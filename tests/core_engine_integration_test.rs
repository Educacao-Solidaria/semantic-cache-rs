//! Suíte formal de integração do core engine (Fase 2) validando pipelines
//! completos multi-tenant e cumprimento da meta de latência < 2ms.

use std::fs;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Barrier, Mutex, PoisonError, RwLock};
use std::time::{Duration, Instant};

use semantic_cache_rs::{
    deserialize_entry, invalidate_selective, lookup_filtered, lookup_hybrid, lookup_vector_cache,
    match_windows_filtered, serialize_entry, store_with_metadata, DashMapStore, EvictionPolicy,
    FastHashBypass, HnswConfig, HnswIndex, HybridLookupResult, HybridScoreConfig,
    InvalidationCriteria, KnnIndex, LookupRequest, LookupResponse, LookupToolOutput, LruPolicy,
    MatchLevel, McpCallToolRequest, McpContent, Metadata, MetadataFilter, MetadataRegistry,
    ModelMatchMode, SemanticCacheEngine, SemanticCacheLookupTool, SemanticCacheStoreTool,
    SimilarityThreshold, SlidingWindowConfig, SpaceMetric, StoreRequest, StoreResponse,
    StoreToolOutput, TtlConfig, TtlManager, Vector, VectorIndex, VectorSnapshot, WhitespaceMeter,
    SEMANTIC_CACHE_LOOKUP_TOOL, SEMANTIC_CACHE_STORE_TOOL,
};

static SLA_LOCK: Mutex<()> = Mutex::new(());
#[cfg(not(debug_assertions))]
const SLA_RELEASE_US: u64 = 2_000;
#[cfg(debug_assertions)]
const SLA_DEBUG_P95_US: u64 = 100_000;
type Pct = (u64, u64, u64, u64);
type Hyb = HybridLookupResult;

fn pct(s: &mut [u64]) -> Pct {
    assert!(!s.is_empty());
    s.sort_unstable();
    let at = |p: usize| s[(s.len() * p).div_ceil(100) - 1];
    (at(50), at(95), at(99), *s.last().unwrap())
}

fn check_sla(tag: &str, w: Pct, r: Pct) {
    assert!(w.0 <= w.1 && w.1 <= w.2 && w.2 <= w.3 && r.0 <= r.1 && r.1 <= r.2 && r.2 <= r.3);
    #[cfg(not(debug_assertions))]
    assert!(
        w.0 < SLA_RELEASE_US / 2 && w.1 < SLA_RELEASE_US && r.1 < SLA_RELEASE_US,
        "{tag}: {w:?} {r:?}"
    );
    #[cfg(debug_assertions)]
    assert!(
        w.1 < SLA_DEBUG_P95_US && r.1 < SLA_DEBUG_P95_US,
        "{tag}: debug {w:?} {r:?}"
    );
    println!(
        "{tag}: p50={}us p95={}us p99={}us (eng={}us)",
        w.0, w.1, w.2, r.1
    );
}

#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn uvec(seed: u64, dim: usize) -> Vector {
    let (mut s, mut raw, mut sq) = (seed | 1, Vec::with_capacity(dim), 0.0f64);
    for _ in 0..dim {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let z = ((s ^ (s >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ (s >> 27))
            .wrapping_mul(0x94D0_49BB_1331_11EB);
        let v = (((z ^ (z >> 31)) >> 40) as f32) / 16_777_216.0 - 0.5;
        sq += f64::from(v) * f64::from(v);
        raw.push(v);
    }
    let norm = sq.sqrt().max(1e-12);
    let data = raw
        .into_iter()
        .map(|x| (f64::from(x) / norm) as f32)
        .collect();
    Vector::new(data).unwrap()
}

#[allow(clippy::cast_possible_truncation)]
fn near(base: &Vector, cos: f32, seed: u64) -> Vector {
    let (mut orth, mut sq) = (uvec(seed, base.dim()), 0.0f64);
    let proj = base.dot(&orth).unwrap();
    for (o, &b) in orth.data.iter_mut().zip(&base.data) {
        *o -= proj * b;
        sq += f64::from(*o) * f64::from(*o);
    }
    let (onorm, sin) = (sq.sqrt().max(1e-12), (1.0 - cos * cos).max(0.0).sqrt());
    let data = base
        .data
        .iter()
        .zip(&orth.data)
        .map(|(&b, &o)| cos * b + sin * ((f64::from(o) / onorm) as f32))
        .collect();
    Vector::new(data).unwrap()
}

fn bench_op(warmup: usize, n: usize, mut op: impl FnMut() -> u64) -> (Pct, Pct) {
    (0..warmup).for_each(|_| {
        std::hint::black_box(op());
    });
    let (mut w, mut r) = (Vec::with_capacity(n), Vec::with_capacity(n));
    for _ in 0..n {
        let t0 = Instant::now();
        r.push(std::hint::black_box(op()));
        w.push(u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX));
    }
    (pct(&mut w), pct(&mut r))
}

fn lq(p: &str, embedding: Vector, threshold: Option<f32>, t: &str) -> LookupRequest {
    LookupRequest {
        prompt: p.into(),
        embedding,
        threshold,
        tenant_id: Some(t.into()),
    }
}

fn mcp(name: &str, arguments: serde_json::Value) -> McpCallToolRequest {
    McpCallToolRequest {
        name: name.into(),
        arguments,
    }
}

struct Engine<I> {
    idx: RwLock<I>,
    store: Arc<DashMapStore>,
    bypass: FastHashBypass,
    reg: MetadataRegistry,
    lru: Mutex<LruPolicy>,
    clock: Arc<AtomicU64>,
    seq: AtomicU64,
}

impl Engine<HnswIndex> {
    fn hnsw(dim: usize, cap: usize, now: u64, cfg: HnswConfig) -> Self {
        let idx = HnswIndex::with_config(dim, SpaceMetric::Cosine, cfg).unwrap();
        Self::new(idx, cap, now)
    }
}

impl<I: VectorIndex> Engine<I> {
    fn new(idx: I, cap: usize, now: u64) -> Self {
        Self {
            idx: RwLock::new(idx),
            store: Arc::new(DashMapStore::with_capacity(cap)),
            bypass: FastHashBypass::new(),
            reg: MetadataRegistry::new(),
            lru: Mutex::new(LruPolicy::try_with_capacity(cap).unwrap()),
            clock: Arc::new(AtomicU64::new(now)),
            seq: AtomicU64::new(1),
        }
    }
    fn now(&self) -> u64 {
        self.clock.load(Ordering::Acquire)
    }
    fn ctx(&self) -> (&DashMapStore, &FastHashBypass, &MetadataRegistry, u64) {
        (&self.store, &self.bypass, &self.reg, self.now())
    }
    fn put_req(&self, k: String, req: &StoreRequest, m: Metadata) -> StoreResponse {
        let mut idx = self.idx.write().unwrap();
        let mut pol = self.lru.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(v) = pol.record_insert(k.clone()).filter(|v| v != &k) {
            let _ = (self.store.remove(&v), idx.remove(&v));
            let _ = (self.bypass.invalidate_key(&v), self.reg.remove(&v));
        }
        let (s, b, r, now) = self.ctx();
        if let Ok(resp) = store_with_metadata(&mut *idx, s, b, r, k.clone(), req, m, now) {
            return resp;
        }
        pol.remove(&k);
        StoreResponse {
            success: false,
            entry_id: String::new(),
            total_entries: s.len(),
        }
    }
    fn put(&self, k: &str, p: &str, emb: Vector, ttl: u64, m: &Metadata) {
        let t = (!m.tenant_id.is_empty()).then(|| m.tenant_id.clone());
        let r = StoreRequest {
            prompt: p.into(),
            response: format!("R:{k}"),
            embedding: emb,
            ttl_seconds: Some(ttl),
            tenant_id: t,
        };
        assert!(self.put_req(k.into(), &r, m.clone()).success);
    }
    fn ask(&self, q: &LookupRequest, f: &MetadataFilter, min_score: f32) -> LookupResponse {
        let (g, (s, b, r, now)) = (self.idx.read().unwrap(), self.ctx());
        lookup_filtered(&*g, s, b, r, q, f, SimilarityThreshold { min_score }, now).unwrap()
    }
    fn hyb(&self, q: &LookupRequest, f: &MetadataFilter, c: &HybridScoreConfig, k: usize) -> Hyb {
        let (g, (s, b, r, now)) = (self.idx.read().unwrap(), self.ctx());
        let res = lookup_hybrid(&*g, s, b, r, q, f, c, k, true, now).unwrap();
        if let Some(k) = res.matched_key.as_deref() {
            self.lru.lock().unwrap().record_access(k);
        }
        res
    }
}

impl<I: VectorIndex> SemanticCacheEngine for Engine<I> {
    fn lookup(&self, req: LookupRequest, th: SimilarityThreshold) -> LookupResponse {
        let tenant_id = Some(req.tenant_id.clone().unwrap_or_default());
        let allow_shared_tenant = req.tenant_id.is_none();
        let f = MetadataFilter {
            tenant_id,
            allow_shared_tenant,
            ..Default::default()
        };
        self.ask(&req, &f, th.min_score)
    }
    fn store(&self, req: StoreRequest) -> StoreResponse {
        let k = format!("eng-{}", self.seq.fetch_add(1, Ordering::Relaxed));
        let m = Metadata::new(req.tenant_id.as_deref().unwrap_or(""), "default-model");
        self.put_req(k, &req, m)
    }
    fn count(&self) -> usize {
        self.store.len()
    }
    fn clear(&self) {
        let mut idx = self.idx.write().unwrap();
        let keys = self.store.snapshot();
        self.store.clear_all();
        self.bypass.clear();
        self.reg.clear();
        for (k, _) in keys {
            let _ = idx.remove(&k);
        }
        self.lru.lock().unwrap().clear();
    }
}

#[test]
fn test_core_engine_e2e_mcp_pipeline_tenant_isolation_eviction_and_ttl() {
    let eng = Arc::new(Engine::hnsw(64, 4, 1_000, HnswConfig::default()));
    let clk = Arc::clone(&eng.clock);
    let tcfg = TtlConfig::new(120, Duration::from_millis(50)).unwrap();
    let clk_fn = Arc::new(move || clk.load(Ordering::Acquire));
    let ttl = TtlManager::with_clock(Arc::clone(&eng.store), tcfg, clk_fn).unwrap();
    let st = SemanticCacheStoreTool::new(Arc::clone(&eng))
        .with_vector_validation(64, true)
        .with_default_ttl(120)
        .with_max_response_bytes(512);
    let lt = SemanticCacheLookupTool::new(Arc::clone(&eng)).with_vector_validation(64, true);

    let [vb, vh, vm, vp, vc] = [11, 22, 33, 44, 55].map(|s| uvec(s, 64));
    let args = serde_json::json!({"prompt": "mitose", "response": "Divisao.", "embedding": vb.data, "tenant_id": "org-a"});
    let s_req = mcp(SEMANTIC_CACHE_STORE_TOOL, args);
    let put_res = st.handle_call(&s_req).unwrap();
    let put_out: StoreToolOutput =
        serde_json::from_value(put_res.structured_content.unwrap()).unwrap();
    assert!(!put_res.is_error && put_out.success && put_out.ttl_applied_seconds == 120);

    let ma = Metadata::new("org-a", "gpt-4o");
    let mb = Metadata::new("org-b", "deepseek");
    eng.put("b-hist", "mitose", vh.clone(), 0, &mb);
    eng.put("a-math", "pitagoras", vm.clone(), 30, &ma);
    eng.put("a-phys", "newton", vp, 0, &ma);

    let l_args =
        serde_json::json!({"prompt": "mitose", "embedding": vh.data, "tenant_id": "org-a"});
    let l_req = mcp(SEMANTIC_CACHE_LOOKUP_TOOL, l_args);
    let l_res = lt.handle_call(&l_req).unwrap();
    let McpContent::Text { text } = &l_res.content[0];
    let exact: LookupToolOutput = serde_json::from_str(text).unwrap();
    assert!(exact.hit && exact.match_level == MatchLevel::ExactHit);
    assert_eq!(exact.cached_response.as_deref(), Some("Divisao."));

    let q_sem = lq("divisao?", near(&vb, 0.96, 777), Some(0.92), "org-a");
    let sem = lt.lookup(q_sem).unwrap();
    let beta = lt.lookup(lq("mitose", vb.clone(), None, "org-b")).unwrap();
    assert!(sem.hit && sem.match_level == MatchLevel::SemanticHit);
    assert_eq!(beta.cached_response.as_deref(), Some("R:b-hist"));

    let fa = MetadataFilter::new().with_tenant("org-a");
    let hc = HybridScoreConfig::default();
    let _ = eng.hyb(&lq("mitose", vb, None, "org-a"), &fa, &hc, 2);
    eng.put("a-chem", "covalente", vc, 0, &ma);
    assert_eq!(eng.count(), 4);
    assert!(!eng.store.contains_key("b-hist") && !eng.idx.read().unwrap().contains_key("b-hist"));

    eng.clock.store(1_045, Ordering::Release);
    assert_eq!(ttl.sweep_now(), 1);
    let exp = eng.ask(&lq("pitagoras", vm, None, "org-a"), &fa, 0.90);
    assert!(!exp.hit && eng.store.contains_key("a-phys") && !eng.store.contains_key("a-math"));
}

#[test]
fn test_core_engine_hybrid_sliding_window_invalidation_and_snapshot_recovery() {
    let eng = Engine::hnsw(32, 16, 500, HnswConfig::default());
    let base = uvec(901, 32);
    let miss_v = uvec(1234, 32);
    let ds = Metadata::new("edu-1", "deepseek/deepseek-v3").with_tag("v1");
    let ds_hot = ds.clone().with_tag("hot");
    let gpt = Metadata::new("edu-1", "openai/gpt-4o");
    let hot_v = near(&base, 0.935, 903);
    eng.put("ds-cold", "fotossintese", near(&base, 0.955, 902), 0, &ds);
    eng.put("ds-hot", "clorofila e luz", hot_v, 0, &ds_hot);
    eng.put("gpt-keep", "bhaskara", uvec(904, 32), 0, &gpt);
    for _ in 0..32 {
        let _ = eng.store.get_entry("ds-hot", true).unwrap();
    }

    let f_ds = MetadataFilter::new()
        .with_tenant("edu-1")
        .with_model("deepseek", ModelMatchMode::Family);
    let hc = HybridScoreConfig::default();
    let hyb = eng.hyb(&lq("q", base.clone(), None, "edu-1"), &f_ds, &hc, 4);
    assert!(hyb.response.hit && hyb.matched_key.as_deref() == Some("ds-hot"));
    let hot_entry = eng.store.get_entry("ds-hot", false).unwrap().unwrap();
    assert_eq!(hot_entry.hit_count, 33);

    let mut sw_cfg = SlidingWindowConfig {
        window_tokens: 5,
        overlap_tokens: 2,
        ..Default::default()
    };
    (sw_cfg.max_windows, sw_cfg.min_window_score) = (16, 0.90);
    let txt = "bom dia professor quero estudar sobre clorofila e luz nas plantas obrigado";
    let fh = f_ds.clone().with_tag("hot");
    let emb = |s: &str| Ok([&miss_v, &base][usize::from(s.contains("clorofila"))].clone());
    let sw = {
        let (g, (s, b, r, now)) = (eng.idx.read().unwrap(), eng.ctx());
        match_windows_filtered(&*g, s, b, r, &fh, txt, &sw_cfg, &WhitespaceMeter, &emb, now)
            .unwrap()
    };
    let best = sw.best_match.unwrap();
    assert_eq!(best.hit.cached_response.as_deref(), Some("R:ds-hot"));

    let mut crit = InvalidationCriteria::by_all_tags(["v1"]);
    crit.metadata = Some(f_ds);
    let mut wg = eng.idx.write().unwrap();
    let rep = invalidate_selective(&mut *wg, &eng.store, &eng.bypass, &eng.reg, &crit).unwrap();
    drop(wg);
    assert!(rep.invalidated_keys == ["ds-cold", "ds-hot"] && eng.count() == 1);

    let dir = std::env::temp_dir().join(format!("semcache-integ-snap-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let (primary, backup) = (dir.join("primary.scsn"), dir.join("backup.scsn"));
    let snap1 = VectorSnapshot::from_hnsw(&eng.idx.read().unwrap(), eng.now());
    snap1.export_with_backup(&primary, &backup).unwrap();
    let mut snap2 = snap1.clone();
    snap2.created_at_secs += 50;
    snap2.export_with_backup(&primary, &backup).unwrap();
    let mut raw = fs::read(&primary).unwrap();
    let last = raw.len() - 1;
    raw[last] ^= 0xAA;
    fs::write(&primary, raw).unwrap();

    let rec = VectorSnapshot::load_verified_or_backup(&primary, &backup).unwrap();
    assert_eq!(rec, snap1);
    let h_rest = rec.restore_hnsw(HnswConfig::default()).unwrap();
    assert!(h_rest.contains_key("gpt-keep") && rec.restore_knn().unwrap().contains_key("gpt-keep"));
    let entry = eng.store.get_entry("gpt-keep", false).unwrap().unwrap();
    let bytes = serialize_entry(&entry).unwrap();
    assert_eq!(deserialize_entry(&bytes).unwrap().response, "R:gpt-keep");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_core_engine_sub_2ms_latency_sla_across_hot_paths() {
    let _guard = SLA_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    #[cfg(not(debug_assertions))]
    const DIM: usize = 384;
    #[cfg(debug_assertions)]
    const DIM: usize = 128;
    const N: usize = 256;

    let mut hcfg = HnswConfig::default();
    (hcfg.ef_construction, hcfg.ef_search, hcfg.seed) = (32, 24, 0x5050);
    let hnsw_eng = Engine::hnsw(DIM, N + 16, 1_000, hcfg);
    let knn_eng = Engine::new(KnnIndex::new(DIM).unwrap(), 128, 1_000);
    let mut anchor = None;
    for i in 0..N {
        let v = uvec(50_000 + i as u64 * 17, DIM);
        let t = if i % 2 == 0 { "t-even" } else { "t-odd" };
        if i == N / 2 {
            anchor = Some(v.clone());
        }
        let (k, p) = (format!("k-{i:04}"), format!("p-{i}"));
        let m = Metadata::new(t, "deepseek/deepseek-v3").with_tag("prod");
        hnsw_eng.put(&k, &p, v.clone(), 3600, &m);
        if i < 128 {
            knn_eng.put(&k, &p, v, 3600, &m);
        }
    }

    let fe = MetadataFilter::new()
        .with_tenant("t-even")
        .with_model("deepseek", ModelMatchMode::Family);
    let fq = lq(&format!("p-{}", N / 2), uvec(999_999, DIM), None, "t-even");
    let (fw, fr) = bench_op(32, 300, || {
        let r = hnsw_eng.ask(&fq, &fe, 0.90);
        assert!(r.hit && (r.score - 1.0).abs() < 1e-6);
        r.latency_us
    });
    check_sla("fast_hash_bypass", fw, fr);

    let sq_v = near(&anchor.unwrap(), 0.985, 77_777);
    let sq = lq("consulta hnsw", sq_v, Some(0.92), "t-even");
    let th = SimilarityThreshold::default();
    let (hw, hr) = bench_op(24, 200, || {
        let (g, (s, b, _, now)) = (hnsw_eng.idx.read().unwrap(), hnsw_eng.ctx());
        let r = lookup_vector_cache(&*g, s, b, None, &sq, th, now).unwrap();
        assert!(r.hit && r.score >= 0.95);
        r.latency_us
    });
    check_sla("hnsw_semantic_lookup", hw, hr);
    assert!(fw.0 <= hw.0.saturating_add(50));

    let kv = near(&uvec(50_000 + 40 * 17, DIM), 0.98, 88_888);
    let kq = lq("consulta knn", kv, None, "t-even");
    let mut hc = HybridScoreConfig::default();
    (hc.min_similarity, hc.min_hybrid_score) = (0.85, 0.80);
    let (kw, kr) = bench_op(24, 200, || {
        let r = knn_eng.hyb(&kq, &fe, &hc, 8);
        assert!(r.response.hit);
        r.response.latency_us
    });
    check_sla("knn_hybrid_lookup", kw, kr);

    let mq = lq("distante", uvec(424_242, DIM), Some(0.95), "t-even");
    let (mw, mr) = bench_op(16, 150, || {
        let r = hnsw_eng.ask(&mq, &fe, 0.95);
        assert!(!r.hit);
        r.latency_us
    });
    check_sla("hnsw_semantic_miss", mw, mr);
}

#[test]
fn test_core_engine_concurrent_readers_writers_consistency_and_latency() {
    let _guard = SLA_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    const DIM: usize = 128;
    const CAP: usize = 128;
    let eng = Arc::new(Engine::hnsw(DIM, CAP, 2_000, HnswConfig::default()));
    let mut seeds = Vec::with_capacity(64);
    for i in 0..64 {
        let v = uvec(70_000 + i as u64, DIM);
        let t = if i % 2 == 0 { "org-1" } else { "org-2" };
        let (k, p) = (format!("seed-{t}-{i:03}"), format!("sp-{i}"));
        eng.put(&k, &p, v.clone(), 0, &Metadata::new(t, "gpt-4o"));
        seeds.push((i, t, v));
    }

    let (readers, writers, r_ops, w_ops) = (6usize, 2usize, 80usize, 48usize);
    let barrier = Arc::new(Barrier::new(readers + writers));
    let latencies: Mutex<Vec<u64>> = Mutex::new(Vec::with_capacity(readers * r_ops));
    let tool = SemanticCacheLookupTool::new(Arc::clone(&eng)).with_vector_validation(DIM, true);

    std::thread::scope(|s| {
        for r in 0..readers {
            let (b, lt, buf, sr) = (&barrier, &tool, &latencies, &seeds);
            s.spawn(move || {
                b.wait();
                let mut local = Vec::with_capacity(r_ops);
                for i in 0..r_ops {
                    let (idx, t, ref v) = sr[(r * 11 + i) % sr.len()];
                    let seed = (r * 1000 + i) as u64;
                    let (p, emb) = if i % 2 == 0 {
                        (format!("sp-{idx}"), v.clone())
                    } else {
                        (format!("q-{r}-{i}"), near(v, 0.97, seed))
                    };
                    let other = if t == "org-1" { "org-2" } else { "org-1" };
                    let out = lt.lookup(lq(&p, emb, Some(0.90), t)).unwrap();
                    let resp = out.cached_response.as_deref();
                    assert!(resp.is_none_or(|x| !x.contains(other)));
                    local.push(out.latency_us);
                }
                buf.lock().unwrap().extend(local);
            });
        }
        for w in 0..writers {
            let (b, e) = (&barrier, Arc::clone(&eng));
            s.spawn(move || {
                b.wait();
                for i in 0..w_ops {
                    let t = if (w + i) % 2 == 0 { "org-1" } else { "org-2" };
                    let ttl = if i % 5 == 0 { 10 } else { 0 };
                    let v = uvec(80_000 + (w * 500 + i) as u64, DIM);
                    let (k, p) = (format!("dyn-{t}-{w}-{i}"), format!("dp-{w}-{i}"));
                    e.put(&k, &p, v, ttl, &Metadata::new(t, "gpt-4o"));
                }
            });
        }
    });

    let mut samples = latencies.into_inner().unwrap();
    let stats = pct(&mut samples);
    check_sla("concurrent_mixed", stats, stats);
    assert!(eng.count() <= CAP && eng.store.stats().hits > 0 && eng.bypass.stats().hits > 0);
    let idx = eng.idx.read().unwrap();
    assert_eq!(idx.len(), eng.store.len());
    for (k, _) in eng.store.snapshot() {
        assert!(idx.contains_key(&k) && eng.reg.get(&k).is_some());
    }
    let hits = idx.search(&uvec(70_000, DIM), 8).unwrap();
    assert!(!hits.is_empty() && hits.iter().all(|h| eng.store.contains_key(&h.key)));
}
