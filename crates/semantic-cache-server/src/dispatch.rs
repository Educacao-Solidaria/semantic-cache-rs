//! Despachante do protocolo binário IPC v1 (`docs/ipc-v1.md`) sobre `semantic-cache-rs`,
//! `MemoryBudget` e `SledStore`.

use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicU64, AtomicUsize};
use std::sync::{Arc, PoisonError, RwLock};
use std::time::Instant;

use semantic_cache_ipc::frame::{code, encode, error_payload, kind, read_frame, Frame, FrameError};
use semantic_cache_ipc::metrics::{self as ipc_metrics, Index, Lookup, Outcome};
use semantic_cache_ipc::server::{Conn, Handler, Stop};
use semantic_cache_ipc::stream::{chunk_bytes, write_stream};
use semantic_cache_rs::{
    system_unix_secs, CacheEntry, CacheError, DashMapStore, EvictionPolicy, FastHashBypass,
    HnswConfig, HnswIndex, LruPolicy, SearchHit, SpaceMetric, Vector, VectorIndex,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use tokio::io::AsyncWriteExt;

use crate::adaptive_threshold::AdaptiveThreshold;
use crate::admin::{AdminSnapshot, IndexInfo};
use crate::auto_calibrate::{AutoCalibrator, CalibratorConfig};
use crate::config::Config;
use crate::event_stream::{EventBus, EventKind, EventSubscriber};
use crate::fallback::{FallbackPolicy, Reason};
use crate::local_embed::LocalEmbedder;
use crate::memory::{Evictor, MemoryBudget, Reservation};
use crate::multi_dim::DimPolicy;
use crate::openrouter_client::OpenRouterClient;
use crate::otel::{now_nanos, record_disk_io_span, record_hnsw_span, record_simd_span, OtelTracer};
use crate::persistence::SledStore;

type OptSled = Option<Arc<SledStore>>;
type Resv = HashMap<String, Reservation>;
/// Um índice por dimensão (no modo de dimensão única, no máximo um).
type Indexes = BTreeMap<usize, HnswIndex>;
type State = (Indexes, LruPolicy, Resv);
const BAD_EMB: &str = "embedding não finito ou de norma zero";

#[derive(Deserialize)]
pub(crate) struct LookupReq {
    pub(crate) prompt: String,
    pub(crate) embedding: Vec<f32>,
    pub(crate) threshold: Option<f32>,
    pub(crate) chunk_bytes: Option<u64>,
}

#[derive(Deserialize)]
pub(crate) struct StoreReq {
    pub(crate) prompt: String,
    pub(crate) response: String,
    pub(crate) embedding: Vec<f32>,
    pub(crate) ttl_seconds: Option<u64>,
}

#[derive(Debug, Serialize)]
pub struct LookupReply {
    pub hit: bool,
    pub score: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cached_response: Option<String>,
    pub latency_micros: i64,
}

#[derive(Debug)]
pub struct IpcErr(pub &'static str, pub String);
fn bad_req(m: impl Into<String>) -> IpcErr {
    IpcErr(code::BAD_REQUEST, m.into())
}
fn internal<E: std::fmt::Display>(e: E) -> IpcErr {
    IpcErr(code::INTERNAL, e.to_string())
}

#[derive(Debug)]
pub struct ServerCache {
    ttl: u64,
    min: f32,
    adaptive: AdaptiveThreshold,
    openrouter: OpenRouterClient,
    local_embed: Option<Arc<dyn LocalEmbedder>>,
    fallback: FallbackPolicy,
    budget: MemoryBudget,
    sled: OptSled,
    store: DashMapStore,
    bypass: FastHashBypass,
    dims: DimPolicy,
    dim: AtomicUsize,
    state: RwLock<State>,
    hits: AtomicU64,
    misses: AtomicU64,
    seq: AtomicU64,
    events: EventBus,
    tracer: Option<Arc<OtelTracer>>,
    calibrator: AutoCalibrator,
}

impl ServerCache {
    /// # Errors
    /// [`CacheError`] se `max_capacity == 0` ou a leitura inicial do `sled` falhar.
    pub fn new(cfg: &Config, budget: MemoryBudget, sled: OptSled) -> Result<Self, CacheError> {
        let cap = cfg.cache.max_capacity;
        let adaptive = AdaptiveThreshold::new(cfg.similarity.adaptive)
            .map_err(|m| CacheError::Internal(m.into()))?;
        let calibrator = AutoCalibrator::new(CalibratorConfig::default(), cfg.similarity.min_score)
            .map_err(|m| CacheError::Internal(m.into()))?;
        let openrouter = OpenRouterClient::new(cfg.openrouter.clone())
            .map_err(|e| CacheError::Internal(e.to_string()))?;
        let state = RwLock::new((
            BTreeMap::new(),
            LruPolicy::try_with_capacity(cap)?,
            HashMap::new(),
        ));
        let c = Self {
            ttl: cfg.cache.default_ttl_secs,
            min: cfg.similarity.min_score,
            adaptive,
            openrouter,
            local_embed: None,
            fallback: FallbackPolicy::new(cfg.fallback),
            budget,
            sled,
            store: DashMapStore::with_capacity(cap),
            bypass: FastHashBypass::new(),
            dims: DimPolicy::new(&cfg.embedding),
            dim: AtomicUsize::new(0),
            state,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            seq: AtomicU64::new(0),
            events: EventBus::default(),
            tracer: None,
            calibrator,
        };
        if let Some(s) = &c.sled {
            let (now, mut max_seq, mut full) = (system_unix_secs(), 0u64, false);
            for item in s.entries() {
                let (k, e) = item?;
                if let Some(n) = k.strip_prefix("k-").and_then(|v| v.parse().ok()) {
                    max_seq = max_seq.max(n);
                }
                if e.is_expired(now) {
                    let _ = s.remove(&k);
                } else if !full {
                    let b = 64 + e.prompt.len() + e.response.len() + e.embedding.dim() * 4;
                    if let Ok(res) = c.budget.try_reserve(b) {
                        let _ = c.ins(&k, &e, res, false);
                    } else {
                        full = true;
                    }
                }
            }
            c.seq.store(max_seq, Relaxed);
        }
        Ok(c)
    }

    /// Os índices por dimensão e os contadores, para `GET /admin/indexes`.
    #[must_use]
    pub fn admin_snapshot(&self) -> AdminSnapshot {
        let indexes = {
            let st = self.state.read().unwrap_or_else(PoisonError::into_inner);
            let info = |(&dimension, i): (&usize, &HnswIndex)| IndexInfo {
                dimension,
                entries: i.len(),
            };
            st.0.iter().map(info).collect()
        };
        let (h, m) = (self.hits.load(Relaxed), self.misses.load(Relaxed));
        #[allow(clippy::cast_precision_loss)]
        let hit_ratio = h as f64 / (h + m).max(1) as f64;
        AdminSnapshot {
            mode: if self.dims.is_multi() {
                "multi"
            } else {
                "single"
            },
            allowed_dimensions: self.dims.allowed().to_vec(),
            indexes,
            total_entries: self.store.len(),
            hit_count: h,
            miss_count: m,
            hit_ratio,
        }
    }

    /// A política de fallback gracioso ([`crate::fallback`]).
    #[must_use]
    pub const fn fallback(&self) -> &FallbackPolicy {
        &self.fallback
    }

    /// Barramento de eventos de observabilidade do cache.
    #[must_use]
    pub const fn event_bus(&self) -> &EventBus {
        &self.events
    }

    /// Assina os eventos de hit, miss, store e fallback em tempo real.
    #[must_use]
    pub fn subscribe_events(&self) -> EventSubscriber {
        self.events.subscribe()
    }

    /// Conecta um adaptador de embeddings local ([`LocalEmbedder`]) ao cache.
    #[must_use]
    pub fn with_local_embedder(mut self, embedder: Arc<dyn LocalEmbedder>) -> Self {
        self.local_embed = Some(embedder);
        self
    }

    /// Conecta um [`OtelTracer`] para emitir spans filhos de SIMD, HNSW e disco.
    #[must_use]
    pub fn with_tracer(mut self, tracer: Arc<OtelTracer>) -> Self {
        self.tracer = Some(tracer);
        self
    }

    /// Calibrador automático de threshold por feedback.
    #[must_use]
    pub const fn calibrator(&self) -> &AutoCalibrator {
        &self.calibrator
    }

    /// MISS transparente: o gateway segue para o modelo como num MISS comum.
    /// Conta no `miss_count` do STATS (é o que o cliente recebeu); a métrica
    /// `semantic_cache_lookups_total` mantém o `error` já registrado.
    fn fallback_miss(&self, reason: Reason, t0: Instant) -> LookupReply {
        self.fallback.record(reason);
        self.misses.fetch_add(1, Relaxed);
        if reason == Reason::Saturated {
            ipc_metrics::lookup(Lookup::Miss);
        }
        let reason_str = match reason {
            Reason::Saturated => "saturated",
            Reason::Overloaded => "overloaded",
            Reason::Internal => "internal",
            Reason::Timeout => "timeout",
            Reason::Upstream => "upstream",
        };
        let reply = rep(false, 0.0, None, t0);
        crate::semantic_metrics::record_miss();
        self.events.emit(
            EventKind::Fallback,
            Some("fallback"),
            None,
            Some(reply.latency_micros),
            None,
            Some(reason_str),
        );
        reply
    }

    /// LOOKUP sob a política: MISS imediato acima do teto de LOOKUPs
    /// simultâneos, e MISS no lugar de `overloaded`/`internal`.
    ///
    /// # Errors
    /// [`IpcErr`] de cliente (`bad_request`), ou qualquer um com a política
    /// desligada.
    pub(crate) fn guarded_lookup(&self, req: LookupReq) -> Result<LookupReply, IpcErr> {
        let t0 = Instant::now();
        let Some(_slot) = self.fallback.try_enter() else {
            return Ok(self.fallback_miss(Reason::Saturated, t0));
        };
        self.lookup(req)
            .or_else(|e| match self.fallback.absorbs(&e) {
                Some(r) => Ok(self.fallback_miss(r, t0)),
                None => Err(e),
            })
    }

    fn prep_vec(&self, raw: Vec<f32>) -> Result<Vector, IpcErr> {
        let tr = self.tracer.as_deref().filter(|t| t.is_enabled());
        let t0 = tr.map_or(0, |_| now_nanos());
        let dim = raw.len();
        let cur = self.dim.load(Acquire);
        self.dims.check(dim, cur).map_err(bad_req)?;
        let n = raw.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>();
        if raw.is_empty() || raw.iter().any(|x| !x.is_finite()) || !(n > 0.0 && n.is_finite()) {
            record_simd_span(tr, None, "normalize", dim, t0, false);
            return Err(bad_req(BAD_EMB));
        }
        let res = Vector::new(raw).map_err(internal);
        record_simd_span(tr, None, "normalize", dim, t0, res.is_ok());
        res
    }

    fn drop_key(&self, idx: &mut Indexes, resv: &mut Resv, key: &str, ev: bool) -> usize {
        for i in idx.values_mut() {
            let _ = i.remove(key);
        }
        let _ = (self.store.remove(key), self.bypass.invalidate_key(key));
        if let Some(s) = self.sled.as_deref().filter(|_| ev) {
            let tr = self.tracer.as_deref().filter(|t| t.is_enabled());
            let t0 = tr.map_or(0, |_| now_nanos());
            let ok = s.remove(key).is_ok();
            record_disk_io_span(tr, None, "remove", 0, t0, ok);
        }
        resv.remove(key).map_or(0, |r| r.bytes())
    }

    fn ins(&self, key: &str, ent: &CacheEntry, res: Reservation, ev: bool) -> Result<(), IpcErr> {
        let mut g = self.state.write().unwrap_or_else(PoisonError::into_inner);
        let (index, lru, resv) = &mut *g;
        let dim = ent.embedding.dim();
        // Sob a trava de escrita: a primeira gravação fixa `dim` (modo único).
        self.dims
            .check(dim, self.dim.load(Acquire))
            .map_err(bad_req)?;
        if let Entry::Vacant(slot) = index.entry(dim) {
            let h = HnswIndex::with_config(dim, SpaceMetric::Cosine, HnswConfig::default())
                .map_err(internal)?;
            slot.insert(h);
            self.dim.store(dim, Release);
        }
        let own = key.to_owned();
        if let Some(v) = lru.record_insert(own.clone()).filter(|v| v != key) {
            self.drop_key(index, resv, &v, ev);
        }
        let Some(idx) = index.get_mut(&dim) else {
            return Err(internal("índice ausente"));
        };
        let tr = self.tracer.as_deref().filter(|t| t.is_enabled());
        let t0 = tr.map_or(0, |_| now_nanos());
        let up = idx.upsert(own.clone(), &ent.embedding);
        record_hnsw_span(tr, None, "upsert", dim, 1, false, t0, up.is_ok());
        up.map_err(internal)?;
        if let Err(err) = self.store.insert(own.clone(), ent.clone()) {
            let _ = (idx.remove(key), lru.remove(key));
            return Err(internal(err));
        }
        self.bypass.register(&ent.prompt, None, own.clone());
        resv.insert(own, res);
        Ok(())
    }

    pub(crate) fn lookup(&self, req: LookupReq) -> Result<LookupReply, IpcErr> {
        let t0 = Instant::now();
        let dim = req.embedding.len();
        let res = (|| -> Result<(LookupReply, &'static str), IpcErr> {
            let vec = self.prep_vec(req.embedding)?;
            if let Some(t) = req.threshold {
                if !t.is_finite() || !(0.0..=1.0).contains(&t) {
                    return Err(bad_req("threshold inválido"));
                }
            }
            let min = self.adaptive.resolve(&req.prompt, req.threshold, self.min);
            if !min.is_finite() || !(0.0..=1.0).contains(&min) {
                return Err(bad_req("threshold inválido"));
            }
            let now = system_unix_secs();
            if !req.prompt.trim().is_empty() {
                if let Some(f) = self.bypass.lookup(&self.store, &req.prompt, None, now) {
                    return Ok((rep(true, 1.0, Some(f.entry.response), t0), "bypass"));
                }
            }
            let st = self.state.read().unwrap_or_else(PoisonError::into_inner);
            let Some(idx) = st.0.get(&vec.dim()).filter(|i| !i.is_empty()) else {
                return Ok((rep(false, 0.0, None, t0), "hnsw"));
            };
            let s0 = Instant::now();
            let tr = self.tracer.as_deref().filter(|t| t.is_enabled());
            let st0 = tr.map_or(0, |_| now_nanos());
            let mut hits = idx.search(&vec, 8).map_err(internal)?;
            let mut live = pick(&self.store, &hits, min, now);
            if live.is_none() && hits.len() == 8 && hits.last().is_some_and(|h| h.score >= min) {
                hits = idx.search(&vec, idx.len()).map_err(internal)?;
                live = pick(&self.store, &hits, min, now);
            }
            ipc_metrics::search(Index::Hnsw, s0.elapsed());
            record_hnsw_span(
                tr,
                None,
                "search",
                vec.dim(),
                hits.len(),
                live.is_some(),
                st0,
                true,
            );
            let top = hits.first().map_or(0.0, |h| h.score);
            Ok((
                match live {
                    Some((s, r)) => rep(true, s, Some(r), t0),
                    None => rep(false, top, None, t0),
                },
                "hnsw",
            ))
        })();
        match res {
            Ok((r, src)) => {
                let (cnt, lbl, ev_kind) = if r.hit {
                    crate::semantic_metrics::record_hit(src == "bypass", r.score);
                    (&self.hits, Lookup::Hit, EventKind::Hit)
                } else {
                    crate::semantic_metrics::record_miss();
                    (&self.misses, Lookup::Miss, EventKind::Miss)
                };
                cnt.fetch_add(1, Relaxed);
                ipc_metrics::lookup(lbl);
                self.events.emit(
                    ev_kind,
                    Some(src),
                    Some(r.score),
                    Some(r.latency_micros),
                    Some(dim),
                    None,
                );
                Ok(r)
            }
            Err(err) => {
                ipc_metrics::lookup(Lookup::Error);
                Err(err)
            }
        }
    }

    /// Busca por vetor ou consulta embeddings `OpenRouter` sob demanda quando `embedding` é `None`.
    ///
    /// # Errors
    /// [`IpcErr`] se disabled, entrada inválida, timeout, erro HTTP ou dimensão incompatível.
    pub async fn lookup_on_demand(
        &self,
        prompt: String,
        embedding: Option<Vec<f32>>,
        threshold: Option<f32>,
    ) -> Result<LookupReply, IpcErr> {
        let emb = if let Some(e) = embedding {
            e
        } else {
            let bad_t = threshold.is_some_and(|t| !t.is_finite() || !(0.0..=1.0).contains(&t));
            if !bad_t && !prompt.trim().is_empty() {
                let now = system_unix_secs();
                if let Some(f) = self.bypass.lookup(&self.store, &prompt, None, now) {
                    self.hits.fetch_add(1, Relaxed);
                    ipc_metrics::lookup(Lookup::Hit);
                    crate::semantic_metrics::record_hit(true, 1.0);
                    let dim = f.entry.embedding.dim();
                    let reply = rep(true, 1.0, Some(f.entry.response), Instant::now());
                    self.events.emit(
                        EventKind::Hit,
                        Some("bypass"),
                        Some(1.0),
                        Some(reply.latency_micros),
                        Some(dim),
                        None,
                    );
                    return Ok(reply);
                }
            }
            let t0 = Instant::now();
            if let Some(le) = self
                .local_embed
                .as_ref()
                .filter(|e| e.is_enabled())
                .cloned()
            {
                let p = prompt.clone();
                let local_res = tokio::task::spawn_blocking(move || le.embed(&p))
                    .await
                    .map_err(|_| internal("local_embed task falhou"))?;
                match local_res {
                    Ok(e) => {
                        return self.guarded_lookup(LookupReq {
                            prompt,
                            embedding: e,
                            threshold,
                            chunk_bytes: None,
                        });
                    }
                    Err(e) if e.is_client_error() => {
                        ipc_metrics::lookup(Lookup::Error);
                        return Err(bad_req(e.to_string()));
                    }
                    Err(e) if self.fallback.config().enabled => {
                        ipc_metrics::lookup(Lookup::Error);
                        let _ = e;
                        return Ok(self.fallback_miss(Reason::Upstream, t0));
                    }
                    Err(e) => {
                        ipc_metrics::lookup(Lookup::Error);
                        return Err(internal(e));
                    }
                }
            }
            let fetch = self.openrouter.fetch_embedding(&prompt);
            let got = match self.fallback.config().budget() {
                Some(d) => tokio::time::timeout(d, fetch).await.ok(),
                None => Some(fetch.await),
            };
            if let Some(Ok(e)) = got {
                e
            } else {
                ipc_metrics::lookup(Lookup::Error);
                match got.map(Result::unwrap_err) {
                    Some(e) if e.is_client_error() => return Err(bad_req(e.to_string())),
                    Some(e) if !self.fallback.config().enabled => return Err(internal(e)),
                    Some(_) => return Ok(self.fallback_miss(Reason::Upstream, t0)),
                    None => return Ok(self.fallback_miss(Reason::Timeout, t0)),
                }
            }
        };
        let chunk_bytes = None;
        self.guarded_lookup(LookupReq {
            prompt,
            embedding: emb,
            threshold,
            chunk_bytes,
        })
    }

    pub(crate) fn store(&self, req: StoreReq) -> Result<(), IpcErr> {
        if req.prompt.trim().is_empty() || req.response.is_empty() {
            return Err(bad_req("STORE_REQ ilegível"));
        }
        let emb = self.prep_vec(req.embedding)?;
        let dim = emb.dim();
        let len = 64 + req.prompt.len() + req.response.len() + dim * 4;
        let res = self
            .budget
            .try_reserve(len)
            .map_err(|_| IpcErr(code::OVERLOADED, "memória esgotada".into()))?;
        let id = format!("k-{}", self.seq.fetch_add(1, Relaxed) + 1);
        let e = CacheEntry {
            id: id.clone(),
            prompt: req.prompt,
            response: req.response,
            embedding: emb,
            hit_count: 0,
            created_at: system_unix_secs(),
            ttl_seconds: req.ttl_seconds.unwrap_or(self.ttl),
        };
        if let Some(s) = self.sled.as_deref() {
            let tr = self.tracer.as_deref().filter(|t| t.is_enabled());
            let t0 = tr.map_or(0, |_| now_nanos());
            let put = s.put(&id, &e);
            record_disk_io_span(tr, None, "put", len, t0, put.is_ok());
            put.map_err(internal)?;
        }
        if let Err(err) = self.ins(&id, &e, res, true) {
            if let Some(s) = self.sled.as_deref() {
                let _ = s.remove(&id);
            }
            return Err(err);
        }
        self.events
            .emit(EventKind::Store, Some("store"), None, None, Some(dim), None);
        Ok(())
    }
}

impl Evictor for ServerCache {
    fn evict(&self, bytes: usize) {
        let mut g = self.state.write().unwrap_or_else(PoisonError::into_inner);
        let (index, lru, resv) = &mut *g;
        let mut freed = 0;
        while freed < bytes {
            let Some(v) = lru.pop_victim() else { break };
            freed += self.drop_key(index, resv, &v, true);
        }
    }
}

#[derive(Debug, Clone)]
pub struct Dispatcher(pub Arc<ServerCache>);

fn enc<T: Serialize>(k: u8, id: u32, v: &T) -> Result<Vec<u8>, IpcErr> {
    encode(k, 0, id, &serde_json::to_vec(v).map_err(internal)?).map_err(internal)
}

fn parse<T: for<'a> Deserialize<'a>>(b: &[u8], tag: &str) -> Result<T, IpcErr> {
    serde_json::from_slice(b).map_err(|_| bad_req(format!("{tag} ilegível")))
}

impl Dispatcher {
    async fn respond<S: Conn>(&self, conn: &mut S, frame: &Frame) -> Result<Outcome, FrameError> {
        let (id, body) = (frame.request_id, &frame.payload);
        let is_obj =
            || body.is_empty() || serde_json::from_slice::<Map<String, Value>>(body).is_ok();
        let reply: Result<Vec<u8>, IpcErr> = match frame.kind {
            kind::PING if is_obj() => encode(kind::PONG, 0, id, b"").map_err(internal),
            kind::PING | kind::STATS_REQ if !is_obj() => Err(bad_req("frame ilegível")),
            kind::STATS_REQ => {
                let (h, m) = (self.0.hits.load(Relaxed), self.0.misses.load(Relaxed));
                #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
                let r = (h as f64 / (h + m).max(1) as f64) as f32;
                let v = json!({"total_entries": self.0.store.len(), "hit_count": h, "miss_count": m, "hit_ratio": r});
                enc(kind::STATS_RESP, id, &v)
            }
            kind::STORE_REQ => parse(body, "STORE_REQ")
                .and_then(|s| self.0.store(s))
                .and_then(|()| encode(kind::STORE_RESP, 0, id, b"{}").map_err(internal)),
            kind::LOOKUP_REQ | kind::LOOKUP_STREAM_REQ => {
                let stream = frame.kind == kind::LOOKUP_STREAM_REQ;
                match parse(body, "LOOKUP_REQ")
                    .inspect_err(|_| ipc_metrics::lookup(Lookup::Error))
                    .and_then(|q: LookupReq| {
                        Ok((chunk_bytes(q.chunk_bytes), self.0.guarded_lookup(q)?))
                    }) {
                    Ok((cb, r)) if stream => {
                        let (s, sc, l) = (r.cached_response.as_deref(), r.score, r.latency_micros);
                        write_stream(conn, id, s, sc, l, cb).await?;
                        return Ok(Outcome::Ok);
                    }
                    Ok((_, r)) => enc(kind::LOOKUP_RESP, id, &r),
                    Err(e) => Err(e),
                }
            }
            other => {
                let m = format!("kind 0x{other:02x} não suportado");
                Err(IpcErr(code::UNSUPPORTED, m))
            }
        };
        let (bytes, out) = match reply {
            Ok(b) => (b, Outcome::Ok),
            Err(e) => {
                let ep = error_payload(e.0, &e.1);
                (encode(kind::ERROR, 0, id, &ep)?, Outcome::Error)
            }
        };
        conn.write_all(&bytes).await?;
        Ok(out)
    }
}

impl Handler for Dispatcher {
    async fn handle<S: Conn>(&self, mut conn: S, mut stop: Stop) {
        let err = loop {
            let f = tokio::select! { biased; _ = stop.wait_for(|&s| s) => return, r = read_frame(&mut conn) => match r { Ok(Some(f)) => f, Ok(None) => return, Err(e) => break e } };
            let t0 = Instant::now();
            let res = self.respond(&mut conn, &f).await;
            let io = match &res {
                Err(FrameError::Io(e)) => Err(std::io::Error::new(e.kind(), e.to_string())),
                _ => Ok(()),
            };
            let out = res.as_ref().map_or(Outcome::Error, |o| *o);
            ipc_metrics::request(f.kind, out.after_write(&io), t0.elapsed());
            if let Err(e) = res {
                break e;
            }
        };
        if let Some(b) = err.reply() {
            let _ = conn.write_all(&b).await;
        }
    }
}

fn pick(store: &DashMapStore, hits: &[SearchHit], min: f32, now: u64) -> Option<(f32, String)> {
    for h in hits {
        if h.score < min {
            break;
        }
        if let Ok(Some(e)) = store.get_fresh(&h.key, now) {
            return Some((h.score, e.response));
        }
    }
    None
}

fn rep(hit: bool, score: f32, resp: Option<String>, t0: Instant) -> LookupReply {
    let latency_micros = i64::try_from(t0.elapsed().as_micros()).unwrap_or(i64::MAX);
    LookupReply {
        hit,
        score,
        cached_response: resp,
        latency_micros,
    }
}
