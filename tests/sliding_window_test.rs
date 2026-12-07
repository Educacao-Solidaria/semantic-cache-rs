use semantic_cache_rs::domain::{Metadata, SimilarityThreshold, Vector};
use semantic_cache_rs::hash_fast::FastHashBypass;
use semantic_cache_rs::index::{HnswConfig, HnswIndex, KnnIndex, SpaceMetric, VectorIndex};
use semantic_cache_rs::mcp::{
    lookup_vector_cache, store_with_metadata, LookupRequest, LookupResponse, SemanticCacheEngine,
    StoreRequest, StoreResponse,
};
use semantic_cache_rs::metadata_filter::{MetadataFilter, MetadataRegistry, ModelMatchMode};
use semantic_cache_rs::sliding_window::{
    match_sliding_windows, match_windows_filtered, segment_text, segment_with_meter,
    SlidingWindowConfig, WhitespaceMeter,
};
use semantic_cache_rs::storage::DashMapStore;

struct BoxedCache<I>(I, DashMapStore, FastHashBypass, MetadataRegistry);
impl<I: VectorIndex> BoxedCache<I> {
    fn new(idx: I) -> Self {
        Self(
            idx,
            DashMapStore::new(),
            FastHashBypass::new(),
            MetadataRegistry::new(),
        )
    }
    fn add(&mut self, k: &str, p: &str, r: &str, v: &[f32], t: &str, m: &str) {
        let emb = Vector::new(v.to_vec()).unwrap();
        let req = StoreRequest {
            prompt: p.into(),
            response: r.into(),
            embedding: emb,
            ttl_seconds: Some(0),
            tenant_id: Some(t.into()),
        };
        store_with_metadata(
            &mut self.0,
            &self.1,
            &self.2,
            &self.3,
            k.into(),
            &req,
            Metadata::new(t, m),
            100,
        )
        .unwrap();
    }
}
impl<I: VectorIndex> SemanticCacheEngine for BoxedCache<I> {
    fn lookup(&self, req: LookupRequest, th: SimilarityThreshold) -> LookupResponse {
        lookup_vector_cache(&self.0, &self.1, &self.2, None, &req, th, 100).unwrap()
    }
    fn store(&self, _: StoreRequest) -> StoreResponse {
        unreachable!()
    }
    fn count(&self) -> usize {
        self.1.len()
    }
    fn clear(&self) {}
}

#[test]
fn test_sliding_window_segmentation_utf8_overlap_and_custom_meter() {
    assert!(SlidingWindowConfig {
        window_tokens: 0,
        ..Default::default()
    }
    .validate()
    .is_err());
    assert!(SlidingWindowConfig {
        window_tokens: 4,
        overlap_tokens: 4,
        ..Default::default()
    }
    .validate()
    .is_err());
    assert!(SlidingWindowConfig {
        min_window_score: 1.2,
        ..Default::default()
    }
    .validate()
    .is_err());

    let cfg = SlidingWindowConfig {
        window_tokens: 4,
        overlap_tokens: 2,
        max_windows: 16,
        min_window_score: 0.9,
        stop_on_first_hit: false,
    };
    assert!(segment_text("   \n\t ", &cfg).unwrap().is_empty());

    let text = "um dois três quatro cinco seis sete oito nove dez";
    let wins = segment_text(text, &cfg).unwrap();
    let slices: Vec<&str> = wins.iter().map(|w| w.as_str(text)).collect();
    assert_eq!(
        slices,
        [
            "um dois três quatro",
            "três quatro cinco seis",
            "cinco seis sete oito",
            "sete oito nove dez"
        ]
    );
    assert!(wins.iter().all(|w| w.token_count == 4));

    let short = segment_text("ação rápida", &cfg).unwrap();
    assert!(short.len() == 1 && short[0].as_str("ação rápida") == "ação rápida");

    let giant = "é".repeat(11);
    let g_cfg = SlidingWindowConfig {
        window_tokens: 4,
        overlap_tokens: 1,
        max_windows: 2,
        ..cfg
    };
    let gw = segment_with_meter(&giant, &g_cfg, &|s: &str| s.chars().count()).unwrap();
    assert_eq!(
        (gw.len(), gw[0].as_str(&giant), gw[1].as_str(&giant)),
        (2, "éééé", "éééé")
    );

    let bpe = |w: &str| if w.chars().count() > 4 { 2 } else { 1 };
    let bw = segment_with_meter("alpha beta gamma delta", &cfg, &bpe).unwrap();
    assert_eq!(
        bw.iter()
            .map(|w| w.as_str("alpha beta gamma delta"))
            .collect::<Vec<_>>(),
        ["alpha beta", "beta gamma", "gamma delta"]
    );
}

#[test]
fn test_sliding_window_partial_intent_matching_and_filtered_lookup() {
    let mut hc = BoxedCache::new(
        HnswIndex::with_config(2, SpaceMetric::Cosine, HnswConfig::default()).unwrap(),
    );
    hc.add(
        "k1",
        "como ocorre a fotossíntese",
        "Clorofila.",
        &[1.0, 0.0],
        "edu-1",
        "deepseek/deepseek-v3",
    );
    hc.add(
        "k2",
        "intro",
        "Outro.",
        &[0.0, 1.0],
        "edu-2",
        "openai/gpt-4o",
    );

    let long = "ola bom dia tudo bem quero estudar hoje sobre como ocorre a fotossíntese nas plantas verdes obrigado pela ajuda";
    let emb = |s: &str| {
        let v = if s.contains("fotossíntese") {
            [0.99, 0.141]
        } else if s.contains("ola") {
            [0.0, 1.0]
        } else {
            [0.5, 0.866]
        };
        Ok(Vector::new(v.to_vec()).unwrap())
    };
    let cfg = SlidingWindowConfig {
        window_tokens: 5,
        overlap_tokens: 2,
        max_windows: 16,
        min_window_score: 0.92,
        stop_on_first_hit: false,
    };
    let f = MetadataFilter::new()
        .with_tenant("edu-1")
        .with_model("deepseek", ModelMatchMode::Family);
    let res = match_windows_filtered(
        &hc.0,
        &hc.1,
        &hc.2,
        &hc.3,
        &f,
        long,
        &cfg,
        &WhitespaceMeter,
        &emb,
        110,
    )
    .unwrap();
    let best = res.best_match.unwrap();
    assert!(
        res.total_windows >= 5
            && best.hit.cached_response.as_deref() == Some("Clorofila.")
            && best.hit.score >= 0.98
    );

    let mut kc = BoxedCache::new(KnnIndex::new(2).unwrap());
    kc.add("k", "fotossíntese", "R1", &[1.0, 0.0], "edu-1", "m");
    let fcfg = SlidingWindowConfig {
        stop_on_first_hit: true,
        ..cfg
    };
    let r2 =
        match_sliding_windows(&kc, long, Some("edu-1"), &fcfg, &WhitespaceMeter, &emb).unwrap();
    assert!(
        r2.matches.len() == 1
            && r2.best_match.unwrap().hit.cached_response.as_deref() == Some("R1")
    );
}
