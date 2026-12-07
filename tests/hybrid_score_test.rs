use semantic_cache_rs::domain::{CacheEntry, Metadata, Vector};
use semantic_cache_rs::hash_fast::FastHashBypass;
use semantic_cache_rs::hybrid_score::{
    lookup_hybrid, rank_hybrid_candidates, score_hybrid, HybridCandidate, HybridScoreConfig,
};
use semantic_cache_rs::index::{HnswConfig, HnswIndex, KnnIndex, SpaceMetric};
use semantic_cache_rs::mcp::{store_with_metadata, LookupRequest, StoreRequest};
use semantic_cache_rs::metadata_filter::{MetadataFilter, MetadataRegistry, ModelMatchMode};
use semantic_cache_rs::storage::DashMapStore;

#[test]
fn test_hybrid_score_validation_saturation_decay_and_ranking() {
    assert!(HybridScoreConfig {
        similarity_weight: 0.6,
        frequency_weight: 0.6,
        ..Default::default()
    }
    .validate()
    .is_err());
    assert!(HybridScoreConfig {
        saturation_hits: 0,
        ..Default::default()
    }
    .validate()
    .is_err());
    assert!(HybridScoreConfig {
        min_similarity: 1.1,
        ..Default::default()
    }
    .validate()
    .is_err());

    let cfg = HybridScoreConfig::default();
    let cold = score_hybrid(0.95, 0, 0, &cfg).unwrap();
    let hot = score_hybrid(0.93, 64, 0, &cfg).unwrap();
    assert!(cold.qualified && hot.qualified && hot.hybrid_score > cold.hybrid_score);
    assert!((hot.frequency_score - 1.0).abs() < 1e-6);

    // Piso min_similarity impede falso hit mesmo com frequência extrema
    let irrelevant = score_hybrid(0.40, 1_000_000, 0, &cfg).unwrap();
    assert!(!irrelevant.qualified);

    // Decaimento temporal por meia-vida reduz bônus de hits antigos
    let dec = HybridScoreConfig {
        recency_half_life_secs: 60,
        ..cfg
    };
    let fresh = score_hybrid(0.93, 64, 0, &dec).unwrap();
    let aged = score_hybrid(0.93, 64, 240, &dec).unwrap();
    assert!(fresh.hybrid_score > aged.hybrid_score);

    let ranked = rank_hybrid_candidates(vec![
        HybridCandidate {
            key: "cold".into(),
            response: "A".into(),
            breakdown: cold,
        },
        HybridCandidate {
            key: "hot".into(),
            response: "B".into(),
            breakdown: hot,
        },
        HybridCandidate {
            key: "irr".into(),
            response: "C".into(),
            breakdown: irrelevant,
        },
    ]);
    assert_eq!(
        ranked.iter().map(|c| c.key.as_str()).collect::<Vec<_>>(),
        ["hot", "cold", "irr"]
    );
}

#[test]
fn test_lookup_hybrid_reranking_touch_and_hnsw_isolation() {
    let (mut knn, store, bp, reg) = (
        KnnIndex::new(2).unwrap(),
        DashMapStore::new(),
        FastHashBypass::new(),
        MetadataRegistry::new(),
    );
    let mut put = |k: &str, p: &str, v: &[f32], hits: u64| {
        let req = StoreRequest {
            prompt: p.into(),
            response: format!("R:{k}"),
            embedding: Vector::new(v.to_vec()).unwrap(),
            ttl_seconds: Some(0),
            tenant_id: Some("t1".into()),
        };
        store_with_metadata(
            &mut knn,
            &store,
            &bp,
            &reg,
            k.into(),
            &req,
            Metadata::new("t1", "deepseek/deepseek-v3"),
            100,
        )
        .unwrap();
        for _ in 0..hits {
            let _ = store.get_entry(k, true);
        }
    };
    put("cold-sim", "p-cold", &[0.95, 0.312], 0);
    put("hot-sim", "p-hot", &[0.93, 0.367], 32);

    let cfg = HybridScoreConfig::default();
    let f = MetadataFilter::new()
        .with_tenant("t1")
        .with_model("deepseek", ModelMatchMode::Family);
    let q = LookupRequest {
        prompt: "nova pergunta".into(),
        embedding: Vector::new(vec![1.0, 0.0]).unwrap(),
        threshold: None,
        tenant_id: Some("t1".into()),
    };
    let res = lookup_hybrid(&knn, &store, &bp, &reg, &q, &f, &cfg, 4, true, 110).unwrap();
    assert!(res.response.hit && res.matched_key.as_deref() == Some("hot-sim"));
    assert_eq!(
        store
            .get_entry("hot-sim", false)
            .unwrap()
            .unwrap()
            .hit_count,
        33
    );

    // Similaridade abaixo de min_similarity não é promovida mesmo após 33 hits
    let q_low = LookupRequest {
        prompt: "longe".into(),
        embedding: Vector::new(vec![0.0, 1.0]).unwrap(),
        threshold: None,
        tenant_id: Some("t1".into()),
    };
    assert!(
        !lookup_hybrid(&knn, &store, &bp, &reg, &q_low, &f, &cfg, 4, true, 110)
            .unwrap()
            .response
            .hit
    );

    // HnswIndex + fast-hash hit com touch_hit e isolamento de tenant
    let mut hnsw = HnswIndex::with_config(2, SpaceMetric::Cosine, HnswConfig::default()).unwrap();
    let (hs, hbp, hreg) = (
        DashMapStore::new(),
        FastHashBypass::new(),
        MetadataRegistry::new(),
    );
    let req_h = StoreRequest {
        prompt: "oi".into(),
        response: "ola".into(),
        embedding: Vector::new(vec![1.0, 0.0]).unwrap(),
        ttl_seconds: Some(0),
        tenant_id: Some("t1".into()),
    };
    store_with_metadata(
        &mut hnsw,
        &hs,
        &hbp,
        &hreg,
        "h1".into(),
        &req_h,
        Metadata::new("t1", "gpt-4o"),
        100,
    )
    .unwrap();
    let q_fast = LookupRequest {
        prompt: "oi".into(),
        embedding: Vector::new(vec![1.0, 0.0]).unwrap(),
        threshold: None,
        tenant_id: Some("t1".into()),
    };
    let fh = lookup_hybrid(
        &hnsw,
        &hs,
        &hbp,
        &hreg,
        &q_fast,
        &MetadataFilter::new().with_tenant("t1"),
        &cfg,
        2,
        true,
        105,
    )
    .unwrap();
    assert!(fh.response.hit && hs.get_entry("h1", false).unwrap().unwrap().hit_count == 1);
    let q_other = LookupRequest {
        tenant_id: Some("t2".into()),
        ..q_fast
    };
    assert!(
        !lookup_hybrid(
            &hnsw,
            &hs,
            &hbp,
            &hreg,
            &q_other,
            &MetadataFilter::new().with_tenant("t2"),
            &cfg,
            2,
            false,
            105
        )
        .unwrap()
        .response
        .hit
    );
    let _: CacheEntry = hs.get_entry("h1", false).unwrap().unwrap();
}
