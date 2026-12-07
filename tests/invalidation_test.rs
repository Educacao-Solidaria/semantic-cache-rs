use semantic_cache_rs::domain::{Metadata, SimilarityThreshold, Vector};
use semantic_cache_rs::hash_fast::FastHashBypass;
use semantic_cache_rs::index::{HnswConfig, HnswIndex, KnnIndex, SpaceMetric, VectorIndex};
use semantic_cache_rs::invalidation::{
    invalidate_selective, matches_glob, InvalidationCriteria, KeyPattern,
};
use semantic_cache_rs::mcp::{
    lookup_filtered, store_vector_cache, store_with_metadata, LookupRequest, StoreRequest,
};
use semantic_cache_rs::metadata_filter::{MetadataFilter, MetadataRegistry, ModelMatchMode};
use semantic_cache_rs::storage::DashMapStore;

fn sreq(p: &str, r: &str, v: &[f32], t: Option<&str>) -> StoreRequest {
    let emb = Vector::new(v.to_vec()).unwrap();
    StoreRequest {
        prompt: p.into(),
        response: r.into(),
        embedding: emb,
        ttl_seconds: Some(0),
        tenant_id: t.map(str::to_owned),
    }
}

#[test]
fn test_key_pattern_glob_and_empty_criteria_guard() {
    assert_eq!(KeyPattern::parse("abc"), KeyPattern::Exact("abc".into()));
    assert_eq!(
        KeyPattern::parse("org:*"),
        KeyPattern::Prefix("org:".into())
    );
    assert_eq!(KeyPattern::parse("*:v2"), KeyPattern::Suffix(":v2".into()));
    assert!(matches!(KeyPattern::parse("doc-??-*"), KeyPattern::Glob(_)));

    assert!(
        KeyPattern::parse("org:*").matches("org:1") && !KeyPattern::parse("org:*").matches("x:1")
    );
    assert!(
        KeyPattern::parse("*:v2").matches("d:v2") && !KeyPattern::parse("*:v2").matches("d:v1")
    );
    assert!(matches_glob("caf?-***-v?", "café-abc-v1") && !matches_glob("caf?", "cafe1"));
    assert!(!matches_glob("a*a*a*a*b", &"a".repeat(40)));

    assert!(InvalidationCriteria::default().is_empty());
    assert!(InvalidationCriteria::by_metadata(MetadataFilter::new()).is_empty());
}

#[test]
fn test_selective_invalidation_across_all_layers_and_indexes() {
    let (mut knn, store, bp, reg) = (
        KnnIndex::new(2).unwrap(),
        DashMapStore::new(),
        FastHashBypass::new(),
        MetadataRegistry::new(),
    );
    let mut put = |k: &str, p: &str, v: &[f32], t: &str, m: &str, tags: &[&str]| {
        let meta = tags
            .iter()
            .fold(Metadata::new(t, m), |acc, &tag| acc.with_tag(tag));
        store_with_metadata(
            &mut knn,
            &store,
            &bp,
            &reg,
            k.into(),
            &sreq(p, &format!("R:{k}"), v, Some(t)),
            meta,
            100,
        )
        .unwrap();
    };
    put(
        "org-a:1",
        "p1",
        &[1.0, 0.0],
        "org-a",
        "openai/gpt-4o",
        &["prod", "v1"],
    );
    put(
        "org-a:2",
        "p2",
        &[0.5, 0.866],
        "org-a",
        "openai/gpt-4o-mini",
        &["staging", "v1"],
    );
    put(
        "org-b:1",
        "p3",
        &[0.0, 1.0],
        "org-b",
        "deepseek/deepseek-v3",
        &["prod", "v2"],
    );
    store_vector_cache(
        &mut knn,
        &store,
        &bp,
        None,
        "tmp:99".into(),
        &sreq("p-tmp", "R:tmp", &[-1.0, 0.0], None),
        100,
    )
    .unwrap();

    assert!(invalidate_selective(
        &mut knn,
        &store,
        &bp,
        &reg,
        &InvalidationCriteria::default()
    )
    .is_err());
    assert_eq!((knn.len(), store.len(), bp.len(), reg.len()), (4, 4, 4, 3));

    let c_tmp = InvalidationCriteria::by_key_pattern(KeyPattern::parse("tmp:*"));
    let r_tmp = invalidate_selective(&mut knn, &store, &bp, &reg, &c_tmp).unwrap();
    assert_eq!(
        (
            r_tmp.matched_keys,
            r_tmp.store_removed,
            r_tmp.index_removed,
            r_tmp.bypass_entries_removed,
            r_tmp.registry_removed
        ),
        (1, 1, 1, 1, 0)
    );

    let c_tag = InvalidationCriteria::by_all_tags(["prod", "v1"]);
    let r_tag = invalidate_selective(&mut knn, &store, &bp, &reg, &c_tag).unwrap();
    assert_eq!(r_tag.invalidated_keys, vec!["org-a:1"]);
    assert_eq!(
        (
            knn.len(),
            store.len(),
            bp.len(),
            reg.len(),
            store.stats().evictions
        ),
        (2, 2, 2, 2, 2)
    );

    let th = SimilarityThreshold::default();
    let ask = |p: &str, v: &[f32], t: &str| {
        let req = LookupRequest {
            prompt: p.into(),
            embedding: Vector::new(v.to_vec()).unwrap(),
            threshold: None,
            tenant_id: Some(t.into()),
        };
        lookup_filtered(
            &knn,
            &store,
            &bp,
            &reg,
            &req,
            &MetadataFilter::new().with_tenant(t),
            th,
            105,
        )
        .unwrap()
        .hit
    };
    assert!(
        !ask("p1", &[1.0, 0.0], "org-a")
            && ask("p2", &[0.5, 0.866], "org-a")
            && ask("p3", &[0.0, 1.0], "org-b")
    );

    let mut hnsw = HnswIndex::with_config(2, SpaceMetric::Cosine, HnswConfig::default()).unwrap();
    let (hs, hb, hr) = (
        DashMapStore::new(),
        FastHashBypass::new(),
        MetadataRegistry::new(),
    );
    let m1 = Metadata::new("t1", "deepseek/deepseek-v3").with_tag("stale");
    let m2 = Metadata::new("t1", "openai/gpt-4o").with_tag("fresh");
    store_with_metadata(
        &mut hnsw,
        &hs,
        &hb,
        &hr,
        "h-1".into(),
        &sreq("q1", "r1", &[1.0, 0.0], Some("t1")),
        m1,
        100,
    )
    .unwrap();
    store_with_metadata(
        &mut hnsw,
        &hs,
        &hb,
        &hr,
        "h-2".into(),
        &sreq("q2", "r2", &[0.0, 1.0], Some("t1")),
        m2,
        100,
    )
    .unwrap();

    let mut crit = InvalidationCriteria::by_any_tag(["stale", "missing"]);
    crit.metadata = Some(
        MetadataFilter::new()
            .with_tenant("t1")
            .with_model("deepseek", ModelMatchMode::Family),
    );
    let r_h = invalidate_selective(&mut hnsw, &hs, &hb, &hr, &crit).unwrap();
    assert_eq!(
        (r_h.matched_keys, hnsw.len(), hs.len(), hb.len(), hr.len()),
        (1, 1, 1, 1, 1)
    );
    assert!(hs.contains_key("h-2") && !hs.contains_key("h-1"));
}
