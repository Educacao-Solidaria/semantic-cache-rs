use semantic_cache_rs::domain::{Vector, VectorError};
use semantic_cache_rs::error::CacheError;
use semantic_cache_rs::index::{HnswConfig, HnswIndex, KnnIndex, SpaceMetric, VectorIndex};

fn unit_from(seed: u64, dim: usize) -> Vector {
    let mut s = seed | 1;
    let mut raw = Vec::with_capacity(dim);
    let mut norm_sq = 0.0f64;
    for _ in 0..dim {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let z = ((s ^ (s >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ (s >> 27))
            .wrapping_mul(0x94D0_49BB_1331_11EB);
        #[allow(clippy::cast_precision_loss)]
        let val = (((z ^ (z >> 31)) >> 40) as f32) / 16_777_216.0 - 0.5;
        norm_sq += f64::from(val) * f64::from(val);
        raw.push(val);
    }
    let norm = norm_sq.sqrt();
    #[allow(clippy::cast_possible_truncation)]
    Vector::new(
        raw.into_iter()
            .map(|x| (f64::from(x) / norm) as f32)
            .collect(),
    )
    .unwrap()
}

#[test]
fn test_hnsw_high_recall_and_dynamic_ops() {
    assert_eq!(
        HnswIndex::new(0).unwrap_err(),
        CacheError::Vector(VectorError::EmptyVector)
    );
    assert!(HnswIndex::with_config(
        4,
        SpaceMetric::Cosine,
        HnswConfig {
            m: 1,
            ..HnswConfig::default()
        }
    )
    .is_err());

    let (dim, k) = (32, 10);
    let (mut exact, mut hnsw) = (KnnIndex::new(dim).unwrap(), HnswIndex::new(dim).unwrap());
    assert!(hnsw.is_empty());

    for i in 0..300u64 {
        let (v, key) = (unit_from(10_000 + i * 7919, dim), format!("doc-{i:03}"));
        exact.upsert(key.clone(), &v).unwrap();
        hnsw.upsert(key, &v).unwrap();
    }
    assert_eq!(hnsw.len(), 300);

    let mut matched = 0usize;
    for q_idx in 0..20u64 {
        let q = unit_from(99_000 + q_idx * 101, dim);
        let (truth, approx) = (exact.search(&q, k).unwrap(), hnsw.search(&q, k).unwrap());
        assert_eq!(approx.len(), k);
        assert!(approx.windows(2).all(|w| w[0].score >= w[1].score));
        matched += approx
            .iter()
            .filter(|a| truth.iter().any(|t| t.key == a.key))
            .count();
    }
    assert!(matched >= 180, "recall@10 abaixo de 0.90: {matched}/200");

    let mut l2 = HnswIndex::with_config(2, SpaceMetric::Euclidean, HnswConfig::default()).unwrap();
    for (key, v) in [("a", [0.0, 0.0]), ("b", [3.0, 4.0]), ("c", [6.0, 8.0])] {
        l2.upsert(key.into(), &Vector::new(v.to_vec()).unwrap())
            .unwrap();
    }
    assert!(l2.get("a").is_some() && l2.contains_key("b"));
    l2.upsert("b".into(), &Vector::new(vec![0.0, 0.0]).unwrap())
        .unwrap();
    assert!(l2.remove("a") && !l2.remove("a"));
    l2.upsert("d".into(), &Vector::new(vec![1.0, 0.0]).unwrap())
        .unwrap();
    let hits = l2.search(&Vector::new(vec![0.0, 0.0]).unwrap(), 2).unwrap();
    assert_eq!(hits[0].key, "b");
    assert!((hits[0].score - 1.0).abs() < 1e-6);
    assert!(l2
        .upsert("bad".into(), &Vector::new(vec![1.0]).unwrap())
        .is_err());
    l2.clear();
    assert!(l2.is_empty() && l2.max_level() == 0);
}
