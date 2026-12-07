use semantic_cache_rs::domain::{Vector, VectorError};
use semantic_cache_rs::error::CacheError;
use semantic_cache_rs::index::{KnnIndex, SpaceMetric, VectorIndex};

fn vec(data: &[f32]) -> Vector {
    Vector::new(data.to_vec()).expect("vetor valido")
}

#[test]
fn test_knn_exact_cosine_top_k_ordering_and_threshold() {
    assert_eq!(
        KnnIndex::new(0).unwrap_err(),
        CacheError::Vector(VectorError::EmptyVector)
    );

    let mut idx = KnnIndex::new(3).unwrap();
    assert!(idx.is_empty() && idx.metric() == SpaceMetric::Cosine);
    assert!(idx.search(&vec(&[1.0, 0.0, 0.0]), 3).unwrap().is_empty());

    idx.upsert("x".into(), &vec(&[1.0, 0.0, 0.0])).unwrap();
    idx.upsert("y".into(), &vec(&[0.0, 1.0, 0.0])).unwrap();
    idx.upsert("diag-a".into(), &vec(&[0.8, 0.6, 0.0])).unwrap();
    idx.upsert("diag-b".into(), &vec(&[1.6, 1.2, 0.0])).unwrap(); // mesma direção -> empate com diag-a
    idx.upsert("neg".into(), &vec(&[-1.0, 0.0, 0.0])).unwrap();
    assert_eq!(idx.len(), 5);

    let q = vec(&[1.0, 0.0, 0.0]);
    let hits = idx.search(&q, 3).unwrap();
    let keys: Vec<&str> = hits.iter().map(|h| h.key.as_str()).collect();
    assert_eq!(keys, ["x", "diag-a", "diag-b"]);
    assert!((hits[0].score - 1.0).abs() < 1e-6);
    assert!((hits[1].score - 0.8).abs() < 1e-6);

    let above = idx.search_above_threshold(&q, 5, 0.9).unwrap();
    assert_eq!(above.len(), 1);
    assert_eq!(above[0].key, "x");
    assert!(idx.search(&q, 0).unwrap().is_empty());
}

#[test]
fn test_knn_upsert_swap_remove_clear_and_validation() {
    let mut idx = KnnIndex::new(2).unwrap();
    idx.upsert("k1".into(), &vec(&[1.0, 0.0])).unwrap();
    idx.upsert("k2".into(), &vec(&[0.0, 1.0])).unwrap();
    idx.upsert("k3".into(), &vec(&[0.6, 0.8])).unwrap();

    // Atualiza k2 para coincidir com [1, 0] sem duplicar entrada.
    idx.upsert("k2".into(), &vec(&[2.0, 0.0])).unwrap();
    assert_eq!((idx.len(), idx.get("k2")), (3, Some([2.0, 0.0].as_slice())));

    // Swap-remove no início move último elemento ("k3") mantendo integridade.
    assert!(idx.remove("k1") && !idx.remove("k1"));
    assert!(!idx.contains_key("k1") && idx.contains_key("k3"));
    assert_eq!(idx.iter().count(), 2);

    let top = idx.search(&vec(&[0.6, 0.8]), 1).unwrap();
    assert_eq!(top[0].key, "k3");

    // Rejeita dimensão incompatível, NaN e norma zero.
    assert!(matches!(
        idx.upsert("bad".into(), &vec(&[1.0])),
        Err(CacheError::Vector(VectorError::DimensionMismatch {
            expected: 2,
            actual: 1
        }))
    ));
    assert!(idx.upsert("nan".into(), &vec(&[f32::NAN, 1.0])).is_err());
    assert_eq!(
        idx.upsert("zero".into(), &vec(&[0.0, 0.0])).unwrap_err(),
        CacheError::Vector(VectorError::ZeroNorm)
    );
    assert_eq!(
        idx.search(&vec(&[0.0, 0.0]), 1).unwrap_err(),
        CacheError::Vector(VectorError::ZeroNorm)
    );

    idx.clear();
    assert!(idx.is_empty());
}

#[test]
fn test_knn_dot_product_and_euclidean_metrics() {
    let mut dot = KnnIndex::with_metric(2, SpaceMetric::DotProduct).unwrap();
    dot.upsert("small".into(), &vec(&[1.0, 0.0])).unwrap();
    dot.upsert("big".into(), &vec(&[5.0, 0.0])).unwrap();
    dot.upsert("zero".into(), &vec(&[0.0, 0.0])).unwrap(); // permitido em DotProduct/Euclidean
    let hits = dot.search(&vec(&[2.0, 0.0]), 2).unwrap();
    assert_eq!((hits[0].key.as_str(), hits[0].score), ("big", 10.0));
    assert_eq!((hits[1].key.as_str(), hits[1].score), ("small", 2.0));

    let mut l2 = KnnIndex::with_metric(2, SpaceMetric::Euclidean).unwrap();
    l2.upsert("origin".into(), &vec(&[0.0, 0.0])).unwrap();
    l2.upsert("near".into(), &vec(&[3.0, 4.0])).unwrap();
    l2.upsert("far".into(), &vec(&[6.0, 8.0])).unwrap();
    let hits = l2.search(&vec(&[0.0, 0.0]), 3).unwrap();
    assert_eq!(hits[0].key, "origin");
    assert!((hits[0].score - 1.0).abs() < 1e-6);
    assert!((hits[1].score - (1.0 / 6.0)).abs() < 1e-6);
    assert!(hits[1].score > hits[2].score);
}
