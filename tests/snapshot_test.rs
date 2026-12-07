use std::fs;
use std::path::PathBuf;

use semantic_cache_rs::domain::Vector;
use semantic_cache_rs::error::CacheError;
use semantic_cache_rs::index::{HnswConfig, HnswIndex, KnnIndex, SpaceMetric, VectorIndex};
use semantic_cache_rs::snapshot::{SnapshotRecord, VectorSnapshot};

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("semcache-snap-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn test_snapshot_roundtrip_atomic_export_and_index_recovery() {
    let dir = temp_dir("roundtrip");
    let path = dir.join("nested/index.scsn");

    let mut knn = KnnIndex::with_metric(3, SpaceMetric::Cosine).unwrap();
    knn.upsert("doc-1".into(), &Vector::new(vec![1.0, 0.0, 0.0]).unwrap())
        .unwrap();
    knn.upsert("doc-2".into(), &Vector::new(vec![0.8, 0.6, 0.0]).unwrap())
        .unwrap();

    let snap = VectorSnapshot::from_knn(&knn, 1_700_000_000);
    let meta = snap.export_atomic(&path).unwrap();
    assert_eq!((meta.entry_count, meta.dimension), (2, 3));
    assert!(meta.bytes_written > 16 && path.exists());

    // Nenhum arquivo temporário deve sobrar após rename atômico.
    let leftovers: Vec<_> = fs::read_dir(path.parent().unwrap())
        .unwrap()
        .filter_map(Result::ok)
        .filter(|e| e.file_name().to_string_lossy().contains(".tmp."))
        .collect();
    assert!(leftovers.is_empty());

    let loaded = VectorSnapshot::load_verified(&path).unwrap();
    assert_eq!(loaded, snap);

    let restored_knn = loaded.restore_knn().unwrap();
    let restored_hnsw = loaded.restore_hnsw(HnswConfig::default()).unwrap();
    let q = Vector::new(vec![1.0, 0.0, 0.0]).unwrap();
    assert_eq!(restored_knn.search(&q, 1).unwrap()[0].key, "doc-1");
    assert_eq!(restored_hnsw.search(&q, 1).unwrap()[0].key, "doc-1");

    let hnsw_snap = VectorSnapshot::from_hnsw(&restored_hnsw, 1_700_000_100);
    assert_eq!(hnsw_snap.entries.len(), 2);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_snapshot_corruption_detection_and_backup_recovery() {
    let dir = temp_dir("corrupt");
    let primary = dir.join("primary.scsn");
    let backup = dir.join("backup.scsn");

    let mut hnsw =
        HnswIndex::with_config(2, SpaceMetric::Euclidean, HnswConfig::default()).unwrap();
    hnsw.upsert("a".into(), &Vector::new(vec![0.0, 0.0]).unwrap())
        .unwrap();
    let snap1 = VectorSnapshot::from_hnsw(&hnsw, 100);
    snap1.export_with_backup(&primary, &backup).unwrap();
    assert!(!backup.exists());

    hnsw.upsert("b".into(), &Vector::new(vec![3.0, 4.0]).unwrap())
        .unwrap();
    let snap2 = VectorSnapshot::from_hnsw(&hnsw, 200);
    snap2.export_with_backup(&primary, &backup).unwrap();
    assert!(backup.exists());

    // Adultera o snapshot primário -> decode falha com CorruptedData e backup recupera snap1.
    let mut bytes = fs::read(&primary).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 0xFF;
    assert!(matches!(
        VectorSnapshot::decode(&bytes),
        Err(CacheError::CorruptedData(_))
    ));
    assert!(matches!(
        VectorSnapshot::decode(&bytes[..4]),
        Err(CacheError::CorruptedData(_))
    ));
    assert!(VectorSnapshot::decode_with_limit(&fs::read(&primary).unwrap(), 4).is_err());

    fs::write(&primary, &bytes).unwrap();
    let recovered = VectorSnapshot::load_verified_or_backup(&primary, &backup).unwrap();
    assert_eq!(recovered, snap1);

    assert!(VectorSnapshot::from_entries(0, SpaceMetric::Cosine, 0, vec![]).is_err());
    assert!(VectorSnapshot::from_entries(
        2,
        SpaceMetric::Cosine,
        0,
        vec![SnapshotRecord {
            key: "bad".into(),
            vector: vec![1.0]
        }],
    )
    .is_err());
    let _ = fs::remove_dir_all(&dir);
}
