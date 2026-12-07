use std::sync::{Arc, Barrier};
use std::thread;

use semantic_cache_rs::domain::{CacheEntry, Vector};
use semantic_cache_rs::error::CacheError;
use semantic_cache_rs::storage::{CacheStore, DashMapStore};

fn item(id: &str, created_at: u64, ttl_seconds: u64) -> CacheEntry {
    CacheEntry {
        id: id.to_owned(),
        prompt: format!("pergunta-{id}"),
        response: format!("resposta-{id}"),
        embedding: Vector::new(vec![0.6, 0.8]).expect("vetor valido"),
        hit_count: 0,
        created_at,
        ttl_seconds,
    }
}

#[test]
fn test_dashmap_store_trait_crud_stats_and_ttl() {
    for bad in [0, 1, 3, 6] {
        assert!(DashMapStore::with_shards(bad).is_err());
        assert!(DashMapStore::with_capacity_and_shards(8, bad).is_err());
    }
    let mut store = DashMapStore::with_shards(8).unwrap();
    assert_eq!((store.shard_count(), store.is_empty()), (8, true));

    store.set("k1".into(), item("e1", 1000, 60)).unwrap();
    let prev = store.insert("k1".into(), item("e1-v2", 1010, 60)).unwrap();
    assert_eq!(prev.unwrap().id, "e1");
    assert_eq!(CacheStore::get(&store, "k1").unwrap().unwrap().id, "e1-v2");
    assert!(CacheStore::get(&store, "ausente").unwrap().is_none());
    assert!(store.evict("k1").unwrap() && !store.evict("k1").unwrap());

    let s = store.stats();
    assert_eq!((s.entries, s.inserts, s.updates), (0, 1, 1));
    assert_eq!((s.hits, s.misses, s.evictions), (1, 1, 1));
    assert!((s.hit_ratio() - 0.5).abs() < f64::EPSILON);

    store.insert("fresh".into(), item("1", 100, 60)).unwrap();
    store.insert("expired".into(), item("2", 100, 10)).unwrap();
    store.insert("immortal".into(), item("3", 100, 0)).unwrap();
    let touched = store.get_entry("fresh", true).unwrap().unwrap();
    assert_eq!(touched.hit_count, 1);
    let err = store.get_fresh("expired", 120).unwrap_err();
    assert_eq!(err, CacheError::TtlExpired("expired".into()));
    assert!(!store.contains_key("expired"));

    store.insert("old".into(), item("4", 10, 5)).unwrap();
    assert_eq!(store.purge_expired(150), 1);
    store.insert("temp-x".into(), item("5", 100, 0)).unwrap();
    assert_eq!(store.retain_entries(|k, _| !k.starts_with("temp-")), 1);
    assert_eq!(store.snapshot().len(), 2);
}

#[test]
fn test_dashmap_store_concurrent_capacity_and_mixed_ops() {
    const THREADS: usize = 16;
    const PER_THREAD: usize = 50;
    const LIMIT: usize = 64;

    let bounded = Arc::new(DashMapStore::with_capacity_and_shards(LIMIT, 16).unwrap());
    let b1 = Arc::new(Barrier::new(THREADS));
    thread::scope(|s| {
        for t in 0..THREADS {
            let (store, b) = (Arc::clone(&bounded), Arc::clone(&b1));
            s.spawn(move || {
                b.wait();
                for i in 0..PER_THREAD {
                    let key = format!("t{t}-k{i}");
                    match store.insert(key.clone(), item(&key, 500, 0)) {
                        Ok(_) => {
                            let upd = item(&format!("{key}-u"), 501, 0);
                            store.insert(key.clone(), upd).unwrap();
                            assert!(store.get_entry(&key, true).unwrap().is_some());
                        }
                        Err(CacheError::CapacityExceeded { max, .. }) => assert_eq!(max, LIMIT),
                        Err(err) => panic!("erro inesperado: {err}"),
                    }
                    assert!(store.len() <= LIMIT);
                }
            });
        }
    });
    let st = bounded.stats();
    assert_eq!((bounded.len(), st.inserts, st.updates), (LIMIT, 64, 64));
    assert_eq!(
        st.capacity_rejections,
        (THREADS * PER_THREAD - LIMIT) as u64
    );

    let shared = Arc::new(DashMapStore::with_shards(16).unwrap());
    let b2 = Arc::new(Barrier::new(12));
    thread::scope(|s| {
        for w in 0..8 {
            let (store, b) = (Arc::clone(&shared), Arc::clone(&b2));
            s.spawn(move || {
                b.wait();
                for i in 0..200 {
                    let key = format!("shared-{}", (w * 13 + i) % 40);
                    store.insert(key.clone(), item(&key, 1000, 10)).unwrap();
                    if i % 3 == 0 {
                        let _ = store.remove(&key).unwrap();
                    }
                }
            });
        }
        for r in 0..4 {
            let (store, b) = (Arc::clone(&shared), Arc::clone(&b2));
            s.spawn(move || {
                b.wait();
                for i in 0..200 {
                    let key = format!("shared-{}", (r + i) % 40);
                    let _ = store.get_entry(&key, false).unwrap();
                    let _ = store.get_fresh(&key, if i % 5 == 0 { 1015 } else { 1005 });
                }
            });
        }
    });
    assert_eq!(shared.len(), shared.snapshot().len());
    let cloned = (*shared).clone();
    assert_eq!(
        (cloned.len(), cloned.clear_all()),
        (shared.len(), shared.len())
    );
    assert!(cloned.is_empty());
}
