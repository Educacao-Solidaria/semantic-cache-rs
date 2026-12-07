use semantic_cache_rs::domain::{CacheEntry, Vector};
use semantic_cache_rs::error::CacheError;
use semantic_cache_rs::eviction::{EvictionPolicy, LfuPolicy, LfuStore};
use semantic_cache_rs::storage::{CacheStore, DashMapStore, InMemoryStore};

fn entry(id: &str) -> CacheEntry {
    CacheEntry {
        id: id.to_owned(),
        prompt: format!("p-{id}"),
        response: format!("r-{id}"),
        embedding: Vector::new(vec![1.0, 0.0]).expect("vetor valido"),
        hit_count: 0,
        created_at: 100,
        ttl_seconds: 0,
    }
}

#[test]
fn test_lfu_policy_buckets_tie_break_and_heat_decay() {
    let mut lfu = LfuPolicy::with_capacity(3);
    assert!(lfu.is_empty() && !lfu.record_access("ausente"));
    for k in ["hot", "warm", "cold"] {
        assert_eq!(lfu.record_insert(k.into()), None);
    }
    assert!(lfu.record_access("hot") && lfu.record_access("hot") && lfu.record_access("warm"));
    assert_eq!(
        (
            lfu.frequency("hot"),
            lfu.frequency("warm"),
            lfu.frequency("cold")
        ),
        (Some(3), Some(2), Some(1))
    );
    assert_eq!(
        (lfu.min_frequency(), lfu.peek_victim()),
        (Some(1), Some("cold"))
    );

    // Despeja menor freq ("cold"), depois "fresh" (freq=1), depois desempate LRU em freq=2 ("warm").
    assert_eq!(lfu.record_insert("fresh".into()).as_deref(), Some("cold"));
    assert_eq!(lfu.record_insert("fresh2".into()).as_deref(), Some("fresh"));
    assert!(lfu.record_access("fresh2"));
    assert_eq!(
        (lfu.min_frequency(), lfu.peek_victim()),
        (Some(2), Some("warm"))
    );
    assert_eq!(lfu.record_insert("x".into()).as_deref(), Some("warm"));

    assert!(lfu.remove("x") && lfu.min_frequency() == Some(2));
    assert_eq!(lfu.pop_victim().as_deref(), Some("fresh2"));
    assert_eq!(lfu.min_frequency(), Some(3));
    lfu.clear();
    assert!(lfu.is_empty() && lfu.min_frequency().is_none());

    assert!(LfuPolicy::try_with_decay(0, 5).is_err() && LfuPolicy::try_with_decay(3, 0).is_err());
    let mut decayed = LfuPolicy::try_with_decay(2, 6).unwrap();
    assert_eq!(decayed.record_insert("legacy".into()), None);
    assert_eq!(decayed.record_insert("recent".into()), None);
    for _ in 0..3 {
        assert!(decayed.record_access("legacy")); // ops 3..5 -> freq=4
    }
    assert!(decayed.record_access("recent")); // op 6 -> dispara decay: 4->2, 2->1
    assert_eq!(
        (
            decayed.decay_count(),
            decayed.frequency("legacy"),
            decayed.frequency("recent")
        ),
        (1, Some(2), Some(1))
    );
    assert!(decayed.record_access("recent") && decayed.record_access("recent"));
    assert_eq!(
        decayed.record_insert("new".into()).as_deref(),
        Some("legacy")
    );
    assert!(decayed.contains_key("recent") && decayed.contains_key("new"));

    let mut unbounded = LfuPolicy::unbounded();
    unbounded.record_insert("u1".into());
    unbounded.record_insert("u2".into());
    unbounded.record_access("u1");
    unbounded.decay_frequencies();
    assert_eq!(unbounded.pop_victim().as_deref(), Some("u2"));
}

#[test]
fn test_lfu_store_with_backends_and_capacity_zero() {
    let mut mem = LfuStore::new(InMemoryStore::with_capacity(2), 2);
    mem.set("a".into(), entry("A")).unwrap();
    mem.set("b".into(), entry("B")).unwrap();
    assert!(mem.get("a").unwrap().is_some() && mem.get("a").unwrap().is_some());
    mem.set("c".into(), entry("C")).unwrap();
    assert!(mem.get("b").unwrap().is_none() && mem.frequency("a") == Some(3));
    assert!(mem.evict("a").unwrap() && mem.len() == 1);
    mem.clear().unwrap();
    assert!(mem.is_empty());

    let mut zero = LfuStore::new(DashMapStore::new(), 0);
    assert!(matches!(
        zero.set("k".into(), entry("0")),
        Err(CacheError::CapacityExceeded { max: 0, .. })
    ));

    let mut dstore = LfuStore::try_with_decay(DashMapStore::with_capacity(2), 2, 4).unwrap();
    dstore.set("x".into(), entry("X")).unwrap();
    dstore.set("y".into(), entry("Y")).unwrap();
    assert!(dstore.get("x").unwrap().is_some());
    dstore.decay_frequencies();
    assert_eq!((dstore.store().len(), dstore.into_inner().len()), (2, 2));
}
