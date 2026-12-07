use semantic_cache_rs::domain::{CacheEntry, Vector};
use semantic_cache_rs::error::CacheError;
use semantic_cache_rs::eviction::{EvictionPolicy, LruPolicy, LruStore};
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

fn assert_links_consistent(lru: &LruPolicy, expected_mru: &[&str]) {
    let mru = lru.keys_mru_to_lru();
    let mut lru_rev = lru.keys_lru_to_mru();
    lru_rev.reverse();
    assert_eq!(mru, lru_rev, "lista duplamente encadeada assimetrica");
    assert_eq!(mru, expected_mru);
    assert_eq!(lru.len(), expected_mru.len());
    assert_eq!(lru.peek_mru(), expected_mru.first().copied());
    assert_eq!(lru.peek_victim(), expected_mru.last().copied());
}

#[test]
fn test_lru_policy_doubly_linked_operations_and_slot_reuse() {
    assert!(LruPolicy::try_with_capacity(0).is_err());
    let mut lru = LruPolicy::try_with_capacity(3).unwrap();
    assert!(lru.is_empty());
    assert!(!lru.record_access("ausente"));

    assert_eq!(lru.record_insert("a".into()), None);
    assert_eq!(lru.record_insert("b".into()), None);
    assert_eq!(lru.record_insert("c".into()), None);
    assert_links_consistent(&lru, &["c", "b", "a"]);

    // Acesso ao tail ("a") promove para head (MRU); acesso ao head é no-op seguro.
    assert!(lru.record_access("a"));
    assert!(lru.record_access("a"));
    assert_links_consistent(&lru, &["a", "c", "b"]);

    // Atualização de chave existente no meio ("c") não despeja ninguém.
    assert_eq!(lru.record_insert("c".into()), None);
    assert_links_consistent(&lru, &["c", "a", "b"]);

    // Inserção além da capacidade despeja LRU ("b") e reutiliza slot.
    assert_eq!(lru.record_insert("d".into()).as_deref(), Some("b"));
    assert!(!lru.contains_key("b"));
    assert_links_consistent(&lru, &["d", "c", "a"]);

    // Remoções de meio ("c"), head ("d") e último item ("a").
    assert!(lru.remove("c"));
    assert!(!lru.remove("c"));
    assert_links_consistent(&lru, &["d", "a"]);
    assert!(lru.remove("d"));
    assert_links_consistent(&lru, &["a"]);
    assert_eq!(lru.pop_victim().as_deref(), Some("a"));
    assert_links_consistent(&lru, &[]);

    // Reutiliza slots livres da arena após remoções.
    assert_eq!(lru.record_insert("x".into()), None);
    assert_eq!(lru.record_insert("y".into()), None);
    assert_links_consistent(&lru, &["y", "x"]);
    lru.clear();
    assert_links_consistent(&lru, &[]);
}

#[test]
fn test_lru_policy_edge_capacities_and_unbounded() {
    let mut zero = LruPolicy::with_capacity(0);
    assert_eq!(zero.record_insert("k".into()).as_deref(), Some("k"));
    assert!(zero.is_empty());

    let mut one = LruPolicy::with_capacity(1);
    assert_eq!(one.record_insert("k1".into()), None);
    assert_eq!(one.record_insert("k2".into()).as_deref(), Some("k1"));
    assert_links_consistent(&one, &["k2"]);

    let mut unbounded = LruPolicy::unbounded();
    assert_eq!(unbounded.capacity(), None);
    for k in ["u1", "u2", "u3"] {
        assert_eq!(unbounded.record_insert(k.into()), None);
    }
    assert!(unbounded.record_access("u1"));
    assert_eq!(unbounded.pop_victim().as_deref(), Some("u2"));
    assert_links_consistent(&unbounded, &["u1", "u3"]);
}

#[test]
fn test_lru_store_with_in_memory_and_dashmap_backends() {
    let mut mem = LruStore::new(InMemoryStore::with_capacity(2), 2);
    mem.set("k1".into(), entry("1")).unwrap();
    mem.set("k2".into(), entry("2")).unwrap();
    assert_eq!(mem.get("k1").unwrap().unwrap().id, "1");
    mem.set("k3".into(), entry("3")).unwrap();
    assert!(mem.get("k2").unwrap().is_none());
    assert_eq!(mem.mru_order(), ["k3", "k1"]);
    assert!(mem.evict("k1").unwrap());
    assert_eq!(mem.len(), 1);
    mem.clear().unwrap();
    assert!(mem.is_empty());

    let mut zero = LruStore::new(DashMapStore::new(), 0);
    assert!(matches!(
        zero.set("k".into(), entry("0")),
        Err(CacheError::CapacityExceeded { max: 0, .. })
    ));

    let mut dstore = LruStore::new(DashMapStore::with_capacity(2), 2);
    dstore.set("a".into(), entry("A")).unwrap();
    dstore.set("b".into(), entry("B")).unwrap();
    assert!(dstore.get("a").unwrap().is_some());
    dstore.set("c".into(), entry("C")).unwrap();
    assert_eq!(dstore.store().len(), 2);
    assert_eq!(dstore.into_inner().snapshot().len(), 2);
}
