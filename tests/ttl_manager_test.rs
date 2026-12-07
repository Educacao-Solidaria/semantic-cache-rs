use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use semantic_cache_rs::domain::{CacheEntry, Vector};
use semantic_cache_rs::storage::DashMapStore;
use semantic_cache_rs::ttl::{system_unix_secs, TtlConfig, TtlManager};

fn entry(id: &str, created_at: u64, ttl_seconds: u64) -> CacheEntry {
    CacheEntry {
        id: id.to_owned(),
        prompt: format!("p-{id}"),
        response: format!("r-{id}"),
        embedding: Vector::new(vec![0.8, 0.6]).expect("vetor valido"),
        hit_count: 0,
        created_at,
        ttl_seconds,
    }
}

#[test]
fn test_ttl_config_helpers_and_manual_sweep() {
    assert!(TtlConfig::new(60, Duration::ZERO).is_err());
    let cfg = TtlConfig::new(120, Duration::from_millis(50)).unwrap();
    assert_eq!(TtlConfig::default().sweep_interval, Duration::from_secs(30));
    assert!(system_unix_secs() > 0);

    let store = Arc::new(DashMapStore::new());
    store.insert("immortal".into(), entry("1", 100, 0)).unwrap();
    store.insert("short".into(), entry("2", 100, 10)).unwrap();
    store.insert("long".into(), entry("3", 100, 100)).unwrap();

    let clock = Arc::new(AtomicU64::new(105));
    let clk = Arc::clone(&clock);
    let mgr = TtlManager::with_clock(
        Arc::clone(&store),
        cfg,
        Arc::new(move || clk.load(Ordering::Acquire)),
    )
    .unwrap();

    assert_eq!(
        (mgr.resolve_ttl(None), mgr.resolve_ttl(Some(15))),
        (120, 15)
    );
    assert_eq!(TtlManager::remaining_ttl(&entry("x", 100, 0), 105), None);
    assert_eq!(
        TtlManager::remaining_ttl(&entry("x", 100, 10), 105),
        Some(5)
    );
    assert!(!TtlManager::is_expired_at(100, 10, 110));
    assert!(TtlManager::is_expired_at(100, 10, 111));
    assert!(!TtlManager::is_expired_at(100, u64::MAX, u64::MAX));

    assert_eq!(mgr.sweep_now(), 0);
    clock.store(120, Ordering::Release);
    assert_eq!(mgr.sweep_now(), 1);
    assert!(
        !store.contains_key("short")
            && store.contains_key("long")
            && store.contains_key("immortal")
    );

    let st = mgr.stats();
    assert_eq!(
        (st.sweeps, st.purged_entries, st.last_sweep_secs, st.running),
        (2, 1, Some(120), false)
    );
}

#[test]
fn test_ttl_background_sweeper_periodic_trigger_and_clean_stop() {
    let store = Arc::new(DashMapStore::new());
    store.insert("exp-a".into(), entry("a", 1000, 20)).unwrap();
    store.insert("exp-b".into(), entry("b", 1000, 50)).unwrap();
    store.insert("keep".into(), entry("c", 1000, 0)).unwrap();

    let clock = Arc::new(AtomicU64::new(1000));
    let clk = Arc::clone(&clock);
    let cfg = TtlConfig::new(60, Duration::from_millis(20)).unwrap();
    let mgr = TtlManager::with_clock(
        Arc::clone(&store),
        cfg,
        Arc::new(move || clk.load(Ordering::Acquire)),
    )
    .unwrap();

    mgr.start().unwrap();
    mgr.start().unwrap(); // idempotente
    assert!(mgr.stats().running);

    clock.store(1025, Ordering::Release);
    mgr.trigger_background_sweep();

    let start = Instant::now();
    while store.contains_key("exp-a") && start.elapsed() < Duration::from_secs(2) {
        thread::sleep(Duration::from_millis(5));
    }
    assert!(!store.contains_key("exp-a"));
    assert!(store.contains_key("exp-b") && store.contains_key("keep"));

    clock.store(1060, Ordering::Release);
    let start = Instant::now();
    while store.contains_key("exp-b") && start.elapsed() < Duration::from_secs(2) {
        thread::sleep(Duration::from_millis(5));
    }
    assert!(!store.contains_key("exp-b"));
    assert_eq!(store.len(), 1);

    mgr.stop();
    mgr.stop(); // idempotente
    let st = mgr.stats();
    assert!(!st.running && st.sweeps >= 2 && st.purged_entries == 2);

    let live = TtlManager::spawn(
        store,
        TtlConfig::new(60, Duration::from_millis(50)).unwrap(),
    )
    .unwrap();
    assert!(live.stats().running);
    drop(live);
}
