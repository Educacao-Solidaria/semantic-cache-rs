use semantic_cache_rs::domain::{CacheEntry, Vector};
use semantic_cache_rs::hash_fast::{prompt_hash, xxhash64, FastHashBypass};
use semantic_cache_rs::storage::DashMapStore;

fn entry(id: &str, prompt: &str, response: &str, created_at: u64, ttl_seconds: u64) -> CacheEntry {
    CacheEntry {
        id: id.to_owned(),
        prompt: prompt.to_owned(),
        response: response.to_owned(),
        embedding: Vector::new(vec![1.0, 0.0]).expect("vetor valido"),
        hit_count: 0,
        created_at,
        ttl_seconds,
    }
}

#[test]
fn test_xxhash64_official_test_vectors() {
    const P32_1: u64 = 0x9E37_79B1;
    const P64_1: u64 = 0x9E37_79B1_85EB_CA87;
    assert_eq!(xxhash64(b"", 0), 0xEF46_DB37_51D8_E999);
    assert_eq!(xxhash64(b"", P32_1), 0xAC75_FDA2_929B_17EF);
    assert_eq!(xxhash64(b"", P64_1), 0x6EC6_D05F_61C7_E7A7);
    assert_eq!(xxhash64(b"a", 0), 0xD24E_C4F1_A98C_6E5B);
    assert_eq!(xxhash64(b"abc", 0), 0x44BC_2CF5_AD77_0999);
    assert_eq!(
        xxhash64(b"12345678901234567890123456789012", 0),
        0x40FD_1AA5_2D98_274C
    );
    let sanity: Vec<u8> = (0..101u64)
        .map(|i| u8::try_from((i.wrapping_mul(0x9E37_79B1) >> 24) & 0xFF).unwrap())
        .collect();
    assert_eq!(xxhash64(&sanity, 0), 0xEB65_198E_8065_3DD3);

    assert_ne!(prompt_hash("bc", Some("a")), prompt_hash("c", Some("ab")));
    assert_ne!(prompt_hash("oi", None), prompt_hash("oi", Some("t1")));
}

#[test]
fn test_fast_hash_bypass_hit_tenant_isolation_expiration_and_invalidation() {
    let store = DashMapStore::new();
    let bypass = FastHashBypass::new();
    assert!(bypass.is_empty());

    store
        .insert(
            "k1".into(),
            entry("1", "Qual a capital do Brasil?", "Brasilia", 100, 30),
        )
        .unwrap();
    store
        .insert(
            "k2".into(),
            entry(
                "2",
                "Qual a capital do Brasil?",
                "Brasilia tenant-b",
                100,
                0,
            ),
        )
        .unwrap();

    let h1 = bypass.register("Qual a capital do Brasil?", Some("tenant-a"), "k1".into());
    let h2 = bypass.register("Qual a capital do Brasil?", Some("tenant-b"), "k2".into());
    assert_ne!(h1, h2);
    assert_eq!(bypass.len(), 2);

    let hit_a = bypass
        .lookup(&store, "Qual a capital do Brasil?", Some("tenant-a"), 110)
        .unwrap();
    assert_eq!(
        (
            hit_a.key.as_str(),
            hit_a.hash,
            hit_a.entry.response.as_str()
        ),
        ("k1", h1, "Brasilia")
    );
    assert!(bypass
        .lookup(&store, "Qual a capital do Brasil?", None, 110)
        .is_none());

    // Entrada vencida no store é podada automaticamente do bypass.
    assert!(bypass
        .lookup(&store, "Qual a capital do Brasil?", Some("tenant-a"), 140)
        .is_none());
    assert_eq!(bypass.len(), 1);

    // Atualização de chave e invalidação por chave/prompt.
    bypass.register("Qual a capital do Brasil?", Some("tenant-b"), "k2".into());
    assert_eq!(bypass.invalidate_key("k2"), 1);
    assert!(bypass.is_empty());

    bypass.register("p-temp", None, "k-temp".into());
    assert!(bypass.invalidate_prompt("p-temp", None));
    assert!(!bypass.invalidate_prompt("p-temp", None));
    bypass.clear();

    let st = bypass.stats();
    assert_eq!((st.hits, st.misses, st.tracked_prompts), (1, 1, 0));
}
