//! Bypass O(1) de busca vetorial para prompts idênticos via `xxHash64` (64 bits).

use std::sync::atomic::{AtomicU64, Ordering};

use dashmap::DashMap;

use crate::domain::CacheEntry;
use crate::storage::DashMapStore;

const PRIME64_1: u64 = 0x9E37_79B1_85EB_CA87;
const PRIME64_2: u64 = 0xC2B2_AE3D_27D4_EB4F;
const PRIME64_3: u64 = 0x1656_67B1_9E37_79F9;
const PRIME64_4: u64 = 0x85EB_CA77_C2B2_AE63;
const PRIME64_5: u64 = 0x27D4_EB2F_1656_67C5;

#[inline]
const fn round64(acc: u64, input: u64) -> u64 {
    acc.wrapping_add(input.wrapping_mul(PRIME64_2))
        .rotate_left(31)
        .wrapping_mul(PRIME64_1)
}

#[inline]
const fn merge_round64(acc: u64, val: u64) -> u64 {
    (acc ^ round64(0, val))
        .wrapping_mul(PRIME64_1)
        .wrapping_add(PRIME64_4)
}

#[inline]
fn read_u64_le(bytes: &[u8]) -> u64 {
    u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ])
}

#[inline]
fn read_u32_le(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

/// Calcula o digest não criptográfico `XXH64` de 64 bits em Rust puro e seguro.
#[must_use]
pub fn xxhash64(data: &[u8], seed: u64) -> u64 {
    let mut idx = 0usize;
    let len = data.len();
    let mut acc = if len >= 32 {
        let mut v1 = seed.wrapping_add(PRIME64_1).wrapping_add(PRIME64_2);
        let mut v2 = seed.wrapping_add(PRIME64_2);
        let mut v3 = seed;
        let mut v4 = seed.wrapping_sub(PRIME64_1);
        while idx + 32 <= len {
            v1 = round64(v1, read_u64_le(&data[idx..idx + 8]));
            v2 = round64(v2, read_u64_le(&data[idx + 8..idx + 16]));
            v3 = round64(v3, read_u64_le(&data[idx + 16..idx + 24]));
            v4 = round64(v4, read_u64_le(&data[idx + 24..idx + 32]));
            idx += 32;
        }
        let mut h = v1
            .rotate_left(1)
            .wrapping_add(v2.rotate_left(7))
            .wrapping_add(v3.rotate_left(12))
            .wrapping_add(v4.rotate_left(18));
        h = merge_round64(h, v1);
        h = merge_round64(h, v2);
        h = merge_round64(h, v3);
        merge_round64(h, v4)
    } else {
        seed.wrapping_add(PRIME64_5)
    };
    acc = acc.wrapping_add(u64::try_from(len).unwrap_or(u64::MAX));
    while idx + 8 <= len {
        let k1 = round64(0, read_u64_le(&data[idx..idx + 8]));
        acc = (acc ^ k1)
            .rotate_left(27)
            .wrapping_mul(PRIME64_1)
            .wrapping_add(PRIME64_4);
        idx += 8;
    }
    while idx + 4 <= len {
        let k1 = u64::from(read_u32_le(&data[idx..idx + 4])).wrapping_mul(PRIME64_1);
        acc = (acc ^ k1)
            .rotate_left(23)
            .wrapping_mul(PRIME64_2)
            .wrapping_add(PRIME64_3);
        idx += 4;
    }
    while idx < len {
        acc = (acc ^ u64::from(data[idx]).wrapping_mul(PRIME64_5))
            .rotate_left(11)
            .wrapping_mul(PRIME64_1);
        idx += 1;
    }
    acc ^= acc >> 33;
    acc = acc.wrapping_mul(PRIME64_2);
    acc ^= acc >> 29;
    acc = acc.wrapping_mul(PRIME64_3);
    acc ^ (acc >> 32)
}

/// Hash canônico de 64 bits para `(tenant_id, prompt)` sem alocações no caminho quente.
#[must_use]
pub fn prompt_hash(prompt: &str, tenant_id: Option<&str>) -> u64 {
    let seed = match tenant_id {
        None => 0,
        Some(tenant) => {
            let len = u64::try_from(tenant.len()).unwrap_or(u64::MAX);
            xxhash64(tenant.as_bytes(), PRIME64_1) ^ len.rotate_left(17)
        }
    };
    xxhash64(prompt.as_bytes(), seed)
}

#[derive(Debug, Clone)]
struct BypassSlot {
    key: String,
    prompt: String,
    tenant_id: Option<String>,
}

/// Resultado de um hit exato no bypass antes da busca vetorial.
#[derive(Debug, Clone)]
pub struct FastHit {
    pub key: String,
    pub hash: u64,
    pub entry: CacheEntry,
}

/// Telemetria do índice de bypass por hash rápido.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FastBypassStats {
    pub hits: u64,
    pub misses: u64,
    pub collisions_avoided: u64,
    pub tracked_prompts: usize,
}

/// Índice concorrente de acesso direto em O(1) para prompts idênticos via `xxHash64`,
/// verificando igualdade exata `(tenant_id, prompt)` para eliminar falsos hits por colisão.
#[derive(Debug, Default)]
pub struct FastHashBypass {
    buckets: DashMap<u64, Vec<BypassSlot>>,
    hits: AtomicU64,
    misses: AtomicU64,
    collisions_avoided: AtomicU64,
}

impl FastHashBypass {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registra ou atualiza o mapeamento de `(tenant_id, prompt)` para `cache_key`,
    /// retornando o `xxHash64` calculado.
    pub fn register(&self, prompt: &str, tenant_id: Option<&str>, cache_key: String) -> u64 {
        let hash = prompt_hash(prompt, tenant_id);
        let mut bucket = self.buckets.entry(hash).or_default();
        if let Some(slot) = bucket
            .iter_mut()
            .find(|s| s.prompt == prompt && s.tenant_id.as_deref() == tenant_id)
        {
            slot.key = cache_key;
        } else {
            bucket.push(BypassSlot {
                key: cache_key,
                prompt: prompt.to_owned(),
                tenant_id: tenant_id.map(str::to_owned),
            });
        }
        hash
    }

    /// Tenta resolver hit exato direto no `DashMapStore` sem varredura vetorial.
    /// Remove automaticamente mapeamentos expirados ou ausentes no `store`.
    #[must_use]
    pub fn lookup(
        &self,
        store: &DashMapStore,
        prompt: &str,
        tenant_id: Option<&str>,
        now_secs: u64,
    ) -> Option<FastHit> {
        let hash = prompt_hash(prompt, tenant_id);
        let candidate_key = {
            let bucket = self.buckets.get(&hash)?;
            let matched = bucket
                .iter()
                .find(|s| s.prompt == prompt && s.tenant_id.as_deref() == tenant_id);
            match matched {
                Some(slot) => slot.key.clone(),
                None => {
                    if !bucket.is_empty() {
                        self.collisions_avoided.fetch_add(1, Ordering::Relaxed);
                    }
                    self.misses.fetch_add(1, Ordering::Relaxed);
                    return None;
                }
            }
        };
        if let Ok(Some(entry)) = store.get_fresh(&candidate_key, now_secs) {
            self.hits.fetch_add(1, Ordering::Relaxed);
            return Some(FastHit {
                key: candidate_key,
                hash,
                entry,
            });
        }
        let _ = self.invalidate_prompt(prompt, tenant_id);
        self.misses.fetch_add(1, Ordering::Relaxed);
        None
    }

    pub fn invalidate_prompt(&self, prompt: &str, tenant_id: Option<&str>) -> bool {
        let hash = prompt_hash(prompt, tenant_id);
        let mut removed = false;
        self.buckets.remove_if_mut(&hash, |_, bucket| {
            let before = bucket.len();
            bucket.retain(|s| !(s.prompt == prompt && s.tenant_id.as_deref() == tenant_id));
            removed = bucket.len() != before;
            bucket.is_empty()
        });
        removed
    }

    pub fn invalidate_key(&self, cache_key: &str) -> usize {
        let mut removed = 0usize;
        self.buckets.retain(|_, bucket| {
            let before = bucket.len();
            bucket.retain(|s| s.key != cache_key);
            removed += before - bucket.len();
            !bucket.is_empty()
        });
        removed
    }

    pub fn invalidate_keys(&self, keys: &std::collections::HashSet<String>) -> usize {
        if keys.is_empty() {
            return 0;
        }
        let mut removed = 0usize;
        self.buckets.retain(|_, bucket| {
            let before = bucket.len();
            bucket.retain(|s| !keys.contains(&s.key));
            removed += before - bucket.len();
            !bucket.is_empty()
        });
        removed
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.buckets.iter().map(|entry| entry.value().len()).sum()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.buckets.is_empty()
    }

    pub fn clear(&self) {
        self.buckets.clear();
    }

    #[must_use]
    pub fn stats(&self) -> FastBypassStats {
        FastBypassStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            collisions_avoided: self.collisions_avoided.load(Ordering::Relaxed),
            tracked_prompts: self.len(),
        }
    }
}
