use std::fmt;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use dashmap::mapref::entry::Entry;
use dashmap::DashMap;

use crate::domain::CacheEntry;
use crate::error::CacheError;
use crate::storage::CacheStore;

/// Snapshot imutável das métricas operacionais de um [`DashMapStore`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct StoreStats {
    pub entries: usize,
    pub shard_count: usize,
    pub capacity_limit: Option<usize>,
    pub hits: u64,
    pub misses: u64,
    pub inserts: u64,
    pub updates: u64,
    pub evictions: u64,
    pub capacity_rejections: u64,
}

impl StoreStats {
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn hit_ratio(&self) -> f64 {
        let total = self.hits.saturating_add(self.misses);
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }
}

const HITS: usize = 0;
const MISSES: usize = 1;
const INSERTS: usize = 2;
const UPDATES: usize = 3;
const EVICTIONS: usize = 4;
const REJECTED: usize = 5;

#[derive(Default)]
struct Counters([AtomicU64; 6]);

impl Counters {
    fn inc(&self, idx: usize, delta: u64) {
        self.0[idx].fetch_add(delta, Ordering::Relaxed);
    }

    fn snap(
        &self,
        entries: usize,
        shard_count: usize,
        capacity_limit: Option<usize>,
    ) -> StoreStats {
        let g = |i: usize| self.0[i].load(Ordering::Relaxed);
        StoreStats {
            entries,
            shard_count,
            capacity_limit,
            hits: g(HITS),
            misses: g(MISSES),
            inserts: g(INSERTS),
            updates: g(UPDATES),
            evictions: g(EVICTIONS),
            capacity_rejections: g(REJECTED),
        }
    }
}

impl Clone for Counters {
    fn clone(&self) -> Self {
        Self(std::array::from_fn(|i| {
            AtomicU64::new(self.0[i].load(Ordering::Relaxed))
        }))
    }
}

/// Armazenamento em memória concorrente particionado em shards via [`DashMap`].
///
/// Operações principais aceitam `&self` para compartilhamento paralelo via
/// `Arc<DashMapStore>` sem trava global, além de implementar [`CacheStore`].
pub struct DashMapStore {
    entries: DashMap<String, CacheEntry>,
    max_capacity: Option<usize>,
    shard_count: usize,
    active_count: AtomicUsize,
    counters: Counters,
}

impl DashMapStore {
    fn default_shards() -> usize {
        (std::thread::available_parallelism().map_or(1, usize::from) * 4)
            .next_power_of_two()
            .max(4)
    }

    fn build(max_capacity: Option<usize>, shards: usize) -> Result<Self, CacheError> {
        if shards < 2 || !shards.is_power_of_two() {
            return Err(CacheError::Internal(format!(
                "quantidade de shards invalida ({shards}): deve ser potencia de 2 >= 2"
            )));
        }
        let initial = max_capacity.map_or(0, |cap| cap.min(65_536));
        Ok(Self {
            entries: DashMap::with_capacity_and_shard_amount(initial, shards),
            max_capacity,
            shard_count: shards,
            active_count: AtomicUsize::new(0),
            counters: Counters::default(),
        })
    }

    #[must_use]
    pub fn new() -> Self {
        Self::build(None, Self::default_shards()).expect("default_shards valido")
    }

    #[must_use]
    pub fn with_capacity(max_capacity: usize) -> Self {
        Self::build(Some(max_capacity), Self::default_shards()).expect("default_shards valido")
    }

    /// # Errors
    /// Retorna [`CacheError::Internal`] se `shards < 2` ou não for potência de 2.
    pub fn with_shards(shards: usize) -> Result<Self, CacheError> {
        Self::build(None, shards)
    }

    /// # Errors
    /// Retorna [`CacheError::Internal`] se `shards < 2` ou não for potência de 2.
    pub fn with_capacity_and_shards(
        max_capacity: usize,
        shards: usize,
    ) -> Result<Self, CacheError> {
        Self::build(Some(max_capacity), shards)
    }

    #[must_use]
    pub fn capacity_limit(&self) -> Option<usize> {
        self.max_capacity
    }

    #[must_use]
    pub fn shard_count(&self) -> usize {
        self.shard_count
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.active_count.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[must_use]
    pub fn contains_key(&self, key: &str) -> bool {
        self.entries.contains_key(key)
    }

    #[must_use]
    pub fn stats(&self) -> StoreStats {
        let len = self.len();
        self.counters.snap(len, self.shard_count, self.max_capacity)
    }

    fn reserve_slot(&self) -> Result<(), CacheError> {
        let Some(limit) = self.max_capacity else {
            self.active_count.fetch_add(1, Ordering::AcqRel);
            return Ok(());
        };
        let mut cur = self.active_count.load(Ordering::Acquire);
        loop {
            if cur >= limit {
                self.counters.inc(REJECTED, 1);
                return Err(CacheError::CapacityExceeded {
                    max: limit,
                    current: cur,
                });
            }
            let cas = self.active_count.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            );
            match cas {
                Ok(_) => return Ok(()),
                Err(next) => cur = next,
            }
        }
    }

    /// Insere ou atualiza entrada por `&self`, retornando o valor anterior se existia.
    ///
    /// # Errors
    /// Retorna [`CacheError::CapacityExceeded`] se a chave for nova e o limite estiver cheio.
    pub fn insert(&self, key: String, entry: CacheEntry) -> Result<Option<CacheEntry>, CacheError> {
        match self.entries.entry(key) {
            Entry::Occupied(mut occupied) => {
                let prev = occupied.insert(entry);
                self.counters.inc(UPDATES, 1);
                Ok(Some(prev))
            }
            Entry::Vacant(vacant) => {
                self.reserve_slot()?;
                vacant.insert(entry);
                self.counters.inc(INSERTS, 1);
                Ok(None)
            }
        }
    }

    /// Recupera uma cópia da entrada (incrementando `hit_count` quando `touch = true`).
    ///
    /// # Errors
    /// Reservado para compatibilidade com [`CacheStore`]; não falha em memória.
    pub fn get_entry(&self, key: &str, touch: bool) -> Result<Option<CacheEntry>, CacheError> {
        let entry = if touch {
            self.entries.get_mut(key).map(|mut g| {
                g.hit_count = g.hit_count.saturating_add(1);
                g.value().clone()
            })
        } else {
            self.entries.get(key).map(|g| g.value().clone())
        };
        self.counters
            .inc(if entry.is_some() { HITS } else { MISSES }, 1);
        Ok(entry)
    }

    /// Recupera a entrada se não expirada em `now_secs`, removendo-a sob demanda se vencida.
    ///
    /// # Errors
    /// Retorna [`CacheError::TtlExpired`] se a entrada existir e estiver expirada.
    pub fn get_fresh(&self, key: &str, now_secs: u64) -> Result<Option<CacheEntry>, CacheError> {
        if let Some(g) = self.entries.get(key) {
            if !g.is_expired(now_secs) {
                self.counters.inc(HITS, 1);
                return Ok(Some(g.value().clone()));
            }
        } else {
            self.counters.inc(MISSES, 1);
            return Ok(None);
        }
        let evicted = self.entries.remove_if(key, |_, e| {
            let expired = e.is_expired(now_secs);
            if expired {
                self.active_count.fetch_sub(1, Ordering::AcqRel);
            }
            expired
        });
        if evicted.is_some() {
            self.counters.inc(EVICTIONS, 1);
            self.counters.inc(MISSES, 1);
            return Err(CacheError::TtlExpired(key.to_owned()));
        }
        if let Some(g) = self.entries.get(key).filter(|g| !g.is_expired(now_secs)) {
            self.counters.inc(HITS, 1);
            return Ok(Some(g.value().clone()));
        }
        self.counters.inc(MISSES, 1);
        Ok(None)
    }

    /// # Errors
    /// Reservado para compatibilidade com [`CacheStore`]; não falha em memória.
    pub fn remove(&self, key: &str) -> Result<bool, CacheError> {
        let removed = self.entries.remove_if(key, |_, _| {
            self.active_count.fetch_sub(1, Ordering::AcqRel);
            true
        });
        let hit = removed.is_some();
        if hit {
            self.counters.inc(EVICTIONS, 1);
        }
        Ok(hit)
    }

    pub fn retain_entries<F>(&self, mut predicate: F) -> usize
    where
        F: FnMut(&str, &mut CacheEntry) -> bool,
    {
        let mut removed = 0usize;
        self.entries.retain(|k, v| {
            let keep = predicate(k, v);
            if !keep {
                self.active_count.fetch_sub(1, Ordering::AcqRel);
                removed += 1;
            }
            keep
        });
        if removed > 0 {
            let delta = u64::try_from(removed).unwrap_or(u64::MAX);
            self.counters.inc(EVICTIONS, delta);
        }
        removed
    }

    pub fn purge_expired(&self, now_secs: u64) -> usize {
        self.retain_entries(|_, e| !e.is_expired(now_secs))
    }

    pub fn clear_all(&self) -> usize {
        self.retain_entries(|_, _| false)
    }

    #[must_use]
    pub fn snapshot(&self) -> Vec<(String, CacheEntry)> {
        let map = |i: dashmap::mapref::multiple::RefMulti<'_, String, CacheEntry>| {
            (i.key().clone(), i.value().clone())
        };
        self.entries.iter().map(map).collect()
    }
}

impl Default for DashMapStore {
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for DashMapStore {
    fn clone(&self) -> Self {
        let entries = self.entries.clone();
        let len = entries.len();
        Self {
            entries,
            max_capacity: self.max_capacity,
            shard_count: self.shard_count,
            active_count: AtomicUsize::new(len),
            counters: self.counters.clone(),
        }
    }
}

impl fmt::Debug for DashMapStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DashMapStore")
            .field("len", &self.len())
            .field("shard_count", &self.shard_count)
            .field("max_capacity", &self.max_capacity)
            .finish_non_exhaustive()
    }
}

impl CacheStore for DashMapStore {
    fn get(&self, key: &str) -> Result<Option<CacheEntry>, CacheError> {
        self.get_entry(key, false)
    }
    fn set(&mut self, key: String, entry: CacheEntry) -> Result<(), CacheError> {
        self.insert(key, entry).map(|_| ())
    }
    fn evict(&mut self, key: &str) -> Result<bool, CacheError> {
        self.remove(key)
    }
    fn len(&self) -> usize {
        self.len()
    }
    fn clear(&mut self) -> Result<(), CacheError> {
        self.clear_all();
        Ok(())
    }
}
