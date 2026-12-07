use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard, PoisonError};

use crate::domain::CacheEntry;
use crate::error::CacheError;
use crate::eviction::EvictionPolicy;
use crate::storage::CacheStore;

#[derive(Debug, Clone)]
struct Node {
    key: String,
    freq: u64,
    prev: Option<usize>,
    next: Option<usize>,
    active: bool,
}

#[derive(Debug, Clone, Copy, Default)]
struct Bucket {
    head: Option<usize>,
    tail: Option<usize>,
}

/// Política de despejo LFU (*Least Frequently Used*) em O(1) com desempate LRU por
/// balde de frequência e amortecimento periódico de calor (*frequency decay*).
#[derive(Debug, Clone)]
pub struct LfuPolicy {
    nodes: Vec<Node>,
    free_slots: Vec<usize>,
    index: HashMap<String, usize>,
    buckets: HashMap<u64, Bucket>,
    min_freq: u64,
    max_capacity: Option<usize>,
    decay_interval: Option<u64>,
    ops_since_decay: u64,
    decay_epochs: u64,
}

impl LfuPolicy {
    fn build(max_capacity: Option<usize>, decay_interval: Option<u64>) -> Self {
        let initial = max_capacity.map_or(0, |cap| cap.min(4096));
        Self {
            nodes: Vec::with_capacity(initial),
            free_slots: Vec::new(),
            index: HashMap::with_capacity(initial),
            buckets: HashMap::new(),
            min_freq: 0,
            max_capacity,
            decay_interval,
            ops_since_decay: 0,
            decay_epochs: 0,
        }
    }

    #[must_use]
    pub fn with_capacity(max_capacity: usize) -> Self {
        Self::build(Some(max_capacity), None)
    }

    /// # Errors
    /// Retorna [`CacheError::Internal`] se `max_capacity == 0` ou `decay_interval == 0`.
    pub fn try_with_decay(max_capacity: usize, decay_interval: u64) -> Result<Self, CacheError> {
        if max_capacity == 0 || decay_interval == 0 {
            return Err(CacheError::Internal(
                "capacidade e intervalo de amortecimento LFU devem ser maiores que zero".to_owned(),
            ));
        }
        Ok(Self::build(Some(max_capacity), Some(decay_interval)))
    }

    #[must_use]
    pub fn unbounded() -> Self {
        Self::build(None, None)
    }

    #[must_use]
    pub fn capacity(&self) -> Option<usize> {
        self.max_capacity
    }

    #[must_use]
    pub fn contains_key(&self, key: &str) -> bool {
        self.index.contains_key(key)
    }

    #[must_use]
    pub fn frequency(&self, key: &str) -> Option<u64> {
        self.index.get(key).map(|&idx| self.nodes[idx].freq)
    }

    #[must_use]
    pub fn min_frequency(&self) -> Option<u64> {
        (!self.index.is_empty()).then_some(self.min_freq)
    }

    #[must_use]
    pub fn decay_count(&self) -> u64 {
        self.decay_epochs
    }

    /// Amortecimento de calor: divide pela metade todas as frequências acumuladas (mínimo 1),
    /// preservando a ordem relativa entre frequências e a recência intra-balde.
    pub fn decay_frequencies(&mut self) {
        self.ops_since_decay = 0;
        self.decay_epochs = self.decay_epochs.saturating_add(1);
        if self.index.is_empty() {
            return;
        }
        let mut old_freqs: Vec<u64> = self.buckets.keys().copied().collect();
        old_freqs.sort_unstable();
        let old_buckets = std::mem::take(&mut self.buckets);
        self.min_freq = u64::MAX;
        for freq in old_freqs {
            let mut cur = old_buckets[&freq].tail;
            while let Some(idx) = cur {
                let prev = self.nodes[idx].prev;
                self.nodes[idx].prev = None;
                self.nodes[idx].next = None;
                let next_freq = (self.nodes[idx].freq / 2).max(1);
                self.nodes[idx].freq = next_freq;
                self.link_head(idx, next_freq);
                self.min_freq = self.min_freq.min(next_freq);
                cur = prev;
            }
        }
    }

    fn maybe_decay(&mut self) {
        if let Some(interval) = self.decay_interval {
            self.ops_since_decay = self.ops_since_decay.saturating_add(1);
            if self.ops_since_decay >= interval {
                self.decay_frequencies();
            }
        }
    }

    fn link_head(&mut self, idx: usize, freq: u64) {
        let bucket = self.buckets.entry(freq).or_default();
        self.nodes[idx].prev = None;
        self.nodes[idx].next = bucket.head;
        match bucket.head {
            Some(old) => self.nodes[old].prev = Some(idx),
            None => bucket.tail = Some(idx),
        }
        bucket.head = Some(idx);
    }

    fn unlink_from_bucket(&mut self, idx: usize, freq: u64) -> bool {
        debug_assert!(self.nodes[idx].active);
        let prev = self.nodes[idx].prev.take();
        let next = self.nodes[idx].next.take();
        let empty = {
            let bucket = self.buckets.get_mut(&freq).expect("balde existente");
            match prev {
                Some(p) => self.nodes[p].next = next,
                None => bucket.head = next,
            }
            match next {
                Some(n) => self.nodes[n].prev = prev,
                None => bucket.tail = prev,
            }
            bucket.head.is_none()
        };
        if empty {
            self.buckets.remove(&freq);
        }
        empty
    }

    fn promote(&mut self, idx: usize) {
        let old_freq = self.nodes[idx].freq;
        let new_freq = old_freq.saturating_add(1);
        if self.unlink_from_bucket(idx, old_freq) && self.min_freq == old_freq {
            self.min_freq = new_freq;
        }
        self.nodes[idx].freq = new_freq;
        self.link_head(idx, new_freq);
    }

    fn alloc_slot(&mut self, key: String) -> usize {
        let node = Node {
            key,
            freq: 1,
            prev: None,
            next: None,
            active: true,
        };
        if let Some(slot) = self.free_slots.pop() {
            self.nodes[slot] = node;
            slot
        } else {
            let slot = self.nodes.len();
            self.nodes.push(node);
            slot
        }
    }

    fn release_slot(&mut self, idx: usize) -> String {
        let freq = self.nodes[idx].freq;
        self.unlink_from_bucket(idx, freq);
        self.nodes[idx].active = false;
        self.free_slots.push(idx);
        let key = std::mem::take(&mut self.nodes[idx].key);
        if self.index.is_empty() {
            self.min_freq = 0;
        } else if self.min_freq == freq && !self.buckets.contains_key(&freq) {
            self.min_freq = self.buckets.keys().copied().min().unwrap_or(0);
        }
        key
    }
}

impl EvictionPolicy for LfuPolicy {
    fn record_access(&mut self, key: &str) -> bool {
        let Some(&idx) = self.index.get(key) else {
            return false;
        };
        self.promote(idx);
        self.maybe_decay();
        true
    }

    fn record_insert(&mut self, key: String) -> Option<String> {
        if let Some(&idx) = self.index.get(&key) {
            self.promote(idx);
            self.maybe_decay();
            return None;
        }
        if self.max_capacity == Some(0) {
            return Some(key);
        }
        let evicted = if self.max_capacity.is_some_and(|cap| self.index.len() >= cap) {
            let victim_freq = self.min_freq;
            let victim_idx = self.buckets.get(&victim_freq)?.tail?;
            self.unlink_from_bucket(victim_idx, victim_freq);
            let old_key = std::mem::replace(&mut self.nodes[victim_idx].key, key.clone());
            self.nodes[victim_idx].freq = 1;
            self.index.remove(&old_key);
            self.index.insert(key, victim_idx);
            self.link_head(victim_idx, 1);
            Some(old_key)
        } else {
            let slot = self.alloc_slot(key.clone());
            self.index.insert(key, slot);
            self.link_head(slot, 1);
            None
        };
        self.min_freq = 1;
        self.maybe_decay();
        evicted
    }

    fn remove(&mut self, key: &str) -> bool {
        let Some(idx) = self.index.remove(key) else {
            return false;
        };
        let _ = self.release_slot(idx);
        true
    }

    fn pop_victim(&mut self) -> Option<String> {
        let idx = self.buckets.get(&self.min_freq)?.tail?;
        let key = self.nodes[idx].key.clone();
        self.index.remove(&key);
        Some(self.release_slot(idx))
    }

    fn peek_victim(&self) -> Option<&str> {
        let idx = self.buckets.get(&self.min_freq)?.tail?;
        Some(self.nodes[idx].key.as_str())
    }

    fn len(&self) -> usize {
        self.index.len()
    }

    fn clear(&mut self) {
        self.index.clear();
        self.buckets.clear();
        self.nodes.clear();
        self.free_slots.clear();
        self.min_freq = 0;
        self.ops_since_decay = 0;
    }
}

/// Decorador de [`CacheStore`] com despejo automático em política LFU.
#[derive(Debug)]
pub struct LfuStore<S> {
    store: S,
    policy: Mutex<LfuPolicy>,
}

impl<S: CacheStore> LfuStore<S> {
    #[must_use]
    pub fn new(store: S, max_capacity: usize) -> Self {
        Self {
            store,
            policy: Mutex::new(LfuPolicy::with_capacity(max_capacity)),
        }
    }

    /// # Errors
    /// Retorna [`CacheError::Internal`] se `max_capacity == 0` ou `decay_interval == 0`.
    pub fn try_with_decay(
        store: S,
        max_capacity: usize,
        decay_interval: u64,
    ) -> Result<Self, CacheError> {
        Ok(Self {
            store,
            policy: Mutex::new(LfuPolicy::try_with_decay(max_capacity, decay_interval)?),
        })
    }

    fn policy(&self) -> MutexGuard<'_, LfuPolicy> {
        self.policy.lock().unwrap_or_else(PoisonError::into_inner)
    }

    #[must_use]
    pub fn store(&self) -> &S {
        &self.store
    }

    #[must_use]
    pub fn into_inner(self) -> S {
        self.store
    }

    #[must_use]
    pub fn frequency(&self, key: &str) -> Option<u64> {
        self.policy().frequency(key)
    }

    pub fn decay_frequencies(&self) {
        self.policy().decay_frequencies();
    }
}

impl<S: CacheStore> CacheStore for LfuStore<S> {
    fn get(&self, key: &str) -> Result<Option<CacheEntry>, CacheError> {
        let entry = self.store.get(key)?;
        if entry.is_some() {
            self.policy().record_access(key);
        }
        Ok(entry)
    }

    fn set(&mut self, key: String, entry: CacheEntry) -> Result<(), CacheError> {
        let current = self.store.len();
        let victim = {
            let mut policy = self.policy();
            if policy.capacity() == Some(0) {
                return Err(CacheError::CapacityExceeded { max: 0, current });
            }
            policy.record_insert(key.clone())
        };
        if let Some(victim) = victim {
            if victim != key {
                let _ = self.store.evict(&victim)?;
            }
        }
        if let Err(err) = self.store.set(key.clone(), entry) {
            self.policy().remove(&key);
            return Err(err);
        }
        Ok(())
    }

    fn evict(&mut self, key: &str) -> Result<bool, CacheError> {
        let removed = self.store.evict(key)?;
        self.policy().remove(key);
        Ok(removed)
    }

    fn len(&self) -> usize {
        self.store.len()
    }

    fn clear(&mut self) -> Result<(), CacheError> {
        self.store.clear()?;
        self.policy().clear();
        Ok(())
    }
}
