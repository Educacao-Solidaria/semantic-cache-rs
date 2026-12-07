use std::collections::HashMap;
use std::sync::{Mutex, PoisonError};

use crate::domain::CacheEntry;
use crate::error::CacheError;
use crate::eviction::EvictionPolicy;
use crate::storage::CacheStore;

#[derive(Debug, Clone)]
struct Node {
    key: String,
    prev: Option<usize>,
    next: Option<usize>,
    active: bool,
}

/// Política de despejo LRU (*Least Recently Used*) baseada em lista duplamente
/// encadeada indexada em arena e tabela hash auxiliar, com custo O(1) em acesso,
/// inserção, remoção e seleção de vítima, sem `unsafe`.
#[derive(Debug, Clone)]
pub struct LruPolicy {
    nodes: Vec<Node>,
    free_slots: Vec<usize>,
    index: HashMap<String, usize>,
    head: Option<usize>,
    tail: Option<usize>,
    max_capacity: Option<usize>,
}

impl LruPolicy {
    /// Cria uma política LRU com capacidade máxima fixa de entradas.
    #[must_use]
    pub fn with_capacity(max_capacity: usize) -> Self {
        let initial = max_capacity.min(4096);
        Self {
            nodes: Vec::with_capacity(initial),
            free_slots: Vec::new(),
            index: HashMap::with_capacity(initial),
            head: None,
            tail: None,
            max_capacity: Some(max_capacity),
        }
    }

    /// Cria uma política LRU sem teto automático (despejo manual via [`pop_victim`]).
    #[must_use]
    pub fn unbounded() -> Self {
        Self {
            nodes: Vec::new(),
            free_slots: Vec::new(),
            index: HashMap::new(),
            head: None,
            tail: None,
            max_capacity: None,
        }
    }

    /// Cria uma política LRU exigindo capacidade estritamente positiva.
    ///
    /// # Errors
    /// Retorna [`CacheError::Internal`] se `max_capacity == 0`.
    pub fn try_with_capacity(max_capacity: usize) -> Result<Self, CacheError> {
        if max_capacity == 0 {
            return Err(CacheError::Internal(
                "capacidade da politica LRU deve ser maior que zero".to_owned(),
            ));
        }
        Ok(Self::with_capacity(max_capacity))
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
    pub fn peek_mru(&self) -> Option<&str> {
        self.head.map(|idx| self.nodes[idx].key.as_str())
    }

    /// Lista as chaves da mais recente (MRU) até a menos recente (LRU).
    #[must_use]
    pub fn keys_mru_to_lru(&self) -> Vec<String> {
        let mut out = Vec::with_capacity(self.index.len());
        let mut cur = self.head;
        while let Some(idx) = cur {
            out.push(self.nodes[idx].key.clone());
            cur = self.nodes[idx].next;
        }
        out
    }

    /// Lista as chaves da menos recente (LRU) até a mais recente (MRU).
    #[must_use]
    pub fn keys_lru_to_mru(&self) -> Vec<String> {
        let mut out = Vec::with_capacity(self.index.len());
        let mut cur = self.tail;
        while let Some(idx) = cur {
            out.push(self.nodes[idx].key.clone());
            cur = self.nodes[idx].prev;
        }
        out
    }

    fn unlink(&mut self, idx: usize) {
        debug_assert!(self.nodes[idx].active);
        let prev = self.nodes[idx].prev.take();
        let next = self.nodes[idx].next.take();
        match prev {
            Some(p) => self.nodes[p].next = next,
            None => self.head = next,
        }
        match next {
            Some(n) => self.nodes[n].prev = prev,
            None => self.tail = prev,
        }
    }

    fn link_head(&mut self, idx: usize) {
        self.nodes[idx].prev = None;
        self.nodes[idx].next = self.head;
        match self.head {
            Some(old_head) => self.nodes[old_head].prev = Some(idx),
            None => self.tail = Some(idx),
        }
        self.head = Some(idx);
    }

    fn move_to_head(&mut self, idx: usize) {
        if self.head != Some(idx) {
            self.unlink(idx);
            self.link_head(idx);
        }
    }

    fn alloc_slot(&mut self, key: String) -> usize {
        let node = Node {
            key,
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

    fn free_slot(&mut self, idx: usize) -> String {
        self.unlink(idx);
        self.nodes[idx].active = false;
        self.free_slots.push(idx);
        std::mem::take(&mut self.nodes[idx].key)
    }
}

impl EvictionPolicy for LruPolicy {
    fn record_access(&mut self, key: &str) -> bool {
        let Some(&idx) = self.index.get(key) else {
            return false;
        };
        self.move_to_head(idx);
        true
    }

    fn record_insert(&mut self, key: String) -> Option<String> {
        if let Some(&idx) = self.index.get(&key) {
            self.move_to_head(idx);
            return None;
        }
        if self.max_capacity == Some(0) {
            return Some(key);
        }
        if self.max_capacity.is_some_and(|cap| self.index.len() >= cap) {
            let victim_idx = self.tail?;
            self.unlink(victim_idx);
            let old_key = std::mem::replace(&mut self.nodes[victim_idx].key, key.clone());
            self.index.remove(&old_key);
            self.index.insert(key, victim_idx);
            self.link_head(victim_idx);
            return Some(old_key);
        }
        let slot = self.alloc_slot(key.clone());
        self.index.insert(key, slot);
        self.link_head(slot);
        None
    }

    fn remove(&mut self, key: &str) -> bool {
        let Some(idx) = self.index.remove(key) else {
            return false;
        };
        let _ = self.free_slot(idx);
        true
    }

    fn pop_victim(&mut self) -> Option<String> {
        let idx = self.tail?;
        let key = self.free_slot(idx);
        self.index.remove(&key);
        Some(key)
    }

    fn peek_victim(&self) -> Option<&str> {
        self.tail.map(|idx| self.nodes[idx].key.as_str())
    }

    fn len(&self) -> usize {
        self.index.len()
    }

    fn clear(&mut self) {
        self.index.clear();
        self.nodes.clear();
        self.free_slots.clear();
        self.head = None;
        self.tail = None;
    }
}

/// Decorador de [`CacheStore`] com despejo automático em política LRU.
#[derive(Debug)]
pub struct LruStore<S> {
    store: S,
    policy: Mutex<LruPolicy>,
}

impl<S: CacheStore> LruStore<S> {
    /// Envolve um [`CacheStore`] aplicando limite LRU de `max_capacity` entradas.
    #[must_use]
    pub fn new(store: S, max_capacity: usize) -> Self {
        Self {
            store,
            policy: Mutex::new(LruPolicy::with_capacity(max_capacity)),
        }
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
    pub fn mru_order(&self) -> Vec<String> {
        self.policy
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .keys_mru_to_lru()
    }
}

impl<S: CacheStore> CacheStore for LruStore<S> {
    fn get(&self, key: &str) -> Result<Option<CacheEntry>, CacheError> {
        let entry = self.store.get(key)?;
        if entry.is_some() {
            self.policy
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .record_access(key);
        }
        Ok(entry)
    }

    fn set(&mut self, key: String, entry: CacheEntry) -> Result<(), CacheError> {
        let mut policy = self.policy.lock().unwrap_or_else(PoisonError::into_inner);
        if policy.capacity() == Some(0) {
            return Err(CacheError::CapacityExceeded {
                max: 0,
                current: self.store.len(),
            });
        }
        let victim = policy.record_insert(key.clone());
        if let Some(ref victim_key) = victim {
            if victim_key != &key {
                let _ = self.store.evict(victim_key)?;
            }
        }
        if let Err(err) = self.store.set(key.clone(), entry) {
            policy.remove(&key);
            return Err(err);
        }
        Ok(())
    }

    fn evict(&mut self, key: &str) -> Result<bool, CacheError> {
        let removed = self.store.evict(key)?;
        self.policy
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(key);
        Ok(removed)
    }

    fn len(&self) -> usize {
        self.store.len()
    }

    fn clear(&mut self) -> Result<(), CacheError> {
        self.store.clear()?;
        self.policy
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
        Ok(())
    }
}
