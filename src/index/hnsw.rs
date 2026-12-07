use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap};

use crate::domain::{Vector, VectorError};
use crate::error::CacheError;
use crate::index::{SearchHit, SpaceMetric, VectorIndex};
use crate::math::{dot_product, squared_euclidean_distance};

const MAX_LAYERS: usize = 16;

/// Hiperparâmetros do grafo hierárquico HNSW.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HnswConfig {
    pub m: usize,
    pub ef_construction: usize,
    pub ef_search: usize,
    pub seed: u64,
}

impl Default for HnswConfig {
    fn default() -> Self {
        Self {
            m: 16,
            ef_construction: 64,
            ef_search: 32,
            seed: 0x5EED_CAFE,
        }
    }
}

impl HnswConfig {
    /// # Errors
    /// Retorna [`CacheError::Internal`] se `m < 2`, `ef_construction < m` ou `ef_search == 0`.
    pub fn validate(&self) -> Result<(), CacheError> {
        if self.m < 2 || self.ef_construction < self.m || self.ef_search == 0 {
            return Err(CacheError::Internal(
                "configuracao HNSW invalida: exija m >= 2, ef_construction >= m e ef_search >= 1"
                    .to_owned(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct Node {
    key: String,
    vector: Vec<f32>,
    level: usize,
    neighbors: Vec<Vec<usize>>,
    active: bool,
}

#[derive(Clone, Copy)]
struct HeapItem(f32, usize);
impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for HeapItem {}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0
            .total_cmp(&other.0)
            .then_with(|| other.1.cmp(&self.1))
    }
}

/// Índice vetorial aproximado HNSW (*Hierarchical Navigable Small World*) em memória
/// para consultas de vizinhos mais próximos em tempo sub-linear.
#[derive(Debug, Clone)]
pub struct HnswIndex {
    dimension: usize,
    metric: SpaceMetric,
    config: HnswConfig,
    nodes: Vec<Node>,
    free_slots: Vec<usize>,
    positions: HashMap<String, usize>,
    entry_point: Option<usize>,
    max_level: usize,
    rng_state: u64,
}

impl HnswIndex {
    /// # Errors
    /// Retorna [`CacheError::Vector`] se `dimension == 0`.
    pub fn new(dimension: usize) -> Result<Self, CacheError> {
        Self::with_config(dimension, SpaceMetric::Cosine, HnswConfig::default())
    }

    /// # Errors
    /// Retorna erro se `dimension == 0` ou `config` for inválida.
    pub fn with_config(
        dimension: usize,
        metric: SpaceMetric,
        config: HnswConfig,
    ) -> Result<Self, CacheError> {
        if dimension == 0 {
            return Err(CacheError::Vector(VectorError::EmptyVector));
        }
        config.validate()?;
        Ok(Self {
            dimension,
            metric,
            config,
            nodes: Vec::new(),
            free_slots: Vec::new(),
            positions: HashMap::new(),
            entry_point: None,
            max_level: 0,
            rng_state: config.seed,
        })
    }

    #[must_use]
    pub fn config(&self) -> HnswConfig {
        self.config
    }
    #[must_use]
    pub fn metric(&self) -> SpaceMetric {
        self.metric
    }
    #[must_use]
    pub fn max_level(&self) -> usize {
        self.max_level
    }
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&[f32]> {
        self.positions
            .get(key)
            .map(|&id| self.nodes[id].vector.as_slice())
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &[f32])> {
        self.nodes
            .iter()
            .filter(|n| n.active)
            .map(|n| (n.key.as_str(), n.vector.as_slice()))
    }

    pub fn clear(&mut self) {
        self.nodes.clear();
        self.free_slots.clear();
        self.positions.clear();
        self.entry_point = None;
        self.max_level = 0;
        self.rng_state = self.config.seed;
    }

    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    fn draw_level(&mut self) -> usize {
        self.rng_state = self.rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let u = (((z ^ (z >> 31)) >> 11) + 1) as f64 / (1u64 << 53) as f64;
        ((-u.ln() / (self.config.m as f64).ln()).floor().max(0.0) as usize).min(MAX_LAYERS)
    }

    fn prepare_vector(&self, vector: &Vector) -> Result<Vec<f32>, CacheError> {
        if vector.dim() != self.dimension {
            return Err(CacheError::Vector(VectorError::DimensionMismatch {
                expected: self.dimension,
                actual: vector.dim(),
            }));
        }
        if !vector.data.iter().all(|x| x.is_finite()) {
            return Err(CacheError::Internal(
                "vetor contem componente nao finita".to_owned(),
            ));
        }
        if self.metric != SpaceMetric::Cosine {
            return Ok(vector.data.clone());
        }
        let norm = vector
            .data
            .iter()
            .fold(0.0f64, |acc, &x| acc + f64::from(x).powi(2))
            .sqrt();
        if norm == 0.0 || !norm.is_finite() {
            return Err(CacheError::Vector(VectorError::ZeroNorm));
        }
        #[allow(clippy::cast_possible_truncation)]
        Ok(vector
            .data
            .iter()
            .map(|&x| (f64::from(x) / norm) as f32)
            .collect())
    }

    fn score_raw(&self, a: &[f32], b: &[f32]) -> f32 {
        match self.metric {
            SpaceMetric::Cosine => dot_product(a, b).unwrap_or(0.0).clamp(-1.0, 1.0),
            SpaceMetric::DotProduct => dot_product(a, b).unwrap_or(0.0),
            SpaceMetric::Euclidean => {
                1.0 / (1.0
                    + squared_euclidean_distance(a, b)
                        .unwrap_or(f32::INFINITY)
                        .sqrt())
            }
        }
    }

    fn greedy_descent(&self, query: &[f32], mut ep: usize, level: usize) -> usize {
        let mut best = self.score_raw(query, &self.nodes[ep].vector);
        loop {
            let mut moved = false;
            for &nb in &self.nodes[ep].neighbors[level] {
                if self.nodes[nb].active {
                    let s = self.score_raw(query, &self.nodes[nb].vector);
                    if s > best {
                        (best, ep, moved) = (s, nb, true);
                    }
                }
            }
            if !moved {
                return ep;
            }
        }
    }

    fn search_layer(&self, query: &[f32], ep: usize, level: usize, ef: usize) -> Vec<(f32, usize)> {
        let mut visited = vec![false; self.nodes.len()];
        let (mut cands, mut res) = (BinaryHeap::new(), BinaryHeap::new());
        let ep_score = self.score_raw(query, &self.nodes[ep].vector);
        visited[ep] = true;
        cands.push(HeapItem(ep_score, ep));
        res.push(Reverse(HeapItem(ep_score, ep)));

        while let Some(HeapItem(cs, cid)) = cands.pop() {
            if res.len() >= ef && cs < res.peek().map_or(f32::NEG_INFINITY, |w| w.0 .0) {
                break;
            }
            for &nb in &self.nodes[cid].neighbors[level] {
                if !self.nodes[nb].active || visited[nb] {
                    continue;
                }
                visited[nb] = true;
                let s = self.score_raw(query, &self.nodes[nb].vector);
                if res.len() < ef || s > res.peek().map_or(f32::NEG_INFINITY, |w| w.0 .0) {
                    cands.push(HeapItem(s, nb));
                    res.push(Reverse(HeapItem(s, nb)));
                    if res.len() > ef {
                        res.pop();
                    }
                }
            }
        }
        let mut out: Vec<_> = res
            .into_iter()
            .map(|Reverse(HeapItem(s, id))| (s, id))
            .collect();
        out.sort_unstable_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| self.nodes[a.1].key.cmp(&self.nodes[b.1].key))
        });
        out
    }

    fn select_neighbors(&self, sorted: &[(f32, usize)], m_limit: usize) -> Vec<usize> {
        let mut selected: Vec<usize> = Vec::with_capacity(m_limit.min(sorted.len()));
        let mut deferred = Vec::new();
        for &(cand_score, cid) in sorted {
            if selected.len() >= m_limit {
                break;
            }
            let cv = &self.nodes[cid].vector;
            if selected
                .iter()
                .all(|&sel| cand_score > self.score_raw(cv, &self.nodes[sel].vector))
            {
                selected.push(cid);
            } else {
                deferred.push(cid);
            }
        }
        selected.extend(
            deferred
                .into_iter()
                .take(m_limit.saturating_sub(selected.len())),
        );
        selected
    }

    fn prune_neighbor(&mut self, nb: usize, level: usize, m_limit: usize) {
        let mut scored: Vec<(f32, usize)> = self.nodes[nb].neighbors[level]
            .iter()
            .filter(|&&n| self.nodes[n].active)
            .map(|&n| {
                (
                    self.score_raw(&self.nodes[nb].vector, &self.nodes[n].vector),
                    n,
                )
            })
            .collect();
        scored.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        self.nodes[nb].neighbors[level] = self.select_neighbors(&scored, m_limit);
    }

    fn alloc_node(&mut self, key: String, vector: Vec<f32>, level: usize) -> usize {
        let node = Node {
            key,
            vector,
            level,
            neighbors: vec![Vec::new(); level + 1],
            active: true,
        };
        if let Some(slot) = self.free_slots.pop() {
            self.nodes[slot] = node;
            slot
        } else {
            self.nodes.push(node);
            self.nodes.len() - 1
        }
    }
}

impl VectorIndex for HnswIndex {
    fn dimension(&self) -> usize {
        self.dimension
    }
    fn len(&self) -> usize {
        self.positions.len()
    }

    fn upsert(&mut self, key: String, vector: &Vector) -> Result<(), CacheError> {
        let vec = self.prepare_vector(vector)?;
        if self.positions.contains_key(&key) {
            self.remove(&key);
        }
        let level = self.draw_level();
        let new_id = self.alloc_node(key.clone(), vec, level);
        self.positions.insert(key, new_id);

        let Some(mut ep) = self.entry_point else {
            (self.entry_point, self.max_level) = (Some(new_id), level);
            return Ok(());
        };
        for l in (level + 1..=self.max_level).rev() {
            ep = self.greedy_descent(&self.nodes[new_id].vector, ep, l);
        }
        for l in (0..=level.min(self.max_level)).rev() {
            let found = self.search_layer(
                &self.nodes[new_id].vector,
                ep,
                l,
                self.config.ef_construction,
            );
            if let Some(&(_, best)) = found.first() {
                ep = best;
            }
            let m_limit = if l == 0 {
                self.config.m * 2
            } else {
                self.config.m
            };
            let chosen = self.select_neighbors(&found, m_limit);
            self.nodes[new_id].neighbors[l].clone_from(&chosen);
            for nb in chosen {
                if !self.nodes[nb].neighbors[l].contains(&new_id) {
                    self.nodes[nb].neighbors[l].push(new_id);
                }
                if self.nodes[nb].neighbors[l].len() > m_limit {
                    self.prune_neighbor(nb, l, m_limit);
                }
            }
        }
        if level > self.max_level {
            (self.max_level, self.entry_point) = (level, Some(new_id));
        }
        Ok(())
    }

    fn remove(&mut self, key: &str) -> bool {
        let Some(idx) = self.positions.remove(key) else {
            return false;
        };
        for l in 0..self.nodes[idx].neighbors.len() {
            let nbs = std::mem::take(&mut self.nodes[idx].neighbors[l]);
            for nb in nbs {
                self.nodes[nb].neighbors[l].retain(|&x| x != idx);
            }
        }
        self.nodes[idx].active = false;
        self.nodes[idx].key.clear();
        self.nodes[idx].vector.clear();
        self.free_slots.push(idx);
        if self.entry_point == Some(idx) {
            let next_ep = self
                .positions
                .values()
                .copied()
                .max_by_key(|&id| self.nodes[id].level);
            self.entry_point = next_ep;
            self.max_level = next_ep.map_or(0, |id| self.nodes[id].level);
        }
        true
    }

    fn contains_key(&self, key: &str) -> bool {
        self.positions.contains_key(key)
    }

    fn search(&self, query: &Vector, k: usize) -> Result<Vec<SearchHit>, CacheError> {
        let q = self.prepare_vector(query)?;
        let Some(mut ep) = self.entry_point else {
            return Ok(Vec::new());
        };
        if k == 0 {
            return Ok(Vec::new());
        }
        for l in (1..=self.max_level).rev() {
            ep = self.greedy_descent(&q, ep, l);
        }
        let mut found = self.search_layer(&q, ep, 0, self.config.ef_search.max(k));
        found.truncate(k);
        Ok(found
            .into_iter()
            .map(|(score, id)| SearchHit {
                key: self.nodes[id].key.clone(),
                score,
            })
            .collect())
    }
}
