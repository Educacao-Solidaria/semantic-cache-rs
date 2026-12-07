use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

use crate::domain::{Vector, VectorError};
use crate::error::CacheError;
use crate::index::{SearchHit, SpaceMetric, VectorIndex};
use crate::math::{dot_product, squared_euclidean_distance};

#[derive(Debug, Clone, Copy)]
struct TopCandidate<'a> {
    key: &'a str,
    score: f32,
}

impl PartialEq for TopCandidate<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for TopCandidate<'_> {}

impl PartialOrd for TopCandidate<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for TopCandidate<'_> {
    // Menor na ordem = melhor resultado (score maior; em empate, chave menor),
    // mantendo o pior candidato no topo do BinaryHeap (max-heap).
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| self.key.cmp(other.key))
    }
}

/// Índice vetorial exato por varredura linear contígua em memória (K-Nearest Neighbors).
///
/// Armazena os vetores densos em um buffer contíguo com remoção em O(1) via swap-remove
/// e heap limitado de tamanho `k` (`O(N log k)`), garantindo recall 100% exato.
#[derive(Debug, Clone)]
pub struct KnnIndex {
    dimension: usize,
    metric: SpaceMetric,
    keys: Vec<String>,
    flat: Vec<f32>,
    inv_norms: Vec<f32>,
    positions: HashMap<String, usize>,
}

impl KnnIndex {
    /// Cria um índice KNN exato com métrica cosseno.
    ///
    /// # Errors
    /// Retorna [`CacheError::Vector`] se `dimension == 0`.
    pub fn new(dimension: usize) -> Result<Self, CacheError> {
        Self::with_metric(dimension, SpaceMetric::Cosine)
    }

    /// Cria um índice KNN exato configurando a métrica de proximidade.
    ///
    /// # Errors
    /// Retorna [`CacheError::Vector`] se `dimension == 0`.
    pub fn with_metric(dimension: usize, metric: SpaceMetric) -> Result<Self, CacheError> {
        if dimension == 0 {
            return Err(CacheError::Vector(VectorError::EmptyVector));
        }
        Ok(Self {
            dimension,
            metric,
            keys: Vec::new(),
            flat: Vec::new(),
            inv_norms: Vec::new(),
            positions: HashMap::new(),
        })
    }

    #[must_use]
    pub fn metric(&self) -> SpaceMetric {
        self.metric
    }

    #[must_use]
    pub fn get(&self, key: &str) -> Option<&[f32]> {
        let &pos = self.positions.get(key)?;
        let start = pos * self.dimension;
        Some(&self.flat[start..start + self.dimension])
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &[f32])> {
        self.keys
            .iter()
            .zip(self.flat.chunks_exact(self.dimension))
            .map(|(k, v)| (k.as_str(), v))
    }

    pub fn clear(&mut self) {
        self.keys.clear();
        self.flat.clear();
        self.inv_norms.clear();
        self.positions.clear();
    }

    fn validate_vector(&self, vector: &Vector) -> Result<f32, CacheError> {
        if vector.dim() != self.dimension {
            return Err(CacheError::Vector(VectorError::DimensionMismatch {
                expected: self.dimension,
                actual: vector.dim(),
            }));
        }
        if !vector.data.iter().all(|x| x.is_finite()) {
            return Err(CacheError::Internal(
                "vetor contem componente nao finita (NaN/infinito)".to_owned(),
            ));
        }
        if self.metric != SpaceMetric::Cosine {
            return Ok(1.0);
        }
        let norm_sq: f64 = vector
            .data
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum();
        let norm = norm_sq.sqrt();
        if norm == 0.0 || !norm.is_finite() {
            return Err(CacheError::Vector(VectorError::ZeroNorm));
        }
        #[allow(clippy::cast_possible_truncation)]
        Ok((1.0 / norm) as f32)
    }

    fn score_at(&self, query: &[f32], q_inv_norm: f32, pos: usize) -> f32 {
        let start = pos * self.dimension;
        let item = &self.flat[start..start + self.dimension];
        match self.metric {
            SpaceMetric::Cosine => {
                let dot = dot_product(query, item).unwrap_or(0.0);
                (dot * self.inv_norms[pos] * q_inv_norm).clamp(-1.0, 1.0)
            }
            SpaceMetric::DotProduct => dot_product(query, item).unwrap_or(0.0),
            SpaceMetric::Euclidean => {
                let sq = squared_euclidean_distance(query, item).unwrap_or(f32::INFINITY);
                1.0 / (1.0 + sq.sqrt())
            }
        }
    }
}

impl VectorIndex for KnnIndex {
    fn dimension(&self) -> usize {
        self.dimension
    }

    fn len(&self) -> usize {
        self.keys.len()
    }

    fn upsert(&mut self, key: String, vector: &Vector) -> Result<(), CacheError> {
        let inv_norm = self.validate_vector(vector)?;
        if let Some(&pos) = self.positions.get(&key) {
            let start = pos * self.dimension;
            self.flat[start..start + self.dimension].copy_from_slice(&vector.data);
            self.inv_norms[pos] = inv_norm;
            return Ok(());
        }
        let pos = self.keys.len();
        self.keys.push(key.clone());
        self.flat.extend_from_slice(&vector.data);
        self.inv_norms.push(inv_norm);
        self.positions.insert(key, pos);
        Ok(())
    }

    fn remove(&mut self, key: &str) -> bool {
        let Some(pos) = self.positions.remove(key) else {
            return false;
        };
        let last = self.keys.len() - 1;
        self.keys.swap_remove(pos);
        self.inv_norms.swap_remove(pos);
        if pos != last {
            let dst = pos * self.dimension;
            let src = last * self.dimension;
            self.flat.copy_within(src..src + self.dimension, dst);
            let moved_key = self.keys[pos].clone();
            self.positions.insert(moved_key, pos);
        }
        self.flat.truncate(last * self.dimension);
        true
    }

    fn contains_key(&self, key: &str) -> bool {
        self.positions.contains_key(key)
    }

    fn search(&self, query: &Vector, k: usize) -> Result<Vec<SearchHit>, CacheError> {
        let q_inv_norm = self.validate_vector(query)?;
        if k == 0 || self.keys.is_empty() {
            return Ok(Vec::new());
        }
        let mut heap: BinaryHeap<TopCandidate<'_>> =
            BinaryHeap::with_capacity(k.min(self.keys.len()) + 1);
        for (pos, key) in self.keys.iter().enumerate() {
            let score = self.score_at(&query.data, q_inv_norm, pos);
            if !score.is_finite() {
                continue;
            }
            let cand = TopCandidate { key, score };
            if heap.len() < k {
                heap.push(cand);
            } else if heap.peek().is_some_and(|worst| cand < *worst) {
                heap.pop();
                heap.push(cand);
            }
        }
        Ok(heap
            .into_sorted_vec()
            .into_iter()
            .map(|c| SearchHit {
                key: c.key.to_owned(),
                score: c.score,
            })
            .collect())
    }
}
