//! Índices vetoriais em memória para busca de vizinhos mais próximos (KNN e HNSW).

use crate::domain::Vector;
use crate::error::CacheError;

pub mod hnsw;
pub mod knn;

pub use hnsw::{HnswConfig, HnswIndex};
pub use knn::KnnIndex;

/// Resultado ranqueado de uma busca vetorial (maior `score` = maior proximidade).
#[derive(Debug, Clone, PartialEq)]
pub struct SearchHit {
    pub key: String,
    pub score: f32,
}

/// Métrica utilizada pelo índice vetorial para pontuar proximidade.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SpaceMetric {
    /// Similaridade cosseno em `[-1.0, 1.0]` com normas pré-calculadas.
    #[default]
    Cosine,
    /// Produto escalar direto (útil para embeddings já normalizados).
    DotProduct,
    /// Similaridade derivada da distância L2 (`1.0 / (1.0 + l2)` em `(0.0, 1.0]`).
    Euclidean,
}

/// Contrato comum para índices vetoriais (varredura exata KNN, grafo HNSW, etc.).
pub trait VectorIndex: Send + Sync {
    fn dimension(&self) -> usize;
    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Insere ou substitui o vetor associado a `key`.
    ///
    /// # Errors
    /// Retorna [`CacheError::Vector`] em dimensão incompatível, valores não finitos ou norma zero.
    fn upsert(&mut self, key: String, vector: &Vector) -> Result<(), CacheError>;

    /// Remove `key` do índice, retornando `true` se estava presente.
    fn remove(&mut self, key: &str) -> bool;

    fn contains_key(&self, key: &str) -> bool;

    /// Retorna até `k` vizinhos mais próximos ordenados do maior para o menor `score`.
    ///
    /// # Errors
    /// Retorna [`CacheError::Vector`] em query incompatível, não finita ou de norma zero.
    fn search(&self, query: &Vector, k: usize) -> Result<Vec<SearchHit>, CacheError>;

    /// Retorna até `k` vizinhos cujo `score >= min_score`.
    ///
    /// # Errors
    /// Propaga os mesmos erros de [`VectorIndex::search`].
    fn search_above_threshold(
        &self,
        query: &Vector,
        k: usize,
        min_score: f32,
    ) -> Result<Vec<SearchHit>, CacheError> {
        let mut hits = self.search(query, k)?;
        hits.retain(|h| h.score >= min_score);
        Ok(hits)
    }
}
