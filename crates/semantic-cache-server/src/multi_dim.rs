//! Suporte dinâmico a várias dimensões de embedding (PR 66/100).
//!
//! Modelos diferentes geram vetores de tamanhos diferentes: `MiniLM` (384),
//! `nomic`/`bge-base` (768), `text-embedding-3-small` (1536) e
//! `text-embedding-3-large` (3072). Com `[embedding] dimensions` preenchido, o
//! cache mantém **um índice HNSW por dimensão** e aceita só as listadas; vetor
//! de outra dimensão recebe `bad_request` com as aceitas na mensagem.
//!
//! Vazio (padrão), vale o modo de dimensão única do IPC v1: a primeira gravação
//! fixa a dimensão e o resto recebe `dimensão X ≠ Y` (o e2e Rust ⇄ Go confere
//! esse texto).
//!
//! ```toml
//! [embedding]
//! dimensions = [384, 768, 1536, 3072]
//! ```

use serde::Deserialize;

/// As dimensões dos modelos de embedding mais usados.
pub const STANDARD_DIMS: [usize; 4] = [384, 768, 1536, 3072];

/// Teto de uma dimensão aceita (16 KiB de `f32` por vetor).
pub const MAX_DIM: usize = 4096;

/// `[embedding]` no TOML.
#[derive(Debug, Clone, PartialEq, Eq, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EmbeddingConfig {
    /// Dimensões aceitas, cada uma com seu índice; vazio = dimensão única.
    pub dimensions: Vec<usize>,
}

impl EmbeddingConfig {
    /// Lê `"384,768"` (a forma da variável de ambiente); `"standard"` vale
    /// [`STANDARD_DIMS`] e `""`, o modo de dimensão única.
    /// `None` se algum item não for inteiro.
    #[must_use]
    pub fn parse_list(s: &str) -> Option<Vec<usize>> {
        match s.trim() {
            "" => Some(Vec::new()),
            "standard" => Some(STANDARD_DIMS.to_vec()),
            list => list.split(',').map(|d| d.trim().parse().ok()).collect(),
        }
    }

    /// # Errors
    /// Dimensão zero, acima de [`MAX_DIM`] ou repetida, ou `expected_dim` do
    /// `OpenRouter` fora da lista.
    pub fn validate(&self, expected_dim: Option<usize>) -> Result<(), &'static str> {
        let d = &self.dimensions;
        if d.iter().any(|&x| x == 0 || x > MAX_DIM) {
            return Err("embedding.dimensions: cada dimensão deve estar em 1..=4096");
        }
        if d.iter().enumerate().any(|(i, x)| d[..i].contains(x)) {
            return Err("embedding.dimensions: dimensão repetida");
        }
        if !d.is_empty() && expected_dim.is_some_and(|e| !d.contains(&e)) {
            return Err("openrouter.expected_dim fora de embedding.dimensions");
        }
        Ok(())
    }
}

/// Decide se um vetor de dimensão `dim` cabe no cache, dado o que já existe.
#[derive(Debug, Clone, Default)]
pub struct DimPolicy {
    allowed: Vec<usize>,
}

impl DimPolicy {
    #[must_use]
    pub fn new(cfg: &EmbeddingConfig) -> Self {
        Self {
            allowed: cfg.dimensions.clone(),
        }
    }

    /// Várias dimensões ao mesmo tempo (lista configurada)?
    #[must_use]
    pub fn is_multi(&self) -> bool {
        !self.allowed.is_empty()
    }

    /// As dimensões configuradas (vazia no modo de dimensão única).
    #[must_use]
    pub fn allowed(&self) -> &[usize] {
        &self.allowed
    }

    /// `Ok` se `dim` é aceita; `current` é a dimensão já fixada no modo de
    /// dimensão única (0 = nenhuma ainda).
    ///
    /// # Errors
    /// A mensagem do `bad_request` (sem dado do usuário).
    pub fn check(&self, dim: usize, current: usize) -> Result<(), String> {
        if self.is_multi() {
            if self.allowed.contains(&dim) {
                return Ok(());
            }
            let list: Vec<String> = self.allowed.iter().map(ToString::to_string).collect();
            return Err(format!(
                "dimensão {dim} não suportada (aceitas: {})",
                list.join(", ")
            ));
        }
        if current != 0 && dim != current {
            return Err(format!("dimensão {dim} ≠ {current}"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(d: &[usize]) -> EmbeddingConfig {
        EmbeddingConfig {
            dimensions: d.to_vec(),
        }
    }

    #[test]
    fn single_mode_keeps_the_ipc_v1_message() {
        let p = DimPolicy::new(&EmbeddingConfig::default());
        assert!(!p.is_multi());
        assert_eq!(p.check(65, 0), Ok(()));
        assert_eq!(p.check(64, 64), Ok(()));
        assert_eq!(p.check(65, 64), Err("dimensão 65 ≠ 64".into()));
    }

    #[test]
    fn multi_mode_accepts_only_listed_dims() {
        let p = DimPolicy::new(&cfg(&STANDARD_DIMS));
        for d in STANDARD_DIMS {
            assert_eq!(p.check(d, 384), Ok(()), "{d}");
        }
        let e = p.check(512, 0).unwrap_err();
        assert_eq!(
            e,
            "dimensão 512 não suportada (aceitas: 384, 768, 1536, 3072)"
        );
    }

    #[test]
    fn parse_and_validate() {
        assert_eq!(
            EmbeddingConfig::parse_list(" 384, 768 "),
            Some(vec![384, 768])
        );
        assert_eq!(
            EmbeddingConfig::parse_list("standard"),
            Some(STANDARD_DIMS.to_vec())
        );
        assert_eq!(EmbeddingConfig::parse_list(""), Some(vec![]));
        assert!(EmbeddingConfig::parse_list("384,x").is_none());
        assert!(cfg(&STANDARD_DIMS).validate(Some(1536)).is_ok());
        assert!(cfg(&[]).validate(Some(7)).is_ok());
        assert!(cfg(&[0]).validate(None).is_err());
        assert!(cfg(&[MAX_DIM + 1]).validate(None).is_err());
        assert!(cfg(&[384, 384]).validate(None).is_err());
        assert!(cfg(&[384]).validate(Some(1536)).is_err());
    }
}
