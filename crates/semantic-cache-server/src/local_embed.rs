//! Adaptador local de embeddings compatível com sessões ORT (PR 74/100).
//! Tokeniza com `semantic-cache-tokenizer`, executa [`OrtSession`], aplica
//! mean pooling com `attention_mask`, normaliza L2 e valida via [`DimPolicy`].

use std::collections::HashMap;
use std::fmt;
use std::path::PathBuf;

use serde::Deserialize;

use crate::multi_dim::DimPolicy;

/// Configuração `[local_embed]` (TOML e variáveis `SEMCACHE_LOCAL_EMBED_*`).
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LocalEmbedConfig {
    pub enabled: bool,
    pub model_path: Option<PathBuf>,
    pub vocab_path: Option<PathBuf>,
    pub max_tokens: usize,
    pub expected_dim: Option<usize>,
    pub normalize: bool,
}

impl Default for LocalEmbedConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            model_path: None,
            vocab_path: None,
            max_tokens: 512,
            expected_dim: None,
            normalize: true,
        }
    }
}

impl LocalEmbedConfig {
    /// # Errors
    /// Retorna mensagem estática se limites, caminho ou dimensão forem inválidos.
    pub fn validate(&self) -> Result<(), &'static str> {
        let bad_model = self.enabled
            && !self
                .model_path
                .as_ref()
                .is_some_and(|p| !p.as_os_str().is_empty());
        if bad_model
            || self.max_tokens == 0
            || self.max_tokens > 8192
            || self.expected_dim == Some(0)
        {
            return Err("local_embed: configuração inválida");
        }
        Ok(())
    }
}

/// Erros do adaptador local sem vazar prompts ou segredos.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum LocalEmbedError {
    #[error("adaptador local desabilitado")]
    Disabled,
    #[error("entrada de texto vazia")]
    EmptyInput,
    #[error("falha na sessão ORT: {0}")]
    Backend(&'static str),
    #[error("saída do modelo inválida: {0}")]
    InvalidOutput(&'static str),
    #[error("dimensão de embedding incompatível: esperado {expected}, recebido {actual}")]
    DimensionMismatch { expected: usize, actual: usize },
    #[error("política de dimensão rejeitou o vetor")]
    PolicyRejected,
}

impl LocalEmbedError {
    #[must_use]
    pub const fn is_client_error(&self) -> bool {
        matches!(
            self,
            Self::Disabled
                | Self::EmptyInput
                | Self::DimensionMismatch { .. }
                | Self::PolicyRejected
        )
    }
}

/// Tensores de entrada preparados para o runtime ONNX.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenInputs {
    pub input_ids: Vec<i64>,
    pub attention_mask: Vec<i64>,
    pub token_type_ids: Vec<i64>,
}

/// Saída densa `[1, seq_len, dim]` (ou `[1, 1, dim]` já agrupada).
#[derive(Debug, Clone, PartialEq)]
pub struct TensorOutput {
    pub hidden: Vec<f32>,
    pub seq_len: usize,
    pub dim: usize,
}

/// Contrato de execução de uma sessão ORT (ou backend determinístico em testes).
pub trait OrtSession: Send + Sync + fmt::Debug {
    /// # Errors
    /// Retorna [`LocalEmbedError::Backend`] ou [`LocalEmbedError::InvalidOutput`].
    fn run(&self, inputs: &TokenInputs) -> Result<TensorOutput, LocalEmbedError>;
}

/// Contrato de tokenização de texto para IDs de entrada.
pub trait TextTokenizer: Send + Sync + fmt::Debug {
    fn encode_ids(&self, text: &str) -> Vec<u32>;
}

/// Tokenizador leve por vocabulário (`vocab.txt` / fallback por hash FNV-1a).
#[derive(Debug, Default, Clone)]
pub struct VocabTokenizer {
    vocab: HashMap<String, u32>,
    unk_id: u32,
}

impl VocabTokenizer {
    #[must_use]
    pub fn from_words<'a>(words: impl IntoIterator<Item = &'a str>, unk_id: u32) -> Self {
        let vocab = words
            .into_iter()
            .enumerate()
            .map(|(i, w)| (w.to_owned(), u32::try_from(i).unwrap_or(u32::MAX)))
            .collect();
        Self { vocab, unk_id }
    }
}

impl TextTokenizer for VocabTokenizer {
    fn encode_ids(&self, text: &str) -> Vec<u32> {
        text.split_whitespace()
            .map(|tok| self.vocab.get(tok).copied().unwrap_or(self.unk_id))
            .collect()
    }
}

/// Interface polimórfica consumida pelo [`crate::dispatch::ServerCache`].
pub trait LocalEmbedder: Send + Sync + fmt::Debug {
    fn is_enabled(&self) -> bool;
    /// # Errors
    /// Erros de entrada, execução ORT, pooling ou dimensão.
    fn embed(&self, text: &str) -> Result<Vec<f32>, LocalEmbedError>;
}

/// Adaptador ORT completo: tokenização, inferência, mean pooling e normalização L2.
#[derive(Debug)]
pub struct OrtAdapter<S, T = VocabTokenizer> {
    cfg: LocalEmbedConfig,
    session: S,
    tokenizer: T,
    dim_policy: DimPolicy,
}

impl<S, T> OrtAdapter<S, T> {
    #[must_use]
    pub const fn new(
        cfg: LocalEmbedConfig,
        session: S,
        tokenizer: T,
        dim_policy: DimPolicy,
    ) -> Self {
        Self {
            cfg,
            session,
            tokenizer,
            dim_policy,
        }
    }
}

impl<S: OrtSession, T: TextTokenizer> LocalEmbedder for OrtAdapter<S, T> {
    fn is_enabled(&self) -> bool {
        self.cfg.enabled
    }

    fn embed(&self, text: &str) -> Result<Vec<f32>, LocalEmbedError> {
        if !self.cfg.enabled {
            return Err(LocalEmbedError::Disabled);
        }
        if text.trim().is_empty() {
            return Err(LocalEmbedError::EmptyInput);
        }
        let mut ids = self.tokenizer.encode_ids(text);
        ids.truncate(self.cfg.max_tokens);
        if ids.is_empty() {
            return Err(LocalEmbedError::EmptyInput);
        }
        let len = ids.len();
        let inputs = TokenInputs {
            input_ids: ids.into_iter().map(i64::from).collect(),
            attention_mask: vec![1; len],
            token_type_ids: vec![0; len],
        };
        let out = self.session.run(&inputs)?;
        let vec = mean_pool_and_normalize(&out, &inputs.attention_mask, self.cfg.normalize)?;
        if let Some(expected) = self.cfg.expected_dim {
            if vec.len() != expected {
                return Err(LocalEmbedError::DimensionMismatch {
                    expected,
                    actual: vec.len(),
                });
            }
        }
        if self.dim_policy.check(vec.len(), 0).is_err() {
            return Err(LocalEmbedError::PolicyRejected);
        }
        Ok(vec)
    }
}

/// Aplica mean pooling mascarado por `attention_mask` e normalização L2 opcional.
///
/// # Errors
/// Retorna [`LocalEmbedError::InvalidOutput`] se o tensor tiver shape inconsistente,
/// máscara vazia ou valores não finitos / norma zero.
pub fn mean_pool_and_normalize(
    out: &TensorOutput,
    attention_mask: &[i64],
    normalize: bool,
) -> Result<Vec<f32>, LocalEmbedError> {
    let expected = out.seq_len.saturating_mul(out.dim);
    if out.seq_len == 0 || out.dim == 0 || out.hidden.len() != expected {
        return Err(LocalEmbedError::InvalidOutput("shape inconsistente"));
    }
    if out.hidden.iter().any(|x| !x.is_finite()) {
        return Err(LocalEmbedError::InvalidOutput("valor não finito"));
    }
    // Se a sessão já devolveu `[1, 1, dim]`, usa a única linha diretamente.
    let mut pooled = vec![0.0_f64; out.dim];
    if out.seq_len == 1 {
        for (dst, &src) in pooled.iter_mut().zip(&out.hidden) {
            *dst = f64::from(src);
        }
    } else {
        if attention_mask.len() != out.seq_len {
            return Err(LocalEmbedError::InvalidOutput("máscara incompatível"));
        }
        let mut active = 0usize;
        for (t, &mask) in attention_mask.iter().enumerate() {
            if mask > 0 {
                active += 1;
                let row = &out.hidden[t * out.dim..(t + 1) * out.dim];
                for (dst, &src) in pooled.iter_mut().zip(row) {
                    *dst += f64::from(src);
                }
            }
        }
        if active == 0 {
            return Err(LocalEmbedError::InvalidOutput("máscara sem tokens ativos"));
        }
        #[allow(clippy::cast_precision_loss)]
        let denom = active as f64;
        for v in &mut pooled {
            *v /= denom;
        }
    }
    let norm = pooled.iter().map(|v| v * v).sum::<f64>().sqrt();
    if !norm.is_finite() || norm <= 0.0 {
        return Err(LocalEmbedError::InvalidOutput("norma zero"));
    }
    #[allow(clippy::cast_possible_truncation)]
    let res: Vec<f32> = if normalize {
        pooled.into_iter().map(|v| (v / norm) as f32).collect()
    } else {
        pooled.into_iter().map(|v| v as f32).collect()
    };
    Ok(res)
}
