//! Segmentação por janela deslizante sobreposta para textos longos e match parcial de intenção.

use std::cmp::Ordering;

use serde::{Deserialize, Serialize};

use crate::domain::{SimilarityThreshold, Vector};
use crate::error::CacheError;
use crate::hash_fast::FastHashBypass;
use crate::index::VectorIndex;
use crate::mcp::{lookup_filtered, LookupRequest, LookupResponse, SemanticCacheEngine};
use crate::metadata_filter::{MetadataFilter, MetadataRegistry};
use crate::storage::DashMapStore;

/// Configuração de divisão e correspondência em janelas deslizantes sobrepostas.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SlidingWindowConfig {
    pub window_tokens: usize,
    pub overlap_tokens: usize,
    pub max_windows: usize,
    pub min_window_score: f32,
    pub stop_on_first_hit: bool,
}

impl Default for SlidingWindowConfig {
    fn default() -> Self {
        Self {
            window_tokens: 128,
            overlap_tokens: 32,
            max_windows: 64,
            min_window_score: SimilarityThreshold::default().min_score,
            stop_on_first_hit: false,
        }
    }
}

impl SlidingWindowConfig {
    /// # Errors
    /// Retorna [`CacheError::Internal`] para parâmetros fora dos limites válidos.
    pub fn validate(&self) -> Result<(), CacheError> {
        let ok = self.window_tokens > 0
            && self.max_windows > 0
            && self.overlap_tokens < self.window_tokens
            && self.min_window_score.is_finite()
            && (0.0..=1.0).contains(&self.min_window_score);
        ok.then_some(())
            .ok_or_else(|| CacheError::Internal("configuracao de janela invalida".into()))
    }
}

/// Medidor plugável de tokens (compatível com [`WhitespaceMeter`] ou BPE `Tokenizer::count`).
pub trait TokenMeter {
    fn count_tokens(&self, text: &str) -> usize;
}

impl<F: Fn(&str) -> usize> TokenMeter for F {
    fn count_tokens(&self, text: &str) -> usize {
        self(text)
    }
}

/// Medidor padrão rápido em O(N) contando palavras delimitadas por whitespace.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WhitespaceMeter;

impl TokenMeter for WhitespaceMeter {
    fn count_tokens(&self, text: &str) -> usize {
        text.split_whitespace().count()
    }
}

/// Descritor zero-copy de uma janela sobreposta no texto original.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WindowSlice {
    pub index: usize,
    pub start_byte: usize,
    pub end_byte: usize,
    pub token_count: usize,
}

impl WindowSlice {
    #[must_use]
    pub fn as_str<'a>(&self, source: &'a str) -> &'a str {
        &source[self.start_byte..self.end_byte]
    }
}

#[derive(Clone, Copy)]
struct Unit {
    start: usize,
    end: usize,
    tokens: usize,
}

fn push_unit<M: TokenMeter + ?Sized>(
    text: &str,
    mut s: usize,
    e: usize,
    max: usize,
    meter: &M,
    out: &mut Vec<Unit>,
) {
    let toks = meter.count_tokens(&text[s..e]).max(1);
    if toks <= max {
        out.push(Unit {
            start: s,
            end: e,
            tokens: toks,
        });
        return;
    }
    while s < e {
        let cut = text[s..e].char_indices().nth(max).map_or(e, |(o, _)| s + o);
        let tokens = meter.count_tokens(&text[s..cut]).clamp(1, max);
        out.push(Unit {
            start: s,
            end: cut,
            tokens,
        });
        s = cut;
    }
}

fn collect_units<M: TokenMeter + ?Sized>(text: &str, max: usize, meter: &M) -> Vec<Unit> {
    let (mut units, mut start) = (Vec::new(), None);
    for (idx, ch) in text.char_indices() {
        if ch.is_whitespace() {
            if let Some(s) = start.take() {
                push_unit(text, s, idx, max, meter, &mut units);
            }
        } else if start.is_none() {
            start = Some(idx);
        }
    }
    if let Some(s) = start {
        push_unit(text, s, text.len(), max, meter, &mut units);
    }
    units
}

/// Segmenta `text` em janelas sobrepostas usando [`WhitespaceMeter`].
///
/// # Errors
/// Retorna [`CacheError::Internal`] se `config` for inválida.
pub fn segment_text(
    text: &str,
    config: &SlidingWindowConfig,
) -> Result<Vec<WindowSlice>, CacheError> {
    segment_with_meter(text, config, &WhitespaceMeter)
}

/// Segmenta `text` em janelas sobrepostas respeitando `config` e qualquer [`TokenMeter`].
///
/// # Errors
/// Retorna [`CacheError::Internal`] se `config` for inválida.
pub fn segment_with_meter<M: TokenMeter + ?Sized>(
    text: &str,
    config: &SlidingWindowConfig,
    meter: &M,
) -> Result<Vec<WindowSlice>, CacheError> {
    config.validate()?;
    let units = collect_units(text, config.window_tokens, meter);
    let step = config.window_tokens - config.overlap_tokens;
    let (mut windows, mut idx) = (Vec::new(), 0usize);
    while idx < units.len() && windows.len() < config.max_windows {
        let (mut end, mut sum) = (idx, 0usize);
        while end < units.len() && (end == idx || sum + units[end].tokens <= config.window_tokens) {
            sum += units[end].tokens;
            end += 1;
        }
        windows.push(WindowSlice {
            index: windows.len(),
            start_byte: units[idx].start,
            end_byte: units[end - 1].end,
            token_count: sum,
        });
        if end == units.len() {
            break;
        }
        let (mut next, mut skipped) = (idx, 0usize);
        while next + 1 < end && skipped < step {
            skipped += units[next].tokens;
            next += 1;
        }
        idx = next.max(idx + 1);
    }
    Ok(windows)
}

/// Provedor de embedding para cada janela segmentada.
pub trait WindowEmbedder {
    /// # Errors
    /// Retorna [`CacheError`] caso a vetorização falhe.
    fn embed(&self, window_text: &str) -> Result<Vector, CacheError>;
}

impl<F: Fn(&str) -> Result<Vector, CacheError>> WindowEmbedder for F {
    fn embed(&self, window_text: &str) -> Result<Vector, CacheError> {
        self(window_text)
    }
}

/// Hit obtido por uma janela específica durante busca parcial de intenção.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WindowMatch {
    pub window: WindowSlice,
    pub hit: LookupResponse,
}

/// Resultado agregado de busca em janelas deslizantes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SlidingMatchResult {
    pub total_windows: usize,
    pub best_match: Option<WindowMatch>,
    pub matches: Vec<WindowMatch>,
}

fn eval<M: TokenMeter + ?Sized, B: WindowEmbedder + ?Sized>(
    prompt: &str,
    cfg: &SlidingWindowConfig,
    meter: &M,
    embedder: &B,
    mut f: impl FnMut(&str, Vector) -> Result<LookupResponse, CacheError>,
) -> Result<SlidingMatchResult, CacheError> {
    let windows = segment_with_meter(prompt, cfg, meter)?;
    let total_windows = windows.len();
    let mut matches = Vec::new();
    for window in windows {
        let slice = window.as_str(prompt);
        let hit = f(slice, embedder.embed(slice)?)?;
        if hit.hit {
            matches.push(WindowMatch { window, hit });
            if cfg.stop_on_first_hit {
                break;
            }
        }
    }
    let best_match = matches
        .iter()
        .max_by(|a, b| {
            a.hit
                .score
                .partial_cmp(&b.hit.score)
                .unwrap_or(Ordering::Equal)
                .then_with(|| b.window.index.cmp(&a.window.index))
        })
        .cloned();
    Ok(SlidingMatchResult {
        total_windows,
        best_match,
        matches,
    })
}

/// Executa busca de intenção parcial por janela deslizante sobre [`SemanticCacheEngine`].
///
/// # Errors
/// Retorna [`CacheError`] em configuração inválida ou falha do `embedder`.
pub fn match_sliding_windows<
    E: SemanticCacheEngine + ?Sized,
    M: TokenMeter + ?Sized,
    B: WindowEmbedder + ?Sized,
>(
    engine: &E,
    prompt: &str,
    tenant_id: Option<&str>,
    config: &SlidingWindowConfig,
    meter: &M,
    embedder: &B,
) -> Result<SlidingMatchResult, CacheError> {
    let th = SimilarityThreshold {
        min_score: config.min_window_score,
    };
    eval(prompt, config, meter, embedder, |s, embedding| {
        Ok(engine.lookup(
            LookupRequest {
                prompt: s.into(),
                embedding,
                threshold: Some(th.min_score),
                tenant_id: tenant_id.map(str::to_owned),
            },
            th,
        ))
    })
}

/// Executa busca por janela deslizante com filtro completo (`tenant_id`, `model`, `tags`) e TTL.
///
/// # Errors
/// Propaga erros de configuração, `embedder`, índice vetorial ou `MetadataFilter`.
#[allow(clippy::too_many_arguments)]
pub fn match_windows_filtered<
    I: VectorIndex + ?Sized,
    M: TokenMeter + ?Sized,
    B: WindowEmbedder + ?Sized,
>(
    index: &I,
    store: &DashMapStore,
    bypass: &FastHashBypass,
    registry: &MetadataRegistry,
    filter: &MetadataFilter,
    prompt: &str,
    config: &SlidingWindowConfig,
    meter: &M,
    embedder: &B,
    now_secs: u64,
) -> Result<SlidingMatchResult, CacheError> {
    let th = SimilarityThreshold {
        min_score: config.min_window_score,
    };
    eval(prompt, config, meter, embedder, |s, embedding| {
        let req = LookupRequest {
            prompt: s.into(),
            embedding,
            threshold: Some(th.min_score),
            tenant_id: filter.tenant_id.clone(),
        };
        lookup_filtered(index, store, bypass, registry, &req, filter, th, now_secs)
    })
}
