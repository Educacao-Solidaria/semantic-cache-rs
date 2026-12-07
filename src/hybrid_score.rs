//! Ponderação híbrida entre similaridade semântica e histórico de frequência de uso.

use std::cmp::Ordering;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::error::CacheError;
use crate::hash_fast::FastHashBypass;
use crate::index::VectorIndex;
use crate::mcp::{LookupRequest, LookupResponse};
use crate::metadata_filter::{search_filtered, MetadataFilter, MetadataRegistry};
use crate::storage::DashMapStore;

/// Configuração da fórmula híbrida `similarity_weight * sim + frequency_weight * freq_norm`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HybridScoreConfig {
    pub similarity_weight: f32,
    pub frequency_weight: f32,
    pub saturation_hits: u64,
    pub min_similarity: f32,
    pub min_hybrid_score: f32,
    pub recency_half_life_secs: u64,
}

impl Default for HybridScoreConfig {
    fn default() -> Self {
        Self {
            similarity_weight: 0.85,
            frequency_weight: 0.15,
            saturation_hits: 64,
            min_similarity: 0.85,
            min_hybrid_score: 0.78,
            recency_half_life_secs: 0,
        }
    }
}

impl HybridScoreConfig {
    /// # Errors
    /// Retorna [`CacheError::Internal`] se pesos, limiares ou `saturation_hits` forem inválidos.
    pub fn validate(&self) -> Result<(), CacheError> {
        let weights_ok = self.similarity_weight.is_finite()
            && self.frequency_weight.is_finite()
            && self.similarity_weight >= 0.0
            && self.frequency_weight >= 0.0
            && (self.similarity_weight + self.frequency_weight - 1.0).abs() <= 1e-4;
        let bounds_ok = self.saturation_hits >= 1
            && self.min_similarity.is_finite()
            && self.min_hybrid_score.is_finite()
            && (0.0..=1.0).contains(&self.min_similarity)
            && (0.0..=1.0).contains(&self.min_hybrid_score);
        (weights_ok && bounds_ok)
            .then_some(())
            .ok_or_else(|| CacheError::Internal("configuracao hybrid_score invalida".into()))
    }
}

/// Decomposição detalhada da pontuação combinada para auditoria e desempate.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HybridScoreBreakdown {
    pub similarity_score: f32,
    pub frequency_score: f32,
    pub hybrid_score: f32,
    pub hit_count: u64,
    pub qualified: bool,
}

/// Candidato avaliado e elegível para re-ranqueamento híbrido.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HybridCandidate {
    pub key: String,
    pub response: String,
    pub breakdown: HybridScoreBreakdown,
}

/// Resposta estendida da consulta com re-ranqueamento híbrido.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HybridLookupResult {
    pub response: LookupResponse,
    pub matched_key: Option<String>,
    pub breakdown: Option<HybridScoreBreakdown>,
}

/// Calcula o score híbrido com saturação logarítmica de frequência e decaimento opcional por idade.
///
/// # Errors
/// Retorna [`CacheError::Internal`] se `config` for inválida ou `similarity` não for finito.
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub fn score_hybrid(
    similarity: f32,
    hit_count: u64,
    age_secs: u64,
    config: &HybridScoreConfig,
) -> Result<HybridScoreBreakdown, CacheError> {
    config.validate()?;
    if !similarity.is_finite() {
        return Err(CacheError::Internal("similaridade nao finita".into()));
    }
    let sim = similarity.clamp(0.0, 1.0);
    let decay = if config.recency_half_life_secs > 0 && age_secs > 0 {
        0.5_f64.powf(age_secs as f64 / config.recency_half_life_secs as f64)
    } else {
        1.0
    };
    let eff_hits = (hit_count as f64) * decay;
    let denom = (1.0 + config.saturation_hits as f64).ln();
    let freq_norm = ((1.0 + eff_hits).ln() / denom).clamp(0.0, 1.0) as f32;
    let hybrid =
        (config.similarity_weight * sim + config.frequency_weight * freq_norm).clamp(0.0, 1.0);
    let qualified = sim >= config.min_similarity && hybrid >= config.min_hybrid_score;
    Ok(HybridScoreBreakdown {
        similarity_score: sim,
        frequency_score: freq_norm,
        hybrid_score: hybrid,
        hit_count,
        qualified,
    })
}

/// Ordena candidatos em ordem decrescente de `hybrid_score` com desempate determinístico.
#[must_use]
pub fn rank_hybrid_candidates(mut candidates: Vec<HybridCandidate>) -> Vec<HybridCandidate> {
    candidates.sort_by(|a, b| {
        b.breakdown
            .hybrid_score
            .partial_cmp(&a.breakdown.hybrid_score)
            .unwrap_or(Ordering::Equal)
            .then_with(|| {
                b.breakdown
                    .similarity_score
                    .partial_cmp(&a.breakdown.similarity_score)
                    .unwrap_or(Ordering::Equal)
            })
            .then_with(|| b.breakdown.hit_count.cmp(&a.breakdown.hit_count))
            .then_with(|| a.key.cmp(&b.key))
    });
    candidates
}

fn build_result(
    hit: bool,
    score: f32,
    cached_response: Option<String>,
    matched_key: Option<String>,
    breakdown: Option<HybridScoreBreakdown>,
    t0: Instant,
) -> HybridLookupResult {
    let latency_us = u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX);
    HybridLookupResult {
        response: LookupResponse {
            hit,
            score,
            cached_response,
            latency_us,
        },
        matched_key,
        breakdown,
    }
}

/// Executa consulta combinando `FastHashBypass`, busca vetorial filtrada e re-ranqueamento por
/// similaridade + frequência (`hit_count`), registrando o hit no store quando `touch_hit = true`.
///
/// # Errors
/// Propaga erros de configuração, conflito de `tenant_id`, vetor inválido ou leitura no `store`.
#[allow(clippy::too_many_arguments)]
pub fn lookup_hybrid<I: VectorIndex + ?Sized>(
    index: &I,
    store: &DashMapStore,
    bypass: &FastHashBypass,
    registry: &MetadataRegistry,
    req: &LookupRequest,
    filter: &MetadataFilter,
    config: &HybridScoreConfig,
    top_k: usize,
    touch_hit: bool,
    now_secs: u64,
) -> Result<HybridLookupResult, CacheError> {
    let t0 = Instant::now();
    config.validate()?;
    let mut eff = filter.clone();
    match (&filter.tenant_id, &req.tenant_id) {
        (Some(ft), Some(rt)) if ft != rt => {
            return Err(CacheError::Internal("conflito de tenant_id".into()))
        }
        (None, rt) => eff.tenant_id = Some(rt.clone().unwrap_or_default()),
        _ => {}
    }
    let b_tenant = eff.tenant_id.as_deref().filter(|t| !t.is_empty());
    let fast_key = bypass
        .lookup(store, &req.prompt, b_tenant, now_secs)
        .filter(|f| registry.matches(&f.key, &eff))
        .map(|f| (f.key, f.entry))
        .or_else(|| {
            registry
                .prompt_candidates(&req.prompt, b_tenant, &eff)
                .into_iter()
                .find_map(|k| {
                    store
                        .get_fresh(&k, now_secs)
                        .ok()
                        .flatten()
                        .filter(|e| e.prompt == req.prompt)
                        .map(|e| (k, e))
                })
        });
    if let Some((key, entry)) = fast_key {
        let bd = score_hybrid(
            1.0,
            entry.hit_count,
            now_secs.saturating_sub(entry.created_at),
            config,
        )?;
        if bd.qualified && touch_hit {
            let _ = store.get_entry(&key, true);
        }
        return Ok(build_result(
            bd.qualified,
            bd.hybrid_score,
            bd.qualified.then_some(entry.response),
            bd.qualified.then_some(key),
            Some(bd),
            t0,
        ));
    }

    let k = top_k.max(1).min(index.len().max(1));
    let mut evaluated = Vec::new();
    for cand in search_filtered(index, &req.embedding, k, registry, &eff)? {
        match store.get_fresh(&cand.key, now_secs) {
            Ok(Some(entry)) => {
                let bd = score_hybrid(
                    cand.score,
                    entry.hit_count,
                    now_secs.saturating_sub(entry.created_at),
                    config,
                )?;
                evaluated.push(HybridCandidate {
                    key: cand.key,
                    response: entry.response,
                    breakdown: bd,
                });
            }
            Ok(None) | Err(CacheError::TtlExpired(_)) => continue,
            Err(err) => return Err(err),
        }
    }
    let ranked = rank_hybrid_candidates(evaluated);
    if let Some(best) = ranked.iter().find(|c| c.breakdown.qualified) {
        if touch_hit {
            let _ = store.get_entry(&best.key, true);
        }
        return Ok(build_result(
            true,
            best.breakdown.hybrid_score,
            Some(best.response.clone()),
            Some(best.key.clone()),
            Some(best.breakdown),
            t0,
        ));
    }
    let top_miss = ranked.first().map(|c| c.breakdown);
    Ok(build_result(
        false,
        top_miss.map_or(0.0, |b| b.hybrid_score),
        None,
        None,
        top_miss,
        t0,
    ))
}
