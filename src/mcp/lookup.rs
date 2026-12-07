//! Ferramenta MCP `semantic_cache_lookup` e pipeline de busca semântica.

use std::time::Instant;

use dashmap::DashMap;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::domain::{SimilarityThreshold, Vector, VectorError};
use crate::error::CacheError;
use crate::hash_fast::FastHashBypass;
use crate::index::VectorIndex;
use crate::mcp::{
    LookupRequest, LookupResponse, McpCallToolRequest, McpCallToolResult, McpToolDefinition,
    McpToolError, SemanticCacheEngine,
};
use crate::storage::DashMapStore;
use crate::threshold::{MatchLevel, SimilarityThresholdConfig};

/// Nome canônico da ferramenta MCP para consulta ao cache semântico.
pub const SEMANTIC_CACHE_LOOKUP_TOOL: &str = "semantic_cache_lookup";

/// Resposta enriquecida da ferramenta MCP `semantic_cache_lookup`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LookupToolOutput {
    pub hit: bool,
    pub score: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_response: Option<String>,
    pub latency_us: u64,
    pub match_level: MatchLevel,
    pub threshold_used: f32,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum EmbeddingArg {
    Flat(Vec<f32>),
    Wrapped(Vector),
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct LookupArgs {
    prompt: String,
    embedding: EmbeddingArg,
    #[serde(default)]
    threshold: Option<f32>,
    #[serde(default)]
    tenant_id: Option<String>,
}

fn validate(req: &LookupRequest, dim: Option<usize>, nz: bool) -> Result<(), McpToolError> {
    let d = &req.embedding.data;
    let norm2: f64 = d.iter().map(|&x| f64::from(x).powi(2)).sum();
    let msg = if req.prompt.trim().is_empty() {
        Some("prompt vazio".into())
    } else if d.is_empty() {
        Some(VectorError::EmptyVector.to_string())
    } else if !d.iter().all(|x| x.is_finite()) {
        Some("embedding nao finito".into())
    } else if nz && (norm2 == 0.0 || !norm2.is_finite()) {
        Some(VectorError::ZeroNorm.to_string())
    } else if let Some(expected) = dim.filter(|&n| d.len() != n) {
        Some(
            VectorError::DimensionMismatch {
                expected,
                actual: d.len(),
            }
            .to_string(),
        )
    } else if req
        .threshold
        .is_some_and(|t| !t.is_finite() || !(0.0..=1.0).contains(&t))
    {
        Some("threshold invalido".into())
    } else if req
        .tenant_id
        .as_deref()
        .is_some_and(|t| t.trim().is_empty())
    {
        Some("tenant_id vazio".into())
    } else {
        None
    };
    msg.map_or(Ok(()), |m| Err(McpToolError::InvalidParams(m)))
}

/// Adaptador MCP da ferramenta `semantic_cache_lookup` sobre [`SemanticCacheEngine`].
#[derive(Debug, Clone)]
pub struct SemanticCacheLookupTool<E> {
    engine: E,
    pub default_threshold: SimilarityThreshold,
    pub threshold_config: SimilarityThresholdConfig,
    pub expected_dimension: Option<usize>,
    pub require_nonzero_norm: bool,
}

impl<E> SemanticCacheLookupTool<E> {
    #[must_use]
    pub fn new(engine: E) -> Self {
        let (default_threshold, threshold_config) = (
            SimilarityThreshold::default(),
            SimilarityThresholdConfig::default(),
        );
        Self {
            engine,
            default_threshold,
            threshold_config,
            expected_dimension: None,
            require_nonzero_norm: false,
        }
    }

    #[must_use]
    pub fn with_vector_validation(mut self, dim: usize, nonzero_norm: bool) -> Self {
        (self.expected_dimension, self.require_nonzero_norm) = (Some(dim), nonzero_norm);
        self
    }

    #[must_use]
    pub fn definition() -> McpToolDefinition {
        McpToolDefinition {
            name: SEMANTIC_CACHE_LOOKUP_TOOL.into(),
            description: "Consulta o cache semantico por hash exato ou similaridade.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "prompt": { "type": "string", "minLength": 1 },
                    "embedding": { "type": "array", "items": { "type": "number" }, "minItems": 1 },
                    "threshold": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                    "tenant_id": { "type": "string", "minLength": 1 }
                },
                "required": ["prompt", "embedding"],
                "additionalProperties": false
            }),
        }
    }
}

impl<E: SemanticCacheEngine> SemanticCacheLookupTool<E> {
    /// Executa busca tipada validando parâmetros e classificando [`MatchLevel`].
    ///
    /// # Errors
    /// Retorna [`McpToolError::InvalidParams`] para parâmetros inválidos.
    pub fn lookup(&self, req: LookupRequest) -> Result<LookupToolOutput, McpToolError> {
        validate(&req, self.expected_dimension, self.require_nonzero_norm)?;
        let min_score = req.threshold.unwrap_or(self.default_threshold.min_score);
        let r = self.engine.lookup(req, SimilarityThreshold { min_score });
        let cfg = self.threshold_config;
        let match_level = match (r.hit, r.score >= cfg.exact_threshold) {
            (true, true) => MatchLevel::ExactHit,
            (true, false) => MatchLevel::SemanticHit,
            (false, _) if r.score >= cfg.ambiguous_threshold => MatchLevel::Ambiguous,
            (false, _) => MatchLevel::Miss,
        };
        Ok(LookupToolOutput {
            hit: r.hit,
            score: r.score,
            cached_response: r.cached_response,
            latency_us: r.latency_us,
            match_level,
            threshold_used: min_score,
        })
    }

    fn call_inner(&self, args: Value) -> Result<McpCallToolResult, McpToolError> {
        let p: LookupArgs = serde_json::from_value(args)
            .map_err(|_| McpToolError::InvalidParams("argumentos invalidos".into()))?;
        let data = match p.embedding {
            EmbeddingArg::Flat(v) => v,
            EmbeddingArg::Wrapped(v) => v.data,
        };
        let embedding =
            Vector::new(data).map_err(|e| McpToolError::InvalidParams(e.to_string()))?;
        let out = self.lookup(LookupRequest {
            prompt: p.prompt,
            embedding,
            threshold: p.threshold,
            tenant_id: p.tenant_id,
        })?;
        McpCallToolResult::success_json(&out)
    }

    /// Invoca `semantic_cache_lookup` a partir de argumentos JSON no formato MCP.
    #[must_use]
    pub fn call(&self, args: Value) -> McpCallToolResult {
        self.call_inner(args)
            .unwrap_or_else(|e| McpCallToolResult::error(e.to_string()))
    }

    /// Despacha requisição MCP `tools/call` validando o nome da ferramenta.
    ///
    /// # Errors
    /// Retorna [`McpToolError::UnknownTool`] para ferramentas diferentes de `semantic_cache_lookup`.
    pub fn handle_call(&self, req: &McpCallToolRequest) -> Result<McpCallToolResult, McpToolError> {
        if req.name != SEMANTIC_CACHE_LOOKUP_TOOL {
            return Err(McpToolError::UnknownTool(req.name.clone()));
        }
        Ok(self.call(req.arguments.clone()))
    }
}

fn reply(hit: bool, score: f32, cached_response: Option<String>, t0: Instant) -> LookupResponse {
    let latency_us = u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX);
    LookupResponse {
        hit,
        score,
        cached_response,
        latency_us,
    }
}

/// Pipeline de busca semântica combinando bypass `xxHash64`, [`VectorIndex`] e [`DashMapStore`].
///
/// # Errors
/// Retorna [`CacheError`] em dimensão incompatível, vetor inválido ou falha no store.
pub fn lookup_vector_cache<I: VectorIndex + ?Sized>(
    index: &I,
    store: &DashMapStore,
    bypass: &FastHashBypass,
    tenants: Option<&DashMap<String, Option<String>>>,
    req: &LookupRequest,
    threshold: SimilarityThreshold,
    now_secs: u64,
) -> Result<LookupResponse, CacheError> {
    let t0 = Instant::now();
    let tenant = req.tenant_id.as_deref();
    if let Some(fast) = bypass.lookup(store, &req.prompt, tenant, now_secs) {
        let hit = threshold.is_hit(1.0);
        return Ok(reply(hit, 1.0, hit.then_some(fast.entry.response), t0));
    }
    for cand in index.search(&req.embedding, index.len())? {
        if tenants.is_some_and(|m| {
            !m.get(&cand.key)
                .is_some_and(|t| t.value().as_deref() == tenant)
        }) {
            continue;
        }
        match store.get_fresh(&cand.key, now_secs) {
            Ok(Some(entry)) => {
                let hit = threshold.is_hit(cand.score);
                return Ok(reply(hit, cand.score, hit.then_some(entry.response), t0));
            }
            Ok(None) | Err(CacheError::TtlExpired(_)) => continue,
            Err(err) => return Err(err),
        }
    }
    Ok(reply(false, 0.0, None, t0))
}

/// Busca semântica com filtro por organização (`tenant_id`), modelo de destino e tags.
///
/// # Errors
/// Retorna [`CacheError`] em conflito de `tenant_id`, vetor inválido ou falha no store.
#[allow(clippy::too_many_arguments)]
pub fn lookup_filtered<I: VectorIndex + ?Sized>(
    index: &I,
    store: &DashMapStore,
    bypass: &FastHashBypass,
    registry: &crate::metadata_filter::MetadataRegistry,
    req: &LookupRequest,
    filter: &crate::metadata_filter::MetadataFilter,
    threshold: SimilarityThreshold,
    now_secs: u64,
) -> Result<LookupResponse, CacheError> {
    let t0 = Instant::now();
    let mut eff = filter.clone();
    match (&filter.tenant_id, &req.tenant_id) {
        (Some(ft), Some(rt)) if ft != rt => {
            return Err(CacheError::Internal("conflito de tenant_id".into()))
        }
        (None, rt) => eff.tenant_id = Some(rt.clone().unwrap_or_default()),
        _ => {}
    }
    let b_tenant = eff.tenant_id.as_deref().filter(|t| !t.is_empty());
    if let Some(fast) = bypass.lookup(store, &req.prompt, b_tenant, now_secs) {
        if registry.matches(&fast.key, &eff) {
            let hit = threshold.is_hit(1.0);
            return Ok(reply(hit, 1.0, hit.then_some(fast.entry.response), t0));
        }
    }
    for key in registry.prompt_candidates(&req.prompt, b_tenant, &eff) {
        if let Ok(Some(entry)) = store.get_fresh(&key, now_secs) {
            if entry.prompt == req.prompt {
                let hit = threshold.is_hit(1.0);
                return Ok(reply(hit, 1.0, hit.then_some(entry.response), t0));
            }
        }
    }
    let total = index.len();
    for k in [16usize.min(total), total] {
        let hits =
            crate::metadata_filter::search_filtered(index, &req.embedding, k, registry, &eff)?;
        for cand in &hits {
            match store.get_fresh(&cand.key, now_secs) {
                Ok(Some(e)) => {
                    let hit = threshold.is_hit(cand.score);
                    return Ok(reply(hit, cand.score, hit.then_some(e.response), t0));
                }
                Ok(None) | Err(CacheError::TtlExpired(_)) => continue,
                Err(err) => return Err(err),
            }
        }
        if k >= total {
            break;
        }
    }
    Ok(reply(false, 0.0, None, t0))
}
