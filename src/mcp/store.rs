//! Ferramenta MCP `semantic_cache_store` e pipeline de gravação semântica.

use dashmap::DashMap;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::domain::{CacheEntry, Vector, VectorError};
use crate::error::CacheError;
use crate::hash_fast::FastHashBypass;
use crate::index::VectorIndex;
use crate::mcp::{
    McpCallToolRequest, McpCallToolResult, McpToolDefinition, McpToolError, SemanticCacheEngine,
    StoreRequest, StoreResponse,
};
use crate::storage::DashMapStore;

/// Nome canônico da ferramenta MCP para gravação de entradas no cache semântico.
pub const SEMANTIC_CACHE_STORE_TOOL: &str = "semantic_cache_store";

/// Resposta enriquecida da ferramenta MCP `semantic_cache_store`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoreToolOutput {
    pub success: bool,
    pub entry_id: String,
    pub total_entries: usize,
    pub ttl_applied_seconds: u64,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum EmbeddingArg {
    Flat(Vec<f32>),
    Wrapped(Vector),
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct StoreArgs {
    prompt: String,
    response: String,
    embedding: EmbeddingArg,
    #[serde(default)]
    ttl_seconds: Option<u64>,
    #[serde(default)]
    tenant_id: Option<String>,
}

fn validate(
    req: &StoreRequest,
    dim: Option<usize>,
    nz: bool,
    max_resp: Option<usize>,
) -> Result<(), McpToolError> {
    let d = &req.embedding.data;
    let norm2: f64 = d.iter().map(|&x| f64::from(x).powi(2)).sum();
    let msg = if req.prompt.trim().is_empty() {
        Some("prompt vazio".into())
    } else if req.response.trim().is_empty() {
        Some("response vazio".into())
    } else if max_resp.is_some_and(|m| req.response.len() > m) {
        Some("response excede tamanho maximo permitido".into())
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

/// Adaptador MCP da ferramenta `semantic_cache_store` sobre [`SemanticCacheEngine`].
#[derive(Debug, Clone)]
pub struct SemanticCacheStoreTool<E> {
    engine: E,
    pub default_ttl_seconds: u64,
    pub max_response_bytes: Option<usize>,
    pub expected_dimension: Option<usize>,
    pub require_nonzero_norm: bool,
}

impl<E> SemanticCacheStoreTool<E> {
    #[must_use]
    pub fn new(engine: E) -> Self {
        Self {
            engine,
            default_ttl_seconds: 0,
            max_response_bytes: None,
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
    pub fn with_default_ttl(mut self, ttl_seconds: u64) -> Self {
        self.default_ttl_seconds = ttl_seconds;
        self
    }

    #[must_use]
    pub fn with_max_response_bytes(mut self, max_bytes: usize) -> Self {
        self.max_response_bytes = Some(max_bytes);
        self
    }

    #[must_use]
    pub fn definition() -> McpToolDefinition {
        McpToolDefinition {
            name: SEMANTIC_CACHE_STORE_TOOL.into(),
            description: "Armazena um par prompt/resposta com embedding e TTL no cache semantico."
                .into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "prompt": { "type": "string", "minLength": 1 },
                    "response": { "type": "string", "minLength": 1 },
                    "embedding": { "type": "array", "items": { "type": "number" }, "minItems": 1 },
                    "ttl_seconds": { "type": "integer", "minimum": 0 },
                    "tenant_id": { "type": "string", "minLength": 1 }
                },
                "required": ["prompt", "response", "embedding"],
                "additionalProperties": false
            }),
        }
    }
}

impl<E: SemanticCacheEngine> SemanticCacheStoreTool<E> {
    /// Valida e armazena uma entrada resolvendo o TTL padrão configurado.
    ///
    /// # Errors
    /// Retorna [`McpToolError::InvalidParams`] para parâmetros inválidos.
    pub fn store(&self, mut req: StoreRequest) -> Result<StoreToolOutput, McpToolError> {
        validate(
            &req,
            self.expected_dimension,
            self.require_nonzero_norm,
            self.max_response_bytes,
        )?;
        let ttl_applied_seconds = req.ttl_seconds.unwrap_or(self.default_ttl_seconds);
        req.ttl_seconds = Some(ttl_applied_seconds);
        let r = self.engine.store(req);
        Ok(StoreToolOutput {
            success: r.success,
            entry_id: r.entry_id,
            total_entries: r.total_entries,
            ttl_applied_seconds,
        })
    }

    fn call_inner(&self, args: Value) -> Result<McpCallToolResult, McpToolError> {
        let p: StoreArgs = serde_json::from_value(args)
            .map_err(|_| McpToolError::InvalidParams("argumentos invalidos".into()))?;
        let data = match p.embedding {
            EmbeddingArg::Flat(v) => v,
            EmbeddingArg::Wrapped(v) => v.data,
        };
        let embedding =
            Vector::new(data).map_err(|e| McpToolError::InvalidParams(e.to_string()))?;
        let out = self.store(StoreRequest {
            prompt: p.prompt,
            response: p.response,
            embedding,
            ttl_seconds: p.ttl_seconds,
            tenant_id: p.tenant_id,
        })?;
        if !out.success {
            return Ok(McpCallToolResult::error(
                "falha ao armazenar entrada no cache",
            ));
        }
        McpCallToolResult::success_json(&out)
    }

    /// Invoca `semantic_cache_store` a partir de argumentos JSON no formato MCP.
    #[must_use]
    pub fn call(&self, args: Value) -> McpCallToolResult {
        self.call_inner(args)
            .unwrap_or_else(|e| McpCallToolResult::error(e.to_string()))
    }

    /// Despacha requisição MCP `tools/call` validando o nome da ferramenta.
    ///
    /// # Errors
    /// Retorna [`McpToolError::UnknownTool`] para ferramentas diferentes de `semantic_cache_store`.
    pub fn handle_call(&self, req: &McpCallToolRequest) -> Result<McpCallToolResult, McpToolError> {
        if req.name != SEMANTIC_CACHE_STORE_TOOL {
            return Err(McpToolError::UnknownTool(req.name.clone()));
        }
        Ok(self.call(req.arguments.clone()))
    }
}

/// Pipeline de armazenamento indexando vetor em [`VectorIndex`], persistindo em [`DashMapStore`]
/// (com rollback se falhar) e registrando bypass `xxHash64` + isolamento por tenant.
///
/// # Errors
/// Retorna [`CacheError`] em vetor inválido, texto vazio ou erro de capacidade do `store`.
pub fn store_vector_cache<I: VectorIndex + ?Sized>(
    index: &mut I,
    store: &DashMapStore,
    bypass: &FastHashBypass,
    tenants: Option<&DashMap<String, Option<String>>>,
    key: String,
    req: &StoreRequest,
    now_secs: u64,
) -> Result<StoreResponse, CacheError> {
    if req.prompt.trim().is_empty() || req.response.trim().is_empty() {
        return Err(CacheError::Internal("prompt ou response vazio".into()));
    }
    let existed = store.contains_key(&key);
    index.upsert(key.clone(), &req.embedding)?;
    let entry = CacheEntry {
        id: key.clone(),
        prompt: req.prompt.clone(),
        response: req.response.clone(),
        embedding: req.embedding.clone(),
        hit_count: 0,
        created_at: now_secs,
        ttl_seconds: req.ttl_seconds.unwrap_or(0),
    };
    if let Err(err) = store.insert(key.clone(), entry) {
        if !existed {
            let _ = index.remove(&key);
        }
        return Err(err);
    }
    if let Some(map) = tenants {
        map.insert(key.clone(), req.tenant_id.clone());
    }
    if existed {
        let _ = bypass.invalidate_key(&key);
    }
    let _ = bypass.register(&req.prompt, req.tenant_id.as_deref(), key.clone());
    Ok(StoreResponse {
        success: true,
        entry_id: key,
        total_entries: store.len(),
    })
}

/// Armazena entrada com [`Metadata`] completo no [`MetadataRegistry`], mantendo rollback atômico
/// no [`VectorIndex`] e sincronização com `FastHashBypass`.
///
/// # Errors
/// Retorna [`CacheError`] em conflito de `tenant_id`, entrada vazia, vetor inválido ou erro do `store`.
#[allow(clippy::too_many_arguments)]
pub fn store_with_metadata<I: VectorIndex + ?Sized>(
    index: &mut I,
    store: &DashMapStore,
    bypass: &FastHashBypass,
    registry: &crate::metadata_filter::MetadataRegistry,
    key: String,
    req: &StoreRequest,
    mut metadata: crate::domain::Metadata,
    now_secs: u64,
) -> Result<StoreResponse, CacheError> {
    if let Some(rt) = &req.tenant_id {
        if metadata.tenant_id.is_empty() {
            metadata.tenant_id = rt.clone();
        } else if metadata.tenant_id != *rt {
            return Err(CacheError::Internal(
                "conflito de tenant_id entre StoreRequest e Metadata".into(),
            ));
        }
    }
    let mut scoped_req = req.clone();
    if scoped_req.tenant_id.is_none() && !metadata.tenant_id.is_empty() {
        scoped_req.tenant_id = Some(metadata.tenant_id.clone());
    }
    let resp = store_vector_cache(
        index,
        store,
        bypass,
        None,
        key.clone(),
        &scoped_req,
        now_secs,
    )?;
    registry.register(&key, metadata);
    registry.index_prompt(&key, &req.prompt, scoped_req.tenant_id.as_deref());
    Ok(resp)
}
