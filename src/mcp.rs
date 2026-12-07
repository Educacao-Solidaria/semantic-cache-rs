use std::sync::Arc;

use crate::domain::{SimilarityThreshold, Vector};
use crate::error::CacheError;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

pub mod lookup;
pub mod store;
pub use lookup::{
    lookup_filtered, lookup_vector_cache, LookupToolOutput, SemanticCacheLookupTool,
    SEMANTIC_CACHE_LOOKUP_TOOL,
};
pub use store::{
    store_vector_cache, store_with_metadata, SemanticCacheStoreTool, StoreToolOutput,
    SEMANTIC_CACHE_STORE_TOOL,
};

/// Requisição para a ferramenta MCP `semantic_cache_lookup`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LookupRequest {
    pub prompt: String,
    pub embedding: Vector,
    #[serde(default)]
    pub threshold: Option<f32>,
    pub tenant_id: Option<String>,
}

/// Resposta emitida pela ferramenta MCP `semantic_cache_lookup`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LookupResponse {
    pub hit: bool,
    pub score: f32,
    pub cached_response: Option<String>,
    pub latency_us: u64,
}

/// Requisição para a ferramenta MCP `semantic_cache_store`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoreRequest {
    pub prompt: String,
    pub response: String,
    pub embedding: Vector,
    pub ttl_seconds: Option<u64>,
    pub tenant_id: Option<String>,
}

/// Resposta emitida pela ferramenta MCP `semantic_cache_store`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoreResponse {
    pub success: bool,
    pub entry_id: String,
    pub total_entries: usize,
}

/// Contrato da trait canônica para integração do motor de cache ao protocolo MCP.
pub trait SemanticCacheEngine: Send + Sync {
    fn lookup(&self, req: LookupRequest, threshold: SimilarityThreshold) -> LookupResponse;
    fn store(&self, req: StoreRequest) -> StoreResponse;
    fn count(&self) -> usize;
    fn clear(&self);
}

impl<T: SemanticCacheEngine + ?Sized> SemanticCacheEngine for Arc<T> {
    fn lookup(&self, req: LookupRequest, t: SimilarityThreshold) -> LookupResponse {
        (**self).lookup(req, t)
    }
    fn store(&self, req: StoreRequest) -> StoreResponse {
        (**self).store(req)
    }
    fn count(&self) -> usize {
        (**self).count()
    }
    fn clear(&self) {
        (**self).clear();
    }
}

/// Descritor MCP (`tools/list`), conteúdo e envelope `tools/call`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct McpToolDefinition {
    pub name: String,
    pub description: String,
    pub input_schema: Value,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum McpContent {
    Text { text: String },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct McpCallToolRequest {
    pub name: String,
    #[serde(default)]
    pub arguments: Value,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct McpCallToolResult {
    pub content: Vec<McpContent>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub structured_content: Option<Value>,
    #[serde(default)]
    pub is_error: bool,
}

impl McpCallToolResult {
    /// # Errors
    /// Retorna [`McpToolError::InvalidParams`] se falhar a serialização JSON.
    pub fn success_json<T: Serialize>(value: &T) -> Result<Self, McpToolError> {
        let s =
            serde_json::to_value(value).map_err(|e| McpToolError::InvalidParams(e.to_string()))?;
        let text =
            serde_json::to_string(&s).map_err(|e| McpToolError::InvalidParams(e.to_string()))?;
        Ok(Self {
            content: vec![McpContent::Text { text }],
            structured_content: Some(s),
            is_error: false,
        })
    }

    #[must_use]
    pub fn error(msg: impl Into<String>) -> Self {
        Self {
            content: vec![McpContent::Text { text: msg.into() }],
            structured_content: None,
            is_error: true,
        }
    }
}

/// Erros de protocolo, validação ou execução MCP.
#[derive(Debug, Error, PartialEq)]
pub enum McpToolError {
    #[error("ferramenta MCP desconhecida: '{0}'")]
    UnknownTool(String),
    #[error("parametros MCP invalidos: {0}")]
    InvalidParams(String),
    #[error("erro interno na execucao MCP: {0}")]
    Internal(#[from] CacheError),
}

impl McpToolError {
    #[must_use]
    pub const fn json_rpc_code(&self) -> i32 {
        match self {
            Self::UnknownTool(_) => -32601,
            Self::InvalidParams(_) => -32602,
            Self::Internal(_) => -32603,
        }
    }
}
