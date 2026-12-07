//! Servidor MCP sobre stdio (`--mcp-stdio`): JSON-RPC 2.0 em NDJSON (uma
//! mensagem por linha) em stdin/stdout, sobre o mesmo [`ServerCache`] do IPC e
//! da API HTTP. Expõe `semantic_cache_lookup` e `semantic_cache_store`.
//!
//! O stdout é só do protocolo (os logs vão para stderr, ver `logging`). Erros
//! nunca repetem prompt, resposta ou embedding do cliente.

use std::io;
use std::sync::Arc;

use semantic_cache_rs::{
    McpCallToolResult, McpToolDefinition, McpToolError, SemanticCacheLookupTool,
    SemanticCacheStoreTool, SEMANTIC_CACHE_LOOKUP_TOOL, SEMANTIC_CACHE_STORE_TOOL,
};
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncReadExt, AsyncWrite, AsyncWriteExt};

use crate::dispatch::{LookupReq, ServerCache, StoreReq};

/// Versão do protocolo MCP anunciada em `initialize` (a mesma do brain-router).
pub const PROTOCOL_VERSION: &str = "2024-11-05";
/// Teto de uma linha de entrada, em bytes.
pub const MAX_LINE_BYTES: usize = 1 << 20;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LookupArgs {
    prompt: String,
    embedding: Vec<f32>,
    #[serde(default)]
    threshold: Option<f32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StoreArgs {
    prompt: String,
    response: String,
    embedding: Vec<f32>,
    #[serde(default)]
    ttl_seconds: Option<u64>,
}

#[allow(clippy::needless_pass_by_value)]
fn rpc_error(id: Value, code: i32, message: &str) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": message } })
}

#[allow(clippy::needless_pass_by_value)]
fn rpc_result(id: Value, result: Value) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "result": result })
}

/// Definição da tool sem o `tenant_id`: o cache do servidor não é por tenant,
/// e aceitar o campo sem isolar seria enganoso.
fn definition(mut def: McpToolDefinition) -> Value {
    if let Some(props) = def.input_schema["properties"].as_object_mut() {
        props.remove("tenant_id");
    }
    serde_json::to_value(def).unwrap_or(Value::Null)
}

/// As tools anunciadas em `tools/list`.
#[must_use]
pub fn tools() -> Vec<Value> {
    vec![
        definition(SemanticCacheLookupTool::<()>::definition()),
        definition(SemanticCacheStoreTool::<()>::definition()),
    ]
}

fn run_tool(cache: &ServerCache, name: &str, args: Value) -> McpCallToolResult {
    const BAD: &str = "argumentos invalidos";
    let done = |out: Result<McpCallToolResult, McpToolError>| {
        out.unwrap_or_else(|e| McpCallToolResult::error(e.to_string()))
    };
    if name == SEMANTIC_CACHE_LOOKUP_TOOL {
        let Ok(a) = serde_json::from_value::<LookupArgs>(args) else {
            return McpCallToolResult::error(BAD);
        };
        let req = LookupReq {
            prompt: a.prompt,
            embedding: a.embedding,
            threshold: a.threshold,
            chunk_bytes: None,
        };
        return match cache.lookup(req) {
            Ok(reply) => done(McpCallToolResult::success_json(&reply)),
            Err(err) => McpCallToolResult::error(err.1),
        };
    }
    let Ok(a) = serde_json::from_value::<StoreArgs>(args) else {
        return McpCallToolResult::error(BAD);
    };
    let req = StoreReq {
        prompt: a.prompt,
        response: a.response,
        embedding: a.embedding,
        ttl_seconds: a.ttl_seconds,
    };
    match cache.store(req) {
        Ok(()) => done(McpCallToolResult::success_json(&json!({ "stored": true }))),
        Err(err) => McpCallToolResult::error(err.1),
    }
}

async fn call_tool(cache: &Arc<ServerCache>, params: &Value) -> Result<Value, (i32, String)> {
    let Some(name) = params.get("name").and_then(Value::as_str) else {
        return Err((-32602, "name obrigatório".into()));
    };
    if name != SEMANTIC_CACHE_LOOKUP_TOOL && name != SEMANTIC_CACHE_STORE_TOOL {
        let code = McpToolError::UnknownTool(String::new()).json_rpc_code();
        return Err((code, "ferramenta MCP desconhecida".into()));
    }
    let args = params
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| json!({}));
    let (cache, name) = (Arc::clone(cache), name.to_owned());
    let run = tokio::task::spawn_blocking(move || run_tool(&cache, &name, args));
    let result = run.await.map_err(|_| (-32603, "erro interno".to_owned()))?;
    serde_json::to_value(result).map_err(|_| (-32603, "erro interno".to_owned()))
}

/// Interpreta uma mensagem JSON-RPC 2.0. `None` para notificação (sem `id`),
/// que não tem resposta.
pub async fn handle(cache: &Arc<ServerCache>, raw: &[u8]) -> Option<Value> {
    let Ok(msg) = serde_json::from_slice::<Value>(raw) else {
        return Some(rpc_error(Value::Null, -32700, "Parse error: JSON inválido"));
    };
    if msg.get("jsonrpc") != Some(&json!("2.0")) {
        return Some(rpc_error(Value::Null, -32600, "Invalid Request"));
    }
    let Some(method) = msg.get("method").and_then(Value::as_str) else {
        return Some(rpc_error(Value::Null, -32600, "Invalid Request: method"));
    };
    let id = msg.get("id")?.clone();
    if !(id.is_string() || id.is_i64() || id.is_u64() || id.is_null()) {
        return Some(rpc_error(Value::Null, -32600, "Invalid Request: id"));
    }
    let params = msg.get("params").cloned().unwrap_or(Value::Null);
    Some(match method {
        "initialize" => rpc_result(
            id,
            json!({
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": { "tools": { "listChanged": false } },
                "serverInfo": { "name": crate::NAME, "version": crate::VERSION },
            }),
        ),
        "ping" => rpc_result(id, json!({})),
        "tools/list" => rpc_result(id, json!({ "tools": tools() })),
        "tools/call" => match call_tool(cache, &params).await {
            Ok(result) => rpc_result(id, result),
            Err((code, message)) => rpc_error(id, code, &message),
        },
        _ => rpc_error(id, -32601, "Método não encontrado"),
    })
}

/// Lê uma linha de até `max` bytes. `Ok(None)` no fim da entrada; `Ok(Some(Err(())))`
/// se a linha passou do teto (o resto dela é descartado).
async fn next_line<R: AsyncBufRead + Unpin>(
    reader: &mut R,
    buf: &mut Vec<u8>,
    max: usize,
) -> io::Result<Option<Result<(), ()>>> {
    buf.clear();
    let cap = max as u64 + 1;
    if reader.take(cap).read_until(b'\n', buf).await? == 0 {
        return Ok(None);
    }
    if buf.ends_with(b"\n") || buf.len() <= max {
        return Ok(Some(Ok(())));
    }
    let mut sink = Vec::new();
    loop {
        sink.clear();
        let n = reader.take(cap).read_until(b'\n', &mut sink).await?;
        if n == 0 || sink.ends_with(b"\n") {
            return Ok(Some(Err(())));
        }
    }
}

/// Laço NDJSON: uma resposta por requisição, na ordem, até o fim da entrada.
///
/// # Errors
/// Falha de leitura ou escrita no transporte.
pub async fn serve<R, W>(
    cache: &Arc<ServerCache>,
    mut reader: R,
    mut writer: W,
    max_line: usize,
) -> io::Result<()>
where
    R: AsyncBufRead + Unpin,
    W: AsyncWrite + Unpin,
{
    let mut buf = Vec::new();
    while let Some(line) = next_line(&mut reader, &mut buf, max_line).await? {
        let reply = if line.is_err() {
            Some(rpc_error(
                Value::Null,
                -32600,
                "Invalid Request: linha longa",
            ))
        } else if buf.trim_ascii().is_empty() {
            None
        } else {
            handle(cache, buf.trim_ascii()).await
        };
        if let Some(reply) = reply {
            let mut out = serde_json::to_vec(&reply).map_err(io::Error::other)?;
            out.push(b'\n');
            writer.write_all(&out).await?;
            writer.flush().await?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use crate::memory::MemoryBudget;

    fn cache() -> Arc<ServerCache> {
        let cfg = Config::default();
        let budget = MemoryBudget::new(&cfg.memory).unwrap();
        Arc::new(ServerCache::new(&cfg, budget, None).unwrap())
    }

    async fn talk(cache: &Arc<ServerCache>, input: &str, max: usize) -> Vec<Value> {
        let mut out = Vec::new();
        serve(cache, input.as_bytes(), &mut out, max).await.unwrap();
        let text = String::from_utf8(out).unwrap();
        text.lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }

    #[tokio::test]
    async fn long_lines_are_rejected_and_the_stream_resyncs() {
        let long = format!(
            r#"{{"jsonrpc":"2.0","id":1,"method":"ping","pad":"{}"}}"#,
            "x".repeat(300)
        );
        let input = format!(
            "\n{long}\n{}\n{{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"ping\"}}",
            "y".repeat(500)
        );
        let r = talk(&cache(), &input, 128).await;
        let codes: Vec<_> = r.iter().map(|m| m["error"]["code"].as_i64()).collect();
        assert_eq!(codes, [Some(-32600), Some(-32600), None]);
        assert_eq!(r[2]["id"], 3, "última linha sem \\n ainda é atendida");
    }
}
