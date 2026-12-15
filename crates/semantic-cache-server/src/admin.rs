//! CLI administrativa (PR 68/100): `semantic-cache-server admin <comando>`
//! inspeciona um servidor no ar pela API HTTP de depuração (`[http]`), sem
//! abrir o `sled` (travado pelo servidor) nem falar o IPC binário. O cliente
//! HTTP/1.1 é mínimo (só `GET`, `Connection: close`, resposta com teto), para
//! não puxar dependência nova.

use std::fmt::Write as _;
use std::net::SocketAddr;
use std::time::Duration;

use serde::Serialize;
use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

/// A linha de uso, impressa em erro de argumento.
pub const USAGE: &str =
    "uso: semantic-cache-server admin <indexes|stats|health> [--addr HOST:PORTA] [--json]";
/// Teto da resposta lida (cabeçalhos + corpo).
pub const MAX_RESPONSE_BYTES: usize = 1 << 20;
/// Prazo da troca inteira (conectar, pedir e ler).
pub const TIMEOUT: Duration = Duration::from_secs(5);

/// Um índice HNSW: a dimensão e quantas entradas ele tem.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct IndexInfo {
    pub dimension: usize,
    pub entries: usize,
}

/// O corpo de `GET /admin/indexes`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AdminSnapshot {
    /// `"single"` (a primeira gravação fixa a dimensão) ou `"multi"` (PR 66/100).
    pub mode: &'static str,
    /// `[embedding] dimensions` (vazia no modo único).
    pub allowed_dimensions: Vec<usize>,
    /// Em ordem crescente de dimensão.
    pub indexes: Vec<IndexInfo>,
    pub total_entries: usize,
    pub hit_count: u64,
    pub miss_count: u64,
    pub hit_ratio: f64,
}

/// Os subcomandos de `admin`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Command {
    Indexes,
    Stats,
    Health,
}

impl Command {
    /// A rota da API HTTP de depuração que o comando lê.
    #[must_use]
    pub const fn path(self) -> &'static str {
        match self {
            Self::Indexes => "/admin/indexes",
            Self::Stats => "/stats",
            Self::Health => "/health",
        }
    }
}

/// `admin` já interpretado; `addr` `None` usa o `[http] listen`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Invocation {
    pub command: Command,
    pub addr: Option<SocketAddr>,
    pub json: bool,
}

/// Interpreta os argumentos depois de `admin`.
///
/// # Errors
/// Comando ausente ou desconhecido, opção desconhecida ou `--addr` inválido.
pub fn parse_args<I: IntoIterator<Item = String>>(args: I) -> Result<Invocation, String> {
    let mut args = args.into_iter();
    let command = match args.next().as_deref() {
        Some("indexes") => Command::Indexes,
        Some("stats") => Command::Stats,
        Some("health") => Command::Health,
        Some(other) => return Err(format!("comando desconhecido: {other}")),
        None => return Err("falta o comando".to_owned()),
    };
    let (mut addr, mut json) = (None, false);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--json" => json = true,
            "--addr" => {
                let value = args.next().ok_or("--addr sem endereço")?;
                let bad = |_| format!("--addr inválido: {value}");
                addr = Some(value.parse().map_err(bad)?);
            }
            other => return Err(format!("opção desconhecida: {other}")),
        }
    }
    Ok(Invocation {
        command,
        addr,
        json,
    })
}

/// `GET path` em `addr`, com o corpo em JSON.
///
/// # Errors
/// Conexão recusada, prazo de [`TIMEOUT`] ou os de [`parse_response`].
pub async fn get(addr: SocketAddr, path: &str) -> Result<Value, String> {
    let exchange = async {
        let mut conn = TcpStream::connect(addr).await?;
        // `Host` com o próprio endereço: a API no loopback só aceita esse.
        let head = format!("GET {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
        conn.write_all(head.as_bytes()).await?;
        let mut buf = Vec::new();
        let cap = u64::try_from(MAX_RESPONSE_BYTES).unwrap_or(u64::MAX) + 1;
        conn.take(cap).read_to_end(&mut buf).await?;
        Ok::<_, std::io::Error>(buf)
    };
    match tokio::time::timeout(TIMEOUT, exchange).await {
        Ok(Ok(buf)) => parse_response(&buf),
        Ok(Err(err)) => Err(format!("{addr}: {err} (API HTTP ligada? [http] enabled)")),
        Err(_) => Err(format!("{addr}: sem resposta em {}s", TIMEOUT.as_secs())),
    }
}

/// O corpo JSON de uma resposta HTTP/1.1 completa com status 200 (o axum
/// manda `content-length` nas respostas JSON, nunca `chunked`).
///
/// # Errors
/// Resposta acima do teto, sem cabeçalhos, status diferente de 200 ou corpo
/// que não é JSON.
pub fn parse_response(buf: &[u8]) -> Result<Value, String> {
    if buf.len() > MAX_RESPONSE_BYTES {
        return Err(format!("resposta acima de {MAX_RESPONSE_BYTES} bytes"));
    }
    let Some(split) = buf.windows(4).position(|w| w == b"\r\n\r\n") else {
        return Err("resposta HTTP sem cabeçalhos".to_owned());
    };
    let (head, body) = (String::from_utf8_lossy(&buf[..split]), &buf[split + 4..]);
    match head.split_whitespace().nth(1).map(str::parse::<u16>) {
        Some(Ok(200)) => serde_json::from_slice(body).map_err(|_| "corpo não é JSON".to_owned()),
        Some(Ok(code)) => {
            let text = String::from_utf8_lossy(&body[..body.len().min(200)]);
            Err(format!("HTTP {code}: {}", text.trim()))
        }
        _ => Err("linha de status inválida".to_owned()),
    }
}

/// O texto para o terminal: tabela para `indexes`; senão, `chave.sub: valor`
/// por linha, na ordem das chaves (`null` vira `-`).
#[must_use]
pub fn render(command: Command, v: &Value) -> String {
    let mut out = String::new();
    if command != Command::Indexes {
        flatten("", v, &mut out);
        return out;
    }
    let items = |key: &str| v[key].as_array().cloned().unwrap_or_default();
    if v["mode"] == "multi" {
        let dims: Vec<_> = items("allowed_dimensions")
            .iter()
            .map(Value::to_string)
            .collect();
        let _ = writeln!(out, "modo: várias dimensões (aceitas: {})", dims.join(", "));
    } else {
        out.push_str("modo: dimensão única\n");
    }
    let ratio = v["hit_ratio"].as_f64().unwrap_or(0.0) * 100.0;
    let (n, h, m) = (&v["total_entries"], &v["hit_count"], &v["miss_count"]);
    let _ = writeln!(
        out,
        "entradas: {n} | hits: {h} | misses: {m} | hit ratio: {ratio:.1}%"
    );
    let indexes = items("indexes");
    if indexes.is_empty() {
        out.push_str("(nenhum índice ainda)\n");
    } else {
        let _ = writeln!(out, "{:>9}  {:>9}", "DIMENSÃO", "ENTRADAS");
    }
    for index in indexes {
        // O `Display` de `Value` ignora a largura: vira `String` antes.
        let (dim, n) = (index["dimension"].to_string(), index["entries"].to_string());
        let _ = writeln!(out, "{dim:>9}  {n:>9}");
    }
    out
}

fn flatten(prefix: &str, v: &Value, out: &mut String) {
    match v {
        Value::Object(map) => {
            let mut keys: Vec<_> = map.keys().collect();
            keys.sort();
            for key in keys {
                let name = if prefix.is_empty() {
                    key.clone()
                } else {
                    format!("{prefix}.{key}")
                };
                flatten(&name, &map[key], out);
            }
        }
        Value::Null => drop(writeln!(out, "{prefix}: -")),
        Value::String(s) => drop(writeln!(out, "{prefix}: {s}")),
        other => drop(writeln!(out, "{prefix}: {other}")),
    }
}

/// Roda `inv` contra `addr` e devolve o que imprimir.
///
/// # Errors
/// Os de [`get`].
pub async fn execute(inv: &Invocation, addr: SocketAddr) -> Result<String, String> {
    let v = get(addr, inv.command.path()).await?;
    if inv.json {
        return serde_json::to_string_pretty(&v)
            .map(|t| t + "\n")
            .map_err(|e| e.to_string());
    }
    Ok(render(inv.command, &v))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn args(s: &str) -> Result<Invocation, String> {
        parse_args(s.split_whitespace().map(str::to_owned))
    }

    #[test]
    fn parses_commands_and_options() {
        let inv = args("indexes --addr 127.0.0.1:9000 --json").unwrap();
        assert_eq!(inv.addr, Some("127.0.0.1:9000".parse().unwrap()));
        assert_eq!((inv.command, inv.json), (Command::Indexes, true));
        let inv = args("stats").unwrap();
        assert_eq!(
            (inv.command, inv.addr, inv.json),
            (Command::Stats, None, false)
        );
        assert_eq!(args("health").unwrap().command.path(), "/health");
        assert_eq!(args("").unwrap_err(), "falta o comando");
        assert_eq!(args("drop").unwrap_err(), "comando desconhecido: drop");
        assert_eq!(args("stats --addr").unwrap_err(), "--addr sem endereço");
        assert_eq!(args("stats --addr x").unwrap_err(), "--addr inválido: x");
        assert_eq!(args("stats -v").unwrap_err(), "opção desconhecida: -v");
    }

    #[test]
    fn parses_http_responses() {
        let ok = b"HTTP/1.1 200 OK\r\ncontent-length: 11\r\n\r\n{\"a\": true}";
        assert_eq!(parse_response(ok), Ok(json!({"a": true})));
        let denied = "HTTP/1.1 403 Forbidden\r\n\r\nHost não é loopback";
        let err = parse_response(denied.as_bytes()).unwrap_err();
        assert_eq!(err, "HTTP 403: Host não é loopback");
        assert!(parse_response(b"HTTP/1.1 200 OK\r\n").is_err());
        assert!(parse_response(b"HTTP/1.1 200 OK\r\n\r\nnot json").is_err());
        assert!(parse_response(b"lixo\r\n\r\n{}").is_err());
        let big = vec![b' '; MAX_RESPONSE_BYTES + 1];
        assert!(parse_response(&big).unwrap_err().contains("acima"));
    }
}
