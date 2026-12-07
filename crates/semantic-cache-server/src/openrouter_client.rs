//! Cliente HTTP assíncrono para embeddings da `OpenRouter` quando o vetor de consulta é omitido.
//!
//! Usa apenas `tokio::net::TcpStream` e `serde_json` (sem novas dependências nem TLS no binário
//! `scratch`), suporta proxy HTTP local (`http://...`), aplica timeouts/retries limitados,
//! valida dimensão/finitude e nunca vaza `OPENROUTER_API_KEY`.

use std::fmt;
use std::time::Duration;

use serde::Deserialize;
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpStream;

const MAX_BODY_BYTES: usize = 128 << 10;

/// Configuração do cliente de embeddings `OpenRouter` (`[openrouter]` no TOML / `OPENROUTER_API_KEY`).
#[derive(Clone, PartialEq, Eq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct OpenRouterConfig {
    pub enabled: bool,
    pub base_url: String,
    pub model: String,
    pub api_key: Option<String>,
    pub timeout_ms: u64,
    pub max_retries: usize,
    pub expected_dim: Option<usize>,
}

impl fmt::Debug for OpenRouterConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let key = self.api_key.as_ref().map(|_| "[REDACTED]");
        f.debug_struct("OpenRouterConfig")
            .field("enabled", &self.enabled)
            .field("base_url", &self.base_url)
            .field("model", &self.model)
            .field("api_key", &key)
            .field("timeout_ms", &self.timeout_ms)
            .field("max_retries", &self.max_retries)
            .field("expected_dim", &self.expected_dim)
            .finish()
    }
}

impl Default for OpenRouterConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            base_url: "https://openrouter.ai/api/v1".into(),
            model: "openai/text-embedding-3-small".into(),
            api_key: None,
            timeout_ms: 3_000,
            max_retries: 2,
            expected_dim: None,
        }
    }
}

impl OpenRouterConfig {
    /// # Errors
    /// Mensagem estática se URL, modelo, limites, chave ou dimensão forem inválidos.
    pub fn validate(&self) -> Result<(), &'static str> {
        let u = self.base_url.trim();
        let sch = u.starts_with("http://") || u.starts_with("https://");
        let host = u
            .split("://")
            .nth(1)
            .and_then(|r| r.split('/').next())
            .unwrap_or("");
        let ok_u =
            sch && !host.is_empty() && !u.contains('@') && !u.chars().any(char::is_whitespace);
        let ok_n = self.timeout_ms > 0 && self.max_retries <= 5 && self.expected_dim != Some(0);
        let bad_k = self
            .api_key
            .as_deref()
            .is_some_and(|k| k.contains(['\r', '\n']));
        if ok_u && ok_n && !bad_k && !self.model.trim().is_empty() {
            return Ok(());
        }
        Err("openrouter: configuração inválida")
    }
}

/// Erros do cliente `OpenRouter` sem vazar chaves, headers, URL com segredo ou prompt.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum OpenRouterError {
    #[error("configuração OpenRouter inválida: {0}")]
    InvalidConfig(&'static str),
    #[error("cliente OpenRouter desabilitado")]
    Disabled,
    #[error("entrada inválida: {0}")]
    InvalidInput(&'static str),
    #[error("esquema https:// requer proxy HTTP local")]
    UnsupportedScheme,
    #[error("timeout na chamada OpenRouter")]
    Timeout,
    #[error("falha de transporte HTTP: {0}")]
    Transport(&'static str),
    #[error("OpenRouter respondeu status HTTP {0}")]
    HttpStatus(u16),
    #[error("resposta OpenRouter excedeu o limite máximo")]
    ResponseTooLarge,
    #[error("resposta OpenRouter inválida: {0}")]
    InvalidResponse(&'static str),
    #[error("dimensão de embedding incompatível: esperado {expected}, recebido {actual}")]
    DimensionMismatch { expected: usize, actual: usize },
}

impl OpenRouterError {
    #[must_use]
    pub const fn is_client_error(&self) -> bool {
        let a = matches!(
            self,
            Self::InvalidInput(_) | Self::Disabled | Self::UnsupportedScheme
        );
        a || matches!(self, Self::DimensionMismatch { .. })
    }
}

type E = OpenRouterError;
type Res<T> = Result<T, E>;
fn inv(m: &'static str) -> E {
    E::InvalidResponse(m)
}
fn tr(m: &'static str) -> E {
    E::Transport(m)
}
fn rd_err(_: std::io::Error) -> E {
    tr("leitura")
}

/// Cliente assíncrono limitado para `POST /embeddings` da `OpenRouter`.
#[derive(Debug)]
pub struct OpenRouterClient {
    cfg: OpenRouterConfig,
}

impl OpenRouterClient {
    /// # Errors
    /// [`OpenRouterError::InvalidConfig`] se `cfg` for inválida.
    pub fn new(cfg: OpenRouterConfig) -> Res<Self> {
        cfg.validate().map_err(E::InvalidConfig)?;
        Ok(Self { cfg })
    }

    /// Busca o embedding de `prompt` sob demanda com retries em falhas transitórias (`429`/`5xx`/rede).
    ///
    /// # Errors
    /// [`OpenRouterError`] se desabilitado, entrada vazia, timeout, erro HTTP ou vetor inválido.
    pub async fn fetch_embedding(&self, prompt: &str) -> Res<Vec<f32>> {
        if !self.cfg.enabled {
            return Err(E::Disabled);
        }
        if prompt.trim().is_empty() {
            return Err(E::InvalidInput("prompt vazio"));
        }
        let val = json!({"model": &self.cfg.model, "input": prompt, "provider": {"data_collection": "deny"}});
        let body = serde_json::to_vec(&val).map_err(|_| E::InvalidInput("json"))?;

        for attempt in 0..=self.cfg.max_retries {
            match post_http1(&self.cfg, &body).await {
                Ok((200..=299, raw)) => return self.parse_embedding(&raw),
                Ok((st, _)) if (st == 429 || st >= 500) && attempt < self.cfg.max_retries => {}
                Ok((st, _)) => return Err(E::HttpStatus(st)),
                Err(E::Timeout | E::Transport(_)) if attempt < self.cfg.max_retries => {}
                Err(e) => return Err(e),
            }
            tracing::debug!(attempt, "retry openrouter");
            tokio::time::sleep(Duration::from_millis(10 << attempt.min(4))).await;
        }
        Err(tr("tentativas esgotadas"))
    }

    fn parse_embedding(&self, raw: &[u8]) -> Res<Vec<f32>> {
        let val: Value = serde_json::from_slice(raw).map_err(|_| inv("JSON"))?;
        let data = val["data"].as_array().ok_or_else(|| inv("ausente"))?;
        let item = data.iter().find(|i| i["index"] == 0);
        let emb_v = item.ok_or_else(|| inv("ausente"))?["embedding"].clone();
        let emb: Vec<f32> = serde_json::from_value(emb_v).map_err(|_| inv("vetor"))?;
        if emb.is_empty() {
            return Err(inv("embedding vazio"));
        }
        if let Some(expected) = self.cfg.expected_dim.filter(|&d| emb.len() != d) {
            return Err(E::DimensionMismatch {
                expected,
                actual: emb.len(),
            });
        }
        let norm2: f64 = emb.iter().map(|&x| f64::from(x).powi(2)).sum();
        if emb.iter().any(|x| !x.is_finite()) || !(norm2 > 0.0 && norm2.is_finite()) {
            return Err(inv("vetor inválido"));
        }
        tracing::debug!(dim = emb.len(), "embedding obtido");
        Ok(emb)
    }
}

async fn post_http1(cfg: &OpenRouterConfig, body: &[u8]) -> Res<(u16, Vec<u8>)> {
    let url = cfg.base_url.trim().trim_end_matches('/');
    if url.starts_with("https://") {
        return Err(E::UnsupportedScheme);
    }
    let rest = url
        .strip_prefix("http://")
        .ok_or(E::InvalidConfig("esquema"))?;
    let (auth, pfx) = rest.split_once('/').unwrap_or((rest, ""));
    let slash = if pfx.is_empty() { "" } else { "/" };
    let sep = if auth.starts_with('[') { "]:" } else { ":" };
    let mut addr = String::from(auth);
    if !addr.contains(sep) {
        addr.push_str(":80");
    }
    let key = cfg.api_key.as_deref().filter(|k| !k.is_empty());
    let auth_h = key.map_or_else(String::new, |k| format!("Authorization: Bearer {k}\r\n"));
    let len = body.len();
    let head = format!("POST {slash}{pfx}/embeddings HTTP/1.1\r\nHost: {auth}\r\nContent-Type: application/json\r\nAccept: application/json\r\nContent-Length: {len}\r\nConnection: close\r\n{auth_h}\r\n");
    let mut req = head.into_bytes();
    req.extend_from_slice(body);
    tokio::time::timeout(Duration::from_millis(cfg.timeout_ms), async {
        let mut io = TcpStream::connect(&addr).await.map_err(|_| tr("conexão"))?;
        io.write_all(&req).await.map_err(|_| tr("escrita"))?;
        read_http1(&mut io).await
    })
    .await
    .map_err(|_| E::Timeout)?
}

async fn rd_line<R: AsyncBufReadExt + Unpin>(r: &mut R, s: &mut String, cap: usize) -> Res<usize> {
    s.clear();
    let lim = u64::try_from(cap).unwrap_or(u64::MAX).saturating_add(1);
    let n = r.take(lim).read_line(s).await.map_err(rd_err)?;
    if n > cap {
        return Err(E::ResponseTooLarge);
    }
    Ok(n)
}

async fn read_http1(io: &mut TcpStream) -> Res<(u16, Vec<u8>)> {
    let (mut br, mut line, mut rem) = (BufReader::new(io), String::new(), 16 << 10);
    let (mut st, mut cl, mut chunked) = (0u16, None, false);
    loop {
        let n = rd_line(&mut br, &mut line, rem).await?;
        rem -= n;
        if st == 0 {
            if n == 0 {
                return Err(inv("HTTP truncado"));
            }
            let c = line.split_whitespace().nth(1);
            let p = c.and_then(|s| s.parse::<u16>().ok());
            st = p
                .filter(|&x| (100..=599).contains(&x))
                .ok_or_else(|| inv("status"))?;
        } else if n == 0 || line == "\r\n" || line == "\n" {
            break;
        } else if let Some((k, v)) = line.split_once(':') {
            let (k, v) = (k.trim(), v.trim());
            if k.eq_ignore_ascii_case("transfer-encoding") {
                chunked |= v.to_ascii_lowercase().contains("chunked");
            } else if k.eq_ignore_ascii_case("content-length") {
                cl = Some(v.parse::<usize>().map_err(|_| inv("cl"))?);
            }
        }
    }
    if chunked {
        let mut out = Vec::new();
        loop {
            if rd_line(&mut br, &mut line, 128).await? == 0 {
                return Err(inv("chunk"));
            }
            let sz_s = line.split(';').next().unwrap_or("").trim();
            let sz = usize::from_str_radix(sz_s, 16).map_err(|_| inv("chunk"))?;
            if sz == 0 {
                return Ok((st, out));
            }
            if out.len().saturating_add(sz) > MAX_BODY_BYTES {
                return Err(E::ResponseTooLarge);
            }
            let off = out.len();
            out.resize(off + sz, 0);
            br.read_exact(&mut out[off..]).await.map_err(rd_err)?;
            rd_line(&mut br, &mut line, 16).await?;
        }
    }
    if cl.is_some_and(|n| n > MAX_BODY_BYTES) {
        return Err(E::ResponseTooLarge);
    }
    let lim = cl.unwrap_or(MAX_BODY_BYTES + 1);
    let mut body = Vec::new();
    let mut t = br.take(u64::try_from(lim).unwrap_or(u64::MAX));
    t.read_to_end(&mut body).await.map_err(rd_err)?;
    if cl.is_some_and(|n| body.len() < n) {
        return Err(inv("corpo truncado"));
    }
    if cl.is_none() && body.len() > MAX_BODY_BYTES {
        return Err(E::ResponseTooLarge);
    }
    Ok((st, body))
}
