//! Instrumentação OpenTelemetry compatível com W3C Trace Context (PR 76/100).
//! Propaga `traceparent`/`tracestate`, gera spans OTLP JSON em buffer limitado
//! e filtra estritamente atributos sensíveis (prompts, embeddings, segredos).

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::http::{HeaderMap, HeaderName, HeaderValue};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

const MAX_SPANS: usize = 512;
const SENSITIVE_KEYS: &[&str] = &[
    "prompt",
    "response",
    "embedding",
    "api_key",
    "authorization",
    "secret",
    "token",
    "password",
];

/// Cabeçalho W3C `traceparent`.
pub static TRACEPARENT_HEADER: HeaderName = HeaderName::from_static("traceparent");
/// Cabeçalho W3C `tracestate`.
pub static TRACESTATE_HEADER: HeaderName = HeaderName::from_static("tracestate");

/// Configuração `[otel]` (TOML e `SEMCACHE_OTEL_*`).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct OtelConfig {
    pub enabled: bool,
    pub service_name: String,
    pub endpoint: Option<String>,
    pub sample_ratio: f64,
}

impl Default for OtelConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            service_name: "semantic-cache-rs".into(),
            endpoint: None,
            sample_ratio: 1.0,
        }
    }
}

impl OtelConfig {
    /// # Errors
    /// Retorna erro estático se `service_name` for vazio ou `sample_ratio` fora de `0.0..=1.0`.
    pub fn validate(&self) -> Result<(), &'static str> {
        let bad_ratio = !self.sample_ratio.is_finite() || !(0.0..=1.0).contains(&self.sample_ratio);
        if self.service_name.trim().is_empty() || bad_ratio {
            return Err("otel: service_name vazio ou sample_ratio fora de 0.0..=1.0");
        }
        Ok(())
    }
}

/// Contexto W3C extraído ou gerado para uma requisição.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceContext {
    pub trace_id: String,
    pub span_id: String,
    pub parent_span_id: Option<String>,
    pub trace_flags: u8,
    pub tracestate: Option<String>,
}

impl TraceContext {
    #[must_use]
    pub fn format_traceparent(&self) -> String {
        format!(
            "00-{}-{}-{:02x}",
            self.trace_id, self.span_id, self.trace_flags
        )
    }
}

/// Valida e extrai `(trace_id, parent_span_id, flags)` de um cabeçalho W3C `traceparent`.
#[must_use]
pub fn parse_traceparent(raw: &str) -> Option<(String, String, u8)> {
    let mut parts = raw.trim().split('-');
    let (ver, tid, sid, flg) = (parts.next()?, parts.next()?, parts.next()?, parts.next()?);
    if parts.next().is_some()
        || ver != "00"
        || !is_hex(tid, 32)
        || !is_hex(sid, 16)
        || !is_hex(flg, 2)
    {
        return None;
    }
    if tid.bytes().all(|b| b == b'0') || sid.bytes().all(|b| b == b'0') {
        return None;
    }
    let flags = u8::from_str_radix(flg, 16).ok()?;
    Some((tid.to_ascii_lowercase(), sid.to_ascii_lowercase(), flags))
}

fn is_hex(s: &str, len: usize) -> bool {
    s.len() == len && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Span serializável no formato OTLP JSON.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SpanRecord {
    pub trace_id: String,
    pub span_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent_span_id: Option<String>,
    pub name: String,
    pub start_time_unix_nano: u64,
    pub end_time_unix_nano: u64,
    pub status_ok: bool,
    pub attributes: BTreeMap<String, Value>,
}

/// Tracer em processo com amostragem, sanitização de atributos e exportação OTLP JSON.
#[derive(Debug)]
pub struct OtelTracer {
    cfg: OtelConfig,
    seq: AtomicU64,
    spans: Mutex<VecDeque<SpanRecord>>,
}

impl OtelTracer {
    #[must_use]
    pub fn new(cfg: OtelConfig) -> Self {
        Self {
            cfg,
            seq: AtomicU64::new(1),
            spans: Mutex::new(VecDeque::with_capacity(MAX_SPANS)),
        }
    }

    #[must_use]
    pub const fn config(&self) -> &OtelConfig {
        &self.cfg
    }

    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.cfg.enabled
    }

    /// Cria um contexto filho preservando `trace_id` e apontando `parent_span_id` para `parent`.
    #[must_use]
    pub fn start_child(&self, parent: Option<&TraceContext>) -> TraceContext {
        let span_id = self.next_span_id();
        if let Some(p) = parent {
            return TraceContext {
                trace_id: p.trace_id.clone(),
                span_id,
                parent_span_id: Some(p.span_id.clone()),
                trace_flags: p.trace_flags,
                tracestate: p.tracestate.clone(),
            };
        }
        let n = self.seq.fetch_add(1, Relaxed);
        let trace_id = format!("{:016x}{:016x}", now_nanos(), n);
        TraceContext {
            trace_id,
            span_id,
            parent_span_id: None,
            trace_flags: u8::from(self.should_sample(&format!("{n:032x}"))),
            tracestate: None,
        }
    }

    /// Extrai contexto W3C de `headers` ou cria um novo trace raiz com amostragem.
    #[must_use]
    pub fn start_from_headers(&self, headers: &HeaderMap) -> TraceContext {
        let state = headers
            .get(&TRACESTATE_HEADER)
            .and_then(|v| v.to_str().ok())
            .map(|s| s.trim().chars().take(512).collect::<String>())
            .filter(|s| !s.is_empty());
        let span_id = self.next_span_id();
        if let Some((tid, pid, flags)) = headers
            .get(&TRACEPARENT_HEADER)
            .and_then(|v| v.to_str().ok())
            .and_then(parse_traceparent)
        {
            return TraceContext {
                trace_id: tid,
                span_id,
                parent_span_id: Some(pid),
                trace_flags: flags,
                tracestate: state,
            };
        }
        let n = self.seq.fetch_add(1, Relaxed);
        let trace_id = format!("{:016x}{:016x}", now_nanos(), n);
        let sampled = u8::from(self.should_sample(&trace_id));
        TraceContext {
            trace_id,
            span_id,
            parent_span_id: None,
            trace_flags: sampled,
            tracestate: state,
        }
    }

    /// Injeta `traceparent` (e `tracestate` se houver) nos cabeçalhos de resposta.
    pub fn inject_headers(ctx: &TraceContext, headers: &mut HeaderMap) {
        if let Ok(v) = HeaderValue::from_str(&ctx.format_traceparent()) {
            headers.insert(TRACEPARENT_HEADER.clone(), v);
        }
        if let Some(st) = &ctx.tracestate {
            if let Ok(v) = HeaderValue::from_str(st) {
                headers.insert(TRACESTATE_HEADER.clone(), v);
            }
        }
    }

    #[must_use]
    pub fn should_sample(&self, trace_id: &str) -> bool {
        if !self.cfg.enabled || self.cfg.sample_ratio <= 0.0 {
            return false;
        }
        if self.cfg.sample_ratio >= 1.0 {
            return true;
        }
        let byte = trace_id
            .get(trace_id.len().saturating_sub(2)..)
            .and_then(|h| u8::from_str_radix(h, 16).ok())
            .unwrap_or(0);
        f64::from(byte) / 255.0 <= self.cfg.sample_ratio
    }

    /// Registra um span sanitizado se `enabled` e `sampled`.
    pub fn record_span(
        &self,
        ctx: &TraceContext,
        name: &str,
        start_nanos: u64,
        end_nanos: u64,
        status_ok: bool,
        attrs: impl IntoIterator<Item = (String, Value)>,
    ) {
        if !self.cfg.enabled || (ctx.trace_flags & 1) == 0 {
            return;
        }
        let attributes = attrs
            .into_iter()
            .map(|(k, v)| {
                let lower = k.to_ascii_lowercase();
                if SENSITIVE_KEYS.iter().any(|s| lower.contains(s)) {
                    (k, Value::String("[REDACTED]".into()))
                } else {
                    (k, v)
                }
            })
            .collect();
        let rec = SpanRecord {
            trace_id: ctx.trace_id.clone(),
            span_id: ctx.span_id.clone(),
            parent_span_id: ctx.parent_span_id.clone(),
            name: name.to_owned(),
            start_time_unix_nano: start_nanos,
            end_time_unix_nano: end_nanos.max(start_nanos),
            status_ok,
            attributes,
        };
        let mut guard = self.spans.lock().unwrap_or_else(PoisonError::into_inner);
        if guard.len() >= MAX_SPANS {
            guard.pop_front();
        }
        guard.push_back(rec);
    }

    /// Exporta os spans acumulados no envelope OTLP JSON (`resourceSpans`).
    #[must_use]
    pub fn export_otlp_json(&self) -> Value {
        let spans: Vec<SpanRecord> = self
            .spans
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .cloned()
            .collect();
        json!({
            "resourceSpans": [{
                "resource": { "attributes": [{ "key": "service.name", "value": { "stringValue": self.cfg.service_name } }] },
                "scopeSpans": [{ "scope": { "name": "semantic-cache-server" }, "spans": spans }]
            }]
        })
    }

    fn next_span_id(&self) -> String {
        let n = self.seq.fetch_add(1, Relaxed);
        format!("{:016x}", (now_nanos() & 0xffff_ffff) ^ (n << 32) ^ n)
    }
}

/// Registra span filho `cache.simd` (normalização / similaridade) sem overhead quando desligado.
pub fn record_simd_span(
    tracer: Option<&OtelTracer>,
    parent: Option<&TraceContext>,
    op: &str,
    dim: usize,
    start_nanos: u64,
    ok: bool,
) {
    let Some(t) = tracer.filter(|t| t.is_enabled()) else {
        return;
    };
    let ctx = t.start_child(parent);
    t.record_span(
        &ctx,
        "cache.simd",
        start_nanos,
        now_nanos(),
        ok,
        [
            ("simd.op".into(), json!(op)),
            ("embedding.dim".into(), json!(dim)),
        ],
    );
}

/// Registra span filho `cache.hnsw` (busca / inserção no índice) sem overhead quando desligado.
#[allow(clippy::too_many_arguments)]
pub fn record_hnsw_span(
    tracer: Option<&OtelTracer>,
    parent: Option<&TraceContext>,
    op: &str,
    dim: usize,
    candidates: usize,
    hit: bool,
    start_nanos: u64,
    ok: bool,
) {
    let Some(t) = tracer.filter(|t| t.is_enabled()) else {
        return;
    };
    let ctx = t.start_child(parent);
    t.record_span(
        &ctx,
        "cache.hnsw",
        start_nanos,
        now_nanos(),
        ok,
        [
            ("hnsw.op".into(), json!(op)),
            ("embedding.dim".into(), json!(dim)),
            ("hnsw.candidates".into(), json!(candidates)),
            ("cache.hit".into(), json!(hit)),
        ],
    );
}

/// Registra span filho `cache.disk_io` (persistência `sled`) sem overhead quando desligado.
pub fn record_disk_io_span(
    tracer: Option<&OtelTracer>,
    parent: Option<&TraceContext>,
    op: &str,
    bytes: usize,
    start_nanos: u64,
    ok: bool,
) {
    let Some(t) = tracer.filter(|t| t.is_enabled()) else {
        return;
    };
    let ctx = t.start_child(parent);
    t.record_span(
        &ctx,
        "cache.disk_io",
        start_nanos,
        now_nanos(),
        ok,
        [
            ("disk.backend".into(), json!("sled")),
            ("disk.op".into(), json!(op)),
            ("disk.bytes".into(), json!(bytes)),
        ],
    );
}

#[must_use]
pub fn now_nanos() -> u64 {
    let d = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    u64::try_from(d.as_nanos()).unwrap_or(u64::MAX)
}
