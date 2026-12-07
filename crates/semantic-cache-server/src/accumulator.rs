//! Acumulador limitado de chunks SSE para indexação automática no [`ServerCache`].
//!
//! Suporta `text/event-stream` (`OpenRouter` `chat.completion.chunk` e `StreamChunk`
//! do gateway) ou [`SseAccumulator::push_chunk`], com teto de buffer/linha,
//! timeouts, `finish_reason == "stop"` e `[DONE]`.

use std::mem;
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::Value;
use tokio::io::{AsyncRead, AsyncReadExt};

use crate::dispatch::{ServerCache, StoreReq};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AccumulatorConfig {
    pub max_response_bytes: usize,
    pub max_line_bytes: usize,
    pub idle_timeout: Duration,
    pub total_timeout: Duration,
}

impl Default for AccumulatorConfig {
    fn default() -> Self {
        Self {
            max_response_bytes: 1 << 20,
            max_line_bytes: 64 << 10,
            idle_timeout: Duration::from_secs(30),
            total_timeout: Duration::from_secs(120),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DropReason {
    Overflow,
    LineTooLong,
    TimedOut,
    NonCacheableFinishReason,
    InvalidSequence,
    MissingStopReason,
    MissingDone,
    EmptyResponse,
    UpstreamError,
    MalformedEvent,
}

#[derive(Debug, thiserror::Error)]
pub enum AccumulatorError {
    #[error("configuração inválida do acumulador: {0}")]
    InvalidConfig(&'static str),
    #[error("falha de leitura no stream SSE: {0}")]
    Io(#[from] std::io::Error),
    #[error("falha interna ao gravar resposta acumulada")]
    Internal,
}

#[derive(Debug, Clone)]
pub struct CacheKey {
    pub prompt: String,
    pub embedding: Vec<f32>,
    pub ttl_seconds: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StoreOutcome {
    Stored { bytes: usize },
    Dropped(DropReason),
    StoreRejected { code: &'static str, message: String },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Streaming,
    Done,
    Dropped(DropReason),
}

#[derive(Debug, Default)]
struct Parser {
    line: Vec<u8>,
    event: Option<String>,
    data: Vec<u8>,
    has_data: bool,
    cr: bool,
}

type SseEvent = (Option<String>, Vec<u8>);

impl Parser {
    fn push(&mut self, b: u8, max: usize) -> Result<Option<SseEvent>, DropReason> {
        if b == b'\n' && mem::take(&mut self.cr) {
            return Ok(None);
        }
        if b != b'\n' && b != b'\r' {
            self.cr = false;
            if self.line.len() >= max {
                return Err(DropReason::LineTooLong);
            }
            self.line.push(b);
            return Ok(None);
        }
        let line = std::str::from_utf8(&self.line).map_err(|_| DropReason::MalformedEvent)?;
        let out = if line.is_empty() {
            let ev = self.event.take();
            mem::take(&mut self.has_data).then(|| (ev, mem::take(&mut self.data)))
        } else {
            if let Some((k, v)) =
                (!line.starts_with(':')).then(|| line.split_once(':').unwrap_or((line, "")))
            {
                let val = v.strip_prefix(' ').unwrap_or(v);
                if k == "event" {
                    self.event = Some(val.to_owned());
                } else if k == "data" {
                    let sep = usize::from(self.has_data);
                    if val.len() + sep > max - self.data.len() {
                        return Err(DropReason::LineTooLong);
                    }
                    if mem::replace(&mut self.has_data, true) {
                        self.data.push(b'\n');
                    }
                    self.data.extend_from_slice(val.as_bytes());
                }
            }
            None
        };
        self.line.clear();
        self.cr = b == b'\r';
        Ok(out)
    }
}

/// Máquina de estados limitada que acumula deltas SSE até formar o texto final.
#[derive(Debug)]
pub struct SseAccumulator {
    cfg: AccumulatorConfig,
    text: String,
    parser: Parser,
    state: State,
    saw_stop: bool,
    started_at: Instant,
    last_at: Instant,
}

impl SseAccumulator {
    /// # Errors
    /// [`AccumulatorError::InvalidConfig`] se qualquer limite ou timeout for zero.
    pub fn new(cfg: AccumulatorConfig) -> Result<Self, AccumulatorError> {
        let zero = cfg.max_response_bytes == 0 || cfg.max_line_bytes == 0;
        if zero || cfg.idle_timeout.is_zero() || cfg.total_timeout.is_zero() {
            return Err(AccumulatorError::InvalidConfig("limites e timeouts > 0"));
        }
        let now = Instant::now();
        let (text, parser, state) = (String::new(), Parser::default(), State::Streaming);
        Ok(Self {
            cfg,
            text,
            parser,
            state,
            saw_stop: false,
            started_at: now,
            last_at: now,
        })
    }

    #[must_use]
    pub const fn is_finished(&self) -> bool {
        !matches!(self.state, State::Streaming)
    }

    #[must_use]
    pub fn buffered_bytes(&self) -> usize {
        self.text.len()
    }

    pub fn check_timeout_at(&mut self, now: Instant) -> bool {
        if self.is_finished() {
            return matches!(self.state, State::Dropped(DropReason::TimedOut));
        }
        let idle = now.saturating_duration_since(self.last_at) > self.cfg.idle_timeout;
        let total = now.saturating_duration_since(self.started_at) > self.cfg.total_timeout;
        (idle || total) && !self.fail(DropReason::TimedOut)
    }

    pub fn push_chunk(&mut self, delta: &str, finish_reason: Option<&str>) -> bool {
        let now = Instant::now();
        if self.is_finished() || self.check_timeout_at(now) {
            return false;
        }
        self.last_at = now;
        let fr = finish_reason.filter(|r| !r.is_empty());
        if self.saw_stop && (!delta.is_empty() || fr.is_some()) {
            return self.fail(DropReason::InvalidSequence);
        }
        if let Some(r) = fr {
            if r != "stop" {
                return self.fail(DropReason::NonCacheableFinishReason);
            }
            self.saw_stop = true;
        }
        if delta.len() > self.cfg.max_response_bytes - self.text.len() {
            return self.fail(DropReason::Overflow);
        }
        self.text.push_str(delta);
        true
    }

    pub fn mark_done(&mut self) {
        if !self.is_finished() && !self.check_timeout_at(Instant::now()) {
            self.state = State::Done;
        }
    }

    pub fn abort(&mut self, reason: DropReason) {
        if !matches!(self.state, State::Dropped(_)) {
            self.state = State::Dropped(reason);
            self.text = String::new();
            self.parser = Parser::default();
            tracing::debug!(?reason, "sse descartado");
        }
    }

    pub fn feed_bytes(&mut self, bytes: &[u8]) -> bool {
        let now = Instant::now();
        if self.is_finished() || self.check_timeout_at(now) {
            return false;
        }
        if !bytes.is_empty() {
            self.last_at = now;
        }
        for &b in bytes {
            if self.is_finished() {
                break;
            }
            match self.parser.push(b, self.cfg.max_line_bytes) {
                Ok(Some((ev, data))) => self.apply_event(ev.as_deref(), &data),
                Ok(None) => {}
                Err(r) => return self.fail(r),
            }
        }
        !matches!(self.state, State::Dropped(_))
    }

    fn apply_event(&mut self, name: Option<&str>, data: &[u8]) {
        match name {
            Some("error") => return self.abort(DropReason::UpstreamError),
            Some("done") => return self.state = State::Done,
            None | Some("chunk" | "message") if data == b"[DONE]" => {
                return self.state = State::Done
            }
            None | Some("chunk" | "message") => {}
            Some(_) => return,
        }
        let Ok(v) = serde_json::from_slice::<Value>(data) else {
            return self.abort(DropReason::MalformedEvent);
        };
        if !v["error"].is_null() {
            return self.abort(DropReason::UpstreamError);
        }
        let cs = v["choices"].as_array();
        if cs.is_some_and(|a| a.len() > 1) {
            return self.abort(DropReason::InvalidSequence);
        }
        let src = cs.and_then(|a| a.first()).unwrap_or(&v);
        let dc = src["delta_content"].as_str();
        let d = src["delta"]["content"].as_str().or(dc).unwrap_or("");
        let fr = src["finish_reason"].as_str();
        if !d.is_empty() || fr.is_some_and(|r| !r.is_empty()) {
            let _ = self.push_chunk(d, fr);
        }
    }

    /// # Errors
    /// [`DropReason`] se o stream tiver estourado, falhado ou terminado incompleto.
    pub fn finish(mut self) -> Result<String, DropReason> {
        let _ = self.check_timeout_at(Instant::now());
        let reason = match self.state {
            State::Dropped(r) => return Err(r),
            State::Streaming => DropReason::MissingDone,
            State::Done if !self.saw_stop => DropReason::MissingStopReason,
            State::Done if self.text.is_empty() => DropReason::EmptyResponse,
            State::Done => return Ok(mem::take(&mut self.text)),
        };
        self.abort(reason);
        Err(reason)
    }

    /// # Errors
    /// [`AccumulatorError::Internal`] se a task bloqueante falhar.
    pub async fn commit(
        self,
        cache: Arc<ServerCache>,
        key: CacheKey,
    ) -> Result<StoreOutcome, AccumulatorError> {
        let resp = match self.finish() {
            Err(r) => return Ok(StoreOutcome::Dropped(r)),
            Ok(s) => s,
        };
        let (p, e, t) = (key.prompt, key.embedding, key.ttl_seconds);
        tokio::task::spawn_blocking(move || {
            let bytes = resp.len();
            let req = StoreReq {
                prompt: p,
                response: resp,
                embedding: e,
                ttl_seconds: t,
            };
            match cache.store(req) {
                Ok(()) => StoreOutcome::Stored { bytes },
                Err(err) => StoreOutcome::StoreRejected {
                    code: err.0,
                    message: err.1,
                },
            }
        })
        .await
        .map_err(|_| AccumulatorError::Internal)
    }

    fn fail(&mut self, reason: DropReason) -> bool {
        self.abort(reason);
        false
    }
}

/// Consome um leitor assíncrono `text/event-stream` com prazos e indexa no fim.
///
/// # Errors
/// [`AccumulatorError::InvalidConfig`], [`AccumulatorError::Io`] ou [`AccumulatorError::Internal`].
pub async fn accumulate_sse_reader<R: AsyncRead + Unpin>(
    cache: Arc<ServerCache>,
    key: CacheKey,
    cfg: AccumulatorConfig,
    mut reader: R,
) -> Result<StoreOutcome, AccumulatorError> {
    let (mut acc, mut buf) = (SseAccumulator::new(cfg)?, [0u8; 8192]);
    let deadline = tokio::time::Instant::now() + cfg.total_timeout;
    while !acc.is_finished() {
        let Some(rem) = deadline.checked_duration_since(tokio::time::Instant::now()) else {
            acc.abort(DropReason::TimedOut);
            break;
        };
        match tokio::time::timeout(cfg.idle_timeout.min(rem), reader.read(&mut buf)).await {
            Err(_) => acc.abort(DropReason::TimedOut),
            Ok(Err(e)) => {
                acc.abort(DropReason::UpstreamError);
                return Err(AccumulatorError::Io(e));
            }
            Ok(Ok(0)) => break,
            Ok(Ok(n)) => _ = acc.feed_bytes(&buf[..n]),
        }
    }
    acc.commit(cache, key).await
}
