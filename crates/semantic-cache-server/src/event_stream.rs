//! Fluxo de eventos de observabilidade do cache (PR 72/100).
//! Canal limitado e sem bloqueio para eventos de hit, miss, store e fallback,
//! sem expor prompts, respostas, embeddings ou segredos.

use std::borrow::Cow;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use semantic_cache_rs::system_unix_secs;
use serde::{Deserialize, Serialize};
use tokio::sync::broadcast::{self, error::RecvError};

/// Capacidade padrão do canal de broadcast e do buffer circular.
pub const DEFAULT_CAPACITY: usize = 256;

/// Tipo de evento emitido pelo cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EventKind {
    Hit,
    Miss,
    Store,
    Fallback,
}

/// Evento estruturado e livre de dados sensíveis do usuário.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CacheEvent {
    pub seq: u64,
    pub timestamp_unix: u64,
    pub kind: EventKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<Cow<'static, str>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub latency_micros: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dimension: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<Cow<'static, str>>,
}

/// Item recebido por um assinante de [`EventBus::subscribe`].
#[derive(Debug, Clone, PartialEq)]
pub enum StreamItem {
    Event(CacheEvent),
    Lagged(u64),
}

/// Assinante assíncrono com detecção de atraso (drop-oldest no canal).
#[derive(Debug)]
pub struct EventSubscriber {
    rx: broadcast::Receiver<CacheEvent>,
}

impl EventSubscriber {
    /// Aguarda o próximo evento ou informa quantos eventos foram descartados por atraso.
    pub async fn recv(&mut self) -> Option<StreamItem> {
        match self.rx.recv().await {
            Ok(ev) => Some(StreamItem::Event(ev)),
            Err(RecvError::Lagged(skipped)) => Some(StreamItem::Lagged(skipped)),
            Err(RecvError::Closed) => None,
        }
    }
}

/// Barramento limitado de eventos de cache (broadcast + histórico circular).
#[derive(Debug)]
pub struct EventBus {
    capacity: usize,
    seq: AtomicU64,
    tx: broadcast::Sender<CacheEvent>,
    ring: Mutex<VecDeque<CacheEvent>>,
}

impl Default for EventBus {
    fn default() -> Self {
        Self::new(DEFAULT_CAPACITY)
    }
}

impl EventBus {
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        let (tx, _) = broadcast::channel(cap);
        Self {
            capacity: cap,
            seq: AtomicU64::new(0),
            tx,
            ring: Mutex::new(VecDeque::with_capacity(cap)),
        }
    }

    /// Emite um evento sem bloquear o caminho crítico; descarta o mais antigo se cheio.
    pub fn emit(
        &self,
        kind: EventKind,
        source: Option<&'static str>,
        score: Option<f32>,
        latency_micros: Option<i64>,
        dimension: Option<usize>,
        reason: Option<&'static str>,
    ) {
        let ev = CacheEvent {
            seq: self.seq.fetch_add(1, Relaxed) + 1,
            timestamp_unix: system_unix_secs(),
            kind,
            source: source.map(Cow::Borrowed),
            score,
            latency_micros,
            dimension,
            reason: reason.map(Cow::Borrowed),
        };
        {
            let mut ring = self.ring.lock().unwrap_or_else(PoisonError::into_inner);
            if ring.len() >= self.capacity {
                ring.pop_front();
            }
            ring.push_back(ev.clone());
        }
        let _ = self.tx.send(ev);
    }

    /// Cria um assinante em tempo real para novos eventos.
    #[must_use]
    pub fn subscribe(&self) -> EventSubscriber {
        EventSubscriber {
            rx: self.tx.subscribe(),
        }
    }

    /// Retorna eventos com `seq > since`, limitados a `limit`.
    #[must_use]
    pub fn recent(&self, since: u64, limit: usize) -> Vec<CacheEvent> {
        let ring = self.ring.lock().unwrap_or_else(PoisonError::into_inner);
        ring.iter()
            .filter(|e| e.seq > since)
            .take(limit)
            .cloned()
            .collect()
    }

    /// Lê eventos `> since` ou aguarda até `wait` por um novo evento.
    pub async fn poll(&self, since: u64, limit: usize, wait: Duration) -> Vec<CacheEvent> {
        let mut sub = self.subscribe();
        let items = self.recent(since, limit);
        if !items.is_empty() || wait.is_zero() || limit == 0 {
            return items;
        }
        let _ = tokio::time::timeout(wait, sub.recv()).await;
        self.recent(since, limit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn bounded_ring_and_subscriber_handle_lag() {
        let bus = EventBus::new(2);
        let mut sub = bus.subscribe();
        for i in 0..4 {
            bus.emit(
                EventKind::Hit,
                Some("hnsw"),
                Some(0.95),
                Some(i),
                Some(384),
                None,
            );
        }
        assert_eq!(
            bus.recent(0, 10).iter().map(|e| e.seq).collect::<Vec<_>>(),
            vec![3, 4]
        );
        assert_eq!(sub.recv().await, Some(StreamItem::Lagged(2)));
        match sub.recv().await {
            Some(StreamItem::Event(ev)) => assert_eq!(ev.seq, 3),
            other => panic!("esperado evento 3, veio {other:?}"),
        }
    }
}
