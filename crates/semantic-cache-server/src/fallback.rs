//! Política de fallback gracioso para o socket sobrecarregado (PR 64/100).
//!
//! O cache é uma otimização: quando ele não consegue responder a tempo, o
//! gateway deve seguir para o modelo como num MISS comum, sem ver um `ERROR`
//! que interrompa a geração. Esta política decide quando um LOOKUP vira MISS
//! transparente (`hit: false`, `score: 0`, sem `cached_response`), sem mudar o
//! framing nem as chaves do IPC v1:
//!
//! - **saturação**: mais de `max_inflight` LOOKUPs em andamento ao mesmo tempo;
//!   o excedente recebe MISS imediato em vez de esperar a trava do índice;
//! - **sobrecarga/falha interna**: erros `overloaded` e `internal` da busca;
//! - **prazo**: embedding sob demanda acima de `lookup_budget_ms` (0 = sem prazo);
//! - **upstream**: falha não atribuível ao pedido no `OpenRouter`.
//!
//! Erros do cliente (`bad_request`: JSON ilegível, embedding inválido,
//! threshold fora da faixa) continuam `ERROR`: escondê-los esconderia bugs.

use std::sync::atomic::Ordering::Relaxed;
use std::sync::atomic::{AtomicU64, AtomicUsize};
use std::time::Duration;

use semantic_cache_ipc::frame::code;
use serde::Deserialize;

use crate::dispatch::IpcErr;

/// Parâmetros da política (`[fallback]` no TOML).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FallbackConfig {
    /// Desligada, todo erro volta como `ERROR` e não há teto de LOOKUPs.
    pub enabled: bool,
    /// LOOKUPs simultâneos antes de responder MISS imediato.
    pub max_inflight: usize,
    /// Prazo da busca de embedding sob demanda, em ms; 0 = sem prazo próprio.
    pub lookup_budget_ms: u64,
}

impl Default for FallbackConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_inflight: 1024,
            lookup_budget_ms: 0,
        }
    }
}

impl FallbackConfig {
    /// # Errors
    /// `max_inflight` zero com a política ligada (todo LOOKUP viraria MISS).
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.enabled && self.max_inflight == 0 {
            return Err("fallback.max_inflight deve ser > 0");
        }
        Ok(())
    }

    /// O prazo da busca sob demanda, se houver.
    #[must_use]
    pub fn budget(&self) -> Option<Duration> {
        (self.enabled && self.lookup_budget_ms > 0)
            .then(|| Duration::from_millis(self.lookup_budget_ms))
    }
}

/// Por que um LOOKUP virou MISS.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reason {
    Saturated,
    Overloaded,
    Internal,
    Timeout,
    Upstream,
}

impl Reason {
    const COUNT: usize = 5;
}

/// Estado da política: o teto de LOOKUPs em andamento e os contadores.
#[derive(Debug)]
pub struct FallbackPolicy {
    cfg: FallbackConfig,
    inflight: AtomicUsize,
    counts: [AtomicU64; Reason::COUNT],
}

/// Vaga de um LOOKUP em andamento; devolve a vaga ao sair de escopo.
#[derive(Debug)]
pub struct Slot<'a>(&'a AtomicUsize);

impl Drop for Slot<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Relaxed);
    }
}

impl FallbackPolicy {
    #[must_use]
    pub fn new(cfg: FallbackConfig) -> Self {
        Self {
            cfg,
            inflight: AtomicUsize::new(0),
            counts: [const { AtomicU64::new(0) }; Reason::COUNT],
        }
    }

    #[must_use]
    pub const fn config(&self) -> &FallbackConfig {
        &self.cfg
    }

    /// Reserva uma vaga; `None` quando a política está ligada e o teto foi
    /// atingido (o chamador responde MISS). Desligada, sempre reserva.
    #[must_use]
    pub fn try_enter(&self) -> Option<Slot<'_>> {
        let prev = self.inflight.fetch_add(1, Relaxed);
        let slot = Slot(&self.inflight);
        (!self.cfg.enabled || prev < self.cfg.max_inflight).then_some(slot)
    }

    /// O motivo de fallback para um erro da busca, se ele deve virar MISS.
    #[must_use]
    pub fn absorbs(&self, err: &IpcErr) -> Option<Reason> {
        if !self.cfg.enabled {
            return None;
        }
        match err.0 {
            code::OVERLOADED => Some(Reason::Overloaded),
            code::INTERNAL => Some(Reason::Internal),
            _ => None,
        }
    }

    /// Conta um fallback e registra o motivo (sem prompt nem embedding).
    pub fn record(&self, reason: Reason) {
        self.counts[reason as usize].fetch_add(1, Relaxed);
        tracing::debug!(?reason, "lookup degradado para MISS");
    }

    /// Fallbacks já servidos por um motivo.
    #[must_use]
    pub fn count(&self, reason: Reason) -> u64 {
        self.counts[reason as usize].load(Relaxed)
    }

    /// Total de fallbacks servidos.
    #[must_use]
    pub fn total(&self) -> u64 {
        self.counts.iter().map(|c| c.load(Relaxed)).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn policy(enabled: bool, max: usize) -> FallbackPolicy {
        FallbackPolicy::new(FallbackConfig {
            enabled,
            max_inflight: max,
            lookup_budget_ms: 0,
        })
    }

    #[test]
    fn slots_cap_inflight_and_release_on_drop() {
        let p = policy(true, 2);
        let (a, b) = (p.try_enter(), p.try_enter());
        assert!(a.is_some() && b.is_some());
        assert!(
            p.try_enter().is_none(),
            "a vaga recusada também é devolvida"
        );
        drop(a);
        assert!(p.try_enter().is_some());
        drop(b);
        assert_eq!(p.inflight.load(Relaxed), 0);
    }

    #[test]
    fn only_server_side_errors_are_absorbed() {
        let p = policy(true, 4);
        let ov = IpcErr(code::OVERLOADED, String::new());
        let int = IpcErr(code::INTERNAL, String::new());
        assert_eq!(p.absorbs(&ov), Some(Reason::Overloaded));
        assert_eq!(p.absorbs(&int), Some(Reason::Internal));
        for c in [code::BAD_REQUEST, code::UNSUPPORTED, code::TOO_LARGE] {
            assert_eq!(p.absorbs(&IpcErr(c, String::new())), None, "{c}");
        }
        let off = policy(false, 1);
        let slots: Vec<_> = (0..4).map(|_| off.try_enter()).collect();
        assert!(slots.iter().all(Option::is_some) && off.absorbs(&ov).is_none());
    }
}
