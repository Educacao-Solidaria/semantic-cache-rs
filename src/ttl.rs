//! Gerenciador de expiração por Time-To-Live (TTL) com varredura periódica assíncrona.

use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::domain::CacheEntry;
use crate::error::CacheError;
use crate::storage::DashMapStore;

/// Alvo capaz de expurgar entradas vencidas em função do instante atual (`now_secs`).
pub trait TtlPurgeTarget: Send + Sync {
    /// Remove entradas expiradas no instante `now_secs` e retorna o total expurgado.
    fn purge_expired(&self, now_secs: u64) -> usize;
}

impl TtlPurgeTarget for DashMapStore {
    fn purge_expired(&self, now_secs: u64) -> usize {
        DashMapStore::purge_expired(self, now_secs)
    }
}

impl<T: TtlPurgeTarget + ?Sized> TtlPurgeTarget for Arc<T> {
    fn purge_expired(&self, now_secs: u64) -> usize {
        (**self).purge_expired(now_secs)
    }
}

/// Política de configuração de expiração e periodicidade de varredura TTL.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TtlConfig {
    /// TTL padrão em segundos para novas entradas (`0` desativa expiração por padrão).
    pub default_ttl_secs: u64,
    /// Intervalo entre varreduras periódicas da tarefa em background.
    pub sweep_interval: Duration,
}

impl Default for TtlConfig {
    fn default() -> Self {
        Self {
            default_ttl_secs: 3600,
            sweep_interval: Duration::from_secs(30),
        }
    }
}

impl TtlConfig {
    /// Cria e valida uma configuração TTL.
    ///
    /// # Errors
    /// Retorna [`CacheError::Internal`] se `sweep_interval` for zero.
    pub fn new(default_ttl_secs: u64, sweep_interval: Duration) -> Result<Self, CacheError> {
        let cfg = Self {
            default_ttl_secs,
            sweep_interval,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// # Errors
    /// Retorna [`CacheError::Internal`] se `sweep_interval` for zero.
    pub fn validate(&self) -> Result<(), CacheError> {
        if self.sweep_interval.is_zero() {
            return Err(CacheError::Internal(
                "intervalo de varredura TTL deve ser maior que zero".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Snapshot imutável das métricas do gerenciador de expiração TTL.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TtlStats {
    pub sweeps: u64,
    pub purged_entries: u64,
    pub last_sweep_secs: Option<u64>,
    pub running: bool,
}

#[derive(Default)]
struct Control {
    stopped: bool,
    wake_seq: u64,
}

type Clock = Arc<dyn Fn() -> u64 + Send + Sync>;

struct Shared {
    target: Arc<dyn TtlPurgeTarget>,
    clock: Clock,
    control: Mutex<Control>,
    wake: Condvar,
    sweeps: AtomicU64,
    purged_entries: AtomicU64,
    last_sweep_secs: AtomicU64,
    has_swept: AtomicBool,
    running: AtomicBool,
}

impl Shared {
    fn run_sweep(&self) -> usize {
        let now = (self.clock)();
        let purged = self.target.purge_expired(now);
        self.sweeps.fetch_add(1, Ordering::Relaxed);
        self.purged_entries
            .fetch_add(u64::try_from(purged).unwrap_or(u64::MAX), Ordering::Relaxed);
        self.last_sweep_secs.store(now, Ordering::Relaxed);
        self.has_swept.store(true, Ordering::Release);
        purged
    }
}

/// Relógio padrão em segundos UNIX desde a época.
#[must_use]
pub fn system_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// Gerenciador de expiração TTL com varredura periódica assíncrona em background.
///
/// Ao ser descartado (`Drop`), sinaliza parada imediata e aguarda o encerramento
/// limpo da thread de varredura.
pub struct TtlManager {
    config: TtlConfig,
    shared: Arc<Shared>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl TtlManager {
    /// Cria um gerenciador sem iniciar a thread de varredura (útil para modo sob demanda
    /// antes de chamar [`TtlManager::start`]).
    ///
    /// # Errors
    /// Retorna [`CacheError::Internal`] se a configuração for inválida.
    pub fn new<T: TtlPurgeTarget + 'static>(
        target: Arc<T>,
        config: TtlConfig,
    ) -> Result<Self, CacheError> {
        Self::with_clock(target, config, Arc::new(system_unix_secs))
    }

    /// Cria um gerenciador com relógio injetável (para testes determinísticos).
    ///
    /// # Errors
    /// Retorna [`CacheError::Internal`] se a configuração for inválida.
    pub fn with_clock<T: TtlPurgeTarget + 'static>(
        target: Arc<T>,
        config: TtlConfig,
        clock: Clock,
    ) -> Result<Self, CacheError> {
        config.validate()?;
        let target: Arc<dyn TtlPurgeTarget> = target;
        let shared = Arc::new(Shared {
            target,
            clock,
            control: Mutex::new(Control::default()),
            wake: Condvar::new(),
            sweeps: AtomicU64::new(0),
            purged_entries: AtomicU64::new(0),
            last_sweep_secs: AtomicU64::new(0),
            has_swept: AtomicBool::new(false),
            running: AtomicBool::new(false),
        });
        Ok(Self {
            config,
            shared,
            worker: Mutex::new(None),
        })
    }

    /// Cria o gerenciador e inicia imediatamente a tarefa assíncrona de varredura.
    ///
    /// # Errors
    /// Retorna [`CacheError::Internal`] se a configuração for inválida ou falhar ao criar thread.
    pub fn spawn<T: TtlPurgeTarget + 'static>(
        target: Arc<T>,
        config: TtlConfig,
    ) -> Result<Self, CacheError> {
        let mgr = Self::new(target, config)?;
        mgr.start()?;
        Ok(mgr)
    }

    /// Inicia a thread de varredura em background se ainda não estiver ativa (idempotente).
    ///
    /// # Errors
    /// Retorna [`CacheError::Internal`] se o sistema operacional falhar ao criar a thread.
    pub fn start(&self) -> Result<(), CacheError> {
        let mut slot = self.worker.lock().unwrap_or_else(PoisonError::into_inner);
        if slot.is_some() {
            return Ok(());
        }
        {
            let mut ctrl = self
                .shared
                .control
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            ctrl.stopped = false;
        }
        let shared = Arc::clone(&self.shared);
        let interval = self.config.sweep_interval;
        shared.running.store(true, Ordering::Release);
        let handle = thread::Builder::new()
            .name("semantic-cache-ttl-sweeper".to_owned())
            .spawn(move || {
                let mut seen_seq = 0u64;
                loop {
                    let mut ctrl = shared
                        .control
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner);
                    while !ctrl.stopped && ctrl.wake_seq == seen_seq {
                        let (next, res) = shared
                            .wake
                            .wait_timeout(ctrl, interval)
                            .unwrap_or_else(PoisonError::into_inner);
                        ctrl = next;
                        if res.timed_out() {
                            break;
                        }
                    }
                    if ctrl.stopped {
                        break;
                    }
                    seen_seq = ctrl.wake_seq;
                    drop(ctrl);
                    let _ = shared.run_sweep();
                }
                shared.running.store(false, Ordering::Release);
            })
            .map_err(|e| {
                self.shared.running.store(false, Ordering::Release);
                CacheError::Internal(format!("falha ao iniciar worker TTL: {e}"))
            })?;
        *slot = Some(handle);
        Ok(())
    }

    /// Executa uma varredura síncrona imediata usando o relógio configurado.
    pub fn sweep_now(&self) -> usize {
        self.shared.run_sweep()
    }

    /// Acorda a tarefa em background para executar uma varredura imediata sem bloquear.
    pub fn trigger_background_sweep(&self) {
        let mut ctrl = self
            .shared
            .control
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        ctrl.wake_seq = ctrl.wake_seq.wrapping_add(1);
        self.shared.wake.notify_all();
    }

    /// Solicita parada limpa da thread em background e aguarda seu término (idempotente).
    pub fn stop(&self) {
        {
            let mut ctrl = self
                .shared
                .control
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            ctrl.stopped = true;
            self.shared.wake.notify_all();
        }
        if let Some(handle) = self
            .worker
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
        {
            let _ = handle.join();
        }
        self.shared.running.store(false, Ordering::Release);
    }

    #[must_use]
    pub fn config(&self) -> TtlConfig {
        self.config
    }

    #[must_use]
    pub fn resolve_ttl(&self, requested_ttl: Option<u64>) -> u64 {
        requested_ttl.unwrap_or(self.config.default_ttl_secs)
    }

    #[must_use]
    pub fn is_expired_at(created_at: u64, ttl_seconds: u64, now_secs: u64) -> bool {
        ttl_seconds > 0 && now_secs > created_at.saturating_add(ttl_seconds)
    }

    #[must_use]
    pub fn remaining_ttl(entry: &CacheEntry, now_secs: u64) -> Option<u64> {
        if entry.ttl_seconds == 0 {
            None
        } else {
            let expires_at = entry.created_at.saturating_add(entry.ttl_seconds);
            Some(expires_at.saturating_sub(now_secs))
        }
    }

    #[must_use]
    pub fn stats(&self) -> TtlStats {
        let last_sweep_secs = self
            .shared
            .has_swept
            .load(Ordering::Acquire)
            .then(|| self.shared.last_sweep_secs.load(Ordering::Relaxed));
        TtlStats {
            sweeps: self.shared.sweeps.load(Ordering::Relaxed),
            purged_entries: self.shared.purged_entries.load(Ordering::Relaxed),
            last_sweep_secs,
            running: self.shared.running.load(Ordering::Acquire),
        }
    }
}

impl Drop for TtlManager {
    fn drop(&mut self) {
        self.stop();
    }
}

impl fmt::Debug for TtlManager {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TtlManager")
            .field("config", &self.config)
            .field("stats", &self.stats())
            .finish_non_exhaustive()
    }
}
