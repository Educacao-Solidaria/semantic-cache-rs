//! Logging estruturado com `tracing` e recarga dinâmica de nível (PR 84/100).
//!
//! Os logs vão para **stderr**: no transporte stdio do MCP, o stdout é o
//! canal do protocolo e qualquer linha de log ali corromperia as mensagens.

use std::fmt;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use tracing::Subscriber;
use tracing_subscriber::fmt::format::FmtSpan;
use tracing_subscriber::fmt::MakeWriter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::{reload, EnvFilter};

use crate::config::{LogConfig, LogFormat};

static GLOBAL_HANDLE: OnceLock<LogHandle> = OnceLock::new();

#[derive(Debug, thiserror::Error)]
pub enum LoggingError {
    #[error("diretiva de log inválida: {0}")]
    Filter(#[from] tracing_subscriber::filter::ParseError),
    #[error("diretiva de log vazia ou acima do limite")]
    InvalidDirective,
    #[error("falha ao recarregar filtro de log")]
    Reload,
    #[error("subscriber global já instalado: {0}")]
    Init(#[from] tracing::subscriber::SetGlobalDefaultError),
}

/// Alça para consultar e alterar a diretiva `EnvFilter` em tempo de execução.
#[derive(Clone)]
pub struct LogHandle {
    current: Arc<Mutex<String>>,
    reloader: Arc<dyn Fn(EnvFilter) -> Result<(), LoggingError> + Send + Sync>,
}

impl fmt::Debug for LogHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let level = self.current();
        f.debug_struct("LogHandle").field("level", &level).finish()
    }
}

impl LogHandle {
    /// Diretiva de log ativa no momento.
    #[must_use]
    pub fn current(&self) -> String {
        self.current
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Valida e aplica uma nova diretiva `EnvFilter` sem reiniciar o daemon.
    ///
    /// # Errors
    /// [`LoggingError::InvalidDirective`], [`LoggingError::Filter`] ou [`LoggingError::Reload`].
    pub fn set_level(&self, directive: &str) -> Result<(), LoggingError> {
        let trimmed = directive.trim();
        if trimmed.is_empty() || trimmed.len() > 512 {
            return Err(LoggingError::InvalidDirective);
        }
        let filter = EnvFilter::try_new(trimmed)?;
        (self.reloader)(filter)?;
        trimmed.clone_into(&mut self.current.lock().unwrap_or_else(PoisonError::into_inner));
        Ok(())
    }
}

/// Alça global instalada por [`init`], se inicializada.
#[must_use]
pub fn global_handle() -> Option<&'static LogHandle> {
    GLOBAL_HANDLE.get()
}

/// Monta o subscriber e a alça dinâmica de recarga sem instalar globalmente.
///
/// # Errors
/// [`LoggingError::Filter`] se `config.level` não for uma diretiva válida.
pub fn subscriber_with_handle<W>(
    config: &LogConfig,
    writer: W,
) -> Result<(Box<dyn Subscriber + Send + Sync>, LogHandle), LoggingError>
where
    W: for<'a> MakeWriter<'a> + Send + Sync + 'static,
{
    let filter = EnvFilter::try_new(&config.level)?;
    let (filter_layer, reload_handle) = reload::Layer::new(filter);
    let current = Arc::new(Mutex::new(config.level.clone()));
    let handle = LogHandle {
        current,
        reloader: Arc::new(move |next| {
            reload_handle.reload(next).map_err(|_| LoggingError::Reload)
        }),
    };
    let fmt_base = tracing_subscriber::fmt::layer()
        .with_writer(writer)
        .with_span_events(FmtSpan::CLOSE);
    let sub: Box<dyn Subscriber + Send + Sync> = match config.format {
        LogFormat::Json => Box::new(
            tracing_subscriber::registry().with(filter_layer).with(
                fmt_base
                    .json()
                    .flatten_event(true)
                    .with_current_span(true)
                    .with_span_list(true),
            ),
        ),
        LogFormat::Pretty => Box::new(
            tracing_subscriber::registry()
                .with(filter_layer)
                .with(fmt_base),
        ),
    };
    Ok((sub, handle))
}

/// Monta o subscriber descrito em `config`, escrevendo em `writer`.
///
/// # Errors
/// [`LoggingError::Filter`] se `config.level` não for uma diretiva válida.
pub fn subscriber<W>(
    config: &LogConfig,
    writer: W,
) -> Result<Box<dyn Subscriber + Send + Sync>, LoggingError>
where
    W: for<'a> MakeWriter<'a> + Send + Sync + 'static,
{
    subscriber_with_handle(config, writer).map(|(sub, _)| sub)
}

/// Instala o subscriber global escrevendo em stderr e registra [`global_handle`].
///
/// # Errors
/// Diretiva inválida ou subscriber global já instalado.
pub fn init(config: &LogConfig) -> Result<(), LoggingError> {
    let (sub, handle) = subscriber_with_handle(config, std::io::stderr)?;
    tracing::subscriber::set_global_default(sub)?;
    let _ = GLOBAL_HANDLE.set(handle);
    Ok(())
}
