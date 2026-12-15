//! Servidor MCP do semantic-cache-rs: identificação do binário, configuração,
//! logging, alocador, orçamento de memória, persistência (com group commit
//! dos escritores concorrentes, entradas no formato zero-copy do rkyv),
//! leitura sem trava do estado compartilhado e a API HTTP de depuração, com
//! as métricas no formato do Prometheus.

pub mod accumulator;
pub mod adaptive_threshold;
pub mod admin;
pub mod alloc;
pub mod archive;
pub mod auto_calibrate;
pub mod build_info;
pub mod cli;
pub mod config;
pub mod dispatch;
pub mod eval_accuracy;
pub mod event_stream;
pub mod export_import;
pub mod fallback;
pub mod group_commit;
pub mod http;
pub mod http_cache;
pub mod local_embed;
pub mod logging;
pub mod mcp_stdio;
pub mod memory;
pub mod metrics;
pub mod multi_dim;
pub mod openrouter_client;
pub mod otel;
pub mod persistence;
pub mod semantic_metrics;
pub mod snapshot;

/// Nome do binário, usado em logs e na saída de `--version`.
pub const NAME: &str = env!("CARGO_PKG_NAME");

/// Versão semântica vinda do `Cargo.toml`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Linha de identificação impressa na inicialização e em `--version`.
#[must_use]
pub fn banner() -> String {
    format!("{NAME} {VERSION}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn banner_has_name_and_version() {
        assert_eq!(banner(), "semantic-cache-server 0.1.0");
    }

    #[test]
    fn version_is_semver() {
        let parts: Vec<&str> = VERSION.split('.').collect();
        assert_eq!(parts.len(), 3);
        assert!(parts.iter().all(|p| p.parse::<u32>().is_ok()));
    }
}
