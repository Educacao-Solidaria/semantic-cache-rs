//! Drift-guard do guia de tuning Linux (`docs/guides/linux-ipc-tuning.md`, PR 98/100).

use std::collections::HashSet;

use semantic_cache_server::config::{IpcConfig, MemoryConfig};
use semantic_cache_server::memory::MemoryBudget;
use semantic_cache_server::metrics;
use semantic_cache_simd::cpu::KERNEL_ENV;

#[test]
fn linux_tuning_guide_matches_ipc_defaults_env_vars_and_metrics() {
    let guide = include_str!("../../../docs/guides/linux-ipc-tuning.md");
    let readme = include_str!("../../../README.md");
    assert!(readme.contains("docs/guides/linux-ipc-tuning.md"));

    let ipc = IpcConfig::default();
    for val in [
        ipc.socket_path.to_str().unwrap(),
        &ipc.max_connections.to_string(),
        &ipc.drain_timeout_ms.to_string(),
        &ipc.idle_timeout_ms.to_string(),
        "SEMCACHE_IPC_SOCKET_PATH",
        "SEMCACHE_IPC_MAX_CONNECTIONS",
        "SEMCACHE_IPC_DRAIN_TIMEOUT_MS",
        "SEMCACHE_IPC_IDLE_TIMEOUT_MS",
        KERNEL_ENV,
        "net.core.somaxconn",
        "net.unix.max_dgram_qlen",
        "transparent_hugepage",
        "LimitNOFILE",
    ] {
        assert!(guide.contains(val), "falta {val} no guia de tuning");
    }

    let budget = MemoryBudget::new(&MemoryConfig::default()).unwrap();
    let text = metrics::render(&budget, None);
    let exported: HashSet<&str> = text
        .lines()
        .filter(|l| !l.starts_with('#'))
        .filter_map(|l| l.split(['{', ' ']).next())
        .collect();
    for (doc_name, series_name) in [
        (
            "semantic_cache_ipc_request_duration_seconds",
            "semantic_cache_ipc_request_duration_seconds_bucket",
        ),
        (
            "semantic_cache_search_duration_seconds",
            "semantic_cache_search_duration_seconds_bucket",
        ),
        (
            "semantic_cache_ipc_connections",
            "semantic_cache_ipc_connections",
        ),
        (
            "semantic_cache_ipc_frames_discarded_total",
            "semantic_cache_ipc_frames_discarded_total",
        ),
    ] {
        assert!(guide.contains(doc_name), "falta métrica {doc_name} no guia");
        assert!(
            exported.contains(series_name),
            "métrica {series_name} não exportada"
        );
    }
}
