//! Valida o dashboard Grafana (`deploy/grafana/semantic-cache-dashboard.json`):
//! JSON válido, IDs de painéis únicos e somente métricas exportadas em `/metrics`.

use std::collections::HashSet;

use semantic_cache_server::config::MemoryConfig;
use semantic_cache_server::memory::MemoryBudget;
use semantic_cache_server::metrics;
use serde_json::Value;

#[test]
fn grafana_dashboard_is_valid_and_only_cites_exported_metrics() {
    let raw = include_str!("../../../deploy/grafana/semantic-cache-dashboard.json");
    let doc: Value = serde_json::from_str(raw).expect("JSON do dashboard válido");
    assert_eq!(doc["uid"], "semantic-cache-rs");
    let panels = doc["panels"].as_array().expect("panels array");
    assert!(panels.len() >= 8);

    let budget = MemoryBudget::new(&MemoryConfig::default()).unwrap();
    let exported_text = metrics::render(&budget, None);
    let exported: HashSet<&str> = exported_text
        .lines()
        .filter(|l| !l.starts_with('#'))
        .filter_map(|l| l.split(['{', ' ']).next())
        .collect();

    let mut seen_ids = HashSet::new();
    let mut all_exprs = String::new();
    for panel in panels {
        let id = panel["id"].as_u64().expect("panel id");
        assert!(seen_ids.insert(id), "id de painel duplicado: {id}");
        let targets = panel["targets"].as_array().expect("panel targets");
        assert!(!targets.is_empty(), "painel {id} sem targets");
        for target in targets {
            let expr = target["expr"].as_str().expect("target expr");
            assert!(!expr.trim().is_empty(), "expr vazia no painel {id}");
            all_exprs.push_str(expr);
            all_exprs.push('\n');
            for (at, _) in expr.match_indices("semantic_cache_") {
                let tail = &expr[at..];
                let end = tail
                    .find(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                    .unwrap_or(tail.len());
                let name = &tail[..end];
                assert!(
                    exported.contains(name),
                    "painel {id} cita métrica inexistente: {name}"
                );
            }
        }
    }

    for required in [
        "semantic_cache_lookup_precision_total",
        "semantic_cache_hit_similarity_score_bucket",
        "histogram_quantile(0.99",
        "semantic_cache_memory_bytes",
        "semantic_cache_entries",
    ] {
        assert!(
            all_exprs.contains(required),
            "falta {required} no dashboard"
        );
    }
}
