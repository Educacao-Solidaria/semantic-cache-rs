//! Testes dos spans dedicados de SIMD, HNSW e I/O em disco (PR 80/100).

use std::sync::Arc;

use axum::body::Body;
use axum::http::{header::HOST, Request, StatusCode};
use semantic_cache_server::config::{Config, PersistenceConfig};
use semantic_cache_server::dispatch::ServerCache;
use semantic_cache_server::http_cache;
use semantic_cache_server::memory::MemoryBudget;
use semantic_cache_server::otel::{OtelConfig, OtelTracer};
use semantic_cache_server::persistence::SledStore;
use serde_json::{json, Value};
use tower::ServiceExt;

struct TempDir(std::path::PathBuf);
impl TempDir {
    fn new() -> Self {
        let ns = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let d = std::env::temp_dir().join(format!("scs-spans-{}-{ns}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        Self(d)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[tokio::test]
async fn emits_simd_hnsw_and_disk_io_spans_without_leaking_secrets() {
    let dir = TempDir::new();
    let cfg = Config::default();
    let budget = MemoryBudget::new(&cfg.memory).unwrap();
    let sled = Arc::new(SledStore::open(&dir.0, &PersistenceConfig::default()).unwrap());
    let tracer = Arc::new(OtelTracer::new(OtelConfig {
        enabled: true,
        ..OtelConfig::default()
    }));
    let cache = Arc::new(
        ServerCache::new(&cfg, budget, Some(sled))
            .unwrap()
            .with_tracer(Arc::clone(&tracer)),
    );
    let app = http_cache::routes(cache);

    let secret_p = "prompt-secreto-spans";
    let secret_r = "resposta-secreta-spans";
    let post = |uri: &'static str, body: Value| {
        let app = app.clone();
        async move {
            let req = Request::post(uri)
                .header(HOST, "localhost")
                .body(Body::from(body.to_string()))
                .unwrap();
            app.oneshot(req).await.unwrap().status()
        }
    };

    assert_eq!(
        post(
            "/cache/store",
            json!({"prompt": secret_p, "response": secret_r, "embedding": [1.0, 0.0, 0.0, 0.0]})
        )
        .await,
        StatusCode::OK
    );
    assert_eq!(
        post(
            "/cache/lookup",
            json!({"prompt": "consulta", "embedding": [1.0, 0.0, 0.0, 0.0]})
        )
        .await,
        StatusCode::OK
    );

    let otlp = tracer.export_otlp_json();
    let raw = otlp.to_string();
    assert!(!raw.contains(secret_p) && !raw.contains(secret_r) && !raw.contains("consulta"));
    let spans = otlp["resourceSpans"][0]["scopeSpans"][0]["spans"]
        .as_array()
        .unwrap();
    let names: Vec<_> = spans.iter().filter_map(|s| s["name"].as_str()).collect();
    assert!(
        names.contains(&"cache.simd")
            && names.contains(&"cache.hnsw")
            && names.contains(&"cache.disk_io")
    );
    assert!(spans.iter().any(|s| s["name"] == "cache.hnsw"
        && s["attributes"]["hnsw.op"] == "search"
        && s["attributes"]["cache.hit"] == true));
    assert!(spans.iter().any(|s| s["name"] == "cache.disk_io"
        && s["attributes"]["disk.op"] == "put"
        && s["attributes"]["disk.bytes"].as_u64().unwrap() > 0));
}

#[test]
fn disabled_tracer_emits_no_spans_and_child_links_parent() {
    let off = OtelTracer::new(OtelConfig::default());
    semantic_cache_server::otel::record_simd_span(Some(&off), None, "normalize", 4, 1, true);
    assert_eq!(
        off.export_otlp_json()["resourceSpans"][0]["scopeSpans"][0]["spans"],
        json!([])
    );

    let on = OtelTracer::new(OtelConfig {
        enabled: true,
        ..OtelConfig::default()
    });
    let parent = on.start_child(None);
    let child = on.start_child(Some(&parent));
    assert_eq!(child.trace_id, parent.trace_id);
    assert_eq!(
        child.parent_span_id.as_deref(),
        Some(parent.span_id.as_str())
    );
}
