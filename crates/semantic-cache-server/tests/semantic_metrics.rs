//! Testes de métricas de precisão semântica: `exact_hit` vs `semantic_hit` vs miss (PR 78/100).

use std::sync::Arc;

use axum::body::{to_bytes, Body};
use axum::http::{header::HOST, Request, StatusCode};
use semantic_cache_server::config::Config;
use semantic_cache_server::dispatch::ServerCache;
use semantic_cache_server::memory::MemoryBudget;
use semantic_cache_server::semantic_metrics::{classify_hit, snapshot, PrecisionKind};
use semantic_cache_server::{http, http_cache};
use serde_json::{json, Value};
use tower::ServiceExt;

#[test]
fn classifies_exact_vs_semantic_hit() {
    assert_eq!(classify_hit(true, 0.85), PrecisionKind::ExactHit);
    assert_eq!(classify_hit(false, 1.0), PrecisionKind::ExactHit);
    assert_eq!(classify_hit(false, 0.9999), PrecisionKind::ExactHit);
    assert_eq!(classify_hit(false, 0.95), PrecisionKind::SemanticHit);
}

#[tokio::test]
async fn records_precision_counters_histogram_and_http_endpoints() {
    let cfg = Config::default();
    let budget = MemoryBudget::new(&cfg.memory).unwrap();
    let cache = Arc::new(ServerCache::new(&cfg, budget.clone(), None).unwrap());
    let app = http::with_limits(
        http::routes(None, budget).merge(http_cache::routes(cache)),
        &cfg.http,
    );
    let before = snapshot();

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
            json!({"prompt": "p1", "response": "r1", "embedding": [1.0, 0.0, 0.0, 0.0]})
        )
        .await,
        StatusCode::OK
    );
    // Exact hit via bypass
    assert_eq!(
        post(
            "/cache/lookup",
            json!({"prompt": "p1", "embedding": [1.0, 0.0, 0.0, 0.0]})
        )
        .await,
        StatusCode::OK
    );
    // Semantic hit via HNSW (score ~0.97 < 0.9999)
    assert_eq!(
        post(
            "/cache/lookup",
            json!({"prompt": "variacao", "embedding": [0.97, 0.24, 0.0, 0.0]})
        )
        .await,
        StatusCode::OK
    );
    // Miss
    assert_eq!(
        post(
            "/cache/lookup",
            json!({"prompt": "miss", "embedding": [0.0, 0.0, 1.0, 0.0]})
        )
        .await,
        StatusCode::OK
    );

    let after = snapshot();
    assert!(after.exact_hits > before.exact_hits);
    assert!(after.semantic_hits > before.semantic_hits);
    assert!(after.misses > before.misses);

    let json_req = Request::get("/metrics/semantic")
        .header(HOST, "localhost")
        .body(Body::empty())
        .unwrap();
    let json_reply = app.clone().oneshot(json_req).await.unwrap();
    assert_eq!(json_reply.status(), StatusCode::OK);
    let body_json: Value =
        serde_json::from_slice(&to_bytes(json_reply.into_body(), usize::MAX).await.unwrap())
            .unwrap();
    assert!(body_json["exact_hits"].as_u64().unwrap() >= 1);
    assert!(body_json["semantic_hits"].as_u64().unwrap() >= 1);

    let prom_req = Request::get("/metrics")
        .header(HOST, "localhost")
        .body(Body::empty())
        .unwrap();
    let prom_reply = app.oneshot(prom_req).await.unwrap();
    assert_eq!(prom_reply.status(), StatusCode::OK);
    let text = String::from_utf8(
        to_bytes(prom_reply.into_body(), usize::MAX)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    assert!(text.contains(r#"semantic_cache_lookup_precision_total{kind="exact_hit"}"#));
    assert!(text.contains(r#"semantic_cache_lookup_precision_total{kind="semantic_hit"}"#));
    assert!(text
        .contains(r#"semantic_cache_hit_similarity_score_bucket{kind="semantic_hit",le="0.98"}"#));
}
