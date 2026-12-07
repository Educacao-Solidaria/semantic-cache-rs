//! Integração das rotas REST JSON `/cache/lookup` e `/cache/store`.

use std::sync::Arc;

use axum::body::{to_bytes, Body};
use axum::http::{header::HOST, Request, StatusCode};
use axum::Router;
use semantic_cache_server::config::{Config, HttpConfig, MemoryConfig, PersistenceConfig};
use semantic_cache_server::dispatch::ServerCache;
use semantic_cache_server::memory::MemoryBudget;
use semantic_cache_server::persistence::SledStore;
use semantic_cache_server::{http, http_cache, metrics};
use serde_json::{json, Value};
use tower::ServiceExt;

async fn call(app: &Router, method: &str, uri: &str, body: &str) -> (StatusCode, Value) {
    let req = Request::builder()
        .method(method)
        .uri(uri)
        .header(HOST, "localhost")
        .body(Body::from(body.to_owned()))
        .unwrap();
    let res = app.clone().oneshot(req).await.unwrap();
    let status = res.status();
    let bytes = to_bytes(res.into_body(), usize::MAX).await.unwrap();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

fn app(max_bytes: usize, sled: Option<Arc<SledStore>>) -> (Router, MemoryBudget) {
    let mem = MemoryConfig {
        max_bytes,
        ..Default::default()
    };
    let cfg = Config {
        memory: mem,
        ..Default::default()
    };
    let budget = MemoryBudget::new(&cfg.memory).unwrap();
    let cache = Arc::new(ServerCache::new(&cfg, budget.clone(), sled.clone()).unwrap());
    assert!(budget.set_evictor(&cache));
    let merged = http::routes(sled, budget.clone()).merge(http_cache::routes(cache));
    (http::with_limits(merged, &HttpConfig::default()), budget)
}

fn metric(prom: &str, prefix: &str) -> u64 {
    prom.lines()
        .find_map(|l| l.strip_prefix(prefix)?.trim().parse().ok())
        .unwrap()
}

#[tokio::test]
async fn lookup_store_validation_and_metrics_via_http() {
    let (router, budget) = app(4096, None);
    let b0 = metrics::render(&budget, None);
    let (h0, m0, e0, s0) = (
        metric(&b0, "semantic_cache_lookups_total{result=\"hit\"} "),
        metric(&b0, "semantic_cache_lookups_total{result=\"miss\"} "),
        metric(&b0, "semantic_cache_lookups_total{result=\"error\"} "),
        metric(
            &b0,
            "semantic_cache_search_duration_seconds_count{index=\"hnsw\"} ",
        ),
    );
    let st = r#"{"prompt":"p1","response":"r1","embedding":[0.6,0.8]}"#;
    assert_eq!(
        call(&router, "POST", "/cache/store", st).await,
        (StatusCode::OK, json!({"stored": true}))
    );

    let (c1, hit) = call(
        &router,
        "POST",
        "/cache/lookup",
        r#"{"prompt":"q","embedding":[0.6,0.8],"threshold":0.95}"#,
    )
    .await;
    assert!(
        c1 == StatusCode::OK
            && hit["hit"] == true
            && hit["cached_response"] == "r1"
            && hit["latency_micros"].as_i64().is_some_and(|l| l >= 0)
    );

    let (c2, miss) = call(
        &router,
        "POST",
        "/cache/lookup",
        r#"{"prompt":"q","embedding":[-1,0],"threshold":0.95}"#,
    )
    .await;
    assert!(c2 == StatusCode::OK && miss["hit"] == false && miss.get("cached_response").is_none());

    for (uri, body) in [
        (
            "/cache/lookup",
            r#"{"prompt":"segredo","embedding":[1e39]}"#,
        ),
        ("/cache/lookup", r#"{"prompt":"segredo","embedding":[0,0]}"#),
        (
            "/cache/lookup",
            r#"{"prompt":"segredo","embedding":[1,0,0]}"#,
        ),
        (
            "/cache/lookup",
            r#"{"prompt":"segredo","embedding":[1,0],"threshold":1.5}"#,
        ),
        ("/cache/lookup", "segredo invalido"),
        (
            "/cache/store",
            r#"{"prompt":"segredo","response":"","embedding":[1,0]}"#,
        ),
        ("/cache/store", "segredo invalido"),
    ] {
        let (status, err) = call(&router, "POST", uri, body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{uri}");
        assert!(
            err["code"] == "bad_request"
                && !err["message"].as_str().unwrap_or("").contains("segredo")
        );
    }

    let b1 = metrics::render(&budget, None);
    assert!(metric(&b1, "semantic_cache_lookups_total{result=\"hit\"} ") > h0);
    assert!(metric(&b1, "semantic_cache_lookups_total{result=\"miss\"} ") > m0);
    assert!(metric(&b1, "semantic_cache_lookups_total{result=\"error\"} ") >= e0 + 5);
    assert!(
        metric(
            &b1,
            "semantic_cache_search_duration_seconds_count{index=\"hnsw\"} "
        ) >= s0 + 2
    );
    assert_eq!(
        metric(
            &b1,
            "semantic_cache_ipc_requests_total{kind=\"lookup\",outcome=\"ok\"} "
        ),
        0
    );
}

#[tokio::test]
async fn limits_overload_and_sled_restart_via_http() {
    let (tight, _) = app(10, None);
    let st = r#"{"prompt":"p1","response":"r1","embedding":[0.6,0.8]}"#;
    let (ov, ob) = call(&tight, "POST", "/cache/store", st).await;
    assert!(ov == StatusCode::SERVICE_UNAVAILABLE && ob["code"] == "overloaded");
    assert_eq!(
        call(&tight, "GET", "/cache/lookup", "").await.0,
        StatusCode::METHOD_NOT_ALLOWED
    );
    assert_eq!(
        call(&tight, "GET", "/cache/store", "").await.0,
        StatusCode::METHOD_NOT_ALLOWED
    );
    assert_eq!(call(&tight, "GET", "/health", "").await.0, StatusCode::OK);

    let cfg = Config::default();
    let b = MemoryBudget::new(&cfg.memory).unwrap();
    let c = Arc::new(ServerCache::new(&cfg, b.clone(), None).unwrap());
    let lim = HttpConfig {
        max_body_bytes: 16,
        ..Default::default()
    };
    let capped = http::with_limits(http::routes(None, b).merge(http_cache::routes(c)), &lim);
    assert_eq!(
        call(&capped, "POST", "/cache/lookup", st).await.0,
        StatusCode::PAYLOAD_TOO_LARGE
    );
    let evil = Request::post("/cache/lookup")
        .header(HOST, "evil.test")
        .body(Body::empty())
        .unwrap();
    assert_eq!(
        capped.oneshot(evil).await.unwrap().status(),
        StatusCode::FORBIDDEN
    );

    let dir = std::env::temp_dir().join(format!("semcache-http-cache-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let sled = Arc::new(
        SledStore::open(
            &dir,
            &PersistenceConfig {
                path: Some(dir.clone()),
                ..Default::default()
            },
        )
        .unwrap(),
    );
    let (r1, _) = app(4096, Some(Arc::clone(&sled)));
    assert_eq!(
        call(&r1, "POST", "/cache/store", st).await.0,
        StatusCode::OK
    );
    drop(r1);

    let (r2, _) = app(4096, Some(sled));
    assert_eq!(
        call(
            &r2,
            "POST",
            "/cache/store",
            r#"{"prompt":"p2","response":"r2","embedding":[1,0]}"#
        )
        .await
        .0,
        StatusCode::OK
    );
    assert_eq!(
        call(
            &r2,
            "POST",
            "/cache/lookup",
            r#"{"prompt":"p1","embedding":[0.6,0.8]}"#
        )
        .await
        .1["cached_response"],
        "r1"
    );
    assert_eq!(
        call(
            &r2,
            "POST",
            "/cache/lookup",
            r#"{"prompt":"p2","embedding":[1,0]}"#
        )
        .await
        .1["cached_response"],
        "r2"
    );
    assert_eq!(
        call(&r2, "GET", "/cache/entries", "").await.1["entries"]
            .as_array()
            .map(Vec::len),
        Some(2)
    );
    let _ = std::fs::remove_dir_all(&dir);
}
