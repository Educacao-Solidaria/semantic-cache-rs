//! Testes de instrumentação OpenTelemetry e propagação W3C (PR 76/100).

use axum::body::Body;
use axum::http::{header::HOST, HeaderMap, Request, StatusCode};
use semantic_cache_server::config::Config;
use semantic_cache_server::http;
use semantic_cache_server::memory::MemoryBudget;
use semantic_cache_server::otel::{
    parse_traceparent, OtelConfig, OtelTracer, TRACEPARENT_HEADER, TRACESTATE_HEADER,
};
use serde_json::json;
use tower::ServiceExt;

#[test]
fn config_and_env_validation() {
    let mut cfg = Config::from_toml(
        "[otel]\nenabled = true\nservice_name = \"cache-prod\"\nendpoint = \"http://127.0.0.1:4318/v1/traces\"\nsample_ratio = 0.5\n",
    )
    .unwrap();
    assert!(
        cfg.validate().is_ok() && cfg.otel.enabled && (cfg.otel.sample_ratio - 0.5).abs() < 1e-9
    );
    cfg.otel.sample_ratio = 1.5;
    assert!(cfg.validate().is_err());

    let loaded = Config::load_with(|k| match k {
        "SEMCACHE_OTEL_ENABLED" => Some("true".into()),
        "SEMCACHE_OTEL_SERVICE_NAME" => Some("svc-x".into()),
        "SEMCACHE_OTEL_ENDPOINT" => Some("http://localhost:4318/v1/traces".into()),
        "SEMCACHE_OTEL_SAMPLE_RATIO" => Some("0.25".into()),
        _ => None,
    })
    .unwrap();
    assert!(loaded.otel.enabled && loaded.otel.service_name == "svc-x");
    assert_eq!(
        loaded.otel.endpoint.as_deref(),
        Some("http://localhost:4318/v1/traces")
    );
}

#[test]
fn w3c_traceparent_parsing_sampling_and_redaction() {
    let tid = "4bf92f3577b34da6a3ce929d0e0e4736";
    let sid = "00f067aa0ba902b7";
    assert_eq!(
        parse_traceparent(&format!("00-{tid}-{sid}-01")),
        Some((tid.into(), sid.into(), 1))
    );
    assert!(parse_traceparent("01-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01").is_none());
    assert!(parse_traceparent("00-00000000000000000000000000000000-00f067aa0ba902b7-01").is_none());

    let tracer = OtelTracer::new(OtelConfig {
        enabled: true,
        sample_ratio: 1.0,
        ..OtelConfig::default()
    });
    let mut headers = HeaderMap::new();
    headers.insert(
        TRACEPARENT_HEADER.clone(),
        format!("00-{tid}-{sid}-01").parse().unwrap(),
    );
    let ctx = tracer.start_from_headers(&headers);
    assert_eq!(
        (ctx.trace_id.as_str(), ctx.parent_span_id.as_deref()),
        (tid, Some(sid))
    );

    tracer.record_span(
        &ctx,
        "cache.lookup",
        100,
        250,
        true,
        [
            ("cache.hit".into(), json!(true)),
            ("prompt".into(), json!("segredo-usuario")),
            ("openrouter.api_key".into(), json!("sk-123")),
            ("embedding".into(), json!([0.1, 0.2])),
        ],
    );
    let otlp = tracer.export_otlp_json();
    let s = otlp.to_string();
    assert!(!s.contains("segredo-usuario") && !s.contains("sk-123"));
    let attrs = &otlp["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["attributes"];
    assert_eq!(
        (attrs["cache.hit"].clone(), attrs["prompt"].clone()),
        (json!(true), json!("[REDACTED]"))
    );
}

#[tokio::test]
async fn http_propagates_traceparent_and_tracestate() {
    let cfg = Config::default();
    let budget = MemoryBudget::new(&cfg.memory).unwrap();
    let app = http::with_limits(http::routes(None, budget), &cfg.http);

    let tid = "4bf92f3577b34da6a3ce929d0e0e4736";
    let req = Request::get("/health")
        .header(HOST, "localhost")
        .header(
            TRACEPARENT_HEADER.clone(),
            format!("00-{tid}-00f067aa0ba902b7-01"),
        )
        .header(TRACESTATE_HEADER.clone(), "congo=t61rcWkgMzE")
        .body(Body::empty())
        .unwrap();
    let res = app.clone().oneshot(req).await.unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let tp = res
        .headers()
        .get(&TRACEPARENT_HEADER)
        .unwrap()
        .to_str()
        .unwrap();
    assert_eq!(parse_traceparent(tp).unwrap().0, tid);
    assert_eq!(
        res.headers()
            .get(&TRACESTATE_HEADER)
            .unwrap()
            .to_str()
            .unwrap(),
        "congo=t61rcWkgMzE"
    );

    let root_req = Request::get("/health")
        .header(HOST, "localhost")
        .body(Body::empty())
        .unwrap();
    let reply = app.oneshot(root_req).await.unwrap();
    assert!(parse_traceparent(
        reply
            .headers()
            .get(&TRACEPARENT_HEADER)
            .unwrap()
            .to_str()
            .unwrap()
    )
    .is_some());
}
