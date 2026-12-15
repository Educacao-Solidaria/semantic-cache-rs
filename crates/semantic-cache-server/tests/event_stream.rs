//! Testes de integração do fluxo de eventos de cache hit/miss/store/fallback (PR 72/100).

use std::sync::Arc;

use axum::body::{to_bytes, Body};
use axum::http::{header::CONTENT_TYPE, Request, StatusCode};
use semantic_cache_server::config::Config;
use semantic_cache_server::dispatch::ServerCache;
use semantic_cache_server::event_stream::{CacheEvent, EventKind, StreamItem};
use semantic_cache_server::http_cache;
use semantic_cache_server::memory::MemoryBudget;
use serde_json::{json, Value};
use tower::ServiceExt;

fn setup() -> (Arc<ServerCache>, axum::Router) {
    let mut cfg = Config::default();
    cfg.fallback.enabled = true;
    cfg.fallback.max_inflight = 1;
    let budget = MemoryBudget::new(&cfg.memory).unwrap();
    let cache = Arc::new(ServerCache::new(&cfg, budget, None).unwrap());
    let app = http_cache::routes(Arc::clone(&cache));
    (cache, app)
}

async fn post_json(app: &axum::Router, uri: &str, body: Value) -> StatusCode {
    let req = Request::post(uri)
        .body(Body::from(body.to_string()))
        .unwrap();
    app.clone().oneshot(req).await.unwrap().status()
}

async fn get_body(app: &axum::Router, uri: &str) -> (StatusCode, String, String) {
    let res = app
        .clone()
        .oneshot(Request::get(uri).body(Body::empty()).unwrap())
        .await
        .unwrap();
    let st = res.status();
    let ct = res
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_owned();
    let bytes = to_bytes(res.into_body(), usize::MAX).await.unwrap();
    (st, ct, String::from_utf8(bytes.to_vec()).unwrap())
}

#[tokio::test]
async fn emits_store_hit_miss_fallback_without_leaking_user_data() {
    let (cache, app) = setup();
    let mut sub = cache.subscribe_events();

    let secret_prompt = "segredo-do-usuario-123";
    let secret_resp = "resposta-confidencial-456";
    assert_eq!(post_json(&app, "/cache/store", json!({"prompt": secret_prompt, "response": secret_resp, "embedding": [1.0, 0.0, 0.0, 0.0]})).await, StatusCode::OK);
    assert_eq!(
        post_json(
            &app,
            "/cache/lookup",
            json!({"prompt": secret_prompt, "embedding": [1.0, 0.0, 0.0, 0.0]})
        )
        .await,
        StatusCode::OK
    );
    assert_eq!(
        post_json(
            &app,
            "/cache/lookup",
            json!({"prompt": "outro", "embedding": [1.0, 0.0, 0.0, 0.0]})
        )
        .await,
        StatusCode::OK
    );
    assert_eq!(
        post_json(
            &app,
            "/cache/lookup",
            json!({"prompt": "miss", "embedding": [0.0, 1.0, 0.0, 0.0]})
        )
        .await,
        StatusCode::OK
    );

    let _slot = cache.fallback().try_enter().unwrap();
    let sat = cache
        .lookup_on_demand("sat".into(), Some(vec![0.0, 1.0, 0.0, 0.0]), None)
        .await
        .unwrap();
    assert!(!sat.hit);

    let mut kinds = Vec::new();
    for _ in 0..5 {
        match sub.recv().await {
            Some(StreamItem::Event(ev)) => {
                kinds.push((ev.kind, ev.source.unwrap_or_default().into_owned()));
            }
            other => panic!("esperado evento, veio {other:?}"),
        }
    }
    assert_eq!(
        kinds,
        vec![
            (EventKind::Store, "store".into()),
            (EventKind::Hit, "bypass".into()),
            (EventKind::Hit, "hnsw".into()),
            (EventKind::Miss, "hnsw".into()),
            (EventKind::Fallback, "fallback".into()),
        ]
    );

    let (st, ct, ndjson) = get_body(&app, "/events?format=ndjson&since=1").await;
    assert_eq!((st, ct.as_str()), (StatusCode::OK, "application/x-ndjson"));
    assert!(!ndjson.contains(secret_prompt) && !ndjson.contains(secret_resp));
    let parsed: Vec<CacheEvent> = ndjson
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(
        parsed.iter().map(|e| e.seq).collect::<Vec<_>>(),
        vec![2, 3, 4, 5]
    );

    let (st, ct, sse) = get_body(&app, "/events?format=sse&limit=2").await;
    assert_eq!((st, ct.as_str()), (StatusCode::OK, "text/event-stream"));
    assert!(sse.contains("event: cache\ndata: ") && sse.matches("id: ").count() == 2);
}

#[tokio::test]
async fn poll_wakes_on_new_event() {
    let (_cache, app) = setup();
    let app2 = app.clone();
    tokio::spawn(async move {
        tokio::time::sleep(std::time::Duration::from_millis(30)).await;
        let _ = post_json(
            &app2,
            "/cache/lookup",
            json!({"prompt": "miss", "embedding": [1.0, 0.0]}),
        )
        .await;
    });
    let (st, _, body) = get_body(&app, "/events?since=0&wait_ms=500").await;
    assert_eq!(st, StatusCode::OK);
    let val: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(val["events"].as_array().unwrap().len(), 1);
}
