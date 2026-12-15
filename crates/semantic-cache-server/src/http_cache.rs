//! Rotas HTTP REST JSON de consulta (`POST /cache/lookup`) e gravação
//! (`POST /cache/store`) respaldadas por [`ServerCache`].

use std::fmt::Write as _;
use std::sync::Arc;
use std::time::Duration;

use axum::body::Bytes;
use axum::extract::{Query, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use semantic_cache_ipc::frame::code;
use semantic_cache_ipc::metrics::{self as ipc_metrics, Lookup};
use serde::Deserialize;
use serde_json::json;

use crate::dispatch::{IpcErr, LookupReq, ServerCache, StoreReq};

/// Rotas `POST /cache/lookup`, `POST /cache/store`, `GET /admin/indexes` e `GET /events`.
pub fn routes(cache: Arc<ServerCache>) -> Router {
    Router::new()
        .route("/cache/lookup", post(lookup))
        .route("/cache/store", post(store))
        .route("/admin/indexes", get(indexes))
        .route("/events", get(events))
        .route("/metrics/semantic", get(semantic_stats))
        .route("/admin/feedback", post(feedback))
        .route("/admin/calibration", get(calibration))
        .with_state(cache)
}

async fn semantic_stats() -> Response {
    Json(crate::semantic_metrics::snapshot()).into_response()
}

async fn calibration(State(cache): State<Arc<ServerCache>>) -> Response {
    Json(cache.calibrator().snapshot()).into_response()
}

async fn feedback(State(cache): State<Arc<ServerCache>>, body: Bytes) -> Response {
    let Ok(ev) = serde_json::from_slice::<crate::auto_calibrate::FeedbackEvent>(&body) else {
        return api_err(&IpcErr(code::BAD_REQUEST, "feedback JSON inválido".into()));
    };
    match cache.calibrator().record_feedback(ev) {
        Ok(snap) => (StatusCode::OK, Json(snap)).into_response(),
        Err(msg) => api_err(&IpcErr(code::BAD_REQUEST, msg.into())),
    }
}

#[derive(Debug, Deserialize)]
struct EventsQuery {
    since: Option<u64>,
    limit: Option<usize>,
    wait_ms: Option<u64>,
    format: Option<String>,
}

async fn events(State(cache): State<Arc<ServerCache>>, Query(q): Query<EventsQuery>) -> Response {
    let since = q.since.unwrap_or(0);
    let limit = q.limit.unwrap_or(100).min(1000);
    let wait = Duration::from_millis(q.wait_ms.unwrap_or(0).min(2000));
    let list = cache.event_bus().poll(since, limit, wait).await;
    match q.format.as_deref() {
        Some("ndjson") => {
            let mut body = String::new();
            for ev in &list {
                if let Ok(line) = serde_json::to_string(ev) {
                    let _ = writeln!(body, "{line}");
                }
            }
            ([(header::CONTENT_TYPE, "application/x-ndjson")], body).into_response()
        }
        Some("sse") => {
            let mut body = String::new();
            for ev in &list {
                if let Ok(line) = serde_json::to_string(ev) {
                    let _ = write!(body, "id: {}\nevent: cache\ndata: {line}\n\n", ev.seq);
                }
            }
            ([(header::CONTENT_TYPE, "text/event-stream")], body).into_response()
        }
        _ => Json(json!({ "events": list })).into_response(),
    }
}

/// Só leitura: os índices por dimensão e os contadores (CLI `admin indexes`).
async fn indexes(State(cache): State<Arc<ServerCache>>) -> Response {
    match tokio::task::spawn_blocking(move || cache.admin_snapshot()).await {
        Ok(snapshot) => Json(snapshot).into_response(),
        Err(_) => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
    }
}

async fn lookup(State(cache): State<Arc<ServerCache>>, body: Bytes) -> Response {
    let Ok(req) = serde_json::from_slice::<LookupReq>(&body) else {
        ipc_metrics::lookup(Lookup::Error);
        return api_err(&IpcErr(code::BAD_REQUEST, "LOOKUP_REQ ilegível".into()));
    };
    match tokio::task::spawn_blocking(move || cache.lookup(req)).await {
        Ok(Ok(reply)) => (StatusCode::OK, Json(reply)).into_response(),
        Ok(Err(err)) => api_err(&err),
        Err(_) => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
    }
}

async fn store(State(cache): State<Arc<ServerCache>>, body: Bytes) -> Response {
    let Ok(req) = serde_json::from_slice::<StoreReq>(&body) else {
        return api_err(&IpcErr(code::BAD_REQUEST, "STORE_REQ ilegível".into()));
    };
    match tokio::task::spawn_blocking(move || cache.store(req)).await {
        Ok(Ok(())) => (StatusCode::OK, Json(json!({ "stored": true }))).into_response(),
        Ok(Err(err)) => api_err(&err),
        Err(_) => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
    }
}

fn api_err(err: &IpcErr) -> Response {
    let status = match err.0 {
        code::BAD_REQUEST => StatusCode::BAD_REQUEST,
        code::OVERLOADED => StatusCode::SERVICE_UNAVAILABLE,
        _ => StatusCode::INTERNAL_SERVER_ERROR,
    };
    (status, Json(json!({ "code": err.0, "message": err.1 }))).into_response()
}

#[cfg(test)]
mod tests {
    use axum::body::{to_bytes, Body};
    use axum::http::Request;
    use serde_json::Value;
    use tower::ServiceExt;

    use super::*;
    use crate::config::Config;
    use crate::memory::MemoryBudget;

    #[tokio::test]
    async fn api_err_maps_status_and_rejects_malformed_store_without_echo() {
        for (c, expected) in [
            (code::BAD_REQUEST, StatusCode::BAD_REQUEST),
            (code::OVERLOADED, StatusCode::SERVICE_UNAVAILABLE),
            (code::INTERNAL, StatusCode::INTERNAL_SERVER_ERROR),
        ] {
            let res = api_err(&IpcErr(c, "msg".into()));
            assert_eq!(res.status(), expected);
        }
        let cfg = Config::default();
        let budget = MemoryBudget::new(&cfg.memory).unwrap();
        let app = routes(Arc::new(ServerCache::new(&cfg, budget, None).unwrap()));
        let req = Request::post("/cache/store")
            .body(Body::from("segredo invalido"))
            .unwrap();
        let res = app.oneshot(req).await.unwrap();
        assert_eq!(res.status(), StatusCode::BAD_REQUEST);
        let bytes = to_bytes(res.into_body(), usize::MAX).await.unwrap();
        let val: Value = serde_json::from_slice(&bytes).unwrap();
        assert!(
            val["code"] == "bad_request" && !val["message"].as_str().unwrap().contains("segredo")
        );
    }
}
