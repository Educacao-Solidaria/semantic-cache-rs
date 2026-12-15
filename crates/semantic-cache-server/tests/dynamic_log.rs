//! Testes de controle dinâmico de nível de log sem reiniciar o daemon (PR 84/100).

use std::io::Write;
use std::sync::{Arc, Mutex};

use axum::body::{to_bytes, Body};
use axum::http::{header::HOST, Method, Request, StatusCode};
use semantic_cache_server::config::{HttpConfig, LogConfig, LogFormat};
use semantic_cache_server::http;
use semantic_cache_server::logging::{self, LoggingError};
use serde_json::{json, Value};
use tower::ServiceExt;
use tracing::{debug, info};

#[derive(Clone, Default)]
struct Capture(Arc<Mutex<Vec<u8>>>);

impl Write for Capture {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().write(buf)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Capture {
    fn lines(&self) -> Vec<Value> {
        let bytes = self.0.lock().unwrap();
        std::str::from_utf8(&bytes)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }
}

#[test]
fn reloads_log_level_at_runtime_and_rejects_invalid_directives() {
    let out = Capture::default();
    let cfg = LogConfig {
        level: "info".into(),
        format: LogFormat::Json,
    };
    let (sub, handle) = logging::subscriber_with_handle(&cfg, {
        let out = out.clone();
        move || out.clone()
    })
    .unwrap();

    tracing::subscriber::with_default(sub, || {
        debug!("oculto-inicial");
        info!("visivel-1");
        handle.set_level("debug").unwrap();
        assert_eq!(handle.current(), "debug");
        debug!("visivel-debug");
        assert!(matches!(
            handle.set_level("info,=[bad"),
            Err(LoggingError::Filter(_))
        ));
        assert!(matches!(
            handle.set_level("   "),
            Err(LoggingError::InvalidDirective)
        ));
        assert_eq!(handle.current(), "debug");
        handle.set_level("info").unwrap();
        debug!("oculto-final");
    });

    let msgs: Vec<_> = out
        .lines()
        .into_iter()
        .map(|v| v["message"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(msgs, vec!["visivel-1", "visivel-debug"]);
}

#[tokio::test]
async fn http_admin_log_level_endpoints_update_and_enforce_loopback() {
    let cfg = LogConfig {
        level: "info".into(),
        format: LogFormat::Json,
    };
    let (_sub, handle) = logging::subscriber_with_handle(&cfg, std::io::sink).unwrap();
    let app = http::with_limits(http::log_routes(handle), &HttpConfig::default());

    let get_req = Request::get("/admin/log-level")
        .header(HOST, "localhost")
        .body(Body::empty())
        .unwrap();
    let get_res = app.clone().oneshot(get_req).await.unwrap();
    assert_eq!(get_res.status(), StatusCode::OK);
    let body: Value =
        serde_json::from_slice(&to_bytes(get_res.into_body(), usize::MAX).await.unwrap()).unwrap();
    assert_eq!(body["level"], "info");

    let put_req = Request::builder()
        .method(Method::PUT)
        .uri("/admin/log-level")
        .header(HOST, "localhost")
        .body(Body::from(
            json!({"level": "debug,semantic_cache_server=trace"}).to_string(),
        ))
        .unwrap();
    let put_reply = app.clone().oneshot(put_req).await.unwrap();
    assert_eq!(put_reply.status(), StatusCode::OK);
    let body2: Value =
        serde_json::from_slice(&to_bytes(put_reply.into_body(), usize::MAX).await.unwrap())
            .unwrap();
    assert_eq!(body2["level"], "debug,semantic_cache_server=trace");

    let bad_req = Request::builder()
        .method(Method::PUT)
        .uri("/admin/log-level")
        .header(HOST, "localhost")
        .body(Body::from(json!({"level": "=[invalid"}).to_string()))
        .unwrap();
    assert_eq!(
        app.clone().oneshot(bad_req).await.unwrap().status(),
        StatusCode::BAD_REQUEST
    );

    let remote_req = Request::get("/admin/log-level")
        .header(HOST, "evil.example")
        .body(Body::empty())
        .unwrap();
    assert_eq!(
        app.oneshot(remote_req).await.unwrap().status(),
        StatusCode::FORBIDDEN
    );
}
