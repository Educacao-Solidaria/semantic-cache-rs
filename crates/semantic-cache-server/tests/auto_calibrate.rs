//! Testes do auto-calibrador de threshold por feedback (PR 86/100).

use std::sync::Arc;

use axum::body::{to_bytes, Body};
use axum::http::{header::HOST, Request, StatusCode};
use semantic_cache_server::auto_calibrate::{AutoCalibrator, CalibratorConfig, FeedbackEvent};
use semantic_cache_server::config::Config;
use semantic_cache_server::dispatch::ServerCache;
use semantic_cache_server::memory::MemoryBudget;
use semantic_cache_server::{http, http_cache};
use serde_json::{json, Value};
use tower::ServiceExt;

#[test]
fn calibrates_with_min_samples_hysteresis_and_bounds() {
    let cfg = CalibratorConfig {
        min_threshold: 0.80,
        max_threshold: 0.96,
        window_size: 10,
        min_samples: 4,
        step_size: 0.02,
        target_negative_rate: 0.20,
        hysteresis: 0.10,
    };
    let cal = AutoCalibrator::new(cfg, 0.90).unwrap();

    // Abaixo de min_samples (4): não ajusta mesmo com feedbacks negativos.
    for _ in 0..3 {
        let s = cal
            .record_feedback(FeedbackEvent {
                positive: false,
                score: 0.88,
            })
            .unwrap();
        assert!((s.current_threshold - 0.90).abs() < 1e-6);
        assert_eq!(s.adjustments, 0);
    }

    // 4ª amostra negativa (rate = 1.0 > 0.30): sobe +0.02 -> 0.92.
    let up = cal
        .record_feedback(FeedbackEvent {
            positive: false,
            score: 0.88,
        })
        .unwrap();
    assert!((up.current_threshold - 0.92).abs() < 1e-6 && up.adjustments == 1);

    // Enche janela com positivos (rate < 0.10): desce e respeita min_threshold (0.80).
    for _ in 0..20 {
        let _ = cal
            .record_feedback(FeedbackEvent {
                positive: true,
                score: 0.95,
            })
            .unwrap();
    }
    assert!((cal.current_threshold() - 0.80).abs() < 1e-6);

    // Banda de histerese (2 negativos em 10 -> rate = 0.20 == target): não oscila.
    let stable = AutoCalibrator::new(cfg, 0.90).unwrap();
    for i in 0..10 {
        let _ = stable
            .record_feedback(FeedbackEvent {
                positive: i >= 2,
                score: 0.91,
            })
            .unwrap();
    }
    assert!((stable.snapshot().negative_rate - 0.20).abs() < 1e-6);
}

#[tokio::test]
async fn http_feedback_and_calibration_endpoints_validate_and_enforce_loopback() {
    let cfg = Config::default();
    let budget = MemoryBudget::new(&cfg.memory).unwrap();
    let cache = Arc::new(ServerCache::new(&cfg, budget.clone(), None).unwrap());
    let app = http::with_limits(
        http::routes(None, budget).merge(http_cache::routes(cache)),
        &cfg.http,
    );

    let post_req = Request::post("/admin/feedback")
        .header(HOST, "localhost")
        .body(Body::from(
            json!({"positive": true, "score": 0.94}).to_string(),
        ))
        .unwrap();
    let post_reply = app.clone().oneshot(post_req).await.unwrap();
    assert_eq!(post_reply.status(), StatusCode::OK);
    let snap: Value =
        serde_json::from_slice(&to_bytes(post_reply.into_body(), usize::MAX).await.unwrap())
            .unwrap();
    assert_eq!(snap["sample_count"], 1);

    let bad_req = Request::post("/admin/feedback")
        .header(HOST, "localhost")
        .body(Body::from(
            json!({"positive": false, "score": 1.5}).to_string(),
        ))
        .unwrap();
    assert_eq!(
        app.clone().oneshot(bad_req).await.unwrap().status(),
        StatusCode::BAD_REQUEST
    );

    let get_req = Request::get("/admin/calibration")
        .header(HOST, "localhost")
        .body(Body::empty())
        .unwrap();
    let get_reply = app.clone().oneshot(get_req).await.unwrap();
    assert_eq!(get_reply.status(), StatusCode::OK);

    let remote_req = Request::get("/admin/calibration")
        .header(HOST, "evil.example")
        .body(Body::empty())
        .unwrap();
    assert_eq!(
        app.oneshot(remote_req).await.unwrap().status(),
        StatusCode::FORBIDDEN
    );
}
