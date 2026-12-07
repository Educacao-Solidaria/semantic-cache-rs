//! Testes unitários e de integração do limiar semântico adaptativo.

use std::collections::HashMap;
use std::sync::Arc;

use axum::body::{to_bytes, Body};
use axum::http::{header::HOST, Request, StatusCode};
use semantic_cache_rs::TokenMeter;
use semantic_cache_rs::WhitespaceMeter;
use semantic_cache_server::adaptive_threshold::{
    AdaptiveCurve, AdaptiveThreshold, AdaptiveThresholdConfig, PromptTokenMeter,
};
use semantic_cache_server::config::{Config, ConfigError, HttpConfig};
use semantic_cache_server::dispatch::ServerCache;
use semantic_cache_server::memory::MemoryBudget;
use semantic_cache_server::{http, http_cache, mcp_stdio};
use serde_json::Value;
use tower::ServiceExt;

fn server(adaptive: AdaptiveThresholdConfig) -> Arc<ServerCache> {
    let mut cfg = Config::default();
    cfg.memory.max_bytes = 16_384;
    cfg.similarity.adaptive = adaptive;
    let budget = MemoryBudget::new(&cfg.memory).unwrap();
    let cache = Arc::new(ServerCache::new(&cfg, budget.clone(), None).unwrap());
    assert!(budget.set_evictor(&cache));
    cache
}

async fn http_lookup(cache: &Arc<ServerCache>, body: &str) -> (StatusCode, Value) {
    let app = http::with_limits(
        http_cache::routes(Arc::clone(cache)),
        &HttpConfig::default(),
    );
    let req = Request::post("/cache/lookup")
        .header(HOST, "localhost")
        .body(Body::from(body.to_owned()))
        .unwrap();
    let res = app.oneshot(req).await.unwrap();
    let status = res.status();
    let raw = to_bytes(res.into_body(), usize::MAX).await.unwrap();
    (status, serde_json::from_slice(&raw).unwrap())
}

#[test]
fn curves_are_monotonic_clamped_and_support_pluggable_meters() {
    for curve in [
        AdaptiveCurve::Linear,
        AdaptiveCurve::Logarithmic,
        AdaptiveCurve::Exponential,
    ] {
        let cfg = AdaptiveThresholdConfig {
            enabled: true,
            min_threshold: 0.85,
            max_threshold: 0.98,
            short_tokens: 4,
            long_tokens: 64,
            curve,
            apply_floor: false,
        };
        let th = AdaptiveThreshold::new(cfg).unwrap();
        assert_eq!(th.for_tokens(0), 0.98);
        assert_eq!(th.for_tokens(4), 0.98);
        assert_eq!(th.for_tokens(64), 0.85);
        assert_eq!(th.for_tokens(200), 0.85);
        let mut prev = th.for_tokens(0);
        for t in 1..=80 {
            let cur = th.for_tokens(t);
            assert!(cur.is_finite() && (0.85..=0.98).contains(&cur));
            assert!(
                cur <= prev,
                "{curve:?} non-monotonic at {t}: {cur} > {prev}"
            );
            prev = cur;
        }
        assert!(th.for_tokens(16) < 0.98 && th.for_tokens(16) > 0.85);
    }

    assert_eq!(PromptTokenMeter.count_tokens(""), 0);
    assert_eq!(PromptTokenMeter.count_tokens("   \t\n "), 0);
    assert_eq!(PromptTokenMeter.count_tokens("oi"), 1);
    assert_eq!(PromptTokenMeter.count_tokens("olá ≠ mundo"), 3);
    assert_eq!(PromptTokenMeter.count_tokens(&"a".repeat(40)), 10);

    let th = AdaptiveThreshold::new(AdaptiveThresholdConfig {
        enabled: true,
        ..Default::default()
    })
    .unwrap();
    let short = th.for_prompt_with("a b", &WhitespaceMeter);
    let long = th.for_prompt_with("a b", &|_: &str| 64usize);
    assert_eq!((short, long), (0.98, 0.85));
}

#[test]
fn config_parses_toml_and_env_and_validates_bounds() {
    let toml = "[similarity]\nmin_score = 0.90\n[similarity.adaptive]\nenabled = true\nmin_threshold = 0.82\nmax_threshold = 0.97\nshort_tokens = 3\nlong_tokens = 48\ncurve = \"exponential\"\napply_floor = true\n";
    let parsed = Config::from_toml(toml).unwrap();
    parsed.validate().unwrap();
    let ad = parsed.similarity.adaptive;
    assert!(ad.enabled && ad.apply_floor && ad.curve == AdaptiveCurve::Exponential);
    assert_eq!((ad.short_tokens, ad.long_tokens), (3, 48));

    let pairs: HashMap<&str, &str> = [
        ("SEMCACHE_ADAPTIVE_ENABLED", "true"),
        ("SEMCACHE_ADAPTIVE_MIN_THRESHOLD", "0.80"),
        ("SEMCACHE_ADAPTIVE_MAX_THRESHOLD", "0.96"),
        ("SEMCACHE_ADAPTIVE_SHORT_TOKENS", "2"),
        ("SEMCACHE_ADAPTIVE_LONG_TOKENS", "32"),
        ("SEMCACHE_ADAPTIVE_CURVE", "linear"),
        ("SEMCACHE_ADAPTIVE_APPLY_FLOOR", "true"),
    ]
    .into_iter()
    .collect();
    let cfg = Config::load_with(|k| pairs.get(k).map(|v| (*v).to_owned())).unwrap();
    assert!(
        cfg.similarity.adaptive.enabled && cfg.similarity.adaptive.curve == AdaptiveCurve::Linear
    );

    for bad in [
        AdaptiveThresholdConfig {
            min_threshold: 0.0,
            ..Default::default()
        },
        AdaptiveThresholdConfig {
            max_threshold: 1.1,
            ..Default::default()
        },
        AdaptiveThresholdConfig {
            min_threshold: f32::NAN,
            ..Default::default()
        },
        AdaptiveThresholdConfig {
            min_threshold: 0.95,
            max_threshold: 0.90,
            ..Default::default()
        },
        AdaptiveThresholdConfig {
            short_tokens: 10,
            long_tokens: 10,
            ..Default::default()
        },
    ] {
        assert!(bad.validate().is_err());
    }
    let bad_env = Config::load_with(|k| (k == "SEMCACHE_ADAPTIVE_CURVE").then(|| "cubic".into()));
    assert!(matches!(bad_env, Err(ConfigError::Env { .. })));
}

#[tokio::test]
async fn server_cache_applies_adaptive_threshold_while_preserving_explicit_contract() {
    let store_body = r#"{"prompt":"texto base armazenado","response":"ok","embedding":[1.0,0.0]}"#;
    let near_cos = format!("[0.94,{}]", (1.0_f32 - 0.94_f32 * 0.94_f32).sqrt());
    let long_prompt = "palavra ".repeat(70);

    // 1) Padrão (desligado): prompt curto sem threshold usa min_score = 0.92 -> 0.94 acerta.
    let off = server(AdaptiveThresholdConfig::default());
    let app = http::with_limits(http_cache::routes(Arc::clone(&off)), &HttpConfig::default());
    let st = Request::post("/cache/store")
        .header(HOST, "localhost")
        .body(Body::from(store_body))
        .unwrap();
    assert_eq!(app.oneshot(st).await.unwrap().status(), StatusCode::OK);
    let (_, res) = http_lookup(
        &off,
        &format!(r#"{{"prompt":"oi","embedding":{near_cos}}}"#),
    )
    .await;
    assert_eq!(res["hit"], true);

    // 2) Adaptativo ligado (apply_floor = false): curto (0.98) erra em 0.94; longo (0.85) acerta; explícito 0.90 acerta.
    let on = server(AdaptiveThresholdConfig {
        enabled: true,
        ..Default::default()
    });
    let app_on = http::with_limits(http_cache::routes(Arc::clone(&on)), &HttpConfig::default());
    let st2 = Request::post("/cache/store")
        .header(HOST, "localhost")
        .body(Body::from(store_body))
        .unwrap();
    assert_eq!(app_on.oneshot(st2).await.unwrap().status(), StatusCode::OK);

    let (_, short_miss) =
        http_lookup(&on, &format!(r#"{{"prompt":"oi","embedding":{near_cos}}}"#)).await;
    assert_eq!(short_miss["hit"], false);
    let (_, long_hit) = http_lookup(
        &on,
        &format!(r#"{{"prompt":"{long_prompt}","embedding":{near_cos}}}"#),
    )
    .await;
    assert_eq!(
        (&long_hit["hit"], &long_hit["cached_response"]),
        (&Value::Bool(true), &Value::from("ok"))
    );
    let (_, explicit_hit) = http_lookup(
        &on,
        &format!(r#"{{"prompt":"p","embedding":{near_cos},"threshold":0.90}}"#),
    )
    .await;
    assert_eq!(explicit_hit["hit"], true);
    let (bad_code, _) = http_lookup(
        &on,
        &format!(r#"{{"prompt":"p","embedding":{near_cos},"threshold":1.5}}"#),
    )
    .await;
    assert_eq!(bad_code, StatusCode::BAD_REQUEST);

    // 3) Com apply_floor = true e MCP: threshold explícito 0.90 é elevado ao piso adaptativo no prompt curto.
    let floor = server(AdaptiveThresholdConfig {
        enabled: true,
        apply_floor: true,
        ..Default::default()
    });
    let q_st = format!(
        r#"{{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{{"name":"semantic_cache_store","arguments":{store_body}}}}}"#
    );
    assert_eq!(
        mcp_stdio::handle(&floor, q_st.as_bytes()).await.unwrap()["result"]["isError"],
        false
    );
    let q_short = format!(
        r#"{{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{{"name":"semantic_cache_lookup","arguments":{{"prompt":"oi","embedding":{near_cos},"threshold":0.90}}}}}}"#
    );
    assert_eq!(
        mcp_stdio::handle(&floor, q_short.as_bytes()).await.unwrap()["result"]["structuredContent"]
            ["hit"],
        false
    );
    let q_long = format!(
        r#"{{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{{"name":"semantic_cache_lookup","arguments":{{"prompt":"{long_prompt}","embedding":{near_cos},"threshold":0.90}}}}}}"#
    );
    assert_eq!(
        mcp_stdio::handle(&floor, q_long.as_bytes()).await.unwrap()["result"]["structuredContent"]
            ["hit"],
        true
    );
}
