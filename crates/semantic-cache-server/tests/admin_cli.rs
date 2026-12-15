//! CLI administrativa (PR 68/100): `admin indexes|stats|health` contra a API
//! HTTP de depuração de verdade, numa porta TCP efêmera do loopback.

use std::net::SocketAddr;
use std::process::Command as Process;
use std::sync::Arc;

use axum::body::Body;
use axum::http::{header::HOST, Request, StatusCode};
use axum::Router;
use semantic_cache_server::admin::{execute, get, parse_args};
use semantic_cache_server::config::Config;
use semantic_cache_server::dispatch::ServerCache;
use semantic_cache_server::memory::MemoryBudget;
use semantic_cache_server::multi_dim::EmbeddingConfig;
use semantic_cache_server::{http, http_cache};
use serde_json::{json, Value};
use tower::ServiceExt;

/// O app como o `main` monta (sem persistência), já com os limites.
fn app(dims: &[usize]) -> Router {
    let cfg = Config {
        embedding: EmbeddingConfig {
            dimensions: dims.to_vec(),
        },
        ..Config::default()
    };
    let budget = MemoryBudget::new(&cfg.memory).unwrap();
    let cache = Arc::new(ServerCache::new(&cfg, budget.clone(), None).unwrap());
    let routes = http::routes(None, budget).merge(http_cache::routes(cache));
    http::with_limits(routes, &cfg.http)
}

async fn serve(app: Router) -> SocketAddr {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    addr
}

async fn post(app: &Router, uri: &str, body: &Value) -> StatusCode {
    let request = Request::post(uri)
        .header(HOST, "localhost")
        .body(Body::from(body.to_string()))
        .unwrap();
    app.clone().oneshot(request).await.unwrap().status()
}

async fn run(addr: SocketAddr, line: &str) -> Result<String, String> {
    let inv = parse_args(line.split_whitespace().map(str::to_owned)).unwrap();
    execute(&inv, addr).await
}

#[tokio::test]
async fn indexes_lists_one_index_per_dimension_with_counters() {
    let app = app(&[384, 768, 1536, 3072]);
    for (dim, seed, prompt) in [(384, 1.0, "a"), (384, 50.0, "b"), (768, 1.0, "c")] {
        let store = json!({"prompt": prompt, "response": "r", "embedding": vec![seed; dim]});
        assert_eq!(post(&app, "/cache/store", &store).await, StatusCode::OK);
    }
    let lookup = json!({"prompt": "", "embedding": vec![1.0; 768]});
    assert_eq!(post(&app, "/cache/lookup", &lookup).await, StatusCode::OK);
    let addr = serve(app).await;

    let snap = get(addr, "/admin/indexes").await.unwrap();
    let expected = json!({
        "mode": "multi", "allowed_dimensions": [384, 768, 1536, 3072],
        "indexes": [{"dimension": 384, "entries": 2}, {"dimension": 768, "entries": 1}],
        "total_entries": 3, "hit_count": 1, "miss_count": 0, "hit_ratio": 1.0,
    });
    assert_eq!(snap, expected);
    let text = run(addr, "indexes").await.unwrap();
    assert!(text.starts_with("modo: várias dimensões (aceitas: 384, 768, 1536, 3072)"));
    assert!(text.contains("entradas: 3 | hits: 1 | misses: 0 | hit ratio: 100.0%"));
    assert!(text.ends_with(" DIMENSÃO   ENTRADAS\n      384          2\n      768          1\n"));
    let raw: Value = serde_json::from_str(&run(addr, "indexes --json").await.unwrap()).unwrap();
    assert_eq!(raw, snap);
}

#[tokio::test]
async fn single_mode_stats_health_and_errors() {
    let addr = serve(app(&[])).await;
    let text = run(addr, "indexes").await.unwrap();
    assert_eq!(
        text,
        "modo: dimensão única\nentradas: 0 | hits: 0 | misses: 0 | hit ratio: 0.0%\n(nenhum índice ainda)\n"
    );
    let stats = run(addr, "stats").await.unwrap();
    assert!(
        stats.contains("store_entries: -\n") && stats.contains("uptime_secs: "),
        "{stats}"
    );
    let health = run(addr, "health").await.unwrap();
    assert!(health.starts_with("status: ok\nversion: "), "{health}");
    assert!(get(addr, "/nada")
        .await
        .unwrap_err()
        .starts_with("HTTP 404"));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let closed = listener.local_addr().unwrap();
    drop(listener);
    let err = run(closed, "health").await.unwrap_err();
    assert!(err.contains("[http] enabled"), "{err}");
}

#[tokio::test(flavor = "multi_thread")]
async fn binary_exit_codes() {
    let addr = serve(app(&[384])).await;
    let bin = env!("CARGO_BIN_EXE_semantic-cache-server");
    let out = tokio::task::spawn_blocking(move || {
        let ok = Process::new(bin)
            .args(["admin", "indexes", "--addr", &addr.to_string()])
            .output();
        let usage = Process::new(bin).args(["admin", "apagar"]).output();
        (ok.unwrap(), usage.unwrap())
    })
    .await
    .unwrap();
    let (ok, usage) = out;
    assert_eq!(ok.status.code(), Some(0));
    let stdout = String::from_utf8(ok.stdout).unwrap();
    assert!(
        stdout.starts_with("modo: várias dimensões (aceitas: 384)"),
        "{stdout}"
    );
    assert_eq!(usage.status.code(), Some(2));
    let stderr = String::from_utf8(usage.stderr).unwrap();
    assert!(stderr.contains("comando desconhecido: apagar") && stderr.contains("uso:"));
}
