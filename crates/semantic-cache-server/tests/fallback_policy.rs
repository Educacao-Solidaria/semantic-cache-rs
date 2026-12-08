//! Política de fallback gracioso (PR 64/100): sob sobrecarga, o LOOKUP volta
//! como MISS transparente pelo IPC v1, sem `ERROR` para o gateway.

use std::{io, sync::Arc, time::Duration};

use semantic_cache_ipc::frame::{encode, kind, read_frame};
use semantic_cache_ipc::server::{serve, Listener};
use semantic_cache_server::config::Config;
use semantic_cache_server::dispatch::{Dispatcher, ServerCache};
use semantic_cache_server::fallback::{FallbackConfig, Reason};
use semantic_cache_server::memory::MemoryBudget;
use semantic_cache_server::openrouter_client::OpenRouterConfig;
use serde_json::Value;
use tokio::io::{duplex, AsyncReadExt, AsyncWriteExt, DuplexStream};
use tokio::net::TcpListener;

struct One(Option<DuplexStream>);

impl Listener for One {
    type Conn = DuplexStream;
    async fn accept(&mut self) -> io::Result<DuplexStream> {
        match self.0.take() {
            Some(c) => Ok(c),
            None => std::future::pending().await,
        }
    }
}

fn fb_cfg(enabled: bool, max_inflight: usize, lookup_budget_ms: u64) -> Config {
    let fallback = FallbackConfig {
        enabled,
        max_inflight,
        lookup_budget_ms,
    };
    Config {
        fallback,
        ..Config::default()
    }
}

fn cache(cfg: &Config) -> Arc<ServerCache> {
    let budget = MemoryBudget::new(&cfg.memory).unwrap();
    let c = Arc::new(ServerCache::new(cfg, budget.clone(), None).unwrap());
    assert!(budget.set_evictor(&c));
    c
}

/// Manda os pedidos numa conexão e lê `count` frames de volta.
async fn run(c: &Arc<ServerCache>, reqs: &[(u8, &str)], count: usize) -> Vec<(u8, Value)> {
    let (mut cli, side) = duplex(1 << 16);
    let (tx, rx) = tokio::sync::oneshot::channel();
    let lim = Config::default().ipc.limits();
    let srv = tokio::spawn(serve(One(Some(side)), Dispatcher(Arc::clone(c)), rx, lim));
    let mut raw = Vec::new();
    for (i, (k, p)) in reqs.iter().enumerate() {
        raw.extend(encode(*k, 0, u32::try_from(i).unwrap() + 1, p.as_bytes()).unwrap());
    }
    cli.write_all(&raw).await.unwrap();
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let f = read_frame(&mut cli).await.unwrap().unwrap();
        let v = serde_json::from_slice(&f.payload).unwrap_or(Value::Null);
        out.push((f.kind, v));
    }
    drop(cli);
    let _ = tx.send(());
    srv.await.unwrap();
    out
}

const STORE: &str = r#"{"prompt":"p1","response":"olá","embedding":[1,0]}"#;
const LOOKUP: &str = r#"{"prompt":"q","embedding":[1,0],"threshold":0.9}"#;
const STREAM: &str = r#"{"prompt":"q","embedding":[1,0],"chunk_bytes":2}"#;

fn is_fallback_miss((k, v): &(u8, Value)) -> bool {
    let empty = v.get("cached_response").is_none() && v["latency_micros"].is_i64();
    *k == kind::LOOKUP_RESP && v["hit"] == false && v["score"] == 0.0 && empty
}

#[tokio::test]
async fn saturated_socket_answers_transparent_miss() {
    let c = cache(&fb_cfg(true, 1, 0));
    let held = c.fallback().try_enter().unwrap();
    let reqs = [
        (kind::STORE_REQ, STORE),
        (kind::LOOKUP_REQ, LOOKUP),
        (kind::LOOKUP_STREAM_REQ, STREAM),
        (kind::LOOKUP_REQ, r#"{"prompt":"q","embedding":[1e39]}"#),
        (kind::STATS_REQ, "{}"),
    ];
    let out = run(&c, &reqs, 5).await;
    assert_eq!(out[0].0, kind::STORE_RESP);
    // Stream saturado: nenhum chunk, só o STREAM_END de MISS. E o teto vem
    // antes da validação do embedding (out[3]): saturado, nada é gasto.
    assert!(
        is_fallback_miss(&out[1]) && is_fallback_miss(&out[3]),
        "{out:?}"
    );
    assert_eq!(
        (out[2].0, &out[2].1["hit"]),
        (kind::STREAM_END, &Value::Bool(false))
    );
    assert_eq!(
        (out[4].0, &out[4].1["miss_count"]),
        (kind::STATS_RESP, &3.into())
    );
    assert_eq!(c.fallback().count(Reason::Saturated), 3);
    assert_eq!(c.fallback().total(), 3);

    drop(held);
    let out = run(&c, &[(kind::LOOKUP_REQ, LOOKUP)], 1).await;
    assert_eq!(out[0].1["hit"], true, "com vaga, o HIT volta");
    assert_eq!(out[0].1["cached_response"], "olá");
}

#[tokio::test]
async fn client_errors_stay_errors_and_disabled_policy_never_sheds() {
    let c = cache(&fb_cfg(false, 1, 0));
    let _held = c.fallback().try_enter();
    let reqs = [
        (kind::STORE_REQ, STORE),
        (kind::LOOKUP_REQ, LOOKUP),
        (kind::LOOKUP_REQ, r#"{"prompt":"q","embedding":[1e39]}"#),
        (kind::LOOKUP_REQ, "não é json"),
    ];
    let out = run(&c, &reqs, 4).await;
    assert_eq!(out[1].1["hit"], true, "desligada, não há teto");
    for (k, v) in &out[2..] {
        assert_eq!((*k, v["code"].as_str()), (kind::ERROR, Some("bad_request")));
    }
    assert_eq!(c.fallback().total(), 0);
}

/// Servidor HTTP que aceita e nunca responde (`hang`) ou responde 500.
async fn upstream(hang: bool) -> String {
    let ln = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = ln.local_addr().unwrap();
    tokio::spawn(async move {
        while let Ok((mut s, _)) = ln.accept().await {
            tokio::spawn(async move {
                let mut buf = [0u8; 4096];
                let _ = s.read(&mut buf).await;
                if hang {
                    tokio::time::sleep(Duration::from_secs(30)).await;
                } else {
                    let r = b"HTTP/1.1 500 Internal\r\nContent-Length: 0\r\n\r\n";
                    let _ = s.write_all(r).await;
                }
            });
        }
    });
    format!("http://{addr}/api/v1")
}

fn on_demand_cfg(url: String, budget_ms: u64, enabled: bool) -> Config {
    let openrouter = OpenRouterConfig {
        enabled: true,
        base_url: url,
        api_key: Some("k".into()),
        timeout_ms: 10_000,
        max_retries: 0,
        expected_dim: Some(2),
        ..OpenRouterConfig::default()
    };
    Config {
        openrouter,
        ..fb_cfg(enabled, 1024, budget_ms)
    }
}

#[tokio::test]
async fn on_demand_embedding_timeout_and_upstream_failure_become_miss() {
    let slow = cache(&on_demand_cfg(upstream(true).await, 50, true));
    let r = slow.lookup_on_demand("p".into(), None, None).await.unwrap();
    assert!(!r.hit && r.cached_response.is_none());
    assert_eq!(slow.fallback().count(Reason::Timeout), 1);

    let broken = cache(&on_demand_cfg(upstream(false).await, 0, true));
    let r = broken.lookup_on_demand("p".into(), None, None).await;
    assert!(!r.unwrap().hit);
    assert_eq!(broken.fallback().count(Reason::Upstream), 1);

    let strict = cache(&on_demand_cfg(upstream(false).await, 0, false));
    let e = strict.lookup_on_demand("p".into(), None, None).await;
    assert_eq!(e.unwrap_err().0, "internal", "desligada, o erro volta");
}

#[test]
fn config_reads_fallback_from_toml_and_env() {
    let t = "[fallback]\nenabled = true\nmax_inflight = 8\nlookup_budget_ms = 150\n";
    let c = Config::from_toml(t).unwrap();
    assert_eq!(c.fallback.max_inflight, 8);
    assert_eq!(c.fallback.budget(), Some(Duration::from_millis(150)));
    assert!(Config::from_toml("[fallback]\nnope = 1\n").is_err());
    let zero = |k: &str| (k == "SEMCACHE_FALLBACK_MAX_INFLIGHT").then(|| "0".into());
    assert!(
        Config::load_with(zero).is_err(),
        "teto zero ligado é inválido"
    );
    let env = |k: &str| match k {
        "SEMCACHE_FALLBACK_ENABLED" => Some("false".into()),
        "SEMCACHE_FALLBACK_LOOKUP_BUDGET_MS" => Some("90".into()),
        _ => None,
    };
    let c = Config::load_with(env).unwrap();
    assert!(!c.fallback.enabled && c.fallback.budget().is_none());
}
