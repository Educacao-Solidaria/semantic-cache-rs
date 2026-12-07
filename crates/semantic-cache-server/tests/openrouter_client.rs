//! Testes de integração do cliente assíncrono `OpenRouter` e `ServerCache::lookup_on_demand`.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use semantic_cache_server::config::{Config, ConfigError};
use semantic_cache_server::openrouter_client::{
    OpenRouterClient, OpenRouterConfig as Cfg, OpenRouterError as Err,
};
use semantic_cache_server::{dispatch::ServerCache, mcp_stdio, memory::MemoryBudget};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

async fn mock(replies: Vec<(u16, Vec<u8>)>) -> (String, Arc<Mutex<Vec<String>>>) {
    let ln = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = ln.local_addr().unwrap();
    let log = Arc::new(Mutex::new(Vec::new()));
    let q = Arc::new(Mutex::new(VecDeque::from(replies)));
    let l2 = Arc::clone(&log);
    tokio::spawn(async move {
        while let Ok((mut s, _)) = ln.accept().await {
            let Some((st, body)) = q.lock().unwrap().pop_front() else {
                break;
            };
            let mut buf = [0u8; 4096];
            let n = s.read(&mut buf).await.unwrap_or(0);
            let txt = String::from_utf8_lossy(&buf[..n]).into();
            l2.lock().unwrap().push(txt);
            if st == 0 {
                tokio::time::sleep(Duration::from_millis(120)).await;
                continue;
            }
            let cl = body.len();
            let h = if st == 201 {
                "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n".into()
            } else {
                format!("HTTP/1.1 {st} OK\r\nContent-Length: {cl}\r\n\r\n")
            };
            let _ = s.write_all(&[h.as_bytes(), &body].concat()).await;
        }
    });
    (format!("http://{addr}/api/v1"), log)
}

fn cfg(url: String, key: Option<&str>) -> Cfg {
    let mut c = Cfg {
        enabled: true,
        ..Cfg::default()
    };
    (c.base_url, c.api_key, c.timeout_ms, c.expected_dim) =
        (url, key.map(str::to_owned), 80, Some(2));
    c
}
async fn fetch(url: String, key: Option<&str>) -> Result<Vec<f32>, Err> {
    let cl = OpenRouterClient::new(cfg(url, key)).unwrap();
    cl.fetch_embedding("p").await
}
async fn one(body: &[u8]) -> String {
    mock(vec![(200, body.to_vec())]).await.0
}
async fn ask(c: &ServerCache, p: &str, th: Option<f32>) -> (bool, Option<String>) {
    let r = c.lookup_on_demand(p.into(), None, th).await.unwrap();
    (r.hit, r.cached_response)
}

#[tokio::test]
async fn openrouter_retries_bounds_redaction_and_server_on_demand_lookup() {
    let ch = b"2c\r\n{\"data\":[{\"index\":0,\"embedding\":[0.6,0.8]}]}\r\n0\r\n\r\n".to_vec();
    let (url, log) = mock(vec![(429, b"w".to_vec()), (502, b"b".to_vec()), (201, ch)]).await;
    let secret = "sk-or-secret-xyz";
    let c = cfg(url, Some(secret));
    let cl = OpenRouterClient::new(c.clone()).unwrap();
    assert!(!format!("{c:?} {cl:?}").contains(secret) && format!("{c:?}").contains("[REDACTED]"));
    assert_eq!(cl.fetch_embedding("ola").await.unwrap(), vec![0.6, 0.8]);
    let req = log.lock().unwrap().clone();
    assert!(req.len() == 3 && req[0].starts_with("POST /api/v1/embeddings HTTP/1.1\r\n"));
    assert!(req[0].contains("Authorization: Bearer sk-or-secret-xyz\r\n"));

    let (u401, l401) = mock(vec![(401, secret.as_bytes().to_vec())]).await;
    let err = fetch(u401, None).await.unwrap_err();
    let r401 = l401.lock().unwrap().clone();
    assert!(err == Err::HttpStatus(401) && !err.to_string().contains(secret));
    assert!(r401.len() == 1 && !r401[0].contains("Authorization:"));

    let (utime, _) = mock(vec![(0, vec![]); 3]).await;
    assert_eq!(fetch(utime, None).await, Err(Err::Timeout));
    let r_big = fetch(one(&vec![b'x'; 132 << 10]).await, None).await;
    assert_eq!(r_big, Err(Err::ResponseTooLarge));
    let udim = one(br#"{"data":[{"index":0,"embedding":[1.0]}]}"#).await;
    let Err(Err::DimensionMismatch { expected, actual }) = fetch(udim, None).await else {
        panic!("expected DimensionMismatch");
    };
    assert_eq!((expected, actual), (2, 1));
    let uzero = one(br#"{"data":[{"index":0,"embedding":[0.0,0.0]}]}"#).await;
    let r_zero = fetch(uzero, None).await;
    assert!(matches!(r_zero, Err(Err::InvalidResponse(_))));
    let r_https = fetch("https://openrouter.ai/api/v1".into(), None).await;
    assert_eq!(r_https, Err(Err::UnsupportedScheme));

    let uok = one(br#"{"data":[{"index":0,"embedding":[0.6,0.8]}]}"#).await;
    let mut scfg = Config::default();
    (scfg.memory.max_bytes, scfg.openrouter) = (16_384, cfg(uok, None));
    let budget = MemoryBudget::new(&scfg.memory).unwrap();
    let cache = Arc::new(ServerCache::new(&scfg, budget.clone(), None).unwrap());
    assert!(budget.set_evictor(&cache));
    let st = br#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"semantic_cache_store","arguments":{"prompt":"base","response":"resp_base","embedding":[1.0,0.0]}}}"#;
    let _ = mcp_stdio::handle(&cache, st).await;
    assert!(ask(&cache, "base", None).await.0);
    let hit = ask(&cache, "sinonimo", Some(0.5)).await;
    assert_eq!(hit, (true, Some("resp_base".into())));
    let off = ServerCache::new(&Config::default(), budget, None).unwrap();
    assert!(off.lookup_on_demand("p".into(), None, None).await.is_err());

    let env = |k: &str| match k {
        "OPENROUTER_API_KEY" => Some("sk-or-env".into()),
        "SEMCACHE_OPENROUTER_ENABLED" => Some("true".into()),
        _ => None,
    };
    let loaded = Config::load_with(env).unwrap();
    assert!(loaded.openrouter.enabled && !format!("{loaded:?}").contains("sk-or-env"));
    let bad = |k: &str| (k == "SEMCACHE_OPENROUTER_BASE_URL").then(|| "http://u:s@h".into());
    let rb = Config::load_with(bad);
    assert!(matches!(rb, Err(ConfigError::Invalid(_))));
}
