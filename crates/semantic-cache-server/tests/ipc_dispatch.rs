//! Integração do despachante IPC (`Dispatcher`), persistência e métricas.

use std::{io, sync::Arc};

use semantic_cache_ipc::frame::{encode, kind, read_frame};
use semantic_cache_ipc::server::{serve, Listener};
use semantic_cache_server::config::{Config, MemoryConfig, PersistenceConfig};
use semantic_cache_server::dispatch::{Dispatcher, ServerCache};
use semantic_cache_server::memory::MemoryBudget;
use semantic_cache_server::metrics::render;
use semantic_cache_server::persistence::SledStore;
use serde_json::Value;
use tokio::io::{duplex, AsyncWriteExt, DuplexStream};

type Out = (MemoryBudget, Vec<(u8, Value)>);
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

async fn run(max: usize, sled: Arc<SledStore>, reqs: &[(u8, String)], count: usize) -> Out {
    let mem = MemoryConfig {
        max_bytes: max,
        ..Default::default()
    };
    let cfg = Config {
        memory: mem,
        ..Default::default()
    };
    let budget = MemoryBudget::new(&cfg.memory).unwrap();
    let cache = Arc::new(ServerCache::new(&cfg, budget.clone(), Some(sled)).unwrap());
    assert!(budget.set_evictor(&cache));
    let (mut cli, side) = duplex(1 << 16);
    let (tx, rx) = tokio::sync::oneshot::channel();
    let (one, disp, lim) = (One(Some(side)), Dispatcher(cache), cfg.ipc.limits());
    let srv = tokio::spawn(serve(one, disp, rx, lim));
    let mut raw = Vec::new();
    for (i, (k, p)) in reqs.iter().enumerate() {
        raw.extend(encode(*k, 0, u32::try_from(i).unwrap() + 1, p.as_bytes()).unwrap());
    }
    cli.write_all(&raw).await.unwrap();
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let frame = read_frame(&mut cli).await.unwrap().unwrap();
        let val = serde_json::from_slice(&frame.payload).unwrap_or(Value::Null);
        out.push((frame.kind, val));
    }
    drop(cli);
    let _ = tx.send(());
    srv.await.unwrap();
    (budget, out)
}

#[tokio::test]
async fn dispatcher_serves_ipc_pipeline_metrics_and_sled() {
    let dir = std::env::temp_dir().join(format!("semcache-ipc-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let sled = Arc::new(SledStore::open(&dir, &PersistenceConfig::default()).unwrap());
    let st = |p, r, e| format!(r#"{{"prompt":"{p}","response":"{r}","embedding":{e}}}"#);
    let lq = |p, e, th| format!(r#"{{"prompt":"{p}","embedding":{e},"threshold":{th}}}"#);
    let ls = r#"{"prompt":"q","embedding":[0.6,0.8],"chunk_bytes":4}"#.into();
    let reqs1 = [
        (kind::PING, String::new()),
        (kind::STORE_REQ, st("p1", "olá", "[1,0]")),
        (kind::STORE_REQ, st("p2", "r2", "[0.6,0.8]")),
        (kind::LOOKUP_REQ, lq("q", "[0.6,0.8]", 0.95)),
        (kind::LOOKUP_REQ, lq("q", "[-1,0]", 0.9)),
        (kind::LOOKUP_REQ, lq("segredo", "[1e39]", 0.9)),
        (0x55, "{}".into()),
        (kind::LOOKUP_STREAM_REQ, ls),
        (kind::STATS_REQ, "{}".into()),
    ];
    let (budget, r1) = run(150, Arc::clone(&sled), &reqs1, 10).await;
    assert!(r1[0].0 == kind::PONG && r1[1].0 == kind::STORE_RESP && r1[2].0 == kind::STORE_RESP);
    let (hit, miss, bad) = (&r1[3].1, &r1[4].1, &r1[5].1);
    assert!(hit["hit"] == true && hit["cached_response"] == "r2" && miss["hit"] == false);
    assert!(bad["code"] == "bad_request" && !bad["message"].as_str().unwrap().contains("segredo"));
    assert!(
        r1[6].1["code"] == "unsupported"
            && r1[7].0 == kind::STREAM_CHUNK
            && r1[7].1["delta"] == "r2"
    );
    assert!(r1[8].0 == kind::STREAM_END && r1[8].1["hit"] == true && r1[9].1["total_entries"] == 1);
    assert!(r1[9].1["hit_count"] == 2 && r1[9].1["miss_count"] == 1);
    let prom = render(&budget, Some(&sled));
    for r in ["hit\"} 2", "miss\"} 1", "error\"} 1"] {
        assert!(prom.contains(&format!("lookups_total{{result=\"{r}")));
    }
    assert!(prom.contains("search_duration_seconds_count{index=\"hnsw\"} 3"));
    assert!(prom.contains("ipc_requests_total{kind=\"lookup\",outcome=\"ok\"} 2"));
    assert!(prom.contains("semantic_cache_entries 1"));

    let reqs2 = [
        (kind::STATS_REQ, "{}".into()),
        (kind::STORE_REQ, st("p3", "r3", "[1,0]")),
        (kind::LOOKUP_REQ, lq("p2", "[0.6,0.8]", 0.9)),
        (kind::LOOKUP_REQ, lq("p3", "[1,0]", 0.9)),
        (kind::STATS_REQ, "{}".into()),
    ];
    let (_, r2) = run(512, sled, &reqs2, 5).await;
    assert!(r2[0].1["total_entries"] == 1 && r2[1].0 == kind::STORE_RESP);
    assert!(r2[2].1["cached_response"] == "r2" && r2[3].1["cached_response"] == "r3");
    assert_eq!(r2[4].1["total_entries"], 2);
    let _ = std::fs::remove_dir_all(&dir);
}
