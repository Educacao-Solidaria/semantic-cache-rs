//! Várias dimensões de embedding (PR 66/100): um índice por dimensão pelo IPC
//! v1, erro claro fora da lista e o modo de dimensão única preservado.

use std::{io, sync::Arc};

use semantic_cache_ipc::frame::{encode, kind, read_frame};
use semantic_cache_ipc::server::{serve, Listener};
use semantic_cache_server::config::{Config, ConfigError};
use semantic_cache_server::dispatch::{Dispatcher, ServerCache};
use semantic_cache_server::memory::MemoryBudget;
use semantic_cache_server::multi_dim::{EmbeddingConfig, STANDARD_DIMS};
use serde_json::{json, Value};
use tokio::io::{duplex, AsyncWriteExt, DuplexStream};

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

fn cache(dims: &[usize], cap: usize) -> Arc<ServerCache> {
    let mut cfg = Config {
        embedding: EmbeddingConfig {
            dimensions: dims.to_vec(),
        },
        ..Config::default()
    };
    cfg.cache.max_capacity = cap;
    cfg.memory.max_bytes = 1 << 24;
    let budget = MemoryBudget::new(&cfg.memory).unwrap();
    let c = Arc::new(ServerCache::new(&cfg, budget.clone(), None).unwrap());
    assert!(budget.set_evictor(&c));
    c
}

async fn run(c: &Arc<ServerCache>, reqs: &[(u8, Value)]) -> Vec<(u8, Value)> {
    let (mut cli, side) = duplex(1 << 20);
    let (tx, rx) = tokio::sync::oneshot::channel();
    let lim = Config::default().ipc.limits();
    let srv = tokio::spawn(serve(One(Some(side)), Dispatcher(Arc::clone(c)), rx, lim));
    let mut out = Vec::new();
    for (i, (k, p)) in reqs.iter().enumerate() {
        let id = u32::try_from(i).unwrap() + 1;
        let body = serde_json::to_vec(p).unwrap();
        cli.write_all(&encode(*k, 0, id, &body).unwrap())
            .await
            .unwrap();
        let f = read_frame(&mut cli).await.unwrap().unwrap();
        out.push((f.kind, serde_json::from_slice(&f.payload).unwrap()));
    }
    drop(cli);
    let _ = tx.send(());
    srv.await.unwrap();
    out
}

/// Vetor determinístico de `d` dimensões; `seed` muda a direção.
#[allow(clippy::cast_precision_loss)]
fn vec_of(d: usize, seed: usize) -> Vec<f32> {
    (0..d)
        .map(|i| ((i * 7 + seed * 31) % 13) as f32 - 6.0)
        .collect()
}

fn store(d: usize, seed: usize) -> (u8, Value) {
    let (p, r) = (format!("p{d}-{seed}"), format!("r{d}-{seed}"));
    let v = json!({"prompt": p, "response": r, "embedding": vec_of(d, seed)});
    (kind::STORE_REQ, v)
}

fn lookup(d: usize, seed: usize) -> (u8, Value) {
    let v = json!({"prompt": "consulta", "embedding": vec_of(d, seed), "threshold": 0.99});
    (kind::LOOKUP_REQ, v)
}

#[tokio::test]
async fn one_index_per_standard_dimension() {
    let c = cache(&STANDARD_DIMS, 100);
    let mut reqs: Vec<_> = STANDARD_DIMS.iter().map(|&d| store(d, 1)).collect();
    reqs.extend(STANDARD_DIMS.iter().map(|&d| lookup(d, 1)));
    reqs.push(lookup(768, 2));
    reqs.push(lookup(512, 1));
    reqs.push((kind::STORE_REQ, store(100, 1).1));
    let out = run(&c, &reqs).await;
    for (k, _) in &out[..4] {
        assert_eq!(*k, kind::STORE_RESP);
    }
    for (i, d) in STANDARD_DIMS.iter().enumerate() {
        let (k, v) = &out[4 + i];
        assert_eq!((*k, &v["hit"]), (kind::LOOKUP_RESP, &json!(true)), "{d}");
        assert_eq!(
            v["cached_response"],
            format!("r{d}-1"),
            "cada dimensão no seu índice"
        );
    }
    assert_eq!(
        out[8].1["hit"], false,
        "outra direção, mesma dimensão: MISS"
    );
    let msg = "não suportada (aceitas: 384, 768, 1536, 3072)";
    for (k, v) in &out[9..] {
        assert_eq!((*k, v["code"].as_str()), (kind::ERROR, Some("bad_request")));
        assert!(v["message"].as_str().unwrap().ends_with(msg), "{v}");
    }
}

#[tokio::test]
async fn listed_dimension_without_entries_is_a_miss_and_eviction_crosses_indexes() {
    let c = cache(&[384, 768], 2);
    let reqs = [
        lookup(768, 1),
        store(384, 1),
        store(768, 1),
        store(768, 2), // capacidade 2: despeja o de 384, de outro índice
        lookup(384, 1),
        lookup(768, 2),
    ];
    let out = run(&c, &reqs).await;
    assert_eq!(
        (out[0].0, &out[0].1["hit"]),
        (kind::LOOKUP_RESP, &json!(false))
    );
    assert_eq!(out[4].1["hit"], false, "despejado do índice 384");
    assert_eq!(out[5].1["cached_response"], "r768-2");
}

#[tokio::test]
async fn single_dimension_mode_keeps_ipc_v1_error() {
    let c = cache(&[], 100);
    let out = run(
        &c,
        &[store(64, 1), lookup(65, 1), store(32, 1), lookup(64, 1)],
    )
    .await;
    assert_eq!(out[1].1["message"], "dimensão 65 ≠ 64");
    assert_eq!(out[2].1["message"], "dimensão 32 ≠ 64");
    assert_eq!(out[3].1["hit"], true);
}

#[test]
fn config_reads_dimensions_from_toml_and_env() {
    let c = Config::from_toml("[embedding]\ndimensions = [384, 1536]\n").unwrap();
    assert_eq!(c.embedding.dimensions, [384, 1536]);
    let env = |k: &str| (k == "SEMCACHE_EMBEDDING_DIMENSIONS").then(|| "standard".into());
    let c = Config::load_with(env).unwrap();
    assert_eq!(c.embedding.dimensions, STANDARD_DIMS);
    let bad = |k: &str| (k == "SEMCACHE_EMBEDDING_DIMENSIONS").then(|| "384,abc".into());
    assert!(matches!(
        Config::load_with(bad),
        Err(ConfigError::Env { .. })
    ));
    let dup = |k: &str| (k == "SEMCACHE_EMBEDDING_DIMENSIONS").then(|| "768,768".into());
    assert!(matches!(
        Config::load_with(dup),
        Err(ConfigError::Invalid(_))
    ));
}
