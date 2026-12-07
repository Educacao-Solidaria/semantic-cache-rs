//! Integração do acumulador SSE limitado com `ServerCache` e lookup MCP.

use std::io;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context as Cx, Poll};
use std::time::{Duration, Instant};

use semantic_cache_server::accumulator::*;
use semantic_cache_server::config::Config;
use semantic_cache_server::dispatch::ServerCache;
use semantic_cache_server::{mcp_stdio, memory::MemoryBudget};
use tokio::io::{duplex, AsyncRead, AsyncWriteExt, ReadBuf as Rb};

type Out = Result<StoreOutcome, AccumulatorError>;

fn server(max_bytes: usize) -> Arc<ServerCache> {
    let mut cfg = Config::default();
    cfg.memory.max_bytes = max_bytes;
    let budget = MemoryBudget::new(&cfg.memory).unwrap();
    let cache = Arc::new(ServerCache::new(&cfg, budget.clone(), None).unwrap());
    assert!(budget.set_evictor(&cache));
    cache
}

async fn run<R: AsyncRead + Unpin>(sc: &Arc<ServerCache>, cfg: AccumulatorConfig, io: R) -> Out {
    let (pr, emb, ttl) = ("segredo_p".into(), vec![1.0, 0.0], None);
    let key = CacheKey {
        prompt: pr,
        embedding: emb,
        ttl_seconds: ttl,
    };
    accumulate_sse_reader(Arc::clone(sc), key, cfg, io).await
}

async fn hit(cache: &Arc<ServerCache>, emb: &str) -> Option<String> {
    let q = format!(
        r#"{{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{{"name":"semantic_cache_lookup","arguments":{{"prompt":"q","embedding":{emb},"threshold":0.95}}}}}}"#
    );
    let resp = mcp_stdio::handle(cache, q.as_bytes()).await.unwrap();
    let sc = &resp["result"]["structuredContent"];
    sc["cached_response"].as_str().map(str::to_owned)
}

struct BadIo;
impl AsyncRead for BadIo {
    fn poll_read(self: Pin<&mut Self>, _: &mut Cx<'_>, _: &mut Rb<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Err(io::Error::other("io")))
    }
}

#[tokio::test]
async fn accumulates_openrouter_and_gateway_sse_and_autostores() {
    let (cache, def) = (server(8192), AccumulatorConfig::default());
    let sse = b": keep-alive\r\n\r\nevent: error\r\n\r\ndata: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\r\n\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"Ol\xc3\xa1 \"}}]}\r\n\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"\xe2\x89\xa0 \xf0\x9f\x98\x80\"},\"finish_reason\":\"stop\"}]}\r\n\r\ndata: {\"choices\":[],\"usage\":{\"total_tokens\":5}}\r\n\r\ndata: [DONE]\r\n\r\n";
    let mut acc = SseAccumulator::new(def).unwrap();
    assert!(sse.chunks(7).all(|part| acc.feed_bytes(part)) && acc.is_finished());
    let (pr, emb, ttl) = ("p1".into(), vec![0.6, 0.8], Some(60));
    let key = CacheKey {
        prompt: pr,
        embedding: emb,
        ttl_seconds: ttl,
    };
    let out = acc.commit(Arc::clone(&cache), key).await.unwrap();
    let len = "Olá ≠ 😀".len();
    assert_eq!(out, StoreOutcome::Stored { bytes: len });
    assert_eq!(hit(&cache, "[0.6,0.8]").await.as_deref(), Some("Olá ≠ 😀"));

    let gw = b"event: metadata\ndata: {\"x\":1}\n\nevent: chunk\ndata: {\"delta_content\":\"gw \",\"is_last\":false}\n\nevent: chunk\ndata: {\"delta_content\":\"ok\",\"finish_reason\":\"stop\",\"is_last\":true}\n\nevent: done\ndata: {}\n\n";
    let gw_out = run(&cache, def, &gw[..]).await.unwrap();
    assert_eq!(gw_out, StoreOutcome::Stored { bytes: 5 });
    assert_eq!(hit(&cache, "[1,0]").await.as_deref(), Some("gw ok"));
}

#[tokio::test]
async fn drops_overflow_line_limit_timeouts_and_errors_without_storing() {
    let (cache, def) = (server(8192), AccumulatorConfig::default());
    let (mut lim, mut tcfg) = (def, def);
    (lim.max_response_bytes, lim.max_line_bytes) = (5, 128);
    let mut exact = SseAccumulator::new(lim).unwrap();
    assert!(exact.push_chunk("12", None) && exact.push_chunk("345", Some("stop")));
    exact.mark_done();
    assert_eq!(exact.finish().as_deref(), Ok("12345"));

    let mut over = SseAccumulator::new(lim).unwrap();
    assert!(over.push_chunk("1234", None) && !over.push_chunk("56", Some("stop")));
    assert_eq!(over.buffered_bytes(), 0);
    assert_eq!(over.finish(), Err(DropReason::Overflow));

    let cases: [(&[u8], DropReason); 10] = [
        (b"data: {\"choices\":[{\"delta\":{\"content\":\"x\"},\"finish_reason\":\"length\"}]}\n\ndata: [DONE]\n\n", DropReason::NonCacheableFinishReason),
        (b"data: {\"choices\":[{\"delta\":{\"content\":\"x\"},\"finish_reason\":\"stop\"}]}\n\n", DropReason::MissingDone),
        (b"data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\ndata: [DONE]\n\n", DropReason::MissingStopReason),
        (b"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n", DropReason::EmptyResponse),
        (b"data: {\"choices\":[{\"delta\":{\"content\":\"a\"},\"finish_reason\":\"stop\"}]}\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"b\"}}]}\n\ndata: [DONE]\n\n", DropReason::InvalidSequence),
        (b"data: {\"choices\":[{\"delta\":{\"content\":\"a\"}},{\"delta\":{\"content\":\"b\"}}]}\n\n", DropReason::InvalidSequence),
        (b"event: error\ndata: {\"msg\":\"boom\"}\n\n", DropReason::UpstreamError),
        (b"data: {\"error\":{\"code\":502}}\n\n", DropReason::UpstreamError),
        (b"data: {bad json\n\n", DropReason::MalformedEvent),
        (b"data: \xff\xfe\n\n", DropReason::MalformedEvent),
    ];
    for (raw, want) in cases {
        let got = run(&cache, def, raw).await.unwrap();
        assert_eq!(got, StoreOutcome::Dropped(want));
    }
    let long = format!("data: {}\n\n", "x".repeat(200));
    let got = run(&cache, lim, long.as_bytes()).await.unwrap();
    assert_eq!(got, StoreOutcome::Dropped(DropReason::LineTooLong));
    assert_eq!(hit(&cache, "[0,1]").await, None);

    for (bytes, line, ms) in [(0, 1, 1), (1, 0, 1), (1, 1, 0)] {
        let mut bad = def;
        (bad.max_response_bytes, bad.max_line_bytes) = (bytes, line);
        bad.idle_timeout = Duration::from_millis(ms);
        assert!(SseAccumulator::new(bad).is_err());
    }
    let (ms25, ms200) = (Duration::from_millis(25), Duration::from_millis(200));
    (tcfg.idle_timeout, tcfg.total_timeout) = (ms25, ms200);
    let mut idle = SseAccumulator::new(tcfg).unwrap();
    assert!(idle.push_chunk("hi", None) && idle.check_timeout_at(Instant::now() + ms25 + ms25));
    assert_eq!(idle.finish(), Err(DropReason::TimedOut));

    let (mut tx, rx) = duplex(128);
    let msg = b"data: {\"choices\":[{\"delta\":{\"content\":\"oi\"}}]}\n\n";
    tx.write_all(msg).await.unwrap();
    assert_eq!(
        run(&cache, tcfg, rx).await.unwrap(),
        StoreOutcome::Dropped(DropReason::TimedOut)
    );
    drop(tx);
    tcfg.idle_timeout = Duration::from_secs(5);
    let mut tot = SseAccumulator::new(tcfg).unwrap();
    assert!(tot.push_chunk("hi", None) && tot.check_timeout_at(Instant::now() + ms200 + ms25));
    assert_eq!(tot.finish(), Err(DropReason::TimedOut));
    assert!(matches!(
        run(&cache, def, BadIo).await,
        Err(AccumulatorError::Io(_))
    ));
    let sse = b"data: {\"choices\":[{\"delta\":{\"content\":\"segredo_r\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
    let rej = run(&server(10), def, &sse[..]).await.unwrap();
    let ok = matches!(rej, StoreOutcome::StoreRejected { code: "overloaded", ref message } if !message.contains("segredo"));
    assert!(ok);
}
