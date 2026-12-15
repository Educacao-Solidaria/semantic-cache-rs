//! Testes do adaptador local de embeddings com sessão ORT determinística (PR 74/100).

use std::io::Cursor;
use std::path::PathBuf;
use std::sync::Arc;

use semantic_cache_server::config::Config;
use semantic_cache_server::dispatch::ServerCache;
use semantic_cache_server::event_stream::EventKind;
use semantic_cache_server::local_embed::{
    mean_pool_and_normalize, LocalEmbedConfig, LocalEmbedError, LocalEmbedder, OrtAdapter,
    OrtSession, TensorOutput, TokenInputs,
};
use semantic_cache_server::memory::MemoryBudget;
use semantic_cache_server::multi_dim::{DimPolicy, EmbeddingConfig};
use semantic_cache_tokenizer::Tokenizer;

#[derive(Debug)]
struct MockOrt {
    dim: usize,
    fail: bool,
}

impl OrtSession for MockOrt {
    fn run(&self, inputs: &TokenInputs) -> Result<TensorOutput, LocalEmbedError> {
        if self.fail {
            return Err(LocalEmbedError::Backend("sessão indisponível"));
        }
        let seq_len = inputs.input_ids.len();
        #[allow(clippy::cast_precision_loss)]
        let hidden = (0..seq_len * self.dim)
            .map(|i| (i as f32 + 1.0) * 0.5)
            .collect();
        Ok(TensorOutput {
            hidden,
            seq_len,
            dim: self.dim,
        })
    }
}

fn byte_tok() -> Tokenizer {
    use std::fmt::Write as _;
    const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut vocab = String::new();
    for b in 0u16..256 {
        let _ = writeln!(
            vocab,
            "{}{}== {b}",
            B64[(b >> 2) as usize] as char,
            B64[((b & 3) << 4) as usize] as char
        );
    }
    Tokenizer::cl100k_base(Cursor::new(vocab)).unwrap()
}

fn cfg_en(dim: usize) -> LocalEmbedConfig {
    LocalEmbedConfig {
        enabled: true,
        model_path: Some(PathBuf::from("m.onnx")),
        expected_dim: Some(dim),
        ..LocalEmbedConfig::default()
    }
}

#[test]
fn config_env_and_validation() {
    let mut cfg = Config::from_toml(
        "[local_embed]\nenabled = true\nmodel_path = \"m.onnx\"\nmax_tokens = 128\n",
    )
    .unwrap();
    assert!(cfg.validate().is_ok() && cfg.local_embed.enabled && cfg.local_embed.max_tokens == 128);
    cfg.local_embed.model_path = None;
    assert!(cfg.validate().is_err());
    let loaded = Config::load_with(|k| match k {
        "SEMCACHE_LOCAL_EMBED_ENABLED" => Some("true".into()),
        "SEMCACHE_LOCAL_EMBED_MODEL_PATH" => Some("/opt/m.onnx".into()),
        "SEMCACHE_LOCAL_EMBED_MAX_TOKENS" => Some("256".into()),
        _ => None,
    })
    .unwrap();
    assert!(loaded.local_embed.enabled && loaded.local_embed.max_tokens == 256);
}

#[test]
fn pooling_normalization_and_dim_policy() {
    let out = TensorOutput {
        hidden: vec![1.0, 2.0, 3.0, 4.0, 99.0, 99.0],
        seq_len: 3,
        dim: 2,
    };
    let v = mean_pool_and_normalize(&out, &[1, 1, 0], true).unwrap();
    let norm = (v[0] * v[0] + v[1] * v[1]).sqrt();
    assert!((norm - 1.0).abs() < 1e-5 && (v[0] / v[1] - 2.0 / 3.0).abs() < 1e-5);
    assert!(mean_pool_and_normalize(&out, &[0, 0, 0], true).is_err());

    let adapter = OrtAdapter::new(
        cfg_en(4),
        MockOrt {
            dim: 4,
            fail: false,
        },
        byte_tok(),
        DimPolicy::new(&EmbeddingConfig {
            dimensions: vec![4],
        }),
    );
    assert_eq!(adapter.embed("ola mundo").unwrap().len(), 4);
    let bad = OrtAdapter::new(
        cfg_en(8),
        MockOrt {
            dim: 4,
            fail: false,
        },
        byte_tok(),
        DimPolicy::default(),
    );
    assert!(matches!(
        bad.embed("x"),
        Err(LocalEmbedError::DimensionMismatch {
            expected: 8,
            actual: 4
        })
    ));
}

#[tokio::test]
async fn server_cache_uses_local_embed_and_fallback() {
    let mut cfg = Config::default();
    cfg.fallback.enabled = true;
    let budget = MemoryBudget::new(&cfg.memory).unwrap();

    let ok_a = Arc::new(OrtAdapter::new(
        cfg_en(4),
        MockOrt {
            dim: 4,
            fail: false,
        },
        byte_tok(),
        DimPolicy::default(),
    ));
    let cache = ServerCache::new(&cfg, budget.clone(), None)
        .unwrap()
        .with_local_embedder(ok_a);
    assert!(
        !cache
            .lookup_on_demand("teste local".into(), None, None)
            .await
            .unwrap()
            .hit
    );

    let fail_a = Arc::new(OrtAdapter::new(
        cfg_en(4),
        MockOrt { dim: 4, fail: true },
        byte_tok(),
        DimPolicy::default(),
    ));
    let cache_fb = ServerCache::new(&cfg, budget, None)
        .unwrap()
        .with_local_embedder(fail_a);
    assert!(
        !cache_fb
            .lookup_on_demand("falha".into(), None, None)
            .await
            .unwrap()
            .hit
    );
    let evs = cache_fb.event_bus().recent(0, 5);
    assert_eq!(
        (evs[0].kind, evs[0].reason.as_deref()),
        (EventKind::Fallback, Some("upstream"))
    );
}
