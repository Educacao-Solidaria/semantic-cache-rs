//! Testes de integração da ferramenta de exportação e importação (PR 70/100).

use std::io::Cursor;
use std::process::Command;

use semantic_cache_rs::{CacheEntry, CacheStore, Vector};
use semantic_cache_server::config::PersistenceConfig;
use semantic_cache_server::export_import::{
    export_store, import_store, parse_cli_args, ConflictPolicy, ExportOptions, ImportOptions,
};
use semantic_cache_server::multi_dim::{DimPolicy, EmbeddingConfig};
use semantic_cache_server::persistence::SledStore;

struct TempDir(std::path::PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        let ns = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let d = std::env::temp_dir().join(format!("scs-ei-{tag}-{}-{ns}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        Self(d)
    }
    fn store(&self) -> SledStore {
        SledStore::open(&self.0, &PersistenceConfig::default()).unwrap()
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn put(s: &SledStore, k: &str, dim: usize, created_at: u64, ttl_seconds: u64) {
    let embedding = Vector::new(vec![1.0; dim]).unwrap();
    let e = CacheEntry {
        id: k.into(),
        prompt: format!("p-{k}"),
        response: format!("r-{k}"),
        embedding,
        hit_count: 3,
        created_at,
        ttl_seconds,
    };
    s.put(k, &e).unwrap();
}

#[test]
fn round_trip_and_policies() {
    let (src_d, dst_d) = (TempDir::new("src"), TempDir::new("dst"));
    let src = src_d.store();
    put(&src, "k-1", 4, 1_000, 500);
    put(&src, "k-2", 4, 1_000, 10);
    put(&src, "k-3", 8, 1_000, 0);
    src.flush().unwrap();

    let mut buf = Vec::new();
    let e = export_store(
        &src,
        &mut buf,
        ExportOptions {
            include_expired: false,
            dimension: Some(4),
            now: Some(1_100),
        },
    )
    .unwrap();
    assert_eq!(
        (e.exported, e.skipped_expired, e.skipped_dimension),
        (1, 1, 1)
    );

    let dst = dst_d.store();
    let single = DimPolicy::new(&EmbeddingConfig::default());
    let run = |d: &[u8], p: &DimPolicy, c| {
        import_store(
            &dst,
            Cursor::new(d),
            p,
            ImportOptions {
                include_expired: false,
                on_conflict: c,
                now: Some(1_100),
            },
        )
    };
    assert_eq!(
        run(&buf, &single, ConflictPolicy::Skip).unwrap().imported,
        1
    );
    assert_eq!(dst.get("k-1").unwrap().unwrap().prompt, "p-k-1");

    let ndjson = concat!(
        "{\"type\":\"header\",\"version\":1,\"exported_at\":1000}\n",
        "{\"type\":\"entry\",\"key\":\"k-1\",\"entry\":{\"id\":\"1\",\"prompt\":\"novo\",\"response\":\"r\",\"embedding\":{\"data\":[2.0,2.0,2.0,2.0]},\"hit_count\":1,\"created_at\":1000,\"ttl_seconds\":0}}\n",
        "{\"type\":\"entry\",\"key\":\"k-2\",\"entry\":{\"id\":\"2\",\"prompt\":\"p2\",\"response\":\"r2\",\"embedding\":{\"data\":[1.0,1.0,1.0,1.0]},\"hit_count\":0,\"created_at\":1000,\"ttl_seconds\":0}}\n",
    );
    assert!(run(ndjson.as_bytes(), &single, ConflictPolicy::Error).is_err());
    assert_eq!(
        run(ndjson.as_bytes(), &single, ConflictPolicy::Skip)
            .unwrap()
            .skipped_conflict,
        1
    );
    assert_eq!(
        run(ndjson.as_bytes(), &single, ConflictPolicy::Overwrite)
            .unwrap()
            .overwritten,
        2
    );
    assert_eq!(dst.get("k-1").unwrap().unwrap().prompt, "novo");

    let bad = b"{\"type\":\"entry\",\"key\":\"k-3\",\"entry\":{\"id\":\"3\",\"prompt\":\"p\",\"response\":\"r\",\"embedding\":{\"data\":[1.0,1.0]},\"hit_count\":0,\"created_at\":1000,\"ttl_seconds\":0}}\n";
    let multi = DimPolicy::new(&EmbeddingConfig {
        dimensions: vec![4, 8],
    });
    assert!(run(bad, &single, ConflictPolicy::Skip).is_err());
    assert!(run(bad, &multi, ConflictPolicy::Skip).is_err());
    assert!(run(
        b"{\"type\":\"header\",\"version\":99,\"exported_at\":1000}\n",
        &multi,
        ConflictPolicy::Skip
    )
    .is_err());
}

#[test]
fn cli_args_and_end_to_end() {
    let parse = |sub, s: &str| parse_cli_args(sub, s.split_whitespace().map(str::to_owned));
    let exp = parse(
        "export",
        "--db /tmp/d --output /tmp/o --dim 384 --include-expired",
    )
    .unwrap();
    assert_eq!(
        (exp.is_import, exp.dimension, exp.include_expired),
        (false, Some(384), true)
    );
    let imp_a = parse("import", "--input - --on-conflict overwrite").unwrap();
    assert_eq!(
        (imp_a.is_import, imp_a.path, imp_a.on_conflict),
        (true, None, ConflictPolicy::Overwrite)
    );
    assert!(parse("export", "--dim 0").is_err() && parse("import", "--on-conflict x").is_err());

    let (src_d, dst_d, dump_d) = (TempDir::new("cs"), TempDir::new("cd"), TempDir::new("cp"));
    let dump = dump_d.0.join("cache.ndjson");
    {
        let s = src_d.store();
        put(&s, "k-1", 4, 1_000, 0);
        s.flush().unwrap();
    }
    let bin = env!("CARGO_BIN_EXE_semantic-cache-server");
    let (sp, dp, fp) = (
        src_d.0.to_str().unwrap(),
        dst_d.0.to_str().unwrap(),
        dump.to_str().unwrap(),
    );
    assert!(Command::new(bin)
        .args(["export", "--db", sp, "--output", fp])
        .output()
        .unwrap()
        .status
        .success());
    let out = Command::new(bin)
        .args(["import", "--db", dp, "--input", fp])
        .output()
        .unwrap();
    assert!(out.status.success() && String::from_utf8(out.stdout).unwrap().contains("1 novas"));
    assert_eq!(dst_d.store().get("k-1").unwrap().unwrap().prompt, "p-k-1");
    assert_eq!(
        Command::new(bin)
            .args(["export", "--dim", "0"])
            .output()
            .unwrap()
            .status
            .code(),
        Some(2)
    );
}
