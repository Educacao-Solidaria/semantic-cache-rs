//! Testes de integração da ferramenta de exportação e importação (PR 70/100).

use std::io::Cursor;
use std::process::Command;

use semantic_cache_rs::{CacheEntry, CacheStore, Vector};
use semantic_cache_server::config::PersistenceConfig;
use semantic_cache_server::export_import::{
    export_store, import_store, ConflictPolicy, ExportOptions, ImportOptions,
};
use semantic_cache_server::multi_dim::{DimPolicy, EmbeddingConfig};
use semantic_cache_server::persistence::SledStore;

struct TempDir(std::path::PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "scs-expimp-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn entry(id: &str, dim: usize, val: f32, created_at: u64, ttl_seconds: u64) -> CacheEntry {
    CacheEntry {
        id: id.to_owned(),
        prompt: format!("prompt-{id}"),
        response: format!("resp-{id}"),
        embedding: Vector::new(vec![val; dim]).unwrap(),
        hit_count: 3,
        created_at,
        ttl_seconds,
    }
}

fn open_store(dir: &TempDir) -> SledStore {
    SledStore::open(&dir.0, &PersistenceConfig::default()).unwrap()
}

#[test]
fn round_trip_filters_expired_and_dimension() {
    let src_dir = TempDir::new("src");
    let dst_dir = TempDir::new("dst");
    let src = open_store(&src_dir);
    src.put("k-1", &entry("1", 4, 1.0, 1_000, 500)).unwrap();
    src.put("k-2", &entry("2", 4, 2.0, 1_000, 10)).unwrap(); // expirada em t=1100
    src.put("k-3", &entry("3", 8, 3.0, 1_000, 0)).unwrap();
    src.flush().unwrap();

    let mut buf = Vec::new();
    let rep = export_store(
        &src,
        &mut buf,
        ExportOptions {
            include_expired: false,
            dimension: Some(4),
            now: 1_100,
        },
    )
    .unwrap();
    assert_eq!(rep.exported, 1);
    assert_eq!(rep.skipped_expired, 1);
    assert_eq!(rep.skipped_dimension, 1);

    let dst = open_store(&dst_dir);
    let policy = DimPolicy::new(&EmbeddingConfig::default());
    let imp = import_store(
        &dst,
        Cursor::new(&buf),
        &policy,
        ImportOptions {
            now: 1_100,
            ..ImportOptions::default()
        },
    )
    .unwrap();
    assert_eq!(imp.imported, 1);
    let loaded = dst.get("k-1").unwrap().unwrap();
    assert_eq!(loaded.prompt, "prompt-1");
    assert_eq!(loaded.response, "resp-1");
    assert_eq!(loaded.hit_count, 3);
    assert_eq!(loaded.embedding.dim(), 4);
}

#[test]
fn validates_dimension_policy_and_conflict_modes() {
    let dir = TempDir::new("conflicts");
    let store = open_store(&dir);
    store.put("k-1", &entry("1", 4, 1.0, 1_000, 0)).unwrap();

    let ndjson = concat!(
        "{\"type\":\"header\",\"version\":1,\"exported_at\":1000}\n",
        "{\"type\":\"entry\",\"key\":\"k-1\",\"entry\":{\"id\":\"1\",\"prompt\":\"novo\",\"response\":\"r\",\"embedding\":{\"data\":[2.0,2.0,2.0,2.0]},\"hit_count\":1,\"created_at\":1000,\"ttl_seconds\":0}}\n",
        "{\"type\":\"entry\",\"key\":\"k-2\",\"entry\":{\"id\":\"2\",\"prompt\":\"p2\",\"response\":\"r2\",\"embedding\":{\"data\":[1.0,1.0,1.0,1.0]},\"hit_count\":0,\"created_at\":1000,\"ttl_seconds\":0}}\n",
    );
    let single = DimPolicy::new(&EmbeddingConfig::default());

    let err = import_store(
        &store,
        Cursor::new(ndjson),
        &single,
        ImportOptions {
            on_conflict: ConflictPolicy::Error,
            now: 1_000,
            ..ImportOptions::default()
        },
    )
    .unwrap_err();
    assert!(err.to_string().contains("chave duplicada"));

    let skip = import_store(
        &store,
        Cursor::new(ndjson),
        &single,
        ImportOptions {
            on_conflict: ConflictPolicy::Skip,
            now: 1_000,
            ..ImportOptions::default()
        },
    )
    .unwrap();
    assert_eq!((skip.imported, skip.skipped_conflict), (1, 1));
    assert_eq!(store.get("k-1").unwrap().unwrap().prompt, "prompt-1");

    let over = import_store(
        &store,
        Cursor::new(ndjson),
        &single,
        ImportOptions {
            on_conflict: ConflictPolicy::Overwrite,
            now: 1_000,
            ..ImportOptions::default()
        },
    )
    .unwrap();
    assert_eq!(over.overwritten, 2);
    assert_eq!(store.get("k-1").unwrap().unwrap().prompt, "novo");

    let bad_dim = "{\"type\":\"entry\",\"key\":\"k-3\",\"entry\":{\"id\":\"3\",\"prompt\":\"p\",\"response\":\"r\",\"embedding\":{\"data\":[1.0,1.0]},\"hit_count\":0,\"created_at\":1000,\"ttl_seconds\":0}}\n";
    assert!(import_store(
        &store,
        Cursor::new(bad_dim),
        &single,
        ImportOptions {
            now: 1_000,
            ..ImportOptions::default()
        },
    )
    .is_err());

    let multi = DimPolicy::new(&EmbeddingConfig {
        dimensions: vec![4, 8],
    });
    assert!(import_store(
        &store,
        Cursor::new(bad_dim),
        &multi,
        ImportOptions {
            now: 1_000,
            ..ImportOptions::default()
        },
    )
    .is_err());

    let bad_ver = "{\"type\":\"header\",\"version\":99,\"exported_at\":1000}\n";
    assert!(import_store(
        &store,
        Cursor::new(bad_ver),
        &multi,
        ImportOptions::default(),
    )
    .is_err());
}

#[test]
fn cli_export_and_import_end_to_end() {
    let src_dir = TempDir::new("cli-src");
    let dst_dir = TempDir::new("cli-dst");
    let dump_dir = TempDir::new("cli-dump");
    let dump_file = dump_dir.0.join("cache.ndjson");

    {
        let src = open_store(&src_dir);
        src.put("k-1", &entry("1", 4, 1.0, 1_000, 0)).unwrap();
        src.flush().unwrap();
    }

    let bin = env!("CARGO_BIN_EXE_semantic-cache-server");
    let exp = Command::new(bin)
        .args([
            "export",
            "--db",
            src_dir.0.to_str().unwrap(),
            "--output",
            dump_file.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        exp.status.success(),
        "{:?}",
        String::from_utf8_lossy(&exp.stderr)
    );

    let imp = Command::new(bin)
        .args([
            "import",
            "--db",
            dst_dir.0.to_str().unwrap(),
            "--input",
            dump_file.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        imp.status.success(),
        "{:?}",
        String::from_utf8_lossy(&imp.stderr)
    );
    let stdout = String::from_utf8(imp.stdout).unwrap();
    assert!(stdout.contains("1 importadas"), "{stdout}");

    let dst = open_store(&dst_dir);
    assert_eq!(dst.get("k-1").unwrap().unwrap().prompt, "prompt-1");

    let bad = Command::new(bin)
        .args(["export", "--dim", "0"])
        .output()
        .unwrap();
    assert_eq!(bad.status.code(), Some(2));
}
