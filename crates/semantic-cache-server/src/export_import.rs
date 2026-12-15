//! Ferramenta de exportação e importação de coleções do cache (PR 70/100).
//! Formato NDJSON em streaming com validação de dimensão, TTL e conflitos.

use std::collections::HashSet;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use semantic_cache_rs::{system_unix_secs, CacheEntry, CacheError, CacheStore};
use serde::{Deserialize, Serialize};

use crate::config::Config;
use crate::multi_dim::DimPolicy;
use crate::persistence::SledStore;

/// Versão atual do cabeçalho NDJSON de exportação.
pub const FORMAT_VERSION: u32 = 1;

/// Linha de uso para os subcomandos `export` e `import`.
pub const USAGE: &str = "\
uso:
  semantic-cache-server export [--db CAMINHO] [--output ARQUIVO|-] [--dim N] [--include-expired]
  semantic-cache-server import [--db CAMINHO] [--input ARQUIVO|-] [--on-conflict skip|overwrite|error] [--include-expired]";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ExportLine {
    Header { version: u32, exported_at: u64 },
    Entry { key: String, entry: CacheEntry },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ConflictPolicy {
    #[default]
    Skip,
    Overwrite,
    Error,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ExportOptions {
    pub include_expired: bool,
    pub dimension: Option<usize>,
    pub now: Option<u64>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ImportOptions {
    pub include_expired: bool,
    pub on_conflict: ConflictPolicy,
    pub now: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ExportReport {
    pub exported: usize,
    pub skipped_expired: usize,
    pub skipped_dimension: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ImportReport {
    pub imported: usize,
    pub overwritten: usize,
    pub skipped_expired: usize,
    pub skipped_conflict: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CliArgs {
    pub is_import: bool,
    pub db: Option<PathBuf>,
    pub path: Option<PathBuf>,
    pub dimension: Option<usize>,
    pub include_expired: bool,
    pub on_conflict: ConflictPolicy,
}

/// Interpreta argumentos de `export` ou `import`.
///
/// # Errors
/// Subcomando/opção desconhecida, valor ausente ou inválido.
pub fn parse_cli_args<I: IntoIterator<Item = String>>(
    sub: &str,
    args: I,
) -> Result<CliArgs, String> {
    let is_import = match sub {
        "export" => false,
        "import" => true,
        other => return Err(format!("subcomando desconhecido: {other}")),
    };
    let mut out = CliArgs {
        is_import,
        ..CliArgs::default()
    };
    let mut it = args.into_iter();
    let next = |it: &mut I::IntoIter, f: &str| it.next().ok_or_else(|| format!("{f} sem valor"));
    let io_path = |s: String| (s != "-").then(|| PathBuf::from(s));

    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--db" => out.db = Some(PathBuf::from(next(&mut it, "--db")?)),
            "--include-expired" => out.include_expired = true,
            "--output" if !is_import => out.path = io_path(next(&mut it, "--output")?),
            "--dim" if !is_import => {
                let raw = next(&mut it, "--dim")?;
                let d: usize = raw.parse().map_err(|_| format!("--dim inválido: {raw}"))?;
                if d == 0 {
                    return Err("--dim deve ser maior que zero".into());
                }
                out.dimension = Some(d);
            }
            "--input" if is_import => out.path = io_path(next(&mut it, "--input")?),
            "--on-conflict" if is_import => {
                out.on_conflict = match next(&mut it, "--on-conflict")?.as_str() {
                    "skip" => ConflictPolicy::Skip,
                    "overwrite" => ConflictPolicy::Overwrite,
                    "error" => ConflictPolicy::Error,
                    other => return Err(format!("--on-conflict inválido: {other}")),
                };
            }
            other => return Err(format!("opção desconhecida: {other}")),
        }
    }
    Ok(out)
}

/// Exporta entradas do [`SledStore`] em NDJSON.
///
/// # Errors
/// Erro de leitura do `sled` ou escrita/serialização.
pub fn export_store<W: Write>(
    store: &SledStore,
    writer: &mut W,
    opts: ExportOptions,
) -> Result<ExportReport, CacheError> {
    let now = opts.now.unwrap_or_else(system_unix_secs);
    let hdr = ExportLine::Header {
        version: FORMAT_VERSION,
        exported_at: now,
    };
    write_line(writer, &hdr)?;
    let mut rep = ExportReport::default();
    for item in store.entries() {
        let (key, entry) = item?;
        if !opts.include_expired && entry.is_expired(now) {
            rep.skipped_expired += 1;
            continue;
        }
        if opts.dimension.is_some_and(|w| w != entry.embedding.dim()) {
            rep.skipped_dimension += 1;
            continue;
        }
        write_line(writer, &ExportLine::Entry { key, entry })?;
        rep.exported += 1;
    }
    writer.flush().map_err(|e| CacheError::Io(e.to_string()))?;
    Ok(rep)
}

/// Importa NDJSON para o [`SledStore`] validando dimensão, TTL e conflitos.
///
/// # Errors
/// NDJSON inválido, versão incompatível, violação de [`DimPolicy`] ou conflito.
pub fn import_store<R: BufRead>(
    store: &SledStore,
    reader: R,
    policy: &DimPolicy,
    opts: ImportOptions,
) -> Result<ImportReport, CacheError> {
    let now = opts.now.unwrap_or_else(system_unix_secs);
    let mut cur_dim = store
        .entries()
        .next()
        .transpose()?
        .map_or(0, |(_, e)| e.embedding.dim());
    let (mut seen, mut rep) = (HashSet::new(), ImportReport::default());

    for (idx, line_res) in reader.lines().enumerate() {
        let ln = idx + 1;
        let line = line_res.map_err(|e| CacheError::Io(format!("linha {ln}: {e}")))?;
        if line.trim().is_empty() {
            continue;
        }
        match serde_json::from_str::<ExportLine>(line.trim())
            .map_err(|e| CacheError::Serialization(format!("linha {ln}: {e}")))?
        {
            ExportLine::Header { version, .. } if version != FORMAT_VERSION => {
                return Err(CacheError::corrupted(format!(
                    "versão não suportada: {version}"
                )));
            }
            ExportLine::Header { .. } => {}
            ExportLine::Entry { key, entry } => {
                if key.is_empty() {
                    return Err(CacheError::Serialization(format!(
                        "linha {ln}: chave vazia"
                    )));
                }
                validate_embedding(&entry.embedding.data, ln)?;
                let dim = entry.embedding.dim();
                policy
                    .check(dim, cur_dim)
                    .map_err(|m| CacheError::Serialization(format!("linha {ln}: {m}")))?;
                if !opts.include_expired && entry.is_expired(now) {
                    rep.skipped_expired += 1;
                    continue;
                }
                if !seen.insert(key.clone()) || store.get(&key)?.is_some() {
                    match opts.on_conflict {
                        ConflictPolicy::Skip => {
                            rep.skipped_conflict += 1;
                            continue;
                        }
                        ConflictPolicy::Error => {
                            return Err(CacheError::Internal(format!(
                                "linha {ln}: chave duplicada '{key}'"
                            )))
                        }
                        ConflictPolicy::Overwrite => rep.overwritten += 1,
                    }
                } else {
                    rep.imported += 1;
                }
                store.put(&key, &entry)?;
                if cur_dim == 0 && !policy.is_multi() {
                    cur_dim = dim;
                }
            }
        }
    }
    store.flush()?;
    Ok(rep)
}

/// Executa o subcomando CLI `export` ou `import`.
pub fn run_cli(sub: &str) -> ExitCode {
    let Ok(cmd) =
        parse_cli_args(sub, std::env::args().skip(2)).map_err(|e| eprintln!("{e}\n{USAGE}"))
    else {
        return ExitCode::from(2);
    };
    let Ok(cfg) = Config::load().map_err(|e| eprintln!("erro de configuração: {e}")) else {
        return ExitCode::from(2);
    };
    let Some(db_path) = cmd.db.as_ref().or(cfg.persistence.path.as_ref()) else {
        eprintln!("erro de configuração: informe --db ou [persistence].path");
        return ExitCode::from(2);
    };
    let Ok(store) = SledStore::open(db_path, &cfg.persistence).map_err(|e| eprintln!("{sub}: {e}"))
    else {
        return ExitCode::FAILURE;
    };
    if !cmd.is_import {
        let opts = ExportOptions {
            include_expired: cmd.include_expired,
            dimension: cmd.dimension,
            now: None,
        };
        let res = match cmd.path {
            Some(p) => File::create(p)
                .map_err(io_err)
                .and_then(|f| export_store(&store, &mut BufWriter::new(f), opts)),
            None => export_store(&store, &mut BufWriter::new(std::io::stdout().lock()), opts),
        };
        return finish(
            sub,
            res.map(|r| {
                eprintln!(
                    "export: {} ({} exp, {} dim)",
                    r.exported, r.skipped_expired, r.skipped_dimension
                );
            }),
        );
    }
    let opts = ImportOptions {
        include_expired: cmd.include_expired,
        on_conflict: cmd.on_conflict,
        now: None,
    };
    let policy = DimPolicy::new(&cfg.embedding);
    let res = match cmd.path {
        Some(p) => File::open(p)
            .map_err(io_err)
            .and_then(|f| import_store(&store, BufReader::new(f), &policy, opts)),
        None => import_store(
            &store,
            BufReader::new(std::io::stdin().lock()),
            &policy,
            opts,
        ),
    };
    finish(
        sub,
        res.map(|r| {
            println!(
                "import: {} novas, {} sobrescritas ({} conflitos, {} exp)",
                r.imported, r.overwritten, r.skipped_conflict, r.skipped_expired
            );
        }),
    )
}

fn io_err(e: impl std::fmt::Display) -> CacheError {
    CacheError::Io(e.to_string())
}

fn finish(sub: &str, res: Result<(), CacheError>) -> ExitCode {
    res.map_or_else(
        |e| {
            eprintln!("{sub}: {e}");
            ExitCode::FAILURE
        },
        |()| ExitCode::SUCCESS,
    )
}

fn validate_embedding(data: &[f32], ln: usize) -> Result<(), CacheError> {
    let n: f64 = data.iter().map(|&x| f64::from(x).powi(2)).sum();
    if data.is_empty() || data.iter().any(|x| !x.is_finite()) || !(n > 0.0 && n.is_finite()) {
        return Err(CacheError::Serialization(format!(
            "linha {ln}: embedding inválido"
        )));
    }
    Ok(())
}

fn write_line<W: Write>(w: &mut W, line: &ExportLine) -> Result<(), CacheError> {
    serde_json::to_writer(&mut *w, line).map_err(|e| CacheError::Serialization(e.to_string()))?;
    w.write_all(b"\n").map_err(io_err)
}
