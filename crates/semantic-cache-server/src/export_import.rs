//! Ferramenta de exportação e importação de coleções do cache (PR 70/100).
//!
//! Usa formato NDJSON em streaming (uma linha JSON por registro) para exportar
//! e importar entradas do [`SledStore`] com validação de dimensão
//! ([`DimPolicy`]), TTL e política de conflito para chaves duplicadas.

use std::collections::{BTreeSet, HashSet};
use std::io::{BufRead, Write};
use std::path::PathBuf;

use semantic_cache_rs::{system_unix_secs, CacheEntry, CacheError, CacheStore};
use serde::{Deserialize, Serialize};

use crate::multi_dim::DimPolicy;
use crate::persistence::SledStore;

/// Versão atual do cabeçalho NDJSON de exportação.
pub const FORMAT_VERSION: u32 = 1;

/// Linha do fluxo NDJSON: cabeçalho de versão ou entrada do cache.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ExportLine {
    Header { version: u32, exported_at: u64 },
    Entry { key: String, entry: CacheEntry },
}

/// Política para chaves já existentes durante a importação.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ConflictPolicy {
    /// Mantém a entrada existente e ignora a importada.
    #[default]
    Skip,
    /// Sobrescreve a entrada existente.
    Overwrite,
    /// Interrompe a importação ao encontrar chave duplicada.
    Error,
}

/// Opções de exportação.
#[derive(Debug, Clone, Copy)]
pub struct ExportOptions {
    /// Inclui entradas já expiradas segundo `now`.
    pub include_expired: bool,
    /// Se definido, exporta apenas entradas com essa dimensão de embedding.
    pub dimension: Option<usize>,
    /// Timestamp Unix usado para checar expiração.
    pub now: u64,
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self {
            include_expired: false,
            dimension: None,
            now: system_unix_secs(),
        }
    }
}

/// Opções de importação.
#[derive(Debug, Clone, Copy)]
pub struct ImportOptions {
    /// Inclui entradas já expiradas segundo `now`.
    pub include_expired: bool,
    /// Política de tratamento de chaves duplicadas.
    pub on_conflict: ConflictPolicy,
    /// Timestamp Unix usado para checar expiração.
    pub now: u64,
}

impl Default for ImportOptions {
    fn default() -> Self {
        Self {
            include_expired: false,
            on_conflict: ConflictPolicy::Skip,
            now: system_unix_secs(),
        }
    }
}

/// Resumo retornado por [`export_store`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ExportReport {
    pub exported: usize,
    pub skipped_expired: usize,
    pub skipped_dimension: usize,
    pub dimensions: BTreeSet<usize>,
}

/// Resumo retornado por [`import_store`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ImportReport {
    pub imported: usize,
    pub overwritten: usize,
    pub skipped_expired: usize,
    pub skipped_conflict: usize,
    pub dimensions: BTreeSet<usize>,
}

/// Subcomando CLI (`export` ou `import`) já interpretado.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CliCommand {
    Export {
        db: Option<PathBuf>,
        output: Option<PathBuf>,
        dimension: Option<usize>,
        include_expired: bool,
    },
    Import {
        db: Option<PathBuf>,
        input: Option<PathBuf>,
        on_conflict: ConflictPolicy,
        include_expired: bool,
    },
}

/// Linha de uso para os subcomandos `export` e `import`.
pub const USAGE: &str = "\
uso:
  semantic-cache-server export [--db CAMINHO] [--output ARQUIVO|-] [--dim N] [--include-expired]
  semantic-cache-server import [--db CAMINHO] [--input ARQUIVO|-] [--on-conflict skip|overwrite|error] [--include-expired]";

/// Interpreta os argumentos de `export` ou `import` (após o nome do subcomando).
///
/// # Errors
/// Retorna mensagem descritiva se houver opção desconhecida, valor ausente ou inválido.
pub fn parse_cli_args<I: IntoIterator<Item = String>>(
    subcommand: &str,
    args: I,
) -> Result<CliCommand, String> {
    let mut args = args.into_iter();
    let mut db = None;
    let mut file = None;
    let mut dimension = None;
    let mut include_expired = false;
    let mut on_conflict = ConflictPolicy::Skip;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--db" => db = Some(PathBuf::from(next_val(&mut args, "--db")?)),
            "--include-expired" => include_expired = true,
            "--output" if subcommand == "export" => {
                file = parse_stdio_path(&next_val(&mut args, "--output")?);
            }
            "--dim" if subcommand == "export" => {
                let raw = next_val(&mut args, "--dim")?;
                let dim = raw
                    .parse::<usize>()
                    .map_err(|_| format!("--dim inválido: {raw}"))?;
                if dim == 0 {
                    return Err("--dim deve ser maior que zero".to_owned());
                }
                dimension = Some(dim);
            }
            "--input" if subcommand == "import" => {
                file = parse_stdio_path(&next_val(&mut args, "--input")?);
            }
            "--on-conflict" if subcommand == "import" => {
                on_conflict = match next_val(&mut args, "--on-conflict")?.as_str() {
                    "skip" => ConflictPolicy::Skip,
                    "overwrite" => ConflictPolicy::Overwrite,
                    "error" => ConflictPolicy::Error,
                    other => return Err(format!("--on-conflict inválido: {other}")),
                };
            }
            other => return Err(format!("opção desconhecida: {other}")),
        }
    }

    match subcommand {
        "export" => Ok(CliCommand::Export {
            db,
            output: file,
            dimension,
            include_expired,
        }),
        "import" => Ok(CliCommand::Import {
            db,
            input: file,
            on_conflict,
            include_expired,
        }),
        other => Err(format!("subcomando desconhecido: {other}")),
    }
}

fn next_val<I: Iterator<Item = String>>(args: &mut I, flag: &str) -> Result<String, String> {
    args.next().ok_or_else(|| format!("{flag} sem valor"))
}

fn parse_stdio_path(s: &str) -> Option<PathBuf> {
    (s != "-").then(|| PathBuf::from(s))
}

/// Exporta as entradas do [`SledStore`] em formato NDJSON para `writer`.
///
/// # Errors
/// Falha se houver erro de leitura no `sled` ou erro de escrita/serialização.
pub fn export_store<W: Write>(
    store: &SledStore,
    writer: &mut W,
    options: ExportOptions,
) -> Result<ExportReport, CacheError> {
    let header = ExportLine::Header {
        version: FORMAT_VERSION,
        exported_at: options.now,
    };
    write_ndjson_line(writer, &header)?;

    let mut report = ExportReport::default();
    for item in store.entries() {
        let (key, entry) = item?;
        if !options.include_expired && entry.is_expired(options.now) {
            report.skipped_expired += 1;
            continue;
        }
        let dim = entry.embedding.dim();
        if options.dimension.is_some_and(|want| want != dim) {
            report.skipped_dimension += 1;
            continue;
        }
        write_ndjson_line(writer, &ExportLine::Entry { key, entry })?;
        report.exported += 1;
        report.dimensions.insert(dim);
    }
    writer
        .flush()
        .map_err(|e| CacheError::Io(format!("erro ao gravar exportação: {e}")))?;
    Ok(report)
}

/// Importa entradas NDJSON de `reader` para o [`SledStore`], validando formato,
/// embedding, dimensão ([`DimPolicy`]), TTL e conflitos.
///
/// # Errors
/// Falha se o NDJSON estiver malformado, a versão for incompatível, o embedding
/// ou dimensão violar a política, houver conflito com `ConflictPolicy::Error`,
/// ou ocorrer erro no `sled`.
pub fn import_store<R: BufRead>(
    store: &SledStore,
    reader: R,
    policy: &DimPolicy,
    options: ImportOptions,
) -> Result<ImportReport, CacheError> {
    let mut current_dim = existing_dimension(store)?;
    let mut seen_keys = HashSet::new();
    let mut report = ImportReport::default();

    for (idx, line_res) in reader.lines().enumerate() {
        let line_no = idx + 1;
        let line = line_res.map_err(|e| CacheError::Io(format!("linha {line_no}: {e}")))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parsed: ExportLine = serde_json::from_str(trimmed)
            .map_err(|e| CacheError::Serialization(format!("linha {line_no}: {e}")))?;

        match parsed {
            ExportLine::Header { version, .. } => {
                if version != FORMAT_VERSION {
                    return Err(CacheError::corrupted(format!(
                        "versão de exportação não suportada: {version} (esperada {FORMAT_VERSION})"
                    )));
                }
            }
            ExportLine::Entry { key, entry } => {
                if key.is_empty() {
                    return Err(CacheError::Serialization(format!(
                        "linha {line_no}: chave vazia"
                    )));
                }
                validate_embedding(&entry.embedding.data, line_no)?;
                let dim = entry.embedding.dim();
                policy
                    .check(dim, current_dim)
                    .map_err(|msg| CacheError::Serialization(format!("linha {line_no}: {msg}")))?;

                if !options.include_expired && entry.is_expired(options.now) {
                    report.skipped_expired += 1;
                    continue;
                }

                let exists = !seen_keys.insert(key.clone()) || store.get(&key)?.is_some();
                if exists {
                    match options.on_conflict {
                        ConflictPolicy::Skip => {
                            report.skipped_conflict += 1;
                            continue;
                        }
                        ConflictPolicy::Error => {
                            return Err(CacheError::Internal(format!(
                                "linha {line_no}: chave duplicada '{key}'"
                            )));
                        }
                        ConflictPolicy::Overwrite => {
                            report.overwritten += 1;
                        }
                    }
                } else {
                    report.imported += 1;
                }

                store.put(&key, &entry)?;
                if current_dim == 0 && !policy.is_multi() {
                    current_dim = dim;
                }
                report.dimensions.insert(dim);
            }
        }
    }

    store.flush()?;
    Ok(report)
}

fn existing_dimension(store: &SledStore) -> Result<usize, CacheError> {
    if let Some(first) = store.entries().next() {
        let (_, entry) = first?;
        return Ok(entry.embedding.dim());
    }
    Ok(0)
}

fn validate_embedding(data: &[f32], line_no: usize) -> Result<(), CacheError> {
    let norm_sq: f64 = data.iter().map(|&x| f64::from(x).powi(2)).sum();
    if data.is_empty()
        || data.iter().any(|x| !x.is_finite())
        || !(norm_sq > 0.0 && norm_sq.is_finite())
    {
        return Err(CacheError::Serialization(format!(
            "linha {line_no}: embedding vazio, não finito ou de norma zero"
        )));
    }
    Ok(())
}

fn write_ndjson_line<W: Write>(writer: &mut W, line: &ExportLine) -> Result<(), CacheError> {
    serde_json::to_writer(&mut *writer, line)
        .map_err(|e| CacheError::Serialization(format!("erro ao serializar NDJSON: {e}")))?;
    writer
        .write_all(b"\n")
        .map_err(|e| CacheError::Io(format!("erro ao escrever linha NDJSON: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(sub: &str, s: &str) -> Result<CliCommand, String> {
        parse_cli_args(sub, s.split_whitespace().map(str::to_owned))
    }

    #[test]
    fn parses_export_and_import_cli_args() {
        assert_eq!(
            args(
                "export",
                "--db /tmp/db --output /tmp/out.ndjson --dim 384 --include-expired"
            ),
            Ok(CliCommand::Export {
                db: Some(PathBuf::from("/tmp/db")),
                output: Some(PathBuf::from("/tmp/out.ndjson")),
                dimension: Some(384),
                include_expired: true,
            })
        );
        assert_eq!(
            args("export", "--output -"),
            Ok(CliCommand::Export {
                db: None,
                output: None,
                dimension: None,
                include_expired: false,
            })
        );
        assert_eq!(
            args("import", "--input - --on-conflict overwrite"),
            Ok(CliCommand::Import {
                db: None,
                input: None,
                on_conflict: ConflictPolicy::Overwrite,
                include_expired: false,
            })
        );
        assert!(args("export", "--dim 0").is_err());
        assert!(args("import", "--on-conflict invalid").is_err());
        assert!(args("export", "--unknown").is_err());
    }
}
