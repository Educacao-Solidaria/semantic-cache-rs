//! Exportação e recuperação atômica de snapshots binários do índice vetorial.

use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use crate::codec::{BinaryCodec, BincodeCodec};
use crate::domain::{Vector, VectorError};
use crate::error::CacheError;
use crate::hash_fast::xxhash64;
use crate::index::{HnswConfig, HnswIndex, KnnIndex, SpaceMetric, VectorIndex};

/// Assinatura mágica (`SCSN`) e versão do envelope de snapshot vetorial.
pub const SNAPSHOT_MAGIC: [u8; 4] = *b"SCSN";
pub const SNAPSHOT_VERSION: u16 = 1;
pub const HEADER_LEN: usize = 16;
pub const DEFAULT_SNAPSHOT_MAX_BYTES: usize = 256 * 1024 * 1024;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Entrada serializada de um vetor ativo no índice.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SnapshotRecord {
    pub key: String,
    pub vector: Vec<f32>,
}

/// Metadados retornados após gravação atômica de um snapshot em disco.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SnapshotMeta {
    pub bytes_written: usize,
    pub entry_count: usize,
    pub checksum: u64,
    pub dimension: usize,
}

#[derive(Serialize, Deserialize)]
struct SnapshotPayload {
    dimension: usize,
    metric: u8,
    created_at_secs: u64,
    entries: Vec<SnapshotRecord>,
}

/// Dump consistente em memória de um índice vetorial pronto para persistência atômica.
#[derive(Debug, Clone, PartialEq)]
pub struct VectorSnapshot {
    pub dimension: usize,
    pub metric: SpaceMetric,
    pub created_at_secs: u64,
    pub entries: Vec<SnapshotRecord>,
}

fn metric_to_u8(metric: SpaceMetric) -> u8 {
    match metric {
        SpaceMetric::Cosine => 0,
        SpaceMetric::DotProduct => 1,
        SpaceMetric::Euclidean => 2,
    }
}

fn metric_from_u8(code: u8) -> Result<SpaceMetric, CacheError> {
    match code {
        0 => Ok(SpaceMetric::Cosine),
        1 => Ok(SpaceMetric::DotProduct),
        2 => Ok(SpaceMetric::Euclidean),
        _ => Err(CacheError::corrupted(format!(
            "metrica de snapshot desconhecida: {code}"
        ))),
    }
}

impl VectorSnapshot {
    #[must_use]
    pub fn from_knn(index: &KnnIndex, created_at_secs: u64) -> Self {
        let entries = index
            .iter()
            .map(|(k, v)| SnapshotRecord {
                key: k.to_owned(),
                vector: v.to_vec(),
            })
            .collect();
        Self {
            dimension: index.dimension(),
            metric: index.metric(),
            created_at_secs,
            entries,
        }
    }

    #[must_use]
    pub fn from_hnsw(index: &HnswIndex, created_at_secs: u64) -> Self {
        let entries = index
            .iter()
            .map(|(k, v)| SnapshotRecord {
                key: k.to_owned(),
                vector: v.to_vec(),
            })
            .collect();
        Self {
            dimension: index.dimension(),
            metric: index.metric(),
            created_at_secs,
            entries,
        }
    }

    /// Constrói e valida um snapshot a partir de entradas brutas.
    ///
    /// # Errors
    /// Retorna erro se `dimension == 0`, se algum vetor divergir da dimensão ou tiver componente não finita.
    pub fn from_entries(
        dimension: usize,
        metric: SpaceMetric,
        created_at_secs: u64,
        entries: Vec<SnapshotRecord>,
    ) -> Result<Self, CacheError> {
        let snap = Self {
            dimension,
            metric,
            created_at_secs,
            entries,
        };
        snap.validate()?;
        Ok(snap)
    }

    /// # Errors
    /// Retorna erro caso `dimension == 0` ou alguma entrada possua dimensão inválida ou não finita.
    pub fn validate(&self) -> Result<(), CacheError> {
        if self.dimension == 0 {
            return Err(CacheError::Vector(VectorError::EmptyVector));
        }
        for rec in &self.entries {
            if rec.vector.len() != self.dimension {
                return Err(CacheError::corrupted(format!(
                    "registro '{}' com dimensao {} != {}",
                    rec.key,
                    rec.vector.len(),
                    self.dimension
                )));
            }
            if !rec.vector.iter().all(|x| x.is_finite()) {
                return Err(CacheError::corrupted(format!(
                    "registro '{}' com float nao finito",
                    rec.key
                )));
            }
        }
        Ok(())
    }

    /// Serializa o snapshot com cabeçalho `SCSN`, versão e checksum `xxHash64`.
    ///
    /// # Errors
    /// Retorna erro na validação dos vetores ou falha de serialização bincode.
    pub fn encode(&self) -> Result<Vec<u8>, CacheError> {
        self.validate()?;
        let metric_byte = metric_to_u8(self.metric);
        let payload = BincodeCodec::new(DEFAULT_SNAPSHOT_MAX_BYTES).encode(&SnapshotPayload {
            dimension: self.dimension,
            metric: metric_byte,
            created_at_secs: self.created_at_secs,
            entries: self.entries.clone(),
        })?;
        let checksum = xxhash64(&payload, 0);
        let mut out = Vec::with_capacity(HEADER_LEN + payload.len());
        out.extend_from_slice(&SNAPSHOT_MAGIC);
        out.extend_from_slice(&SNAPSHOT_VERSION.to_le_bytes());
        out.push(metric_byte);
        out.push(0);
        out.extend_from_slice(&checksum.to_le_bytes());
        out.extend_from_slice(&payload);
        Ok(out)
    }

    /// Decodifica e verifica cabeçalho e integridade (`xxHash64`) de bytes de snapshot.
    ///
    /// # Errors
    /// Retorna [`CacheError::CorruptedData`] se cabeçalho, versão ou checksum falharem.
    pub fn decode(bytes: &[u8]) -> Result<Self, CacheError> {
        Self::decode_with_limit(bytes, DEFAULT_SNAPSHOT_MAX_BYTES)
    }

    /// # Errors
    /// Retorna [`CacheError::CorruptedData`] em corrupção/adulteração ou [`CacheError::Serialization`] acima de `max_bytes`.
    pub fn decode_with_limit(bytes: &[u8], max_bytes: usize) -> Result<Self, CacheError> {
        if bytes.len() < HEADER_LEN || bytes[..4] != SNAPSHOT_MAGIC {
            return Err(CacheError::corrupted("snapshot sem cabecalho SCSN valido"));
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != SNAPSHOT_VERSION {
            return Err(CacheError::corrupted(format!(
                "versao de snapshot nao suportada: {version}"
            )));
        }
        let header_metric = metric_from_u8(bytes[6])?;
        let expected_sum = u64::from_le_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]);
        let payload_bytes = &bytes[HEADER_LEN..];
        let actual_sum = xxhash64(payload_bytes, 0);
        if actual_sum != expected_sum {
            return Err(CacheError::corrupted(format!(
                "checksum xxHash64 invalido: esperado {expected_sum:#018x}, obtido {actual_sum:#018x}"
            )));
        }
        let payload: SnapshotPayload =
            BincodeCodec::new(max_bytes)
                .decode(payload_bytes)
                .map_err(|e| match e {
                    CacheError::Serialization(msg) if msg.contains("tamanho maximo") => {
                        CacheError::Serialization(msg)
                    }
                    other => CacheError::corrupted(other.to_string()),
                })?;
        let metric = metric_from_u8(payload.metric)?;
        if metric != header_metric {
            return Err(CacheError::corrupted("divergencia de metrica no cabecalho"));
        }
        let snap = Self {
            dimension: payload.dimension,
            metric,
            created_at_secs: payload.created_at_secs,
            entries: payload.entries,
        };
        snap.validate()?;
        Ok(snap)
    }

    /// Grava o snapshot em arquivo temporário irmão, executa `fsync` e substitui
    /// o destino atomicamente via `rename`.
    ///
    /// # Errors
    /// Retorna [`CacheError::Io`] ou erro de serialização, removendo temporários em caso de falha.
    pub fn export_atomic(&self, path: &Path) -> Result<SnapshotMeta, CacheError> {
        let bytes = self.encode()?;
        let checksum = u64::from_le_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]);
        write_atomic_bytes(path, &bytes)?;
        Ok(SnapshotMeta {
            bytes_written: bytes.len(),
            entry_count: self.entries.len(),
            checksum,
            dimension: self.dimension,
        })
    }

    /// Preserva a versão anterior válida em `backup_path` (também atomicamente) antes
    /// de substituir `path`.
    ///
    /// # Errors
    /// Propaga erros de I/O ou codificação.
    pub fn export_with_backup(
        &self,
        path: &Path,
        backup_path: &Path,
    ) -> Result<SnapshotMeta, CacheError> {
        if path.exists() {
            let previous = fs::read(path)?;
            write_atomic_bytes(backup_path, &previous)?;
        }
        self.export_atomic(path)
    }

    /// Lê e valida integralmente um arquivo de snapshot.
    ///
    /// # Errors
    /// Retorna erro de I/O ou corrupção caso o arquivo esteja ausente ou adulterado.
    pub fn load_verified(path: &Path) -> Result<Self, CacheError> {
        let bytes = fs::read(path)?;
        Self::decode(&bytes)
    }

    /// Tenta carregar `primary` e recorre ao `backup` caso `primary` falte ou esteja corrompido.
    ///
    /// # Errors
    /// Retorna erro se ambos `primary` e `backup` falharem na leitura/validação.
    pub fn load_verified_or_backup(primary: &Path, backup: &Path) -> Result<Self, CacheError> {
        match Self::load_verified(primary) {
            Ok(snap) => Ok(snap),
            Err(primary_err) => Self::load_verified(backup).map_err(|_| primary_err),
        }
    }

    /// Reconstrói um [`KnnIndex`] exato a partir das entradas do snapshot.
    ///
    /// # Errors
    /// Retorna erro se o snapshot for inválido ou incompatível com `KnnIndex`.
    pub fn restore_knn(&self) -> Result<KnnIndex, CacheError> {
        let mut idx = KnnIndex::with_metric(self.dimension, self.metric)?;
        let _ = self.restore_into(&mut idx)?;
        Ok(idx)
    }

    /// Reconstrói um [`HnswIndex`] a partir das entradas do snapshot.
    ///
    /// # Errors
    /// Retorna erro se a configuração ou os vetores forem inválidos.
    pub fn restore_hnsw(&self, config: HnswConfig) -> Result<HnswIndex, CacheError> {
        let mut idx = HnswIndex::with_config(self.dimension, self.metric, config)?;
        let _ = self.restore_into(&mut idx)?;
        Ok(idx)
    }

    /// Popula qualquer [`VectorIndex`] com os registros deste snapshot.
    ///
    /// # Errors
    /// Propaga erros de inserção do índice de destino.
    pub fn restore_into(&self, index: &mut dyn VectorIndex) -> Result<usize, CacheError> {
        self.validate()?;
        for rec in &self.entries {
            let vec = Vector::new(rec.vector.clone())?;
            index.upsert(rec.key.clone(), &vec)?;
        }
        Ok(self.entries.len())
    }
}

fn temp_sibling(path: &Path) -> PathBuf {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("snapshot");
    path.with_file_name(format!(".{name}.tmp.{pid}.{seq}"))
}

fn write_atomic_bytes(path: &Path, bytes: &[u8]) -> Result<(), CacheError> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let tmp = temp_sibling(path);
    let write_res = (|| -> Result<(), CacheError> {
        let mut file = OpenOptions::new().write(true).create_new(true).open(&tmp)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp, path)?;
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            if let Ok(dir) = File::open(parent) {
                let _ = dir.sync_all();
            }
        }
        Ok(())
    })();
    if write_res.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    write_res
}
