//! Métricas de precisão semântica (PR 78/100): distingue `exact_hit` vs
//! `semantic_hit` vs `miss` e mantém histograma de score de similaridade
//! sem trava no caminho quente (`AtomicU64`).

use std::fmt::Write;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use serde::Serialize;

/// Limiar de score para considerar um acerto vetorial como exato (`score ≈ 1.0`).
pub const EXACT_SCORE_MIN: f32 = 0.9999;

/// Buckets do histograma `semantic_cache_hit_similarity_score` (8 + `+Inf` = 9).
pub const SCORE_BUCKETS: [(f32, &str); 8] = [
    (0.70, "0.70"),
    (0.80, "0.80"),
    (0.85, "0.85"),
    (0.90, "0.90"),
    (0.92, "0.92"),
    (0.95, "0.95"),
    (0.98, "0.98"),
    (1.00, "1.0"),
];

const LABELS: [&str; 3] = ["exact_hit", "semantic_hit", "miss"];
static PRECISION: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static SCORE_COUNTS: [[AtomicU64; SCORE_BUCKETS.len() + 1]; 2] =
    [const { [const { AtomicU64::new(0) }; SCORE_BUCKETS.len() + 1] }; 2];
static SCORE_SUM_MICROS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Classificação de precisão de um lookup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrecisionKind {
    ExactHit,
    SemanticHit,
    Miss,
}

/// Resumo JSON de precisão exposto em `GET /metrics/semantic`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PrecisionSnapshot {
    pub exact_hits: u64,
    pub semantic_hits: u64,
    pub misses: u64,
    pub exact_hit_ratio: f64,
    pub semantic_hit_ratio: f64,
    pub avg_hit_score: f64,
}

/// Classifica um acerto: bypass de prompt normalizado ou `score >= 0.9999`.
#[must_use]
pub fn classify_hit(from_bypass: bool, score: f32) -> PrecisionKind {
    if from_bypass || score >= EXACT_SCORE_MIN {
        PrecisionKind::ExactHit
    } else {
        PrecisionKind::SemanticHit
    }
}

/// Registra um hit (`exact_hit` ou `semantic_hit`) e observa `score` no histograma.
pub fn record_hit(from_bypass: bool, score: f32) {
    let idx = match classify_hit(from_bypass, score) {
        PrecisionKind::ExactHit => 0,
        PrecisionKind::SemanticHit => 1,
        PrecisionKind::Miss => 2,
    };
    PRECISION[idx].fetch_add(1, Relaxed);
    let clamped = if score.is_finite() {
        score.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let at = SCORE_BUCKETS.partition_point(|&(le, _)| le < clamped);
    SCORE_COUNTS[idx][at].fetch_add(1, Relaxed);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let micros = (f64::from(clamped) * 1_000_000.0).round() as u64;
    SCORE_SUM_MICROS[idx].fetch_add(micros, Relaxed);
}

/// Registra um miss.
pub fn record_miss() {
    PRECISION[2].fetch_add(1, Relaxed);
}

/// Snapshot atual dos contadores e razões de precisão.
#[must_use]
pub fn snapshot() -> PrecisionSnapshot {
    let (exact_hits, semantic_hits, misses) = (
        PRECISION[0].load(Relaxed),
        PRECISION[1].load(Relaxed),
        PRECISION[2].load(Relaxed),
    );
    let total = (exact_hits + semantic_hits + misses).max(1);
    let total_hits = (exact_hits + semantic_hits).max(1);
    let sum_micros = SCORE_SUM_MICROS[0].load(Relaxed) + SCORE_SUM_MICROS[1].load(Relaxed);
    #[allow(clippy::cast_precision_loss)]
    let (exact_hit_ratio, semantic_hit_ratio, avg_hit_score) = (
        exact_hits as f64 / total as f64,
        semantic_hits as f64 / total as f64,
        (sum_micros as f64 / 1_000_000.0) / total_hits as f64,
    );
    PrecisionSnapshot {
        exact_hits,
        semantic_hits,
        misses,
        exact_hit_ratio,
        semantic_hit_ratio,
        avg_hit_score,
    }
}

/// Emite as famílias `semantic_cache_lookup_precision_total` e
/// `semantic_cache_hit_similarity_score` no formato texto Prometheus.
pub fn render_prometheus(out: &mut String) {
    out.push_str(
        "# HELP semantic_cache_lookup_precision_total Lookups classificados por precisão (exact_hit, semantic_hit, miss).\n\
         # TYPE semantic_cache_lookup_precision_total counter\n",
    );
    for (idx, lbl) in LABELS.iter().enumerate() {
        let v = PRECISION[idx].load(Relaxed);
        let _ = writeln!(
            out,
            r#"semantic_cache_lookup_precision_total{{kind="{lbl}"}} {v}"#
        );
    }
    out.push_str(
        "# HELP semantic_cache_hit_similarity_score Distribuição do score de similaridade nos acertos do cache.\n\
         # TYPE semantic_cache_hit_similarity_score histogram\n",
    );
    for (idx, lbl) in ["exact_hit", "semantic_hit"].iter().enumerate() {
        let mut cum = 0u64;
        for (i, &(_, le)) in SCORE_BUCKETS.iter().enumerate() {
            cum += SCORE_COUNTS[idx][i].load(Relaxed);
            let _ = writeln!(
                out,
                r#"semantic_cache_hit_similarity_score_bucket{{kind="{lbl}",le="{le}"}} {cum}"#
            );
        }
        cum += SCORE_COUNTS[idx][SCORE_BUCKETS.len()].load(Relaxed);
        #[allow(clippy::cast_precision_loss)]
        let sum = SCORE_SUM_MICROS[idx].load(Relaxed) as f64 / 1_000_000.0;
        let _ = writeln!(
            out,
            "semantic_cache_hit_similarity_score_bucket{{kind=\"{lbl}\",le=\"+Inf\"}} {cum}\n\
             semantic_cache_hit_similarity_score_count{{kind=\"{lbl}\"}} {cum}\n\
             semantic_cache_hit_similarity_score_sum{{kind=\"{lbl}\"}} {sum}"
        );
    }
}
