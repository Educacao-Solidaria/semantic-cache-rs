//! Avaliador offline de falsos positivos e acurácia semântica (PR 82/100).
//! Analisa pares `(query, candidate, should_hit)`, calcula distância de cosseno,
//! varredura de thresholds (TP/FP/TN/FN, precisão, recall, FPR) e recomenda o
//! threshold seguro para um `target_fpr`.

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::process::ExitCode;

use semantic_cache_rs::{CacheError, Vector};
use serde::{Deserialize, Serialize};

/// Thresholds padrão da varredura.
pub const DEFAULT_THRESHOLDS: [f32; 7] = [0.75, 0.80, 0.85, 0.90, 0.92, 0.95, 0.98];
const DIST_BUCKETS: [f32; 7] = [0.02, 0.05, 0.10, 0.20, 0.40, 1.00, 2.00];

/// Linha de uso do subcomando CLI `eval-accuracy`.
pub const USAGE: &str =
    "uso: semantic-cache-server eval-accuracy [--input ARQUIVO|-] [--target-fpr 0.02] [--thresholds 0.80,0.85,0.90,0.92,0.95] [--json]";

/// Par rotulado para avaliação offline.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct EvalPair {
    pub query: Vec<f32>,
    pub candidate: Vec<f32>,
    pub should_hit: bool,
}

/// Métricas de matriz de confusão em um threshold.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ThresholdMetrics {
    pub threshold: f32,
    pub tp: usize,
    pub fp: usize,
    pub tn: usize,
    pub fn_count: usize,
    pub precision: f64,
    pub recall: f64,
    pub fpr: f64,
    pub f1: f64,
}

/// Contagem de pares positivos e negativos por faixa de distância (`1 - cos`).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DistanceBucket {
    pub le: f32,
    pub positives: usize,
    pub negatives: usize,
}

/// Relatório completo da avaliação.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct EvalReport {
    pub total_pairs: usize,
    pub target_fpr: f64,
    pub recommended_threshold: Option<f32>,
    pub sweep: Vec<ThresholdMetrics>,
    pub distance_histogram: Vec<DistanceBucket>,
}

/// Avalia pares rotulados nos `thresholds` informados e recomenda um threshold
/// com `fpr <= target_fpr` maximizando o recall.
///
/// # Errors
/// Retorna [`CacheError`] se `pairs` ou `thresholds` forem vazios, `target_fpr`
/// estiver fora de `0.0..=1.0` ou algum vetor for inválido/incompatível.
#[allow(clippy::cast_precision_loss)]
pub fn evaluate_pairs(
    pairs: &[EvalPair],
    thresholds: &[f32],
    target_fpr: f64,
) -> Result<EvalReport, CacheError> {
    if pairs.is_empty()
        || thresholds.is_empty()
        || !target_fpr.is_finite()
        || !(0.0..=1.0).contains(&target_fpr)
    {
        return Err(CacheError::Internal(
            "pares, thresholds ou target_fpr inválidos".into(),
        ));
    }
    let mut sorted_t = thresholds.to_vec();
    if sorted_t
        .iter()
        .any(|t| !t.is_finite() || !(0.0..=1.0).contains(t))
    {
        return Err(CacheError::Internal("threshold fora de [0, 1]".into()));
    }
    sorted_t.sort_by(f32::total_cmp);

    let mut scored = Vec::with_capacity(pairs.len());
    let mut pos_b = [0usize; DIST_BUCKETS.len()];
    let mut neg_b = [0usize; DIST_BUCKETS.len()];
    for p in pairs {
        let q = valid_vec(&p.query)?;
        let c = valid_vec(&p.candidate)?;
        let sim = q.cosine_similarity(&c)?;
        let dist = (1.0 - sim).clamp(0.0, 2.0);
        let bi = DIST_BUCKETS
            .partition_point(|&le| le < dist)
            .min(DIST_BUCKETS.len() - 1);
        if p.should_hit {
            pos_b[bi] += 1;
        } else {
            neg_b[bi] += 1;
        }
        scored.push((sim, p.should_hit));
    }

    let mut sweep = Vec::with_capacity(sorted_t.len());
    let mut recommended: Option<(f32, f64)> = None;
    for threshold in sorted_t {
        let (mut tp, mut fp, mut tn, mut fn_count) = (0, 0, 0, 0);
        for &(sim, want) in &scored {
            match (sim >= threshold, want) {
                (true, true) => tp += 1,
                (true, false) => fp += 1,
                (false, false) => tn += 1,
                (false, true) => fn_count += 1,
            }
        }
        let precision = if tp + fp == 0 {
            1.0
        } else {
            tp as f64 / (tp + fp) as f64
        };
        let recall = if tp + fn_count == 0 {
            0.0
        } else {
            tp as f64 / (tp + fn_count) as f64
        };
        let fpr = if fp + tn == 0 {
            0.0
        } else {
            fp as f64 / (fp + tn) as f64
        };
        let f1 = if precision + recall == 0.0 {
            0.0
        } else {
            2.0 * precision * recall / (precision + recall)
        };
        if fpr <= target_fpr && recommended.map_or(true, |(_, best_r)| recall > best_r) {
            recommended = Some((threshold, recall));
        }
        sweep.push(ThresholdMetrics {
            threshold,
            tp,
            fp,
            tn,
            fn_count,
            precision,
            recall,
            fpr,
            f1,
        });
    }

    let distance_histogram = DIST_BUCKETS
        .iter()
        .enumerate()
        .map(|(i, &le)| DistanceBucket {
            le,
            positives: pos_b[i],
            negatives: neg_b[i],
        })
        .collect();
    Ok(EvalReport {
        total_pairs: pairs.len(),
        target_fpr,
        recommended_threshold: recommended.map(|(t, _)| t),
        sweep,
        distance_histogram,
    })
}

/// Lê pares em formato NDJSON (um JSON por linha).
///
/// # Errors
/// Falha em erro de I/O ou JSON inválido.
pub fn read_ndjson_pairs<R: BufRead>(reader: R) -> Result<Vec<EvalPair>, CacheError> {
    let mut out = Vec::new();
    for (idx, line_res) in reader.lines().enumerate() {
        let line = line_res.map_err(|e| CacheError::Io(format!("linha {}: {e}", idx + 1)))?;
        if line.trim().is_empty() {
            continue;
        }
        let pair: EvalPair = serde_json::from_str(line.trim())
            .map_err(|e| CacheError::Serialization(format!("linha {}: {e}", idx + 1)))?;
        out.push(pair);
    }
    Ok(out)
}

/// Executa o subcomando CLI `eval-accuracy`.
pub fn run_cli() -> ExitCode {
    let mut it = std::env::args().skip(2);
    let (mut input, mut target_fpr, mut thresholds, mut json_out) = (
        None::<PathBuf>,
        0.02_f64,
        DEFAULT_THRESHOLDS.to_vec(),
        false,
    );
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--json" => json_out = true,
            "--input" => {
                let Some(v) = it.next() else {
                    eprintln!("--input sem valor\n{USAGE}");
                    return ExitCode::from(2);
                };
                input = (v != "-").then(|| PathBuf::from(v));
            }
            "--target-fpr" => {
                let Some(Ok(v)) = it.next().map(|s| s.parse::<f64>()) else {
                    eprintln!("--target-fpr inválido\n{USAGE}");
                    return ExitCode::from(2);
                };
                target_fpr = v;
            }
            "--thresholds" => {
                let Some(Ok(list)) = it.next().map(|s| {
                    s.split(',')
                        .map(|x| x.trim().parse::<f32>())
                        .collect::<Result<Vec<_>, _>>()
                }) else {
                    eprintln!("--thresholds inválido\n{USAGE}");
                    return ExitCode::from(2);
                };
                thresholds = list;
            }
            other => {
                eprintln!("opção desconhecida: {other}\n{USAGE}");
                return ExitCode::from(2);
            }
        }
    }
    let pairs = match input {
        Some(p) => File::open(p)
            .map_err(|e| CacheError::Io(e.to_string()))
            .and_then(|f| read_ndjson_pairs(BufReader::new(f))),
        None => read_ndjson_pairs(BufReader::new(std::io::stdin().lock())),
    };
    let report = match pairs.and_then(|ps| evaluate_pairs(&ps, &thresholds, target_fpr)) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("eval-accuracy: {e}");
            return ExitCode::FAILURE;
        }
    };
    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).unwrap_or_default()
        );
    } else {
        println!(
            "pares: {} | target_fpr: {:.3} | threshold recomendado: {}",
            report.total_pairs,
            report.target_fpr,
            report
                .recommended_threshold
                .map_or_else(|| "-".into(), |t| format!("{t:.2}"))
        );
    }
    ExitCode::SUCCESS
}

fn valid_vec(raw: &[f32]) -> Result<Vector, CacheError> {
    if raw.iter().any(|x| !x.is_finite()) {
        return Err(CacheError::Internal("vetor com valor não finito".into()));
    }
    Ok(Vector::new(raw.to_vec())?)
}
