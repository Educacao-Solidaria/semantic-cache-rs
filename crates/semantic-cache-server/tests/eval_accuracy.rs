//! Testes do avaliador offline de falsos positivos e distância (PR 82/100).

use std::io::Cursor;
use std::process::Command;

use semantic_cache_server::eval_accuracy::{
    evaluate_pairs, read_ndjson_pairs, EvalPair, DEFAULT_THRESHOLDS,
};

fn pair(q: [f32; 2], c: [f32; 2], should_hit: bool) -> EvalPair {
    EvalPair {
        query: q.to_vec(),
        candidate: c.to_vec(),
        should_hit,
    }
}

#[test]
fn sweeps_thresholds_computes_confusion_matrix_and_recommends_safe_threshold() {
    let pairs = vec![
        // TP em 0.90..0.98 (cos ≈ 0.99)
        pair([1.0, 0.0], [0.99, 0.14], true),
        // TP em 0.90 (cos ≈ 0.92), FN em 0.95
        pair([1.0, 0.0], [0.92, 0.39], true),
        // FP em 0.80/0.85 (cos ≈ 0.87), TN em >= 0.90
        pair([1.0, 0.0], [0.87, 0.49], false),
        // TN em todos (cos = 0.0)
        pair([1.0, 0.0], [0.0, 1.0], false),
    ];

    let rep = evaluate_pairs(&pairs, &[0.80, 0.90, 0.95], 0.05).unwrap();
    assert_eq!(rep.total_pairs, 4);
    assert_eq!(rep.recommended_threshold, Some(0.90));

    let m80 = &rep.sweep[0];
    assert_eq!((m80.tp, m80.fp, m80.tn, m80.fn_count), (2, 1, 1, 0));
    assert!((m80.fpr - 0.5).abs() < 1e-6);

    let m90 = &rep.sweep[1];
    assert_eq!((m90.tp, m90.fp, m90.tn, m90.fn_count), (2, 0, 2, 0));
    assert!((m90.precision - 1.0).abs() < 1e-6 && (m90.recall - 1.0).abs() < 1e-6);

    let pos_total: usize = rep.distance_histogram.iter().map(|b| b.positives).sum();
    let neg_total: usize = rep.distance_histogram.iter().map(|b| b.negatives).sum();
    assert_eq!((pos_total, neg_total), (2, 2));
}

#[test]
fn rejects_invalid_inputs_and_runs_cli_end_to_end() {
    assert!(evaluate_pairs(&[], &DEFAULT_THRESHOLDS, 0.05).is_err());
    assert!(evaluate_pairs(&[pair([1.0, 0.0], [1.0, 0.0], true)], &[1.5], 0.05).is_err());
    assert!(evaluate_pairs(&[pair([0.0, 0.0], [1.0, 0.0], true)], &[0.9], 0.05).is_err());

    let ndjson = concat!(
        "{\"query\":[1.0,0.0],\"candidate\":[0.99,0.1],\"should_hit\":true}\n",
        "{\"query\":[1.0,0.0],\"candidate\":[0.0,1.0],\"should_hit\":false}\n",
    );
    assert_eq!(read_ndjson_pairs(Cursor::new(ndjson)).unwrap().len(), 2);

    let path = std::env::temp_dir().join(format!("scs-eval-{}.ndjson", std::process::id()));
    std::fs::write(&path, ndjson).unwrap();
    let bin = env!("CARGO_BIN_EXE_semantic-cache-server");
    let out = Command::new(bin)
        .args(["eval-accuracy", "--input", path.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    let _ = std::fs::remove_file(&path);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let val: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(val["total_pairs"], 2);
    assert_eq!(val["recommended_threshold"], 0.75);

    assert_eq!(
        Command::new(bin)
            .args(["eval-accuracy", "--bad"])
            .output()
            .unwrap()
            .status
            .code(),
        Some(2)
    );
}
