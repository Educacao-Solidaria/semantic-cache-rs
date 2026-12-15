//! Drift-guard da documentação matemática (`docs/math-simd.md`, PR 94/100).

use semantic_cache_rs::Vector;
use semantic_cache_server::multi_dim::STANDARD_DIMS;
use semantic_cache_simd::Kernel;

fn l2_norm(v: &[f32]) -> Vec<f32> {
    let n = v.iter().map(|&x| x * x).sum::<f32>().sqrt();
    v.iter().map(|&x| x / n).collect()
}

#[test]
fn math_docs_match_worked_examples_and_workspace_constants() {
    let doc = include_str!("../../../docs/math-simd.md");
    let readme = include_str!("../../../README.md");
    assert!(readme.contains("docs/math-simd.md"));
    for dim in STANDARD_DIMS {
        assert!(doc.contains(&dim.to_string()), "falta dim {dim}");
    }
    for term in [
        "ZeroNorm",
        "AlignedVector",
        "Avx2Fma",
        "Neon",
        "Scalar",
        "HNSW",
    ] {
        assert!(doc.contains(term), "falta {term} em docs/math-simd.md");
    }

    // Exemplo 1: (3, 4) e (6, 8) -> cos = 1.0; (1, 0) e (0, 1) -> cos = 0.0.
    let a = Vector::new(vec![3.0, 4.0]).unwrap();
    let b = Vector::new(vec![6.0, 8.0]).unwrap();
    assert!((a.cosine_similarity(&b).unwrap() - 1.0).abs() < 1e-6);
    assert!(
        Vector::new(vec![1.0, 0.0])
            .unwrap()
            .cosine_similarity(&Vector::new(vec![0.0, 1.0]).unwrap())
            .unwrap()
            .abs()
            < 1e-6
    );
    assert_eq!(
        Kernel::Scalar.cosine(&[0.0, 0.0], &[1.0, 0.0]),
        Err(semantic_cache_simd::SimilarityError::ZeroNorm)
    );

    // Equivalência: ||a_hat - b_hat||_2^2 == 2 * (1 - a_hat · b_hat).
    let (nu, nv) = (l2_norm(&[1.0, 2.0, 3.0]), l2_norm(&[2.0, 1.0, 4.0]));
    let sq_euclid: f32 = nu.iter().zip(&nv).map(|(x, y)| (x - y).powi(2)).sum();
    let cos = Vector::new(nu)
        .unwrap()
        .cosine_similarity(&Vector::new(nv).unwrap())
        .unwrap();
    assert!((sq_euclid - 2.0 * (1.0 - cos)).abs() < 1e-5);
}

#[test]
fn simd_kernels_stay_within_documented_f32_error_bound() {
    for &dim in &STANDARD_DIMS {
        #[allow(clippy::cast_precision_loss)]
        let a: Vec<f32> = (0..dim).map(|i| ((i % 19) as f32 + 1.0) * 0.05).collect();
        #[allow(clippy::cast_precision_loss)]
        let b: Vec<f32> = (0..dim).map(|i| ((i % 11) as f32 + 1.0) * 0.07).collect();
        let (na, nb) = (l2_norm(&a), l2_norm(&b));
        let s = Kernel::Scalar.cosine(&na, &nb).unwrap();
        let k = Kernel::active().cosine(&na, &nb).unwrap();
        assert!((s - k).abs() <= 1e-4, "dim {dim}: |{s} - {k}| > 1e-4");
    }
}
