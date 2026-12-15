//! Drift-guard do relatório técnico de benchmarks SIMD (`docs/benchmarks-simd.md`, PR 90/100).

use semantic_cache_server::multi_dim::STANDARD_DIMS;
use semantic_cache_simd::cpu::KERNEL_ENV;
use semantic_cache_simd::Kernel;

#[test]
fn benchmark_report_matches_workspace_kernels_dims_and_ci_gate() {
    let report = include_str!("../../../docs/benchmarks-simd.md");
    let readme = include_str!("../../../README.md");
    let workflow = include_str!("../../../.github/workflows/bench-regression.yml");

    assert!(readme.contains("docs/benchmarks-simd.md"));
    for dim in STANDARD_DIMS {
        assert!(report.contains(&dim.to_string()), "falta dim {dim}");
    }
    for term in [
        KERNEL_ENV,
        "Scalar",
        "Avx2Fma",
        "Avx512",
        "Neon",
        "AlignedVector",
        "QuantizedVector",
        "bench-regression.yml",
        "crates/semantic-cache-testkit/src/bin/bench-regression.rs",
        "bench-ok",
        "5%",
    ] {
        assert!(report.contains(term), "falta termo {term} no relatório");
    }
    assert!(workflow.contains("5%") && workflow.contains("bench-ok"));
}

#[test]
fn active_and_scalar_kernels_agree_across_standard_dimensions() {
    for &dim in &STANDARD_DIMS {
        #[allow(clippy::cast_precision_loss)]
        let a: Vec<f32> = (0..dim).map(|i| ((i % 17) as f32 + 1.0) * 0.1).collect();
        #[allow(clippy::cast_precision_loss)]
        let b: Vec<f32> = (0..dim).map(|i| ((i % 13) as f32 + 1.0) * 0.2).collect();

        let sim_scalar = Kernel::Scalar.cosine(&a, &b).unwrap();
        let sim_active = Kernel::active().cosine(&a, &b).unwrap();
        assert!(
            (sim_scalar - sim_active).abs() < 1e-4,
            "dim {dim}: {sim_scalar} vs {sim_active}"
        );

        let dot_scalar = Kernel::Scalar.dot(&a, &b).unwrap();
        let dot_active = Kernel::active().dot(&a, &b).unwrap();
        assert!(
            (dot_scalar - dot_active).abs() < 1e-2,
            "dim {dim}: {dot_scalar} vs {dot_active}"
        );
    }
}
