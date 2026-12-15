# Relatório Técnico de Benchmarks SIMD: AVX2/FMA vs NEON vs Rust Puro (`Scalar`)

Análise comparativa dos kernels de similaridade (`dot` e `cosine`) e
quantização (`i8`) do crate `crates/semantic-cache-simd` para as dimensões
padrão do `semantic-cache-rs` (**384**, **768**, **1536** e **3072**).

## 1. Despacho em Runtime e Fallback Seguro

O binário é compilado para x86-64/aarch64 base e detecta extensões uma única
vez por processo (`CpuFeatures::get` + `Kernel::active` em
`crates/semantic-cache-simd/src/cpu.rs`), evitando `cpuid` no caminho quente.

- **Variável de override (`SEMCACHE_SIMD`)**: aceita `scalar`, `avx2`,
  `avx512` e `neon` para rebaixamento ou comparação controlada em produção.
- **Fallback automático**: se a CPU não suporta o kernel pedido,
  `Kernel::runnable()` cai para `Scalar` (Rust puro), evitando instrução ilegal.

| Kernel | Arquitetura | Largura | Acumulação | Fallback |
|---|---|---|---|---|
| `Scalar` | Todas | 1 × `f32` (32 bits) | Loop escalar | — |
| `Avx2Fma` | `x86` / `x86_64` | 8 × `f32` (256 bits) | `_mm256_fmadd_ps` (4 acumuladores) | `Scalar` |
| `Avx512` | `x86` / `x86_64` | 16 × `f32` (512 bits) | Despacho `avx2` em `similarity.rs` | `Avx2Fma` / `Scalar` |
| `Neon` | `aarch64` | 4 × `f32` (128 bits) | `vfmaq_f32` | `Scalar` |

## 2. Alinhamento, Largura de Banda e Tratamento de Cauda

1. **Passada única em `cosine`**: os kernels acumulam `a·b`, `a·a` e `b·b`
   simultaneamente, lendo cada vetor uma única vez da cache L1d.
2. **Alinhamento (`AlignedVector`)**: `crates/semantic-cache-simd/src/aligned.rs`
   alinha vetores a 32 bytes e preenche com zeros até múltiplo de 8 floats,
   eliminando cargas AVX que cruzam linhas de cache (64 B).
3. **Cauda (tail)**: dimensões múltiplas de 8 (`384`, `768`, `1536`, `3072`)
   processam 100% do vetor no loop principal; comprimentos arbitrários tratam o
   resto (`len % 8` no AVX2, `len % 4` no NEON) em loop escalar final.
4. **Precisão numérica**: a soma paralela em árvore + FMA altera a ordem de
   arredondamento em ponto flutuante nos últimos bits em relação ao `Scalar`,
   mantendo erro relativo dentro da tolerância de `1e-4`.

## 3. Análise por Dimensão e Orçamento de Memória

| Dimensão | Modelo típico | Vetor `f32` | Vetor `i8` (`quant`) | FLOPs (`cosine`) | Iterações AVX2 (8f) | Iterações NEON (4f) |
|---|---|---|---|---|---|---|
| `384` | MiniLM | 1.5 KiB | 384 B | ~2 304 | 48 | 96 |
| `768` | nomic / bge-base | 3.0 KiB | 768 B | ~4 608 | 96 | 192 |
| `1536` | text-embedding-3-small | 6.0 KiB | 1.5 KiB | ~9 216 | 192 | 384 |
| `3072` | text-embedding-3-large | 12.0 KiB | 3.0 KiB | ~18 432 | 384 | 768 |

Em L1d (32–48 KiB por núcleo), pares de até `3072` dimensões (`24 KiB` no
total) cabem integralmente em L1d, tornando `Avx2Fma` tipicamente 4×–6× mais
rápido que `Scalar` e `Neon` 2×–3,5× mais rápido que `Scalar`, com ganho
adicional de ~4× em largura de banda ao usar `QuantizedVector` (`i8`).

## 4. Portão de Regressão no CI e Reprodução Local

O workflow `.github/workflows/bench-regression.yml` executa o harness
`crates/semantic-cache-testkit/src/bin/bench-regression.rs` compilado com o
profile release do servidor (`lto = "fat"`, `codegen-units = 1`):

- **Portão determinístico (`count`)**: mede instruções por iteração via
  `valgrind --tool=cachegrind` (variação <= 0,01% nos LOOKUPs) e falha o PR se
  qualquer caso regredir mais de **5%** em relação à base (a label `bench-ok`
  registra exceção justificada).
- **Relatório de relógio (`clock`)**: executa `criterion` (IC 95%) no resumo
  do workflow para inspeção visual.

```bash
cargo build --release --locked --bin bench-regression \
  --manifest-path crates/semantic-cache-testkit/Cargo.toml
SEMCACHE_SIMD=scalar ./target/release/bench-regression clock save
SEMCACHE_SIMD=avx2   ./target/release/bench-regression clock compare
```
