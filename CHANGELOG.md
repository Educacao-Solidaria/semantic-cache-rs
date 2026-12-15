# Changelog

Todas as mudanças notáveis do `semantic-cache-rs` são documentadas neste arquivo.
O formato segue [Keep a Changelog](https://keepachangelog.com/pt-BR/1.1.0/) e
[Semantic Versioning](https://semver.org/lang/pt-BR/).

## [1.0.0] - 2026-12-15

Marco de encerramento dos **100 PRs** planejados (`CACHRS-1`..`CACHRS-108`).

### Adicionado

- **Motor Vetorial & SIMD (`semantic-cache-rs`, `semantic-cache-simd`)**:
  - Despacho em runtime (`Avx2Fma`, `Avx512`, `Neon`, `Scalar`) via `CpuFeatures::get` e override `SEMCACHE_SIMD`.
  - Alinhamento de 32 bytes (`AlignedVector`), quantização `i8` (`QuantizedVector`), índice HNSW multi-dimensão (`384`, `768`, `1536`, `3072`), busca híbrida, janela deslizante e invalidação seletiva.
  - Política de despejo LRU/LFU com orçamento estrito de memória (`MemoryBudget`), fast-hash bypass (XXHash64) e TTL sweeper.
- **Servidor & Protocolo IPC (`semantic-cache-ipc`, `semantic-cache-server`)**:
  - Codec binário `SCIP` v1 (header 16 B big-endian, CRC32 IEEE, `MAX_PAYLOAD` 16 MiB) sobre Unix Domain Socket e Windows Named Pipe.
  - Persistência em `sled` com group-commit, compressão `lz4` / zero-copy `rkyv` e snapshot atômico.
  - API HTTP de depuração/cache com guarda de loopback, `OpenRouterClient` sob demanda, `FallbackPolicy`, `AdaptiveThreshold`, `AutoCalibrator` (`POST /admin/feedback`, `GET /admin/calibration`) e `LocalEmbedder`/`OrtAdapter`.
  - Ferramentas operacionais: CLI unificada (`serve --standalone|--daemon`, `--pid-file`, `admin`, `export`/`import` NDJSON, `eval-accuracy`).
- **Observabilidade, Segurança & Documentação**:
  - Métricas Prometheus em `GET /metrics` + precisão semântica (`exact_hit` vs `semantic_hit` vs `miss`) em `GET /metrics/semantic`.
  - Tracing OpenTelemetry W3C (`traceparent`/`tracestate`), spans dedicados (`cache.simd`, `cache.hnsw`, `cache.disk_io`), event stream (`GET /events`), controle dinâmico de log (`GET/PUT /admin/log-level`) e dashboard Grafana (`deploy/grafana/semantic-cache-dashboard.json`).
  - Documentação formal (`docs/math-simd.md`, `docs/benchmarks-simd.md`, `docs/observability.md`, `docs/guides/ipc-client-integration.md`, `docs/guides/linux-ipc-tuning.md`).
