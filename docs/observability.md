# Observabilidade do semantic-cache-rs

A parte do cache nas convenções da Fase 4, fixas entre os quatro repositórios:
os nomes, tipos, labels e buckets daqui são os que os dashboards, os alertas e
os testes usam. Mudou um nome, muda em todos, ou o painel fica vazio sem erro.

## Métricas (Prometheus)

`GET /metrics` na API HTTP de depuração (`[http]`, PR 53/100), em formato texto
0.0.4. A API vem desligada; ligada, escuta em `127.0.0.1:8099` e só atende
`Host` de loopback (contra DNS rebinding). Não há senha: quem protege é o
loopback. Fora dele (`SEMCACHE_HTTP_LISTEN`), a API inteira fica exposta,
inclusive o `/cache/entries`, que mostra prompts: só em rede interna. Toda
série existe desde a partida, zerada, para o `rate()` ver o primeiro evento.

| Métrica | Tipo | Labels | De onde vem |
|---|---|---|---|
| `semantic_cache_ipc_requests_total` | counter | kind, outcome | `semantic_cache_ipc::metrics::request`, chamado pelo handler a cada pedido: hoje o `Basic`, depois o despachante do PR 52/100 |
| `semantic_cache_ipc_request_duration_seconds` | histogram | kind | o mesmo `request`: do frame lido à resposta escrita (ou à falha da escrita) |
| `semantic_cache_lookups_total` | counter | result | `semantic_cache_ipc::metrics::lookup`, chamado por quem busca; o binário ainda não busca (LOOKUP é `unsupported` até o PR 52/100) e fica em zero |
| `semantic_cache_search_duration_seconds` | histogram | index | `semantic_cache_ipc::metrics::search`, chamado por quem busca, com o tempo de uma busca top-k; zero pelo mesmo motivo |
| `semantic_cache_entries` | gauge | — | tamanho do store persistido (contador atômico do `SledStore`); 0 sem persistência |
| `semantic_cache_memory_bytes` | gauge | — | bytes reservados no `MemoryBudget` (PR 33/100) |
| `semantic_cache_memory_limit_bytes` | gauge | — | teto do orçamento (`memory.max_bytes`) |
| `semantic_cache_ipc_connections` | gauge | — | conexões em atendimento no `serve` (as recusadas pelo teto não contam) |
| `semantic_cache_ipc_frames_discarded_total` | counter | — | frames recusados pelo codec: magic, versão, flags, CRC ou tamanho (PR 63/100) |

Labels, todos de valores fixos:

- `kind`: `lookup`, `store`, `stats`, `lookup_stream`, `ping`; kind fora do v1
  vira `unknown`, para a cardinalidade não crescer com o que o cliente manda.
- `outcome`: `ok`, `error` (respondido com ERROR), `timeout` (a resposta parou
  no prazo de ociosidade) e `canceled` (o par saiu antes da resposta).
- `result`: `hit`, `miss`, `error`.
- `index`: `flat_f32` e `flat_i8` (varredura exata em f32 e nos códigos int8)
  e `hnsw` (o índice do PR 32/100).

Os dois histogramas usam os buckets do contrato, em segundos: `0.0001 0.00025
0.0005 0.001 0.002 0.005 0.01 0.025` e `+Inf`, com `_sum` e `_count`
(`_count` = o `+Inf`). Uma observação conta no primeiro `le` que a cabe
(`le` é "menor ou igual": 100 µs cai em `le="0.0001"`). O p99 do LOOKUP:
`histogram_quantile(0.99, sum by (le) (rate(semantic_cache_ipc_request_duration_seconds_bucket{kind="lookup"}[5m])))`.

Nenhum label leva tenant, prompt, resposta, embedding ou request id. Frame
inválido não é pedido: só conta em `semantic_cache_ipc_frames_discarded_total`.
Não há `process_*` (exportador escrito à mão, sem crate); o heap do alocador
segue no `/stats`.

Coleta com o Prometheus no mesmo host:

```yaml
scrape_configs:
  - job_name: semantic-cache
    static_configs:
      - targets: ["127.0.0.1:8099"]
```

## Alertas

`deploy/prometheus/semantic-cache-alerts.yml`, para o `rule_files` do
Prometheus (regras do Prometheus não têm datasource nem `uid`, que são do
Grafana: os identificadores fixos são o grupo `semantic-cache` e os nomes):

| Alerta | Dispara quando | `for` |
|---|---|---|
| `SemanticCacheMemoryHigh` | `semantic_cache_memory_bytes / semantic_cache_memory_limit_bytes > 0.85` | 10m |
| `SemanticCacheLookupLatencyHigh` | p99 do LOOKUP acima de 3 ms (`histogram_quantile(0.99, …)` sobre o `rate(…_bucket{kind="lookup"}[5m])`), com pelo menos 100 LOOKUPs na janela | 5m |

- Memória é o orçamento declarado, não o RSS: `process_resident_memory_bytes`
  não é exportado, e o teto do processo é do cgroup. Com as marcas d'água
  padrão (0,8 e 0,9), um cache cheio e saudável oscila entre 80% e 90%: o
  alerta é de capacidade (`severity: warning`). Para avisar só quando o despejo
  não dá conta, troque o limiar pela marca alta (0,9).
- Latência por instância (`sum by (job, instance, le)`). Com menos de 100
  LOOKUPs em 5 minutos o p99 é o máximo de poucas amostras: não alerta.
- No CI, o job `alertas (promtool)` roda `promtool check rules` e
  `promtool test rules` (`semantic-cache-alerts.test.yml`: a série que dispara
  e as que não podem), e o teste `the_alert_rules_only_cite_exported_metrics`
  do servidor confere cada métrica, `kind` e `le` citados contra o `/metrics`.

## CLI administrativa

`semantic-cache-server admin <indexes|stats|health> [--addr HOST:PORTA] [--json]`
(PR 68/100) consulta o processo no ar pela API HTTP de depuração. O endereço
padrão é o `[http] listen`. A CLI não abre o `sled`, que o servidor mantém
travado. `indexes` lê `GET /admin/indexes`, só leitura: o modo (`single` ou
`multi`, PR 66/100), as dimensões aceitas, as entradas de cada índice HNSW e os
contadores de hit/miss. Códigos de saída: 0 em sucesso, 1 se o pedido falhar
(API desligada, status diferente de 200, sem resposta em 5 s), 2 em erro de uso
ou de configuração.

## Tracing OpenTelemetry (W3C Trace Context)

Configurado em `[otel]` (`enabled`, `service_name`, `endpoint`, `sample_ratio`) ou
pelas variáveis `SEMCACHE_OTEL_ENABLED`, `SEMCACHE_OTEL_SERVICE_NAME`,
`SEMCACHE_OTEL_ENDPOINT` e `SEMCACHE_OTEL_SAMPLE_RATIO` (PR 76/100).

- A API HTTP propaga `traceparent` e `tracestate` (W3C Trace Context) entre o
  `flow-gateway-go` e o `semantic-cache-rs`, mantendo o mesmo `trace_id`.
- `OtelTracer` registra spans sanitizados no formato OTLP JSON (`resourceSpans`):
  atributos sensíveis (`prompt`, `response`, `embedding`, `api_key`,
  `authorization`, `secret`, `token`, `password`) são sempre substituídos por
  `[REDACTED]`.

## Métricas de Precisão Semântica

Além das 9 famílias base do contrato, o servidor expõe em `GET /metrics` e
`GET /metrics/semantic` (PR 78/100):

- `semantic_cache_lookup_precision_total{kind="exact_hit|semantic_hit|miss"}`
  (`counter`): distingue acertos exatos (bypass por prompt normalizado ou
  `score >= 0.9999`), acertos semânticos (acima do threshold, `< 0.9999`) e
  misses.
- `semantic_cache_hit_similarity_score` (`histogram`, buckets `0.70..1.0`, `+Inf`):
  distribuição do score de similaridade nos acertos.

### Spans Dedicados (SIMD, HNSW e Disco)

Com `OtelTracer` habilitado (`[otel].enabled = true`), o `ServerCache` emite
spans filhos livres de dados do usuário (zero overhead no caminho quente quando
desligado):

- `cache.simd`: `simd.op` (`normalize`), `embedding.dim`.
- `cache.hnsw`: `hnsw.op` (`search` / `upsert`), `embedding.dim`,
  `hnsw.candidates`, `cache.hit`.
- `cache.disk_io`: `disk.backend` (`sled`), `disk.op` (`put` / `remove`),
  `disk.bytes`.

## Controle Dinâmico de Nível de Log

`GET /admin/log-level` e `PUT /admin/log-level` (protegidos por loopback na
API HTTP, PR 84/100) permitem consultar e atualizar a diretiva `EnvFilter` do
`tracing` em tempo de execução via `tracing_subscriber::reload::Layer`
(`LogHandle`), sem reiniciar o daemon (retorna `400` para diretivas inválidas).

## Dashboard Grafana

`deploy/grafana/semantic-cache-dashboard.json` (PR 88/100) reúne painéis de
hit ratio, entradas, uso de memória, conexões IPC, precisão (`exact_hit` vs
`semantic_hit` vs `miss`), latência p50/p95/p99, distribuição do score de
similaridade e erros/frames descartados.
