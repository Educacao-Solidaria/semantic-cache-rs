# Guia de Otimização de Kernel Linux para IPC de Ultra-Baixa Latência

Guia prático de tuning do sistema operacional e runtime para o servidor
`semantic-cache-server` operando em Unix Domain Socket (`SCIP` v1) com
latência p99 sub-milissegundo.

## 1. Parâmetros do Servidor (`[ipc]` e Ambiente)

Valores padrão em `IpcConfig::default()` (`crates/semantic-cache-server/src/config.rs`):

- `SEMCACHE_IPC_SOCKET_PATH`: `/tmp/semantic-cache.sock` (permissão `0600`)
- `SEMCACHE_IPC_MAX_CONNECTIONS`: `256` (conexões simultâneas antes de `overloaded`)
- `SEMCACHE_IPC_DRAIN_TIMEOUT_MS`: `5000` (espera em `SIGINT`/`SIGTERM`)
- `SEMCACHE_IPC_IDLE_TIMEOUT_MS`: `300000` (prazo de ociosidade)
- `SEMCACHE_SIMD`: despacho automático (`Avx2Fma`/`Neon`/`Scalar`); use apenas para override

## 2. Parâmetros de Kernel (`sysctl`)

```ini
# /etc/sysctl.d/99-semantic-cache.conf
net.core.somaxconn = 4096
net.core.rmem_max = 16777216
net.core.wmem_max = 16777216
net.unix.max_dgram_qlen = 512
vm.swappiness = 1
```

Aplicar em runtime com `sudo sysctl --system`.

## 3. Diretório em `tmpfs`, Descritores e Jitter de Memória

1. **Socket em `tmpfs`**: monte `/run/semantic-cache` em `tmpfs` (RAM) para que
   `bind`/`unlink` do socket não toque o disco.
2. **Descritores de arquivo (`ulimit -n`)**: ajuste para `>= 65536` (`nofile` em
   `/etc/security/limits.conf` ou `LimitNOFILE=65536` no `systemd`) para
   comportar `SEMCACHE_IPC_MAX_CONNECTIONS`, `sled` e sockets HTTP.
3. **Transparent Huge Pages (`transparent_hugepage`)**: prefira `madvise` ou
   `never` (`/sys/kernel/mm/transparent_hugepage/enabled`) para evitar picos de
   compactação de memória no p99.

## 4. Afinidade de CPU / NUMA e Unidade `systemd`

Fixe o processo no mesmo nó NUMA do gateway (`flow-gateway-go`) com `taskset`
ou `numactl --cpunodebind=0 --membind=0`:

```ini
[Service]
ExecStart=/usr/local/bin/semantic-cache-server serve --daemon --pid-file /run/semantic-cache/server.pid --socket /run/semantic-cache/cache.sock
LimitNOFILE=65536
CPUAffinity=0-3
OOMScoreAdjust=-500
```

## 5. Checklist de Validação e Observabilidade

1. Confirme prontidão com `semantic-cache-server --ping --socket /run/semantic-cache/cache.sock`.
2. Verifique `GET /metrics` após carga sintética:
   - `semantic_cache_ipc_request_duration_seconds` (`kind="lookup"` p99 <= 3 ms)
   - `semantic_cache_search_duration_seconds` (`index="hnsw"`)
   - `semantic_cache_ipc_connections` abaixo de `max_connections` (`256`)
   - `semantic_cache_ipc_frames_discarded_total` igual a `0`
