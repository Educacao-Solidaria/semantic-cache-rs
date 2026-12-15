# Guia de Integração: Clientes no Socket IPC (`SCIP` v1)

Guia prático para conectar clientes ao daemon `semantic-cache-server` pelo
protocolo binário `SCIP` v1 (`crates/semantic-cache-ipc/src/frame.rs`).

## 1. Transporte (Unix Domain Socket e Windows Named Pipe)

- **Unix / Linux / macOS**: Unix Domain Socket (padrão `/tmp/semantic-cache.sock`,
  configurável via `[ipc].socket_path`, `SEMCACHE_IPC_SOCKET_PATH` ou `--socket`),
  criado com permissão `0600` (apenas o mesmo UID).
- **Windows**: Named Pipe (`\\.\pipe\semantic-cache`).

## 2. Framing Binário (`SCIP` v1)

Cada mensagem é um frame em **big-endian**:

```text
+--------+---------+------+-------+------------+-------------+---------+--------+
| Magic  | Version | Kind | Flags | Request ID | Payload Len | Payload | CRC32  |
| 4 B    | 1 B     | 1 B  | 2 B   | 4 B (u32)  | 4 B (u32)   | N B     | 4 B    |
+--------+---------+------+-------+------------+-------------+---------+--------+
|<----------------- 16 bytes (HEADER_LEN) ------------------>|
|<------------------------ entrada do CRC32 IEEE ------------------------------>|
```

- `MAGIC`: `b"SCIP"` (`0x53 0x43 0x49 0x50`)
- `VERSION`: `1`
- `FLAGS`: `0` no v1 (qualquer bit diferente de `0` é rejeitado como `bad_frame`)
- `MAX_PAYLOAD`: `16 MiB` (`16777216` bytes; acima disso o servidor devolve `too_large` e fecha a conexão)
- `CRC32`: checksum IEEE (`crc32fast` / `zlib.crc32` / `hash/crc32`) sobre os `16 + N` bytes anteriores, em big-endian.

### Message Kinds (`u8`)

| Hex | Nome | Direção | Descrição |
|---|---|---|---|
| `0x01` | `LOOKUP_REQ` | Cliente → Servidor | Consulta semântica (`prompt`, `embedding`, `threshold`) |
| `0x02` | `LOOKUP_RESP` | Servidor → Cliente | Resposta (`hit`, `score`, `cached_response`, `latency_micros`) |
| `0x03` | `STORE_REQ` | Cliente → Servidor | Grava entrada (`prompt`, `response`, `embedding`, `ttl_seconds`) |
| `0x04` | `STORE_RESP` | Servidor → Cliente | Confirmação (`{}`) |
| `0x05` | `STATS_REQ` | Cliente → Servidor | Solicita contadores do cache |
| `0x06` | `STATS_RESP` | Servidor → Cliente | Contadores (`total_entries`, `hit_count`, `miss_count`, `hit_ratio`) |
| `0x07` | `LOOKUP_STREAM_REQ` | Cliente → Servidor | Lookup com resposta em streaming |
| `0x08` | `STREAM_CHUNK` | Servidor → Cliente | Fragmento de resposta em stream |
| `0x09` | `STREAM_END` | Servidor → Cliente | Fim do stream |
| `0x0E` | `PING` | Cliente → Servidor | Sonda de saúde (`HEALTHCHECK`) |
| `0x0F` | `PONG` | Servidor → Cliente | Resposta ao `PING` |
| `0x7F` | `ERROR` | Servidor → Cliente | Envelope `{"code": "...", "message": "..."}` |

## 3. Exemplos Mínimos (PING / LOOKUP)

### Rust (`tokio` + `semantic-cache-ipc`)

```rust
use semantic_cache_ipc::frame::{encode, kind, read_frame};
use tokio::io::AsyncWriteExt;
use tokio::net::UnixStream;

async fn ping(sock: &str) -> std::io::Result<()> {
    let mut conn = UnixStream::connect(sock).await?;
    conn.write_all(&encode(kind::PING, 0, 1, b"").unwrap()).await?;
    let reply = read_frame(&mut conn).await.unwrap().expect("PONG");
    assert_eq!((reply.kind, reply.request_id), (kind::PONG, 1));
    Ok(())
}
```

### Go (`net` + `encoding/binary` + `hash/crc32`)

```go
func encodeFrame(kind byte, reqID uint32, payload []byte) []byte {
	buf := make([]byte, 16+len(payload)+4)
	copy(buf[0:4], "SCIP")
	buf[4], buf[5] = 1, kind
	binary.BigEndian.PutUint16(buf[6:8], 0)
	binary.BigEndian.PutUint32(buf[8:12], reqID)
	binary.BigEndian.PutUint32(buf[12:16], uint32(len(payload)))
	copy(buf[16:], payload)
	crc := crc32.ChecksumIEEE(buf[:16+len(payload)])
	binary.BigEndian.PutUint32(buf[16+len(payload):], crc)
	return buf
}
```

### Python (`socket` + `struct` + `zlib`)

```python
import socket, struct, zlib

def encode_frame(kind: int, req_id: int, payload: bytes = b"") -> bytes:
    hdr = struct.pack(">4sBBHII", b"SCIP", 1, kind, 0, req_id, len(payload))
    body = hdr + payload
    return body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
    s.settimeout(2.0)
    s.connect("/tmp/semantic-cache.sock")
    s.sendall(encode_frame(0x0E, 1))
```

## 4. Códigos de Erro, Timeouts e Fallback Graceful

| Código (`code`) | Causa | Ação recomendada no cliente |
|---|---|---|
| `bad_frame` | Magic, versão, flags ou CRC32 inválidos | Corrigir codec e reabrir conexão |
| `bad_request` | JSON inválido, dimensão errada ou embedding nulo | Não repetir; corrigir payload |
| `too_large` | Payload > `16 MiB` (`16777216` B) | Reduzir entrada; conexão será fechada |
| `overloaded` | Orçamento de memória ou fila saturados | Aplicar *backoff* curto ou tratar como *miss* |
| `unsupported` | `kind` desconhecido nesta versão | Verificar compatibilidade `VERSION = 1` |
| `internal` | Falha interna de índice ou `sled` | Registrar erro e seguir em fallback |

**Timeouts e fallback**: aplique prazo curto por operação (ex.: `25–100 ms` para
`LOOKUP_REQ` e `2 s` para `PING`) e reutilize conexões em pool. Em `timeout`,
`overloaded` ou erro de transporte, trate o cache como **MISS transparente** e
siga para o modelo/OpenRouter sem interromper o usuário.
