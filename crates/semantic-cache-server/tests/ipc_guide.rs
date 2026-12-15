//! Drift-guard do guia de integração IPC (`docs/guides/ipc-client-integration.md`, PR 96/100).

use semantic_cache_ipc::frame::{code, kind, HEADER_LEN, MAGIC, MAX_PAYLOAD, VERSION};

#[test]
fn ipc_guide_matches_scip_v1_constants_kinds_and_error_codes() {
    let guide = include_str!("../../../docs/guides/ipc-client-integration.md");
    let readme = include_str!("../../../README.md");

    assert!(readme.contains("docs/guides/ipc-client-integration.md"));
    assert!(guide.contains(std::str::from_utf8(&MAGIC).unwrap()));
    assert!(guide.contains(&VERSION.to_string()));
    assert!(guide.contains(&HEADER_LEN.to_string()));
    assert!(guide.contains(&MAX_PAYLOAD.to_string()));

    for k in [
        kind::LOOKUP_REQ,
        kind::LOOKUP_RESP,
        kind::STORE_REQ,
        kind::STORE_RESP,
        kind::STATS_REQ,
        kind::STATS_RESP,
        kind::LOOKUP_STREAM_REQ,
        kind::STREAM_CHUNK,
        kind::STREAM_END,
        kind::PING,
        kind::PONG,
        kind::ERROR,
    ] {
        let hex = format!("0x{k:02X}");
        assert!(guide.contains(&hex), "falta kind {hex} no guia");
    }

    for err_code in [
        code::BAD_FRAME,
        code::BAD_REQUEST,
        code::TOO_LARGE,
        code::OVERLOADED,
        code::UNSUPPORTED,
        code::INTERNAL,
    ] {
        assert!(guide.contains(err_code), "falta código {err_code} no guia");
    }

    for lang in ["```rust", "```go", "```python"] {
        assert!(guide.contains(lang), "falta exemplo {lang} no guia");
    }
}
