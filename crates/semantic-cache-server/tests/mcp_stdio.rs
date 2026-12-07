//! O binário de verdade com `--mcp-stdio`: o handshake MCP, store e lookup
//! pelo stdin/stdout, o stdout só com JSON-RPC (os logs vão ao stderr) e a
//! saída limpa com o fim do stdin.

use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use std::sync::Arc;

use semantic_cache_rs::{SEMANTIC_CACHE_LOOKUP_TOOL, SEMANTIC_CACHE_STORE_TOOL};
use semantic_cache_server::config::Config;
use semantic_cache_server::dispatch::ServerCache;
use semantic_cache_server::mcp_stdio::{serve, MAX_LINE_BYTES, PROTOCOL_VERSION};
use semantic_cache_server::memory::MemoryBudget;

fn cache() -> Arc<ServerCache> {
    let cfg = Config::default();
    let budget = MemoryBudget::new(&cfg.memory).unwrap();
    Arc::new(ServerCache::new(&cfg, budget, None).unwrap())
}

async fn talk(cache: &Arc<ServerCache>, input: &str, max: usize) -> Vec<Value> {
    let mut out = Vec::new();
    serve(cache, input.as_bytes(), &mut out, max).await.unwrap();
    let text = String::from_utf8(out).unwrap();
    text.lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

fn call(id: u32, name: &str, args: &Value) -> String {
    let p = json!({ "name": name, "arguments": args });
    json!({ "jsonrpc": "2.0", "id": id, "method": "tools/call", "params": p }).to_string()
}

#[tokio::test]
async fn lifecycle_lists_tools_and_roundtrips_store_and_lookup() {
    let store = json!({ "prompt": "p1", "response": "r1", "embedding": [0.6, 0.8] });
    let hit = json!({ "prompt": "q", "embedding": [0.6, 0.8], "threshold": 0.9 });
    let miss = json!({ "prompt": "q", "embedding": [-1, 0] });
    let lines = [
        r#"{"jsonrpc":"2.0","id":1,"method":"initialize"}"#.to_owned(),
        r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#.to_owned(),
        r#"{"jsonrpc":"2.0","id":"p","method":"ping"}"#.to_owned(),
        r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#.to_owned(),
        call(3, SEMANTIC_CACHE_STORE_TOOL, &store),
        call(4, SEMANTIC_CACHE_LOOKUP_TOOL, &hit),
        call(5, SEMANTIC_CACHE_LOOKUP_TOOL, &miss),
    ];
    let r = talk(&cache(), &(lines.join("\n") + "\n"), MAX_LINE_BYTES).await;
    let ids: Vec<_> = r.iter().map(|m| m["id"].clone()).collect();
    assert_eq!(
        ids,
        [json!(1), json!("p"), json!(2), json!(3), json!(4), json!(5)]
    );
    assert_eq!(r[0]["result"]["protocolVersion"], PROTOCOL_VERSION);
    assert_eq!(
        r[0]["result"]["serverInfo"]["name"],
        semantic_cache_server::NAME
    );
    assert_eq!(r[1]["result"], json!({}));
    let listed = r[2]["result"]["tools"].as_array().unwrap();
    let names: Vec<_> = listed.iter().map(|t| t["name"].as_str().unwrap()).collect();
    assert_eq!(
        names,
        [SEMANTIC_CACHE_LOOKUP_TOOL, SEMANTIC_CACHE_STORE_TOOL]
    );
    assert!(listed
        .iter()
        .all(|t| t["inputSchema"]["properties"]["tenant_id"].is_null()));
    assert_eq!(
        r[3]["result"]["structuredContent"],
        json!({ "stored": true })
    );
    let found = &r[4]["result"];
    assert_eq!(found["isError"], false);
    assert_eq!(found["structuredContent"]["cached_response"], "r1");
    assert_eq!(r[5]["result"]["structuredContent"]["hit"], false);
}

#[tokio::test]
async fn protocol_errors_never_echo_client_data() {
    let tool = |a: &Value| call(1, SEMANTIC_CACHE_LOOKUP_TOOL, a);
    let lines = [
        "segredo {".to_owned(),
        r#"{"jsonrpc":"1.0","id":1,"method":"ping"}"#.to_owned(),
        r#"{"jsonrpc":"2.0","id":1}"#.to_owned(),
        r#"{"jsonrpc":"2.0","id":true,"method":"ping"}"#.to_owned(),
        r#"{"jsonrpc":"2.0","id":2,"method":"nope"}"#.to_owned(),
        call(3, "ferramenta_x", &json!({})),
        r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{}}"#.to_owned(),
        tool(&json!({ "prompt": "segredo", "embedding": [1, 0], "tenant_id": "t" })),
        tool(&json!({ "prompt": "segredo", "embedding": [0, 0] })),
        tool(&json!({ "prompt": "segredo", "embedding": [1, 0, 0], "threshold": 2 })),
        call(
            5,
            SEMANTIC_CACHE_STORE_TOOL,
            &json!({ "prompt": "segredo", "response": "" }),
        ),
    ];
    let r = talk(&cache(), &(lines.join("\n") + "\n"), MAX_LINE_BYTES).await;
    let codes: Vec<_> = r[..7]
        .iter()
        .map(|m| m["error"]["code"].as_i64().unwrap())
        .collect();
    assert_eq!(
        codes,
        [-32700, -32600, -32600, -32600, -32601, -32601, -32602]
    );
    for m in &r[7..] {
        assert_eq!(m["result"]["isError"], true, "{m}");
    }
    assert!(!serde_json::to_string(&r).unwrap().contains("segredo"));
}

#[test]
fn binary_speaks_mcp_over_stdio_and_exits_when_stdin_closes() {
    let id = std::process::id();
    let socket = if cfg!(windows) {
        std::path::PathBuf::from(format!(r"\\.\pipe\scs-mcp-{id}"))
    } else {
        std::env::temp_dir().join(format!("scs-mcp-{id}.sock"))
    };
    let mut child = Command::new(env!("CARGO_BIN_EXE_semantic-cache-server"))
        .arg("--mcp-stdio")
        .env("SEMCACHE_IPC_SOCKET_PATH", &socket)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());
    let mut rpc = |id: u32, method: &str, params: Value| -> Value {
        let msg = json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params });
        writeln!(stdin, "{msg}").unwrap();
        let mut line = String::new();
        stdout.read_line(&mut line).unwrap();
        serde_json::from_str(&line).unwrap_or_else(|_| panic!("stdout fora do protocolo: {line}"))
    };

    let init = rpc(1, "initialize", json!({}));
    assert_eq!(
        init["result"]["serverInfo"]["name"],
        "semantic-cache-server"
    );
    assert_eq!(
        rpc(2, "tools/list", json!({}))["result"]["tools"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    let args = json!({ "prompt": "p1", "response": "r1", "embedding": [0.6, 0.8] });
    let stored = rpc(
        3,
        "tools/call",
        json!({ "name": "semantic_cache_store", "arguments": args }),
    );
    assert_eq!(
        stored["result"]["structuredContent"],
        json!({ "stored": true })
    );
    let args = json!({ "prompt": "q", "embedding": [0.6, 0.8], "threshold": 0.95 });
    let found = rpc(
        4,
        "tools/call",
        json!({ "name": "semantic_cache_lookup", "arguments": args }),
    );
    assert_eq!(
        found["result"]["structuredContent"]["cached_response"],
        "r1"
    );

    drop(stdin);
    let started = Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "o binário não saiu"
        );
        std::thread::sleep(Duration::from_millis(20));
    };
    assert!(status.success());
    let mut rest = String::new();
    stdout.read_line(&mut rest).unwrap();
    assert!(rest.is_empty(), "sobrou saída: {rest}");
    assert!(!socket.exists(), "o socket ficou para trás");
}
