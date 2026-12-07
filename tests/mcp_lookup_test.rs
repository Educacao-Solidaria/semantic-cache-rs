use std::sync::{Arc, RwLock};

use dashmap::DashMap;
use serde_json::{json, Value};

use semantic_cache_rs::domain::{CacheEntry, SimilarityThreshold, Vector, VectorError};
use semantic_cache_rs::error::CacheError;
use semantic_cache_rs::hash_fast::FastHashBypass;
use semantic_cache_rs::index::{HnswConfig, HnswIndex, KnnIndex, SpaceMetric, VectorIndex};
use semantic_cache_rs::mcp::{
    lookup_vector_cache, LookupRequest, LookupResponse, LookupToolOutput, McpCallToolRequest,
    McpContent, McpToolError, SemanticCacheEngine, SemanticCacheLookupTool, StoreRequest,
    StoreResponse, SEMANTIC_CACHE_LOOKUP_TOOL,
};
use semantic_cache_rs::storage::DashMapStore;
use semantic_cache_rs::threshold::MatchLevel;

fn ce(id: &str, p: &str, r: &str, v: Vec<f32>, ttl: u64) -> (CacheEntry, Vector) {
    let emb = Vector::new(v).unwrap();
    let e = CacheEntry {
        id: id.into(),
        prompt: p.into(),
        response: r.into(),
        embedding: emb.clone(),
        hit_count: 0,
        created_at: 100,
        ttl_seconds: ttl,
    };
    (e, emb)
}

struct LocalEngine(RwLock<KnnIndex>, DashMapStore, FastHashBypass);

impl SemanticCacheEngine for LocalEngine {
    fn lookup(&self, req: LookupRequest, th: SimilarityThreshold) -> LookupResponse {
        let g = self.0.read().unwrap();
        lookup_vector_cache(&*g, &self.1, &self.2, None, &req, th, 100).unwrap()
    }
    fn store(&self, _: StoreRequest) -> StoreResponse {
        unreachable!()
    }
    fn count(&self) -> usize {
        self.1.len()
    }
    fn clear(&self) {
        self.1.clear_all();
    }
}

#[test]
fn test_mcp_lookup_protocol_validation_and_knn() {
    let def = SemanticCacheLookupTool::<LocalEngine>::definition();
    let v: Value = serde_json::to_value(&def).unwrap();
    assert_eq!(def.name, SEMANTIC_CACHE_LOOKUP_TOOL);
    assert_eq!(v["inputSchema"]["additionalProperties"], false);
    assert_eq!(v["inputSchema"]["required"], json!(["prompt", "embedding"]));
    assert!(McpToolError::UnknownTool("x".into()).json_rpc_code() == -32601);
    assert!(McpToolError::InvalidParams("x".into()).json_rpc_code() == -32602);
    assert!(McpToolError::Internal(CacheError::Internal("x".into())).json_rpc_code() == -32603);

    let idx = RwLock::new(KnnIndex::new(3).unwrap());
    let eng = Arc::new(LocalEngine(idx, DashMapStore::new(), FastHashBypass::new()));
    let (e, emb) = ce("k-1", "Capital?", "Brasilia", vec![1.0, 0.0, 0.0], 0);
    eng.0.write().unwrap().upsert("k-1".into(), &emb).unwrap();
    eng.1.insert("k-1".into(), e).unwrap();
    let _ = eng.2.register("Capital?", Some("edu-1"), "k-1".into());
    let tool = SemanticCacheLookupTool::new(Arc::clone(&eng)).with_vector_validation(3, true);

    let call = |name: &str, s: &str| {
        let arguments = serde_json::from_str(s).unwrap();
        tool.handle_call(&McpCallToolRequest {
            name: name.into(),
            arguments,
        })
    };
    let res = call(
        SEMANTIC_CACHE_LOOKUP_TOOL,
        r#"{"prompt":"Cap?","embedding":[0.95,0.31225,0.0],"tenant_id":"edu-1"}"#,
    )
    .unwrap();
    let McpContent::Text { text } = &res.content[0];
    let out: LookupToolOutput = serde_json::from_str(text).unwrap();
    let compat: LookupResponse = serde_json::from_str(text).unwrap();
    assert!(!res.is_error && out.hit && compat.hit && out.match_level == MatchLevel::SemanticHit);
    assert!(out.cached_response.as_deref() == Some("Brasilia"));
    assert_eq!(
        res.structured_content.unwrap(),
        serde_json::to_value(&out).unwrap()
    );

    let miss = call(
        SEMANTIC_CACHE_LOOKUP_TOOL,
        r#"{"prompt":"X","embedding":{"data":[0.95,0.31225,0.0]},"threshold":0.99}"#,
    )
    .unwrap();
    let m: LookupToolOutput = serde_json::from_value(miss.structured_content.unwrap()).unwrap();
    assert!(!m.hit && m.cached_response.is_none() && m.match_level == MatchLevel::Ambiguous);
    assert!(matches!(
        call("other", "{}"),
        Err(McpToolError::UnknownTool(_))
    ));

    for bad in [
        r#""bad""#,
        r#"{"prompt":"segredo-abc","embedding":[1,0,0],"extra":1}"#,
        r#"{"prompt":" ","embedding":[1,0,0]}"#,
        r#"{"prompt":"segredo-abc","embedding":[]}"#,
        r#"{"prompt":"segredo-abc","embedding":[0,0,0]}"#,
        r#"{"prompt":"segredo-abc","embedding":[1,0]}"#,
        r#"{"prompt":"segredo-abc","embedding":[1,0,0],"threshold":1.5}"#,
        r#"{"prompt":"segredo-abc","embedding":[1,0,0],"tenant_id":" "}"#,
    ] {
        let err = tool.call(serde_json::from_str(bad).unwrap());
        let McpContent::Text { text } = &err.content[0];
        assert!(err.is_error && err.structured_content.is_none() && !text.contains("segredo-abc"));
    }
}

#[test]
fn test_mcp_lookup_fast_hash_tenant_isolation_ttl_and_hnsw() {
    let mut hnsw = HnswIndex::with_config(2, SpaceMetric::Cosine, HnswConfig::default()).unwrap();
    let (store, bypass, tenants) = (DashMapStore::new(), FastHashBypass::new(), DashMap::new());
    for (k, r, ttl, t) in [("ka", "Resp A", 30, "ta"), ("kb", "Resp B", 0, "tb")] {
        let (e, emb) = ce(k, "Foto?", r, vec![1.0, 0.0], ttl);
        hnsw.upsert(k.into(), &emb).unwrap();
        store.insert(k.into(), e).unwrap();
        tenants.insert(k.into(), Some(t.to_owned()));
        let _ = bypass.register("Foto?", Some(t), k.into());
    }
    let th = SimilarityThreshold::default();
    let run = |p: &str, v: Vec<f32>, t: Option<&str>, now: u64| {
        let embedding = Vector::new(v).unwrap();
        let req = LookupRequest {
            prompt: p.into(),
            embedding,
            threshold: None,
            tenant_id: t.map(str::to_owned),
        };
        lookup_vector_cache(&hnsw, &store, &bypass, Some(&tenants), &req, th, now)
    };

    let hit_a = run("Foto?", vec![0.0, 1.0], Some("ta"), 110).unwrap();
    assert!(hit_a.hit && (hit_a.score - 1.0).abs() < 1e-6);
    assert_eq!(hit_a.cached_response.as_deref(), Some("Resp A"));
    assert!(!run("Foto?", vec![1.0, 0.0], None, 110).unwrap().hit);
    assert!(!run("Foto?", vec![1.0, 0.0], Some("ta"), 140).unwrap().hit);
    assert!(run("Foto?", vec![1.0, 0.0], Some("tb"), 140).unwrap().hit);
    let err = run("dim", vec![1.0], None, 140).unwrap_err();
    assert!(matches!(
        err,
        CacheError::Vector(VectorError::DimensionMismatch {
            expected: 2,
            actual: 1
        })
    ));
}
