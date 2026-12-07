use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use dashmap::DashMap;
use serde_json::{json, Value};

use semantic_cache_rs::domain::{SimilarityThreshold, Vector};
use semantic_cache_rs::error::CacheError;
use semantic_cache_rs::hash_fast::FastHashBypass;
use semantic_cache_rs::index::{HnswConfig, HnswIndex, KnnIndex, SpaceMetric, VectorIndex};
use semantic_cache_rs::mcp::{
    lookup_vector_cache, store_vector_cache, LookupRequest, LookupResponse, McpCallToolRequest,
    McpContent, McpToolError, SemanticCacheEngine, SemanticCacheLookupTool, SemanticCacheStoreTool,
    StoreRequest, StoreResponse, StoreToolOutput, SEMANTIC_CACHE_STORE_TOOL,
};
use semantic_cache_rs::storage::DashMapStore;

struct SharedCache<I> {
    idx: RwLock<I>,
    store: DashMapStore,
    bypass: FastHashBypass,
    tenants: DashMap<String, Option<String>>,
    seq: AtomicU64,
}

impl<I: VectorIndex> SharedCache<I> {
    fn new(idx: I, cap: usize) -> Self {
        let (store, bypass, tenants) = (
            DashMapStore::with_capacity(cap),
            FastHashBypass::new(),
            DashMap::new(),
        );
        Self {
            idx: RwLock::new(idx),
            store,
            bypass,
            tenants,
            seq: AtomicU64::new(1),
        }
    }
}

impl<I: VectorIndex> SemanticCacheEngine for SharedCache<I> {
    fn lookup(&self, req: LookupRequest, th: SimilarityThreshold) -> LookupResponse {
        lookup_vector_cache(
            &*self.idx.read().unwrap(),
            &self.store,
            &self.bypass,
            Some(&self.tenants),
            &req,
            th,
            100,
        )
        .unwrap()
    }
    fn store(&self, req: StoreRequest) -> StoreResponse {
        let key = format!("s-{}", self.seq.fetch_add(1, Ordering::Relaxed));
        store_vector_cache(
            &mut *self.idx.write().unwrap(),
            &self.store,
            &self.bypass,
            Some(&self.tenants),
            key,
            &req,
            100,
        )
        .unwrap_or(StoreResponse {
            success: false,
            entry_id: String::new(),
            total_entries: self.store.len(),
        })
    }
    fn count(&self) -> usize {
        self.store.len()
    }
    fn clear(&self) {
        self.store.clear_all();
    }
}

#[test]
fn test_mcp_store_protocol_validation_and_roundtrip() {
    let def = SemanticCacheStoreTool::<SharedCache<KnnIndex>>::definition();
    let v: Value = serde_json::to_value(&def).unwrap();
    assert_eq!(def.name, SEMANTIC_CACHE_STORE_TOOL);
    assert_eq!(v["inputSchema"]["additionalProperties"], false);
    assert_eq!(
        v["inputSchema"]["required"],
        json!(["prompt", "response", "embedding"])
    );

    let cache = Arc::new(SharedCache::new(KnnIndex::new(3).unwrap(), 10));
    let store_tool = SemanticCacheStoreTool::new(Arc::clone(&cache))
        .with_vector_validation(3, true)
        .with_default_ttl(120)
        .with_max_response_bytes(64);
    let lookup_tool =
        SemanticCacheLookupTool::new(Arc::clone(&cache)).with_vector_validation(3, true);

    let call = |name: &str, s: &str| {
        let arguments = serde_json::from_str(s).unwrap();
        store_tool.handle_call(&McpCallToolRequest {
            name: name.into(),
            arguments,
        })
    };
    let r1 = call(
        SEMANTIC_CACHE_STORE_TOOL,
        r#"{"prompt":"Capital?","response":"Brasilia","embedding":[1,0,0],"tenant_id":"t1"}"#,
    )
    .unwrap();
    let McpContent::Text { text } = &r1.content[0];
    let (out, compat): (StoreToolOutput, StoreResponse) = (
        serde_json::from_str(text).unwrap(),
        serde_json::from_str(text).unwrap(),
    );
    assert!(
        !r1.is_error
            && out.success
            && compat.success
            && out.total_entries == 1
            && out.ttl_applied_seconds == 120
    );
    assert_eq!(
        r1.structured_content.unwrap(),
        serde_json::to_value(&out).unwrap()
    );

    let r2 = call(SEMANTIC_CACHE_STORE_TOOL, r#"{"prompt":"Oceano?","response":"Pacifico","embedding":{"data":[0,1,0]},"ttl_seconds":30,"tenant_id":"t1"}"#).unwrap();
    let out2: StoreToolOutput = serde_json::from_value(r2.structured_content.unwrap()).unwrap();
    assert!(!r2.is_error && out2.ttl_applied_seconds == 30 && out2.total_entries == 2);

    let lreq = LookupRequest {
        prompt: "Qual?".into(),
        embedding: Vector::new(vec![0.0, 1.0, 0.0]).unwrap(),
        threshold: None,
        tenant_id: Some("t1".into()),
    };
    assert_eq!(
        lookup_tool.lookup(lreq).unwrap().cached_response.as_deref(),
        Some("Pacifico")
    );
    assert!(matches!(
        call("other", "{}"),
        Err(McpToolError::UnknownTool(_))
    ));

    let big = format!(
        r#"{{"prompt":"segredo-p","response":"{}","embedding":[1,0,0]}}"#,
        "x".repeat(65)
    );
    for bad in [
        r#""bad""#,
        r#"{"prompt":" ","response":"segredo-r","embedding":[1,0,0]}"#,
        r#"{"prompt":"segredo-p","response":" ","embedding":[1,0,0]}"#,
        r#"{"prompt":"segredo-p","response":"segredo-r","embedding":[]}"#,
        r#"{"prompt":"segredo-p","response":"segredo-r","embedding":[0,0,0]}"#,
        r#"{"prompt":"segredo-p","response":"segredo-r","embedding":[1,0]}"#,
        r#"{"prompt":"segredo-p","response":"segredo-r","embedding":[1,0,0],"extra":1}"#,
        r#"{"prompt":"segredo-p","response":"segredo-r","embedding":[1,0,0],"tenant_id":" "}"#,
        big.as_str(),
    ] {
        let err = store_tool.call(serde_json::from_str(bad).unwrap());
        let McpContent::Text { text } = &err.content[0];
        assert!(
            err.is_error
                && err.structured_content.is_none()
                && !text.contains("segredo-p")
                && !text.contains("segredo-r")
        );
    }
}

#[test]
fn test_mcp_store_capacity_rollback_update_invalidation_and_hnsw() {
    let mut hnsw = HnswIndex::with_config(2, SpaceMetric::Cosine, HnswConfig::default()).unwrap();
    let (store, bypass, tenants) = (
        DashMapStore::with_capacity(1),
        FastHashBypass::new(),
        DashMap::new(),
    );
    let put = |idx: &mut HnswIndex, k: &str, p: &str, r: &str, v: Vec<f32>, now: u64| {
        let req = StoreRequest {
            prompt: p.into(),
            response: r.into(),
            embedding: Vector::new(v).unwrap(),
            ttl_seconds: Some(60),
            tenant_id: Some("t1".into()),
        };
        store_vector_cache(idx, &store, &bypass, Some(&tenants), k.into(), &req, now)
    };

    let ok = put(&mut hnsw, "k1", "P1", "R1", vec![1.0, 0.0], 100).unwrap();
    assert!(ok.success && ok.total_entries == 1 && hnsw.len() == 1);
    let err = put(&mut hnsw, "k2", "P2", "R2", vec![0.0, 1.0], 100).unwrap_err();
    assert!(matches!(
        err,
        CacheError::CapacityExceeded { max: 1, current: 1 }
    ));
    assert_eq!((hnsw.len(), store.len(), bypass.len()), (1, 1, 1));

    put(&mut hnsw, "k1", "P1-novo", "R1-novo", vec![1.0, 0.0], 105).unwrap();
    assert!(bypass.lookup(&store, "P1", Some("t1"), 110).is_none());
    assert_eq!(
        bypass
            .lookup(&store, "P1-novo", Some("t1"), 110)
            .unwrap()
            .entry
            .response,
        "R1-novo"
    );

    let cap_tool = SemanticCacheStoreTool::new(SharedCache::new(KnnIndex::new(2).unwrap(), 1));
    assert!(
        !cap_tool
            .call(json!({"prompt":"a","response":"b","embedding":[1,0]}))
            .is_error
    );
    assert!(
        cap_tool
            .call(json!({"prompt":"c","response":"d","embedding":[0,1]}))
            .is_error
    );
}
