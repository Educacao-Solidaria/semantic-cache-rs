//! # semantic-cache-rs
//!
//! Sub-millisecond vector semantic cache engine designed for high-concurrency
//! AI systems with explicit SIMD support and Model Context Protocol (MCP) tooling.

pub mod codec;
pub mod domain;
pub mod error;
pub mod eviction;
pub mod hash_fast;
pub mod hybrid_score;
pub mod index;
pub mod invalidation;
pub mod math;
pub mod mcp;
pub mod metadata_filter;
pub mod metric;
pub mod sliding_window;
pub mod snapshot;
pub mod storage;
pub mod threshold;
pub mod ttl;

pub use codec::{
    deserialize_entry, deserialize_vector, serialize_entry, serialize_vector, BinaryCodec,
    BincodeCodec,
};
pub use error::{CacheError, CacheResult};
pub use eviction::{EvictionPolicy, LfuPolicy, LfuStore, LruPolicy, LruStore};
pub use hash_fast::{prompt_hash, xxhash64, FastBypassStats, FastHashBypass, FastHit};
pub use hybrid_score::{
    lookup_hybrid, rank_hybrid_candidates, score_hybrid, HybridCandidate, HybridLookupResult,
    HybridScoreBreakdown, HybridScoreConfig,
};
pub use index::{HnswConfig, HnswIndex, KnnIndex, SearchHit, SpaceMetric, VectorIndex};
pub use invalidation::{
    invalidate_selective, matches_glob, InvalidationCriteria, InvalidationReport, KeyPattern,
};
pub use math::{CosineDistance, NormalizedVector};
pub use metadata_filter::{search_filtered, MetadataFilter, MetadataRegistry, ModelMatchMode};
pub use metric::{
    CosineSimilarity, DistanceMetric, DotProduct, EuclideanDistance, SimilarityCalculator,
};
pub use sliding_window::{
    match_sliding_windows, match_windows_filtered, segment_text, segment_with_meter,
    SlidingMatchResult, SlidingWindowConfig, TokenMeter, WhitespaceMeter, WindowEmbedder,
    WindowMatch, WindowSlice,
};
pub use snapshot::{SnapshotMeta, SnapshotRecord, VectorSnapshot};
pub use storage::{CacheStore, DashMapStore, InMemoryStore, StoreStats};
pub use threshold::{MatchLevel, SimilarityThresholdConfig};
pub use ttl::{system_unix_secs, TtlConfig, TtlManager, TtlPurgeTarget, TtlStats};

pub use domain::{CacheEntry, Metadata, SimilarityThreshold, Vector, VectorBatch, VectorError};
pub use mcp::{
    lookup_filtered, lookup_vector_cache, store_vector_cache, store_with_metadata, LookupRequest,
    LookupResponse, LookupToolOutput, McpCallToolRequest, McpCallToolResult, McpContent,
    McpToolDefinition, McpToolError, SemanticCacheEngine, SemanticCacheLookupTool,
    SemanticCacheStoreTool, StoreRequest, StoreResponse, StoreToolOutput,
    SEMANTIC_CACHE_LOOKUP_TOOL, SEMANTIC_CACHE_STORE_TOOL,
};
