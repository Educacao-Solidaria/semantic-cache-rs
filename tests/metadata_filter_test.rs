use semantic_cache_rs::domain::{Metadata, SimilarityThreshold, Vector};
use semantic_cache_rs::hash_fast::FastHashBypass;
use semantic_cache_rs::index::{HnswConfig, HnswIndex, KnnIndex, SpaceMetric, VectorIndex};
use semantic_cache_rs::mcp::{lookup_filtered, store_with_metadata, LookupRequest, StoreRequest};
use semantic_cache_rs::metadata_filter::{
    matches_model, search_filtered, MetadataFilter, MetadataRegistry, ModelMatchMode,
};
use semantic_cache_rs::storage::DashMapStore;

struct Env<I>(I, DashMapStore, FastHashBypass, MetadataRegistry);

impl<I: VectorIndex> Env<I> {
    fn new(idx: I) -> Self {
        Self(
            idx,
            DashMapStore::new(),
            FastHashBypass::new(),
            MetadataRegistry::new(),
        )
    }
    fn put(&mut self, k: &str, p: &str, v: &[f32], ttl: u64, t: Option<&str>, m: Metadata) -> bool {
        let req = StoreRequest {
            prompt: p.into(),
            response: format!("R:{k}"),
            embedding: Vector::new(v.to_vec()).unwrap(),
            ttl_seconds: Some(ttl),
            tenant_id: t.map(str::to_owned),
        };
        store_with_metadata(
            &mut self.0,
            &self.1,
            &self.2,
            &self.3,
            k.into(),
            &req,
            m,
            100,
        )
        .is_ok()
    }
    fn ask(
        &self,
        p: &str,
        v: &[f32],
        t: Option<&str>,
        f: &MetadataFilter,
        now: u64,
    ) -> Result<Option<String>, ()> {
        let req = LookupRequest {
            prompt: p.into(),
            embedding: Vector::new(v.to_vec()).unwrap(),
            threshold: None,
            tenant_id: t.map(str::to_owned),
        };
        let r = lookup_filtered(
            &self.0,
            &self.1,
            &self.2,
            &self.3,
            &req,
            f,
            SimilarityThreshold::default(),
            now,
        );
        r.map(|x| x.hit.then_some(x.cached_response).flatten())
            .map_err(|_| ())
    }
}

#[test]
fn test_metadata_filter_tenant_isolation_model_families_and_tags() {
    let g = "openai/gpt-4o-mini";
    let m_gpt = Metadata::new("org-a", g)
        .with_tag("prod")
        .with_attribute("tier", "gold");
    let m_sh = Metadata::new("", "deepseek/deepseek-v3");
    let mut f_sh = MetadataFilter::new().with_tenant("org-a");
    assert!(
        MetadataFilter::new().is_unrestricted() && f_sh.matches(&m_gpt) && !f_sh.matches(&m_sh)
    );
    assert!(!MetadataFilter::new().with_tenant("org-b").matches(&m_gpt));
    f_sh.allow_shared_tenant = true;
    assert!(f_sh.matches(&m_sh));

    let (ex, fam) = (ModelMatchMode::Exact, ModelMatchMode::Family);
    assert!(matches_model(g, g, ex) && !matches_model(g, "gpt-4o", ex));
    assert!(matches_model(g, "gpt-4o", fam) && matches_model(g, "openai", fam));
    assert!(!matches_model(g, "gpt-4", fam) && !matches_model("openai/gpt-40", "gpt-4", fam));
    assert!(
        !matches_model("azure/gpt-4o-mini", "openai/gpt-4o", fam)
            && !matches_model("", "gpt-4o", fam)
    );

    let full = MetadataFilter::new()
        .with_tenant("org-a")
        .with_model("gpt-4o", fam)
        .with_tag("prod")
        .with_attribute("tier", "gold");
    assert!(full.matches(&m_gpt) && !full.clone().with_tag("beta").matches(&m_gpt));
    assert!(!full.with_attribute("tier", "free").matches(&m_gpt));
}

#[test]
fn test_search_filtered_oversampling_and_lookup_store_integration() {
    let mut env = Env::new(KnnIndex::new(2).unwrap());
    let (v1, vds, vgpt, fam) = (
        [1.0, 0.0],
        [0.98, 0.199],
        [0.96, 0.28],
        ModelMatchMode::Family,
    );
    let mb = Metadata::new("org-b", "openai/gpt-4o-mini");
    for i in 0..24u32 {
        assert!(env.put(
            &format!("b-{i}"),
            &format!("pb-{i}"),
            &v1,
            0,
            Some("org-b"),
            mb.clone()
        ));
    }
    let (mds, mgpt) = (
        Metadata::new("org-a", "deepseek/deepseek-v3"),
        Metadata::new("org-a", "openai/gpt-4o"),
    );
    assert!(env.put("a-ds", "Q", &vds, 30, Some("org-a"), mds));
    assert!(env.put("a-gpt", "Q", &vgpt, 0, Some("org-a"), mgpt));
    assert!(!env.put(
        "bad",
        "p",
        &v1,
        0,
        Some("org-a"),
        Metadata::new("org-b", "m")
    ));

    let f_ds = MetadataFilter::new()
        .with_tenant("org-a")
        .with_model("deepseek", fam);
    let f_gpt = MetadataFilter::new()
        .with_tenant("org-a")
        .with_model("gpt-4o", fam);
    let hits =
        search_filtered(&env.0, &Vector::new(v1.to_vec()).unwrap(), 2, &env.3, &f_ds).unwrap();
    assert!(hits.len() == 1 && hits[0].key == "a-ds");

    assert_eq!(
        env.ask("Q", &[0.0, 1.0], Some("org-a"), &f_ds, 110)
            .unwrap()
            .as_deref(),
        Some("R:a-ds")
    );
    assert_eq!(
        env.ask("Q", &vgpt, Some("org-a"), &f_gpt, 110)
            .unwrap()
            .as_deref(),
        Some("R:a-gpt")
    );
    let f_only = MetadataFilter::new().with_model("deepseek", fam);
    assert!(env.ask("Q", &vds, None, &f_only, 110).unwrap().is_none());
    assert!(env
        .ask("Q", &vds, Some("org-a"), &f_ds, 140)
        .unwrap()
        .is_none());
    let f_b = MetadataFilter::new().with_tenant("org-b");
    assert!(env.ask("Q", &v1, Some("org-a"), &f_b, 110).is_err());

    let mut henv =
        Env::new(HnswIndex::with_config(2, SpaceMetric::Cosine, HnswConfig::default()).unwrap());
    assert!(henv.put(
        "h1",
        "Oi",
        &v1,
        0,
        None,
        Metadata::new("", "claude-3.5-sonnet")
    ));
    let fh = MetadataFilter::new().with_model("claude-3.5", fam);
    assert_eq!(
        henv.ask("Oi", &v1, None, &fh, 105).unwrap().as_deref(),
        Some("R:h1")
    );
    assert!(henv.3.remove("h1").is_some() && henv.3.is_empty());
}
