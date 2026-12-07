//! Filtragem semântica por organização (`tenant_id`), modelo de destino e metadados.

use std::collections::HashMap;

use dashmap::DashMap;
use serde::{Deserialize, Serialize};

use crate::domain::{Metadata, Vector};
use crate::error::CacheError;
use crate::hash_fast::prompt_hash;
use crate::index::{SearchHit, VectorIndex};

/// Estratégia de correspondência para o modelo de destino nas entradas do cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ModelMatchMode {
    #[default]
    Exact,
    Family,
}

fn family_token_match(cand: &str, fam: &str) -> bool {
    if cand.eq_ignore_ascii_case(fam) {
        return true;
    }
    let ok = cand.len() > fam.len()
        && cand
            .get(..fam.len())
            .is_some_and(|p| p.eq_ignore_ascii_case(fam));
    ok && matches!(cand.as_bytes()[fam.len()], b'-' | b'/' | b':' | b'.' | b'_')
}

/// Verifica se `entry_model` satisfaz `target_model` conforme `mode`.
#[must_use]
pub fn matches_model(entry_model: &str, target_model: &str, mode: ModelMatchMode) -> bool {
    let (em, tm) = (entry_model.trim(), target_model.trim());
    if tm.is_empty() {
        return true;
    }
    if em.is_empty() {
        return false;
    }
    match mode {
        ModelMatchMode::Exact => em.eq_ignore_ascii_case(tm),
        ModelMatchMode::Family => {
            family_token_match(em, tm)
                || (!tm.contains('/')
                    && em
                        .split_once('/')
                        .is_some_and(|(_, s)| family_token_match(s, tm)))
        }
    }
}

/// Predicado lógico para isolamento por organização (`tenant_id`), modelo e tags.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct MetadataFilter {
    pub tenant_id: Option<String>,
    pub model: Option<String>,
    #[serde(default)]
    pub model_mode: ModelMatchMode,
    #[serde(default)]
    pub allow_shared_tenant: bool,
    #[serde(default)]
    pub required_tags: Vec<String>,
    #[serde(default)]
    pub required_attributes: HashMap<String, String>,
}

impl MetadataFilter {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn with_tenant(mut self, t: impl Into<String>) -> Self {
        self.tenant_id = Some(t.into());
        self
    }

    #[must_use]
    pub fn with_model(mut self, m: impl Into<String>, mode: ModelMatchMode) -> Self {
        (self.model, self.model_mode) = (Some(m.into()), mode);
        self
    }

    #[must_use]
    pub fn with_tag(mut self, tag: impl Into<String>) -> Self {
        self.required_tags.push(tag.into());
        self
    }

    #[must_use]
    pub fn with_attribute(mut self, k: impl Into<String>, v: impl Into<String>) -> Self {
        self.required_attributes.insert(k.into(), v.into());
        self
    }

    #[must_use]
    pub fn is_unrestricted(&self) -> bool {
        self.tenant_id.is_none()
            && self.model.as_deref().is_none_or(|m| m.trim().is_empty())
            && self.required_tags.is_empty()
            && self.required_attributes.is_empty()
    }

    #[must_use]
    pub fn matches(&self, meta: &Metadata) -> bool {
        if let Some(exp) = &self.tenant_id {
            let ok = if self.allow_shared_tenant {
                meta.matches_tenant(exp)
            } else {
                meta.tenant_id == *exp
            };
            if !ok {
                return false;
            }
        }
        if let Some(tm) = &self.model {
            if !matches_model(&meta.model, tm, self.model_mode) {
                return false;
            }
        }
        self.required_tags
            .iter()
            .all(|req| meta.tags.iter().any(|t| t == req))
            && self
                .required_attributes
                .iter()
                .all(|(k, v)| meta.attributes.get(k) == Some(v))
    }
}

/// Registro concorrente associando chaves de cache aos seus [`Metadata`].
#[derive(Debug, Default)]
pub struct MetadataRegistry {
    entries: DashMap<String, Metadata>,
    by_prompt: DashMap<u64, Vec<String>>,
}

impl MetadataRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&self, key: impl Into<String>, metadata: Metadata) {
        self.entries.insert(key.into(), metadata);
    }

    pub fn index_prompt(&self, key: &str, prompt: &str, tenant_id: Option<&str>) {
        let mut bucket = self
            .by_prompt
            .entry(prompt_hash(prompt, tenant_id))
            .or_default();
        if !bucket.iter().any(|k| k == key) {
            bucket.push(key.to_owned());
        }
    }

    #[must_use]
    pub fn prompt_candidates(
        &self,
        prompt: &str,
        tenant_id: Option<&str>,
        filter: &MetadataFilter,
    ) -> Vec<String> {
        let h = prompt_hash(prompt, tenant_id);
        self.by_prompt.get(&h).map_or_else(Vec::new, |b| {
            b.iter()
                .filter(|k| self.matches(k, filter))
                .cloned()
                .collect()
        })
    }

    #[must_use]
    pub fn get(&self, key: &str) -> Option<Metadata> {
        self.entries.get(key).map(|e| e.value().clone())
    }

    pub fn remove(&self, key: &str) -> Option<Metadata> {
        let removed = self.entries.remove(key).map(|(_, m)| m);
        if removed.is_some() {
            self.by_prompt.retain(|_, v| {
                v.retain(|k| k != key);
                !v.is_empty()
            });
        }
        removed
    }

    #[must_use]
    pub fn matches(&self, key: &str, filter: &MetadataFilter) -> bool {
        filter.is_unrestricted()
            || self
                .entries
                .get(key)
                .is_some_and(|m| filter.matches(m.value()))
    }

    #[must_use]
    pub fn matches_with(&self, key: &str, pred: impl FnOnce(&Metadata) -> bool) -> bool {
        self.entries.get(key).is_some_and(|m| pred(m.value()))
    }

    #[must_use]
    pub fn matching_keys(&self, mut pred: impl FnMut(&str, &Metadata) -> bool) -> Vec<String> {
        self.entries
            .iter()
            .filter(|e| pred(e.key(), e.value()))
            .map(|e| e.key().clone())
            .collect()
    }

    pub fn remove_batch(&self, keys: &std::collections::HashSet<String>) -> usize {
        if keys.is_empty() {
            return 0;
        }
        let mut removed = 0usize;
        for key in keys {
            if self.entries.remove(key).is_some() {
                removed += 1;
            }
        }
        if removed > 0 {
            self.by_prompt.retain(|_, v| {
                v.retain(|k| !keys.contains(k));
                !v.is_empty()
            });
        }
        removed
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    pub fn clear(&self) {
        self.entries.clear();
        self.by_prompt.clear();
    }
}

/// Busca os `k` vizinhos mais próximos que satisfazem `filter` no [`MetadataRegistry`].
///
/// # Errors
/// Propaga erros vetoriais do [`VectorIndex`].
pub fn search_filtered<I: VectorIndex + ?Sized>(
    index: &I,
    query: &Vector,
    k: usize,
    registry: &MetadataRegistry,
    filter: &MetadataFilter,
) -> Result<Vec<SearchHit>, CacheError> {
    if k == 0 || index.is_empty() {
        let _ = index.search(query, 0)?;
        return Ok(Vec::new());
    }
    if filter.is_unrestricted() {
        return index.search(query, k);
    }
    let total = index.len();
    let initial = k.saturating_mul(4).max(16).min(total);
    let collect = |hits: Vec<SearchHit>| -> Vec<SearchHit> {
        hits.into_iter()
            .filter(|h| registry.matches(&h.key, filter))
            .collect()
    };
    let mut out = collect(index.search(query, initial)?);
    if out.len() < k && initial < total {
        out = collect(index.search(query, total)?);
    }
    out.truncate(k);
    Ok(out)
}
