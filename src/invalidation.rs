//! Invalidação seletiva em lote por padrão de chave, tags ou metadados semânticos.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::domain::Metadata;
use crate::error::CacheError;
use crate::hash_fast::FastHashBypass;
use crate::index::VectorIndex;
use crate::metadata_filter::{MetadataFilter, MetadataRegistry};
use crate::storage::DashMapStore;

/// Padrão de correspondência para chaves de cache (exato, prefixo, sufixo ou glob `*`/`?`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum KeyPattern {
    Exact(String),
    Prefix(String),
    Suffix(String),
    Glob(String),
}

impl KeyPattern {
    #[must_use]
    pub fn parse(pattern: &str) -> Self {
        if !pattern.contains(['*', '?']) {
            return Self::Exact(pattern.to_owned());
        }
        if let Some(prefix) = pattern.strip_suffix('*') {
            if !prefix.contains(['*', '?']) {
                return Self::Prefix(prefix.to_owned());
            }
        }
        if let Some(suffix) = pattern.strip_prefix('*') {
            if !suffix.contains(['*', '?']) {
                return Self::Suffix(suffix.to_owned());
            }
        }
        Self::Glob(pattern.to_owned())
    }

    #[must_use]
    pub fn matches(&self, key: &str) -> bool {
        match self {
            Self::Exact(s) => key == s,
            Self::Prefix(p) => key.starts_with(p),
            Self::Suffix(s) => key.ends_with(s),
            Self::Glob(pat) => matches_glob(pat, key),
        }
    }
}

/// Casamento iterativo de glob suportando `*` (0+ caracteres) e `?` (1 caractere UTF-8).
#[must_use]
pub fn matches_glob(pattern: &str, text: &str) -> bool {
    let (p, t): (Vec<char>, Vec<char>) = (pattern.chars().collect(), text.chars().collect());
    let (mut pi, mut ti, mut star_pi, mut star_ti) = (0usize, 0usize, None, 0usize);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            (pi, ti) = (pi + 1, ti + 1);
        } else if pi < p.len() && p[pi] == '*' {
            (star_pi, star_ti, pi) = (Some(pi), ti, pi + 1);
        } else if let Some(sp) = star_pi {
            star_ti += 1;
            (pi, ti) = (sp + 1, star_ti);
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

/// Critério composto para remoção seletiva sem esvaziar o cache inteiro.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct InvalidationCriteria {
    pub key_pattern: Option<KeyPattern>,
    pub metadata: Option<MetadataFilter>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub match_any_tag: bool,
}

impl InvalidationCriteria {
    #[must_use]
    pub fn by_key_pattern(pattern: KeyPattern) -> Self {
        Self {
            key_pattern: Some(pattern),
            ..Self::default()
        }
    }

    #[must_use]
    pub fn by_metadata(filter: MetadataFilter) -> Self {
        Self {
            metadata: Some(filter),
            ..Self::default()
        }
    }

    #[must_use]
    pub fn by_any_tag<I, S>(tags: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            tags: tags.into_iter().map(Into::into).collect(),
            match_any_tag: true,
            ..Self::default()
        }
    }

    #[must_use]
    pub fn by_all_tags<I, S>(tags: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            tags: tags.into_iter().map(Into::into).collect(),
            match_any_tag: false,
            ..Self::default()
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.key_pattern.is_none()
            && self
                .metadata
                .as_ref()
                .is_none_or(MetadataFilter::is_unrestricted)
            && self.tags.is_empty()
    }

    #[must_use]
    pub fn matches_entry(&self, key: &str, meta: Option<&Metadata>) -> bool {
        if self.is_empty() {
            return false;
        }
        if let Some(pat) = &self.key_pattern {
            if !pat.matches(key) {
                return false;
            }
        }
        let need_meta =
            self.metadata.as_ref().is_some_and(|f| !f.is_unrestricted()) || !self.tags.is_empty();
        if !need_meta {
            return true;
        }
        let Some(m) = meta else {
            return false;
        };
        if let Some(f) = self.metadata.as_ref().filter(|f| !f.is_unrestricted()) {
            if !f.matches(m) {
                return false;
            }
        }
        if self.tags.is_empty() {
            return true;
        }
        if self.match_any_tag {
            self.tags.iter().any(|req| m.tags.iter().any(|t| t == req))
        } else {
            self.tags.iter().all(|req| m.tags.iter().any(|t| t == req))
        }
    }
}

/// Resumo quantitativo e auditável da invalidação seletiva em todas as camadas.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct InvalidationReport {
    pub matched_keys: usize,
    pub store_removed: usize,
    pub index_removed: usize,
    pub bypass_entries_removed: usize,
    pub registry_removed: usize,
    pub invalidated_keys: Vec<String>,
}

/// Executa invalidação seletiva coordenada em [`DashMapStore`], [`VectorIndex`],
/// [`FastHashBypass`] e [`MetadataRegistry`].
///
/// # Errors
/// Retorna [`CacheError::Internal`] se `criteria` estiver vazio (proteção contra limpeza total acidental).
pub fn invalidate_selective<I: VectorIndex + ?Sized>(
    index: &mut I,
    store: &DashMapStore,
    bypass: &FastHashBypass,
    registry: &MetadataRegistry,
    criteria: &InvalidationCriteria,
) -> Result<InvalidationReport, CacheError> {
    if criteria.is_empty() {
        return Err(CacheError::Internal(
            "criterio de invalidacao seletiva nao pode ser vazio".into(),
        ));
    }
    let mut matched = HashSet::new();
    let store_removed = store.retain_entries(|key, _| {
        let hit = if criteria
            .metadata
            .as_ref()
            .is_some_and(|f| !f.is_unrestricted())
            || !criteria.tags.is_empty()
        {
            registry.matches_with(key, |m| criteria.matches_entry(key, Some(m)))
        } else {
            criteria.matches_entry(key, None)
        };
        if hit {
            matched.insert(key.to_owned());
        }
        !hit
    });
    for orphan in registry.matching_keys(|k, m| criteria.matches_entry(k, Some(m))) {
        matched.insert(orphan);
    }
    let mut index_removed = 0usize;
    for key in &matched {
        if index.remove(key) {
            index_removed += 1;
        }
    }
    let bypass_entries_removed = bypass.invalidate_keys(&matched);
    let registry_removed = registry.remove_batch(&matched);
    let mut invalidated_keys: Vec<String> = matched.into_iter().collect();
    invalidated_keys.sort();
    Ok(InvalidationReport {
        matched_keys: invalidated_keys.len(),
        store_removed,
        index_removed,
        bypass_entries_removed,
        registry_removed,
        invalidated_keys,
    })
}
