#![forbid(unsafe_code)]

pub mod cache;
pub mod eval;
pub mod hnsw;
pub mod index;
pub mod math;
pub mod storage;

use cache::{
    CacheConfig, CacheError, CacheGuard, CacheHit, CacheInsert, CacheLookup, CacheScope,
    CacheStats, Clock, GuardRejectionReason, SemanticCache, UsageMetadata,
};
use index::{DocumentRecord, IndexType, SearchFilter, SearchResult, VectorIndex};
use math::{validate_vector, Metric, VectorError};
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;
use storage::{ReplayReport, StorageError, WalOperation, WalOptions, WalStorage};
use thiserror::Error;

#[derive(Error, Debug)]
pub enum EngineError<E> {
    #[error("Vector error: {0}")]
    Vector(#[from] VectorError),
    #[error("Semantic cache error: {0}")]
    Cache(#[from] CacheError),
    #[error("Storage error: {0}")]
    Storage(#[from] StorageError),
    #[error("Generation callback failed: {0}")]
    Compute(E),
}

/// Output returned by caller callbacks in [`SemanticCacheEngine::get_or_compute`]
/// and [`MicroRagEngine::query_with`].
#[derive(Debug, Clone)]
pub struct ComputeResult {
    pub completion: String,
    pub tags: Vec<String>,
    pub ttl: Option<Duration>,
    pub usage: UsageMetadata,
    pub cacheable: bool,
    pub cache_when_empty: bool,
}

impl ComputeResult {
    pub fn new(completion: impl Into<String>) -> Self {
        Self {
            completion: completion.into(),
            tags: Vec::new(),
            ttl: None,
            usage: UsageMetadata::default(),
            cacheable: true,
            cache_when_empty: false,
        }
    }

    pub fn with_tags<I, S>(mut self, tags: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.tags = tags.into_iter().map(Into::into).collect();
        self
    }

    pub fn with_ttl(mut self, ttl: Duration) -> Self {
        self.ttl = Some(ttl);
        self
    }

    pub fn with_usage(mut self, usage: UsageMetadata) -> Self {
        self.usage = usage;
        self
    }

    pub fn with_cacheable(mut self, cacheable: bool) -> Self {
        self.cacheable = cacheable;
        self
    }

    pub fn with_cache_when_empty(mut self, cache_when_empty: bool) -> Self {
        self.cache_when_empty = cache_when_empty;
        self
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum CacheOutcome {
    Hit(CacheHit),
    Computed {
        entry_id: Option<u64>,
        completion: String,
        best_similarity: Option<f32>,
        guard_rejected: Option<GuardRejectionReason>,
    },
}

/// Standalone Semantic Cache + Crash-Safe Binary WAL v2 Engine.
/// This is the primary entry point when using `micro-rag` as an embedded LLM semantic cache.
pub struct SemanticCacheEngine {
    cache: SemanticCache,
    wal: Option<WalStorage>,
    last_replay: Option<ReplayReport>,
}

impl SemanticCacheEngine {
    pub fn new(
        config: CacheConfig,
        wal_path: Option<&Path>,
        wal_options: WalOptions,
    ) -> Result<Self, StorageError> {
        let mut cache = SemanticCache::new(config.clone())?;
        let (wal, last_replay) = if let Some(path) = wal_path {
            let mut storage =
                WalStorage::open_with_options(path, config.dim, Metric::Cosine, wal_options)?;
            let rep = storage.replay(None, Some(&mut cache))?;
            (Some(storage), Some(rep))
        } else {
            (None, None)
        };
        Ok(Self {
            cache,
            wal,
            last_replay,
        })
    }

    pub fn with_guard(mut self, guard: Arc<dyn CacheGuard>) -> Self {
        self.cache = self.cache.with_guard(guard);
        self
    }

    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.cache = self.cache.with_clock(clock);
        self
    }

    pub fn cache(&self) -> &SemanticCache {
        &self.cache
    }

    pub fn stats(&self) -> CacheStats {
        self.cache.stats()
    }

    pub fn last_replay_report(&self) -> Option<&ReplayReport> {
        self.last_replay.as_ref()
    }

    pub fn lookup_exact(&mut self, scope: &CacheScope, query_text: &str) -> Option<CacheHit> {
        self.cache.lookup_exact(scope, query_text)
    }

    pub fn lookup(
        &mut self,
        scope: &CacheScope,
        query_text: &str,
        embedding: &[f32],
    ) -> Result<CacheLookup, CacheError> {
        self.cache.lookup(scope, query_text, embedding)
    }

    pub fn insert(&mut self, item: CacheInsert) -> Result<u64, StorageError> {
        let entry_id = self.cache.insert(item)?;
        if let Some(ref mut wal) = self.wal {
            if let Some(persisted) = self.cache.get_persisted(entry_id) {
                wal.append_cache_put(&persisted)?;
            }
        }
        Ok(entry_id)
    }

    pub fn get_or_compute<E, F>(
        &mut self,
        scope: &CacheScope,
        query_text: &str,
        query_embedding: &[f32],
        compute: F,
    ) -> Result<CacheOutcome, EngineError<E>>
    where
        F: FnOnce() -> Result<ComputeResult, E>,
    {
        let lookup = self.cache.lookup(scope, query_text, query_embedding)?;
        if let Some(hit) = lookup.hit {
            return Ok(CacheOutcome::Hit(hit));
        }

        let computed = compute().map_err(EngineError::Compute)?;
        let entry_id = if computed.cacheable {
            let id = self.insert(CacheInsert {
                scope: scope.clone(),
                query_text: query_text.to_string(),
                query_embedding: query_embedding.to_vec(),
                completion: computed.completion.clone(),
                tags: computed.tags,
                ttl: computed.ttl,
                usage: computed.usage,
            })?;
            Some(id)
        } else {
            None
        };

        Ok(CacheOutcome::Computed {
            entry_id,
            completion: computed.completion,
            best_similarity: lookup.best_similarity,
            guard_rejected: lookup.guard_rejected,
        })
    }

    pub fn remove(&mut self, entry_id: u64) -> Result<bool, StorageError> {
        let removed = self.cache.remove(entry_id);
        if removed {
            if let Some(ref mut wal) = self.wal {
                wal.append(&WalOperation::CacheDelete(entry_id))?;
            }
        }
        Ok(removed)
    }

    pub fn invalidate_tag(&mut self, tag: &str) -> Result<usize, StorageError> {
        let count = self.cache.invalidate_tag(tag);
        if count > 0 {
            if let Some(ref mut wal) = self.wal {
                wal.append(&WalOperation::CacheInvalidateTag(tag.to_string()))?;
            }
        }
        Ok(count)
    }

    pub fn invalidate_scope(&mut self, scope: &CacheScope) -> Result<usize, StorageError> {
        let count = self.cache.invalidate_scope(scope);
        if count > 0 {
            if let Some(ref mut wal) = self.wal {
                wal.append(&WalOperation::CacheInvalidateScope(scope.clone()))?;
            }
        }
        Ok(count)
    }

    pub fn purge_expired(&mut self) -> usize {
        self.cache.purge_expired()
    }

    pub fn clear(&mut self) -> Result<(), StorageError> {
        self.cache.clear();
        if let Some(ref mut wal) = self.wal {
            wal.append(&WalOperation::CacheClear)?;
        }
        Ok(())
    }

    pub fn compact(&mut self) -> Result<(), StorageError> {
        self.cache.purge_expired();
        if let Some(ref mut wal) = self.wal {
            wal.compact(None, Some(&self.cache))?;
        }
        Ok(())
    }
}

/// Thread-safe `&self` wrapper around [`SemanticCacheEngine`].
pub struct ConcurrentSemanticCacheEngine {
    inner: Mutex<SemanticCacheEngine>,
}

impl ConcurrentSemanticCacheEngine {
    pub fn new(engine: SemanticCacheEngine) -> Self {
        Self {
            inner: Mutex::new(engine),
        }
    }

    fn lock(&self) -> MutexGuard<'_, SemanticCacheEngine> {
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn lookup_exact(&self, scope: &CacheScope, query_text: &str) -> Option<CacheHit> {
        self.lock().lookup_exact(scope, query_text)
    }

    pub fn lookup(
        &self,
        scope: &CacheScope,
        query_text: &str,
        embedding: &[f32],
    ) -> Result<CacheLookup, CacheError> {
        self.lock().lookup(scope, query_text, embedding)
    }

    pub fn insert(&self, item: CacheInsert) -> Result<u64, StorageError> {
        self.lock().insert(item)
    }

    pub fn get_or_compute<E, F>(
        &self,
        scope: &CacheScope,
        query_text: &str,
        query_embedding: &[f32],
        compute: F,
    ) -> Result<CacheOutcome, EngineError<E>>
    where
        F: FnOnce() -> Result<ComputeResult, E>,
    {
        let lookup = { self.lock().lookup(scope, query_text, query_embedding)? };
        if let Some(hit) = lookup.hit {
            return Ok(CacheOutcome::Hit(hit));
        }

        // Run compute outside the mutex so slow generation callbacks do not block other callers.
        let computed = compute().map_err(EngineError::Compute)?;
        let entry_id = if computed.cacheable {
            let id = self.lock().insert(CacheInsert {
                scope: scope.clone(),
                query_text: query_text.to_string(),
                query_embedding: query_embedding.to_vec(),
                completion: computed.completion.clone(),
                tags: computed.tags,
                ttl: computed.ttl,
                usage: computed.usage,
            })?;
            Some(id)
        } else {
            None
        };

        Ok(CacheOutcome::Computed {
            entry_id,
            completion: computed.completion,
            best_similarity: lookup.best_similarity,
            guard_rejected: lookup.guard_rejected,
        })
    }

    pub fn remove(&self, entry_id: u64) -> Result<bool, StorageError> {
        self.lock().remove(entry_id)
    }

    pub fn invalidate_tag(&self, tag: &str) -> Result<usize, StorageError> {
        self.lock().invalidate_tag(tag)
    }

    pub fn invalidate_scope(&self, scope: &CacheScope) -> Result<usize, StorageError> {
        self.lock().invalidate_scope(scope)
    }

    pub fn purge_expired(&self) -> usize {
        self.lock().purge_expired()
    }

    pub fn clear(&self) -> Result<(), StorageError> {
        self.lock().clear()
    }

    pub fn compact(&self) -> Result<(), StorageError> {
        self.lock().compact()
    }

    pub fn stats(&self) -> CacheStats {
        self.lock().stats()
    }
}

#[derive(Debug, Clone)]
pub enum RagResponse {
    CacheHit(CacheHit),
    Retrieved {
        context: Vec<SearchResult>,
        completion: String,
        cached: bool,
        best_similarity: Option<f32>,
        guard_rejected: Option<GuardRejectionReason>,
    },
}

/// Encapsulated embedded vector index + layered semantic cache + crash-safe binary WAL.
/// Automatically invalidates cached responses tagged with `"doc:<id>"` when records are
/// updated or deleted.
pub struct MicroRagEngine {
    index: VectorIndex,
    cache: SemanticCache,
    wal: Option<WalStorage>,
    last_replay: Option<ReplayReport>,
}

impl MicroRagEngine {
    pub fn new(
        dim: usize,
        metric: Metric,
        index_type: IndexType,
        cache_config: CacheConfig,
        wal_path: Option<&Path>,
        wal_options: WalOptions,
    ) -> Result<Self, StorageError> {
        if cache_config.dim != dim {
            return Err(VectorError::DimensionMismatch {
                expected: dim,
                actual: cache_config.dim,
            }
            .into());
        }
        let mut index = VectorIndex::new(dim, metric, index_type)?;
        let mut cache = SemanticCache::new(cache_config)?;
        let (wal, last_replay) = if let Some(path) = wal_path {
            let mut storage = WalStorage::open_with_options(path, dim, metric, wal_options)?;
            let rep = storage.replay(Some(&mut index), Some(&mut cache))?;
            (Some(storage), Some(rep))
        } else {
            (None, None)
        };

        Ok(Self {
            index,
            cache,
            wal,
            last_replay,
        })
    }

    pub fn with_guard(mut self, guard: Arc<dyn CacheGuard>) -> Self {
        self.cache = self.cache.with_guard(guard);
        self
    }

    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.cache = self.cache.with_clock(clock);
        self
    }

    pub fn with_auto_compact_tombstone_ratio(mut self, ratio: f32) -> Result<Self, VectorError> {
        self.index.set_auto_compact_tombstone_ratio(Some(ratio))?;
        Ok(self)
    }

    pub fn index(&self) -> &VectorIndex {
        &self.index
    }

    pub fn cache(&self) -> &SemanticCache {
        &self.cache
    }

    pub fn stats(&self) -> CacheStats {
        self.cache.stats()
    }

    pub fn last_replay_report(&self) -> Option<&ReplayReport> {
        self.last_replay.as_ref()
    }

    /// Validates, appends to WAL, indexes, and automatically invalidates cached entries
    /// referencing `"doc:<id>"` if the document already existed.
    pub fn ingest(&mut self, record: DocumentRecord) -> Result<bool, StorageError> {
        validate_vector(
            &record.vector,
            self.index.dimension(),
            self.index.metric() == Metric::Cosine,
        )?;
        let doc_id = record.id.clone();
        if let Some(ref mut wal) = self.wal {
            wal.append_upsert(&record)?;
        }
        let existed = self.index.upsert(record)?;
        if existed {
            let tag = format!("doc:{doc_id}");
            let invalidated = self.cache.invalidate_tag(&tag);
            if invalidated > 0 {
                if let Some(ref mut wal) = self.wal {
                    wal.append(&WalOperation::CacheInvalidateTag(tag))?;
                }
            }
        }
        Ok(existed)
    }

    pub fn ingest_batch(&mut self, records: Vec<DocumentRecord>) -> Result<usize, StorageError> {
        let dim = self.index.dimension();
        let nonzero = self.index.metric() == Metric::Cosine;
        for rec in &records {
            validate_vector(&rec.vector, dim, nonzero)?;
        }
        let count = records.len();
        for rec in records {
            self.ingest(rec)?;
        }
        Ok(count)
    }

    /// Deletes a document by ID, appends tombstone to WAL, and invalidates `"doc:<id>"` cache entries.
    pub fn delete(&mut self, id: &str) -> Result<bool, StorageError> {
        let deleted = self.index.delete(id);
        if deleted {
            let tag = format!("doc:{id}");
            let invalidated = self.cache.invalidate_tag(&tag);
            if let Some(ref mut wal) = self.wal {
                wal.append_delete_doc(id)?;
                if invalidated > 0 {
                    wal.append(&WalOperation::CacheInvalidateTag(tag))?;
                }
            }
        }
        Ok(deleted)
    }

    /// Concurrent-friendly (`&self`) retrieval over the vector index with optional metadata filter.
    pub fn retrieve(
        &self,
        query: &[f32],
        top_k: usize,
        filter: &SearchFilter,
    ) -> Result<Vec<SearchResult>, VectorError> {
        self.index.search_filtered(query, top_k, filter)
    }

    /// Executes layered L1 -> L2 -> L3 cache check under an effective scope binding `top_k` and
    /// `filter`, calling `generate(&context)` on miss and tagging cached results with `"doc:<id>"`.
    pub fn query_with<E, F>(
        &mut self,
        scope: &CacheScope,
        query_text: &str,
        query_embedding: &[f32],
        top_k: usize,
        filter: &SearchFilter,
        generate: F,
    ) -> Result<RagResponse, EngineError<E>>
    where
        F: FnOnce(&[SearchResult]) -> Result<ComputeResult, E>,
    {
        let effective_scope = scope
            .clone()
            .with_param("_top_k", top_k.to_string())
            .with_param("_filter", filter.canonical_key());

        let lookup = self
            .cache
            .lookup(&effective_scope, query_text, query_embedding)?;
        if let Some(hit) = lookup.hit {
            return Ok(RagResponse::CacheHit(hit));
        }

        let context = self.index.search_filtered(query_embedding, top_k, filter)?;
        let mut generated = generate(&context).map_err(EngineError::Compute)?;
        let should_cache =
            generated.cacheable && (!context.is_empty() || generated.cache_when_empty);

        if should_cache {
            for doc in &context {
                generated.tags.push(format!("doc:{}", doc.id));
            }
            let entry_id = self.cache.insert(CacheInsert {
                scope: effective_scope,
                query_text: query_text.to_string(),
                query_embedding: query_embedding.to_vec(),
                completion: generated.completion.clone(),
                tags: generated.tags,
                ttl: generated.ttl,
                usage: generated.usage,
            })?;
            if let Some(ref mut wal) = self.wal {
                if let Some(persisted) = self.cache.get_persisted(entry_id) {
                    wal.append_cache_put(&persisted)?;
                }
            }
        }

        Ok(RagResponse::Retrieved {
            context,
            completion: generated.completion,
            cached: should_cache,
            best_similarity: lookup.best_similarity,
            guard_rejected: lookup.guard_rejected,
        })
    }

    pub fn compact(&mut self) -> Result<(), StorageError> {
        self.index.compact();
        self.cache.purge_expired();
        if let Some(ref mut wal) = self.wal {
            wal.compact(Some(&self.index), Some(&self.cache))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hnsw::HnswConfig;
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicU64, Ordering};

    static LIB_TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

    fn unique_wal(label: &str) -> std::path::PathBuf {
        let seq = LIB_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let mut p = std::env::temp_dir();
        p.push(format!(
            "micro_rag_engine_{}_{}_{}.wal",
            label,
            std::process::id(),
            seq
        ));
        let _ = std::fs::remove_file(&p);
        let _ = std::fs::remove_file(format!("{}.lock", p.display()));
        p
    }

    fn cleanup(path: &Path) {
        let _ = std::fs::remove_file(path);
        let _ = std::fs::remove_file(format!("{}.lock", path.display()));
    }

    #[test]
    fn test_semantic_cache_engine_get_or_compute_and_error_safety() {
        let path = unique_wal("sc_engine");
        let scope = CacheScope::new("org-1").with_model("gpt-4o-mini");

        {
            let mut engine = SemanticCacheEngine::new(
                CacheConfig::new(16, 3, 0.92),
                Some(&path),
                WalOptions::default(),
            )
            .unwrap();

            // Failed computation must NOT poison cache
            let err: Result<CacheOutcome, EngineError<&'static str>> =
                engine.get_or_compute(&scope, "How do I deploy?", &[0.95, 0.2, 0.0], || {
                    Err("upstream timeout")
                });
            assert!(matches!(err, Err(EngineError::Compute("upstream timeout"))));
            assert_eq!(engine.cache().len(), 0);

            // Successful computation caches result
            let out = engine
                .get_or_compute::<&'static str, _>(
                    &scope,
                    "How do I deploy?",
                    &[0.95, 0.2, 0.0],
                    || {
                        Ok(ComputeResult::new("Run cargo build --release")
                            .with_tags(["deploy"])
                            .with_usage(UsageMetadata {
                                input_tokens: 50,
                                output_tokens: 20,
                                latency_ms: 300,
                                cost_micros: 80,
                            }))
                    },
                )
                .unwrap();
            assert!(matches!(
                out,
                CacheOutcome::Computed {
                    entry_id: Some(_),
                    ..
                }
            ));
        }

        // Reopen from WAL and verify cached paraphrase hits without calling compute
        let mut reopened = SemanticCacheEngine::new(
            CacheConfig::new(16, 3, 0.92),
            Some(&path),
            WalOptions::default(),
        )
        .unwrap();
        let hit = reopened
            .get_or_compute::<&'static str, _>(
                &scope,
                "Steps to deploy the app",
                &[0.96, 0.18, 0.02],
                || panic!("compute must not run on cache hit"),
            )
            .unwrap();
        assert!(matches!(hit, CacheOutcome::Hit(_)));

        drop(reopened);
        cleanup(&path);
    }

    #[test]
    fn test_micro_rag_auto_invalidates_cache_on_doc_update_and_delete() {
        let path = unique_wal("rag_invalidate");
        let scope = CacheScope::new("kb");
        let mut engine = MicroRagEngine::new(
            3,
            Metric::Cosine,
            IndexType::Hnsw(HnswConfig::default()),
            CacheConfig::new(16, 3, 0.92),
            Some(&path),
            WalOptions::default(),
        )
        .unwrap();

        engine
            .ingest(DocumentRecord {
                id: "doc-1".into(),
                vector: vec![0.98, 0.15, 0.0],
                text: "v1 answer".into(),
                metadata: BTreeMap::from([("env".into(), "prod".into())]),
            })
            .unwrap();

        let r1 = engine
            .query_with::<&'static str, _>(
                &scope,
                "What is the policy?",
                &[0.97, 0.17, 0.0],
                2,
                &SearchFilter::None,
                |ctx| Ok(ComputeResult::new(format!("Ans: {}", ctx[0].text))),
            )
            .unwrap();
        assert!(matches!(
            r1,
            RagResponse::Retrieved {
                cached: true,
                ref completion,
                ..
            } if completion == "Ans: v1 answer"
        ));

        // Different filter must NOT hit cached unfiltered response
        let r_filtered = engine
            .query_with::<&'static str, _>(
                &scope,
                "What is the policy?",
                &[0.97, 0.17, 0.0],
                2,
                &SearchFilter::Equals {
                    key: "env".into(),
                    value: "staging".into(),
                },
                |ctx| {
                    assert!(ctx.is_empty());
                    Ok(ComputeResult::new("No staging docs"))
                },
            )
            .unwrap();
        assert!(matches!(
            r_filtered,
            RagResponse::Retrieved { cached: false, .. }
        ));

        // Updating doc-1 must automatically invalidate cached entry tagged doc:doc-1
        assert!(engine
            .ingest(DocumentRecord {
                id: "doc-1".into(),
                vector: vec![0.98, 0.15, 0.0],
                text: "v2 updated answer".into(),
                metadata: BTreeMap::from([("env".into(), "prod".into())]),
            })
            .unwrap());

        let r2 = engine
            .query_with::<&'static str, _>(
                &scope,
                "What is the policy?",
                &[0.97, 0.17, 0.0],
                2,
                &SearchFilter::None,
                |ctx| Ok(ComputeResult::new(format!("Ans: {}", ctx[0].text))),
            )
            .unwrap();
        assert!(matches!(
            r2,
            RagResponse::Retrieved {
                ref completion,
                ..
            } if completion == "Ans: v2 updated answer"
        ));

        // Deleting doc-1 also invalidates cache
        assert!(engine.delete("doc-1").unwrap());
        assert_eq!(engine.cache().len(), 0);
        engine.compact().unwrap();

        drop(engine);
        cleanup(&path);
    }

    #[test]
    fn test_concurrent_semantic_cache_engine_releases_lock_during_compute() {
        let engine = Arc::new(ConcurrentSemanticCacheEngine::new(
            SemanticCacheEngine::new(CacheConfig::new(16, 3, 0.92), None, WalOptions::default())
                .unwrap(),
        ));
        let scope = CacheScope::new("org-1");

        let out = engine
            .get_or_compute::<&'static str, _>(&scope, "What is Rust?", &[1.0, 0.0, 0.0], || {
                // Would deadlock if the mutex were held across compute().
                let stats = engine.stats();
                assert_eq!(stats.misses, 1);
                Ok(ComputeResult::new("A systems programming language."))
            })
            .unwrap();

        assert!(matches!(
            out,
            CacheOutcome::Computed {
                entry_id: Some(_),
                ..
            }
        ));

        let hit = engine
            .get_or_compute::<&'static str, _>(&scope, "What is Rust?", &[1.0, 0.0, 0.0], || {
                panic!("compute must not run on cache hit")
            })
            .unwrap();
        assert!(matches!(hit, CacheOutcome::Hit(_)));
    }
}
