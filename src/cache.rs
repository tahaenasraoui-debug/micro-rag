use crate::hnsw::{HnswConfig, HnswGraph};
use crate::math::{
    cosine_unit_unchecked, scale_copy_into_vec, scale_in_place, validate_nonzero_norm_sq, Metric,
    VectorError,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use thiserror::Error;

#[derive(Error, Debug, Clone, PartialEq)]
pub enum CacheError {
    #[error("Cache capacity must be greater than 0")]
    InvalidCapacity,
    #[error("Candidate probe count must be greater than 0")]
    InvalidCandidateProbeK,
    #[error("Similarity threshold must be finite and within 0.0..=1.0, got {0}")]
    InvalidThreshold(f32),
    #[error("Invalid HNSW configuration: {0}")]
    InvalidHnswConfig(&'static str),
    #[error("Vector error: {0}")]
    Vector(#[from] VectorError),
}

/// Hard isolation boundary for cached entries (tenant, model, system prompt, and parameters).
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct CacheScope {
    pub namespace: String,
    pub model: String,
    pub prompt_hash: String,
    pub params: BTreeMap<String, String>,
}

impl CacheScope {
    pub fn new(namespace: impl Into<String>) -> Self {
        Self {
            namespace: namespace.into(),
            ..Default::default()
        }
    }

    pub fn with_namespace(mut self, namespace: impl Into<String>) -> Self {
        self.namespace = namespace.into();
        self
    }

    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }

    pub fn with_prompt_hash(mut self, prompt_hash: impl Into<String>) -> Self {
        self.prompt_hash = prompt_hash.into();
        self
    }

    pub fn with_param(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.params.insert(key.into(), value.into());
        self
    }
}

/// Optional cost & latency metadata recorded per cached entry for savings telemetry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UsageMetadata {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub latency_ms: u64,
    pub cost_micros: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CacheIndexBackend {
    Flat,
    Hnsw(HnswConfig),
    Auto { hnsw_promote_at: usize },
}

impl Default for CacheIndexBackend {
    fn default() -> Self {
        CacheIndexBackend::Auto {
            hnsw_promote_at: 2_048,
        }
    }
}

const DEFAULT_CANDIDATE_PROBE_K: usize = 16;

fn default_candidate_probe_k() -> usize {
    DEFAULT_CANDIDATE_PROBE_K
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CacheConfig {
    pub capacity: usize,
    pub dim: usize,
    pub similarity_threshold: f32,
    pub default_ttl: Option<Duration>,
    pub index_backend: CacheIndexBackend,
    pub normalize_exact_queries: bool,
    pub high_confidence_bypass_guard: Option<f32>,
    #[serde(default = "default_candidate_probe_k")]
    pub candidate_probe_k: usize,
}

impl CacheConfig {
    pub fn new(capacity: usize, dim: usize, similarity_threshold: f32) -> Self {
        Self {
            capacity,
            dim,
            similarity_threshold,
            default_ttl: None,
            index_backend: CacheIndexBackend::default(),
            normalize_exact_queries: true,
            high_confidence_bypass_guard: None,
            candidate_probe_k: DEFAULT_CANDIDATE_PROBE_K,
        }
    }

    pub fn with_ttl(mut self, ttl: Duration) -> Self {
        self.default_ttl = Some(ttl);
        self
    }

    pub fn with_backend(mut self, backend: CacheIndexBackend) -> Self {
        self.index_backend = backend;
        self
    }

    pub fn with_normalize_exact(mut self, normalize: bool) -> Self {
        self.normalize_exact_queries = normalize;
        self
    }

    pub fn with_high_confidence_bypass_guard(mut self, threshold: Option<f32>) -> Self {
        self.high_confidence_bypass_guard = threshold;
        self
    }

    /// Sets the maximum number of live L2 semantic candidates evaluated per lookup.
    pub fn with_candidate_probe_k(mut self, k: usize) -> Self {
        self.candidate_probe_k = k;
        self
    }

    pub fn validate(&self) -> Result<(), CacheError> {
        if self.dim == 0 {
            return Err(CacheError::Vector(VectorError::EmptyVector));
        }
        if self.capacity == 0 {
            return Err(CacheError::InvalidCapacity);
        }
        if self.candidate_probe_k == 0 {
            return Err(CacheError::InvalidCandidateProbeK);
        }
        if !self.similarity_threshold.is_finite()
            || !(0.0..=1.0).contains(&self.similarity_threshold)
        {
            return Err(CacheError::InvalidThreshold(self.similarity_threshold));
        }
        if let Some(bypass) = self.high_confidence_bypass_guard {
            if !bypass.is_finite() || !(0.0..=1.0).contains(&bypass) {
                return Err(CacheError::InvalidThreshold(bypass));
            }
        }
        if let CacheIndexBackend::Hnsw(cfg) = self.index_backend {
            cfg.validate().map_err(|e| match e {
                VectorError::InvalidConfig(msg) => CacheError::InvalidHnswConfig(msg),
                other => CacheError::Vector(other),
            })?;
        }
        Ok(())
    }
}

/// Time source abstraction enabling deterministic TTL testing via `ManualClock`.
pub trait Clock: Send + Sync {
    fn now_ms(&self) -> u64;
}

#[derive(Debug, Default)]
pub struct SystemClock;

impl Clock for SystemClock {
    fn now_ms(&self) -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0)
    }
}

#[derive(Debug)]
pub struct ManualClock {
    now_ms: AtomicU64,
}

impl ManualClock {
    pub fn new(initial_ms: u64) -> Self {
        Self {
            now_ms: AtomicU64::new(initial_ms),
        }
    }

    pub fn advance(&self, delta: Duration) {
        self.now_ms
            .fetch_add(delta.as_millis() as u64, Ordering::SeqCst);
    }

    pub fn set_ms(&self, ms: u64) {
        self.now_ms.store(ms, Ordering::SeqCst);
    }
}

impl Clock for ManualClock {
    fn now_ms(&self) -> u64 {
        self.now_ms.load(Ordering::SeqCst)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum GuardRejectionReason {
    NegationMismatch,
    AntonymConflict {
        query_term: String,
        cached_term: String,
    },
    NumericOrIdMismatch,
    QuotedLiteralMismatch,
    Custom(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GuardVerdict {
    Allow,
    Reject { reason: GuardRejectionReason },
}

/// Pluggable L3 semantic safety validator executed on candidate cache hits.
pub trait CacheGuard: Send + Sync {
    fn verify(&self, query_text: &str, matched_query: &str, similarity: f32) -> GuardVerdict;
}

/// Baseline no-op guard accepting any candidate above the cosine similarity threshold.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoopGuard;

impl CacheGuard for NoopGuard {
    fn verify(&self, _query_text: &str, _matched_query: &str, _similarity: f32) -> GuardVerdict {
        GuardVerdict::Allow
    }
}

/// Deterministic L3 safety guard catching negation flips, antonym conflicts,
/// numeric/ID substitutions, and quoted literal mismatches that raw cosine misses.
#[derive(Debug, Clone)]
pub struct HeuristicSafetyGuard {
    pub check_negations: bool,
    pub check_antonyms: bool,
    pub check_numeric_tokens: bool,
    pub check_quoted_literals: bool,
}

impl Default for HeuristicSafetyGuard {
    fn default() -> Self {
        Self {
            check_negations: true,
            check_antonyms: true,
            check_numeric_tokens: true,
            check_quoted_literals: true,
        }
    }
}

const NEGATION_TOKENS: &[&str] = &[
    "not",
    "no",
    "never",
    "without",
    "cannot",
    "can't",
    "cant",
    "don't",
    "dont",
    "doesn't",
    "doesnt",
    "didn't",
    "didnt",
    "isn't",
    "isnt",
    "aren't",
    "arent",
    "wasn't",
    "wasnt",
    "weren't",
    "werent",
    "won't",
    "wont",
    "wouldn't",
    "wouldnt",
    "shouldn't",
    "shouldnt",
    "couldn't",
    "couldnt",
    "haven't",
    "havent",
    "hasn't",
    "hasnt",
    "hadn't",
    "hadnt",
    "mustn't",
    "neither",
    "nor",
    "none",
    "nothing",
    "nowhere",
    "hardly",
    "barely",
];

const ANTONYM_PAIRS: &[(&str, &str)] = &[
    ("enable", "disable"),
    ("enabled", "disabled"),
    ("enabling", "disabling"),
    ("start", "stop"),
    ("started", "stopped"),
    ("starting", "stopping"),
    ("allow", "deny"),
    ("allow", "block"),
    ("allowed", "denied"),
    ("allowed", "blocked"),
    ("add", "remove"),
    ("added", "removed"),
    ("adding", "removing"),
    ("create", "delete"),
    ("created", "deleted"),
    ("creating", "deleting"),
    ("install", "uninstall"),
    ("installed", "uninstalled"),
    ("open", "close"),
    ("opened", "closed"),
    ("increase", "decrease"),
    ("increment", "decrement"),
    ("encrypt", "decrypt"),
    ("encrypted", "decrypted"),
    ("lock", "unlock"),
    ("locked", "unlocked"),
    ("up", "down"),
    ("online", "offline"),
    ("healthy", "unhealthy"),
    ("working", "broken"),
    ("working", "failing"),
    ("pass", "fail"),
    ("connect", "disconnect"),
    ("grant", "revoke"),
    ("true", "false"),
    ("min", "max"),
    ("minimum", "maximum"),
    ("include", "exclude"),
    ("before", "after"),
    ("asc", "desc"),
    ("ascending", "descending"),
    ("read", "write"),
];

const _: () = assert!(ANTONYM_PAIRS.len() <= 64);

fn scan_guard_tokens(text: &str, check_negations: bool, check_antonyms: bool) -> (usize, u64, u64) {
    let mut negations = 0usize;
    let mut a_mask = 0u64;
    let mut b_mask = 0u64;

    for raw in text.split(|c: char| !c.is_alphanumeric() && c != '\'') {
        let tok = raw.trim_matches('\'');
        if tok.is_empty() {
            continue;
        }
        if check_negations
            && NEGATION_TOKENS
                .iter()
                .any(|&neg| tok.eq_ignore_ascii_case(neg))
        {
            negations += 1;
        }
        if check_antonyms {
            for (idx, &(a, b)) in ANTONYM_PAIRS.iter().enumerate() {
                let bit = 1u64 << idx;
                if tok.eq_ignore_ascii_case(a) {
                    a_mask |= bit;
                }
                if tok.eq_ignore_ascii_case(b) {
                    b_mask |= bit;
                }
            }
        }
    }
    (negations, a_mask, b_mask)
}

#[inline]
fn has_quote_delim(text: &str) -> bool {
    text.bytes().any(|b| b == b'`' || b == b'"')
}

fn extract_numeric_tokens(text: &str) -> Vec<String> {
    let mut out: Vec<String> = text
        .split_whitespace()
        .filter_map(|raw| {
            let trimmed = raw
                .trim_matches(|c: char| {
                    matches!(
                        c,
                        ',' | ';' | ':' | '!' | '?' | '(' | ')' | '[' | ']' | '"' | '`'
                    )
                })
                .trim_start_matches('#')
                .trim_end_matches('.');
            if !trimmed.is_empty() && trimmed.chars().any(|c| c.is_ascii_digit()) {
                Some(trimmed.to_ascii_lowercase())
            } else {
                None
            }
        })
        .collect();
    out.sort();
    out.dedup();
    out
}

fn extract_quoted_literals(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for delim in ['`', '"'] {
        let mut inside = false;
        let mut buf = String::new();
        for ch in text.chars() {
            if ch == delim {
                if inside {
                    let clean = buf.trim();
                    if !clean.is_empty() {
                        out.push(clean.to_string());
                    }
                    buf.clear();
                    inside = false;
                } else {
                    inside = true;
                }
            } else if inside {
                buf.push(ch);
            }
        }
    }
    out.sort();
    out.dedup();
    out
}

impl CacheGuard for HeuristicSafetyGuard {
    fn verify(&self, query_text: &str, matched_query: &str, _similarity: f32) -> GuardVerdict {
        if self.check_negations || self.check_antonyms {
            let (q_neg, q_a, q_b) =
                scan_guard_tokens(query_text, self.check_negations, self.check_antonyms);
            let (c_neg, c_a, c_b) =
                scan_guard_tokens(matched_query, self.check_negations, self.check_antonyms);

            if self.check_negations && (q_neg % 2) != (c_neg % 2) {
                return GuardVerdict::Reject {
                    reason: GuardRejectionReason::NegationMismatch,
                };
            }

            if self.check_antonyms {
                let conflict_ab = q_a & !q_b & c_b & !c_a;
                let conflict_ba = q_b & !q_a & c_a & !c_b;
                let conflict = conflict_ab | conflict_ba;
                if conflict != 0 {
                    let idx = conflict.trailing_zeros() as usize;
                    let (a, b) = ANTONYM_PAIRS[idx];
                    let (query_term, cached_term) = if (conflict_ab & (1u64 << idx)) != 0 {
                        (a, b)
                    } else {
                        (b, a)
                    };
                    return GuardVerdict::Reject {
                        reason: GuardRejectionReason::AntonymConflict {
                            query_term: query_term.to_string(),
                            cached_term: cached_term.to_string(),
                        },
                    };
                }
            }
        }

        if self.check_numeric_tokens
            && (query_text.bytes().any(|b| b.is_ascii_digit())
                || matched_query.bytes().any(|b| b.is_ascii_digit()))
            && extract_numeric_tokens(query_text) != extract_numeric_tokens(matched_query)
        {
            return GuardVerdict::Reject {
                reason: GuardRejectionReason::NumericOrIdMismatch,
            };
        }

        if self.check_quoted_literals
            && (has_quote_delim(query_text) || has_quote_delim(matched_query))
            && extract_quoted_literals(query_text) != extract_quoted_literals(matched_query)
        {
            return GuardVerdict::Reject {
                reason: GuardRejectionReason::QuotedLiteralMismatch,
            };
        }

        GuardVerdict::Allow
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HitLayer {
    L1Exact,
    L2Semantic,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CacheHit {
    pub entry_id: u64,
    pub matched_query: String,
    pub completion: String,
    pub similarity: f32,
    pub layer: HitLayer,
    pub total_hits: u64,
    pub tags: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CacheLookup {
    pub hit: Option<CacheHit>,
    pub best_similarity: Option<f32>,
    pub guard_rejected: Option<GuardRejectionReason>,
}

#[derive(Debug, Clone)]
pub struct CacheInsert {
    pub scope: CacheScope,
    pub query_text: String,
    pub query_embedding: Vec<f32>,
    pub completion: String,
    pub tags: Vec<String>,
    pub ttl: Option<Duration>,
    pub usage: UsageMetadata,
}

impl CacheInsert {
    pub fn new(
        scope: CacheScope,
        query_text: impl Into<String>,
        query_embedding: Vec<f32>,
        completion: impl Into<String>,
    ) -> Self {
        Self {
            scope,
            query_text: query_text.into(),
            query_embedding,
            completion: completion.into(),
            tags: Vec::new(),
            ttl: None,
            usage: UsageMetadata::default(),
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
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PersistedCacheEntry {
    pub entry_id: u64,
    pub scope: CacheScope,
    pub query_text: String,
    pub query_embedding: Vec<f32>,
    pub completion: String,
    pub tags: Vec<String>,
    pub usage: UsageMetadata,
    pub created_at_ms: u64,
    pub expires_at_ms: Option<u64>,
    pub hits: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheStats {
    pub total_lookups: u64,
    pub l1_exact_hits: u64,
    pub l2_semantic_hits: u64,
    pub misses: u64,
    pub guard_rejections: u64,
    pub ttl_expirations: u64,
    pub tag_invalidations: u64,
    pub scope_invalidations: u64,
    pub lru_evictions: u64,
    pub live_entries: usize,
    pub active_scopes: usize,
    pub estimated_input_tokens_saved: u64,
    pub estimated_output_tokens_saved: u64,
    pub estimated_cost_saved_micros: u64,
    pub estimated_latency_saved_ms: u64,
}

impl CacheStats {
    pub fn hit_rate(&self) -> f64 {
        if self.total_lookups == 0 {
            0.0
        } else {
            (self.l1_exact_hits + self.l2_semantic_hits) as f64 / self.total_lookups as f64
        }
    }

    pub fn exact_hit_rate(&self) -> f64 {
        if self.total_lookups == 0 {
            0.0
        } else {
            self.l1_exact_hits as f64 / self.total_lookups as f64
        }
    }

    pub fn semantic_hit_rate(&self) -> f64 {
        if self.total_lookups == 0 {
            0.0
        } else {
            self.l2_semantic_hits as f64 / self.total_lookups as f64
        }
    }
}

fn normalize_exact_key_into(query: &str, normalize: bool, out: &mut String) {
    out.clear();
    if !normalize {
        out.push_str(query);
        return;
    }
    let mut first = true;
    for word in query.split_whitespace() {
        if !first {
            out.push(' ');
        }
        first = false;
        for ch in word.chars() {
            out.push(ch.to_ascii_lowercase());
        }
    }
}

#[derive(Debug, Clone)]
struct EntrySlot {
    entry_id: u64,
    scope: CacheScope,
    query_text: String,
    exact_key: String,
    unit_embedding: Vec<f32>,
    completion: String,
    tags: Vec<String>,
    usage: UsageMetadata,
    created_at_ms: u64,
    expires_at_ms: Option<u64>,
    hits: u64,
    scope_slot: usize,
    prev: Option<usize>,
    next: Option<usize>,
}

/// Per-scope L2 vector store guaranteeing zero cross-scope candidate leakage.
struct ScopeVecStore {
    dim: usize,
    slab: Vec<f32>,
    arena_slots: Vec<Option<usize>>,
    free_local: Vec<usize>,
    exact_map: HashMap<String, usize>,
    live_count: usize,
    tombstones: usize,
    hnsw: Option<HnswGraph>,
}

impl ScopeVecStore {
    fn new(dim: usize, backend: CacheIndexBackend) -> Self {
        let hnsw = match backend {
            CacheIndexBackend::Hnsw(cfg) => Some(
                HnswGraph::new(dim, Metric::Cosine, cfg)
                    .expect("validated HnswConfig on CacheConfig"),
            ),
            CacheIndexBackend::Auto { hnsw_promote_at: 0 } => Some(
                HnswGraph::new(dim, Metric::Cosine, HnswConfig::default())
                    .expect("default HnswConfig is valid"),
            ),
            _ => None,
        };
        Self {
            dim,
            slab: Vec::new(),
            arena_slots: Vec::new(),
            free_local: Vec::new(),
            exact_map: HashMap::new(),
            live_count: 0,
            tombstones: 0,
            hnsw,
        }
    }

    fn insert_vector(
        &mut self,
        arena_slot: usize,
        unit_vec: &[f32],
        backend: CacheIndexBackend,
        arena: &mut [Option<EntrySlot>],
    ) -> usize {
        if self.hnsw.is_none() {
            if let CacheIndexBackend::Auto { hnsw_promote_at } = backend {
                if self.live_count + 1 >= hnsw_promote_at.max(1) {
                    self.promote_to_hnsw(arena);
                }
            }
        }

        if let Some(ref mut hnsw) = self.hnsw {
            let local_slot = self.arena_slots.len();
            self.arena_slots.push(Some(arena_slot));
            self.slab.extend_from_slice(unit_vec);
            self.live_count += 1;
            hnsw.insert(local_slot, &self.slab);
            return local_slot;
        }

        self.live_count += 1;
        if let Some(reuse) = self.free_local.pop() {
            let start = reuse * self.dim;
            self.slab[start..start + self.dim].copy_from_slice(unit_vec);
            self.arena_slots[reuse] = Some(arena_slot);
            reuse
        } else {
            let local_slot = self.arena_slots.len();
            self.arena_slots.push(Some(arena_slot));
            self.slab.extend_from_slice(unit_vec);
            local_slot
        }
    }

    fn promote_to_hnsw(&mut self, arena: &mut [Option<EntrySlot>]) {
        let cfg = HnswConfig::default();
        self.rebuild_hnsw_compacted(cfg, arena);
    }

    fn rebuild_hnsw_compacted(&mut self, cfg: HnswConfig, arena: &mut [Option<EntrySlot>]) {
        let mut live_pairs: Vec<(usize, Vec<f32>)> = Vec::with_capacity(self.live_count);
        for (local_slot, maybe_arena) in self.arena_slots.iter().enumerate() {
            if let Some(arena_slot) = maybe_arena {
                let start = local_slot * self.dim;
                live_pairs.push((*arena_slot, self.slab[start..start + self.dim].to_vec()));
            }
        }
        self.slab.clear();
        self.arena_slots.clear();
        self.free_local.clear();
        self.tombstones = 0;

        let mut hnsw = HnswGraph::new(self.dim, Metric::Cosine, cfg).expect("validated HnswConfig");
        for (new_local, (arena_slot, vec)) in live_pairs.into_iter().enumerate() {
            self.slab.extend_from_slice(&vec);
            self.arena_slots.push(Some(arena_slot));
            if let Some(ref mut entry) = arena[arena_slot] {
                entry.scope_slot = new_local;
            }
            hnsw.insert(new_local, &self.slab);
        }
        self.hnsw = Some(hnsw);
    }

    fn remove_slot(&mut self, local_slot: usize, arena: &mut [Option<EntrySlot>]) {
        if self.arena_slots[local_slot].take().is_some() {
            self.live_count -= 1;
            if self.hnsw.is_none() {
                self.free_local.push(local_slot);
            } else {
                self.tombstones += 1;
                if self.tombstones > 64 && self.tombstones > self.live_count {
                    let cfg = self
                        .hnsw
                        .as_ref()
                        .map_or(HnswConfig::default(), HnswGraph::config);
                    self.rebuild_hnsw_compacted(cfg, arena);
                }
            }
        }
    }

    /// Returns up to `k` `(arena_slot, cosine_sim)` candidates sorted descending by similarity.
    fn search_top_k(&self, unit_query: &[f32], k: usize) -> Vec<(usize, f32)> {
        if self.live_count == 0 || k == 0 {
            return Vec::new();
        }
        if let Some(ref hnsw) = self.hnsw {
            let ef = hnsw.config().ef_search.max(k * 4);
            let raw = hnsw.search(&self.slab, unit_query, k, Some(ef), |local| {
                self.arena_slots[local].is_some()
            });
            if raw.len() >= k || raw.len() == self.live_count {
                let mut out: Vec<(usize, f32)> = raw
                    .into_iter()
                    .filter_map(|(local, _)| {
                        let arena_slot = self.arena_slots[local]?;
                        let start = local * self.dim;
                        let sim =
                            cosine_unit_unchecked(unit_query, &self.slab[start..start + self.dim]);
                        Some((arena_slot, sim))
                    })
                    .collect();
                out.sort_by(|a, b| b.1.total_cmp(&a.1));
                return out;
            }
            // Fall through to flat scan when tombstones/graph sparsity truncate HNSW below k.
        }

        let mut top: Vec<(usize, f32)> = Vec::with_capacity(k + 1);
        for (local, maybe_arena) in self.arena_slots.iter().enumerate() {
            let Some(arena_slot) = *maybe_arena else {
                continue;
            };
            let start = local * self.dim;
            let sim = cosine_unit_unchecked(unit_query, &self.slab[start..start + self.dim]);
            if top.len() < k || top.last().is_some_and(|w| sim > w.1) {
                let pos = top.partition_point(|x| x.1.total_cmp(&sim) != std::cmp::Ordering::Less);
                top.insert(pos, (arena_slot, sim));
                if top.len() > k {
                    top.pop();
                }
            }
        }
        top
    }
}

/// Layered LRU Semantic Cache with L1 normalized exact-match, L2 per-scope HNSW/Flat
/// vector similarity search, L3 semantic safety guards, TTL, and tag/scope invalidation.
pub struct SemanticCache {
    config: CacheConfig,
    guard: Arc<dyn CacheGuard>,
    clock: Arc<dyn Clock>,
    arena: Vec<Option<EntrySlot>>,
    free_slots: Vec<usize>,
    head: Option<usize>,
    tail: Option<usize>,
    len: usize,
    next_entry_id: u64,
    entry_id_to_slot: HashMap<u64, usize>,
    scopes: HashMap<CacheScope, ScopeVecStore>,
    tag_index: HashMap<String, HashSet<usize>>,
    exact_key_buf: String,
    unit_query_buf: Vec<f32>,
    rejected_slots_buf: Vec<usize>,
    stats: CacheStats,
}

impl SemanticCache {
    pub fn new(config: CacheConfig) -> Result<Self, CacheError> {
        config.validate()?;
        let cap = config.capacity;
        let dim = config.dim;
        Ok(Self {
            config,
            guard: Arc::new(HeuristicSafetyGuard::default()),
            clock: Arc::new(SystemClock),
            arena: Vec::with_capacity(cap.min(1024)),
            free_slots: Vec::new(),
            head: None,
            tail: None,
            len: 0,
            next_entry_id: 1,
            entry_id_to_slot: HashMap::new(),
            scopes: HashMap::new(),
            tag_index: HashMap::new(),
            exact_key_buf: String::new(),
            unit_query_buf: Vec::with_capacity(dim),
            rejected_slots_buf: Vec::new(),
            stats: CacheStats::default(),
        })
    }

    pub fn with_guard(mut self, guard: Arc<dyn CacheGuard>) -> Self {
        self.guard = guard;
        self
    }

    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = clock;
        self
    }

    pub fn config(&self) -> &CacheConfig {
        &self.config
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn stats(&self) -> CacheStats {
        let mut s = self.stats.clone();
        s.live_entries = self.len;
        s.active_scopes = self.scopes.len();
        s
    }

    /// L1 exact-match lookup runnable *before* calling an embedding model.
    /// Counts toward `total_lookups` and `l1_exact_hits` only on a hit so callers can fall through
    /// to L2 `lookup()` on `None` without double-counting misses.
    pub fn lookup_exact(&mut self, scope: &CacheScope, query_text: &str) -> Option<CacheHit> {
        let slot = {
            let store = self.scopes.get(scope)?;
            if self.config.normalize_exact_queries {
                normalize_exact_key_into(query_text, true, &mut self.exact_key_buf);
                *store.exact_map.get(self.exact_key_buf.as_str())?
            } else {
                *store.exact_map.get(query_text)?
            }
        };
        let now = self.clock.now_ms();
        if self.is_slot_expired(slot, now) {
            self.remove_arena_slot(slot);
            self.stats.ttl_expirations += 1;
            return None;
        }

        self.stats.total_lookups += 1;
        self.stats.l1_exact_hits += 1;
        self.promote_to_head(slot);
        let entry = self.arena[slot]
            .as_mut()
            .expect("live exact_map slot exists");
        entry.hits += 1;
        let usage = entry.usage;
        let hit = CacheHit {
            entry_id: entry.entry_id,
            matched_query: entry.query_text.clone(),
            completion: entry.completion.clone(),
            similarity: 1.0,
            layer: HitLayer::L1Exact,
            total_hits: entry.hits,
            tags: entry.tags.clone(),
        };
        self.record_savings(usage);
        Some(hit)
    }

    /// Full L1 Exact -> L2 Per-Scope Vector Search -> L3 Safety Guard lookup.
    /// Validates `embedding` before mutating lookup stats.
    pub fn lookup(
        &mut self,
        scope: &CacheScope,
        query_text: &str,
        embedding: &[f32],
    ) -> Result<CacheLookup, CacheError> {
        let norm_sq = validate_nonzero_norm_sq(embedding, self.config.dim)?;

        if let Some(hit) = self.lookup_exact(scope, query_text) {
            return Ok(CacheLookup {
                hit: Some(hit),
                best_similarity: Some(1.0),
                guard_rejected: None,
            });
        }

        self.stats.total_lookups += 1;

        if !self.scopes.contains_key(scope) {
            self.stats.misses += 1;
            return Ok(CacheLookup {
                hit: None,
                best_similarity: None,
                guard_rejected: None,
            });
        }

        scale_copy_into_vec(embedding, 1.0 / norm_sq.sqrt(), &mut self.unit_query_buf);

        let now = self.clock.now_ms();
        let probe_limit = self.config.candidate_probe_k;
        let mut best_sim: Option<f32> = None;
        let mut first_guard_rejection: Option<GuardRejectionReason> = None;
        let mut winning_slot: Option<(usize, f32)> = None;
        self.rejected_slots_buf.clear();
        let mut live_checked = 0usize;

        while let Some(store) = self.scopes.get(scope) {
            let candidates = store.search_top_k(&self.unit_query_buf, probe_limit);
            if candidates.is_empty() {
                break;
            }

            let mut expired_in_batch = 0usize;
            let mut hit_below_threshold = false;

            for (arena_slot, sim) in candidates {
                if self.rejected_slots_buf.contains(&arena_slot) {
                    continue;
                }
                if self.is_slot_expired(arena_slot, now) {
                    self.remove_arena_slot(arena_slot);
                    self.stats.ttl_expirations += 1;
                    expired_in_batch += 1;
                    continue;
                }

                best_sim = Some(best_sim.map_or(sim, |prev| prev.max(sim)));
                if sim < self.config.similarity_threshold {
                    hit_below_threshold = true;
                    break;
                }

                live_checked += 1;

                let bypass = self
                    .config
                    .high_confidence_bypass_guard
                    .is_some_and(|b| sim >= b);

                if !bypass {
                    let matched_query = self.arena[arena_slot]
                        .as_ref()
                        .map(|e| e.query_text.as_str())
                        .unwrap_or("");
                    if let GuardVerdict::Reject { reason } =
                        self.guard.verify(query_text, matched_query, sim)
                    {
                        if first_guard_rejection.is_none() {
                            first_guard_rejection = Some(reason);
                        }
                        self.rejected_slots_buf.push(arena_slot);
                        if live_checked >= probe_limit {
                            break;
                        }
                        continue;
                    }
                }

                winning_slot = Some((arena_slot, sim));
                break;
            }

            if winning_slot.is_some()
                || hit_below_threshold
                || live_checked >= probe_limit
                || expired_in_batch == 0
            {
                break;
            }
        }

        if let Some((slot, sim)) = winning_slot {
            self.stats.l2_semantic_hits += 1;
            self.promote_to_head(slot);
            let entry = self.arena[slot].as_mut().expect("winning slot is live");
            entry.hits += 1;
            let usage = entry.usage;
            let hit = CacheHit {
                entry_id: entry.entry_id,
                matched_query: entry.query_text.clone(),
                completion: entry.completion.clone(),
                similarity: sim,
                layer: HitLayer::L2Semantic,
                total_hits: entry.hits,
                tags: entry.tags.clone(),
            };
            self.record_savings(usage);
            return Ok(CacheLookup {
                hit: Some(hit),
                best_similarity: best_sim,
                guard_rejected: None,
            });
        }

        if first_guard_rejection.is_some() {
            self.stats.guard_rejections += 1;
        }
        self.stats.misses += 1;
        Ok(CacheLookup {
            hit: None,
            best_similarity: best_sim,
            guard_rejected: first_guard_rejection,
        })
    }

    /// Inserts a cache entry directly without rescanning existing vectors,
    /// replacing any existing exact-key entry in the same scope and enforcing LRU capacity.
    pub fn insert(&mut self, item: CacheInsert) -> Result<u64, CacheError> {
        let norm_sq = validate_nonzero_norm_sq(&item.query_embedding, self.config.dim)?;
        let now = self.clock.now_ms();
        let ttl = item.ttl.or(self.config.default_ttl);
        let expires_at_ms = ttl.map(|d| now.saturating_add(d.as_millis() as u64));

        let entry_id = self.next_entry_id;
        self.next_entry_id += 1;

        self.insert_internal(
            PersistedCacheEntry {
                entry_id,
                scope: item.scope,
                query_text: item.query_text,
                query_embedding: item.query_embedding,
                completion: item.completion,
                tags: item.tags,
                usage: item.usage,
                created_at_ms: now,
                expires_at_ms,
                hits: 0,
            },
            1.0 / norm_sq.sqrt(),
        );

        Ok(entry_id)
    }

    pub fn remove(&mut self, entry_id: u64) -> bool {
        let Some(&slot) = self.entry_id_to_slot.get(&entry_id) else {
            return false;
        };
        self.remove_arena_slot(slot).is_some()
    }

    /// Returns a persistable snapshot of a live entry by ID (for WAL persistence).
    pub fn get_persisted(&self, entry_id: u64) -> Option<PersistedCacheEntry> {
        let &slot = self.entry_id_to_slot.get(&entry_id)?;
        let entry = self.arena[slot].as_ref()?;
        Some(PersistedCacheEntry {
            entry_id: entry.entry_id,
            scope: entry.scope.clone(),
            query_text: entry.query_text.clone(),
            query_embedding: entry.unit_embedding.clone(),
            completion: entry.completion.clone(),
            tags: entry.tags.clone(),
            usage: entry.usage,
            created_at_ms: entry.created_at_ms,
            expires_at_ms: entry.expires_at_ms,
            hits: entry.hits,
        })
    }

    pub fn invalidate_tag(&mut self, tag: &str) -> usize {
        let Some(slots) = self.tag_index.remove(tag) else {
            return 0;
        };
        let mut count = 0;
        for slot in slots {
            if self.remove_arena_slot(slot).is_some() {
                count += 1;
            }
        }
        self.stats.tag_invalidations += count as u64;
        count
    }

    pub fn invalidate_scope(&mut self, scope: &CacheScope) -> usize {
        let Some(store) = self.scopes.get(scope) else {
            return 0;
        };
        let slots: Vec<usize> = store.arena_slots.iter().filter_map(|&s| s).collect();
        let mut count = 0;
        for slot in slots {
            if self.remove_arena_slot(slot).is_some() {
                count += 1;
            }
        }
        self.stats.scope_invalidations += count as u64;
        count
    }

    pub fn purge_expired(&mut self) -> usize {
        let now = self.clock.now_ms();
        let expired: Vec<usize> = self
            .arena
            .iter()
            .enumerate()
            .filter_map(|(slot, maybe)| {
                maybe
                    .as_ref()
                    .and_then(|e| e.expires_at_ms.filter(|&exp| now >= exp).map(|_| slot))
            })
            .collect();
        let count = expired.len();
        for slot in expired {
            self.remove_arena_slot(slot);
        }
        self.stats.ttl_expirations += count as u64;
        count
    }

    pub fn clear(&mut self) {
        self.arena.clear();
        self.free_slots.clear();
        self.head = None;
        self.tail = None;
        self.len = 0;
        self.entry_id_to_slot.clear();
        self.scopes.clear();
        self.tag_index.clear();
    }

    /// Exports live non-expired entries ordered MRU -> LRU (used for WAL compaction).
    pub fn export_live_entries(&self) -> Vec<PersistedCacheEntry> {
        let now = self.clock.now_ms();
        let mut out = Vec::with_capacity(self.len);
        let mut cursor = self.head;
        while let Some(slot) = cursor {
            if let Some(entry) = self.arena[slot].as_ref() {
                if !entry.expires_at_ms.is_some_and(|exp| now >= exp) {
                    out.push(PersistedCacheEntry {
                        entry_id: entry.entry_id,
                        scope: entry.scope.clone(),
                        query_text: entry.query_text.clone(),
                        query_embedding: entry.unit_embedding.clone(),
                        completion: entry.completion.clone(),
                        tags: entry.tags.clone(),
                        usage: entry.usage,
                        created_at_ms: entry.created_at_ms,
                        expires_at_ms: entry.expires_at_ms,
                        hits: entry.hits,
                    });
                }
                cursor = entry.next;
            } else {
                break;
            }
        }
        out
    }

    /// Restores a persisted cache entry during WAL replay, skipping if already expired.
    pub fn restore_entry(&mut self, entry: PersistedCacheEntry) -> Result<(), CacheError> {
        let norm_sq = validate_nonzero_norm_sq(&entry.query_embedding, self.config.dim)?;
        let now = self.clock.now_ms();
        if entry.expires_at_ms.is_some_and(|exp| now >= exp) {
            self.next_entry_id = self.next_entry_id.max(entry.entry_id + 1);
            return Ok(());
        }
        self.next_entry_id = self.next_entry_id.max(entry.entry_id + 1);
        self.insert_internal(entry, 1.0 / norm_sq.sqrt());
        Ok(())
    }

    fn insert_internal(&mut self, entry: PersistedCacheEntry, inv_norm: f64) {
        let mut unit_vec = entry.query_embedding;
        scale_in_place(&mut unit_vec, inv_norm);

        let mut exact_key = String::with_capacity(entry.query_text.len());
        normalize_exact_key_into(
            &entry.query_text,
            self.config.normalize_exact_queries,
            &mut exact_key,
        );

        if let Some(old_slot) = self
            .scopes
            .get(&entry.scope)
            .and_then(|store| store.exact_map.get(&exact_key).copied())
        {
            self.remove_arena_slot(old_slot);
        }

        if self.len == self.config.capacity {
            self.purge_expired();
            if self.len == self.config.capacity {
                if let Some(lru_slot) = self.tail {
                    self.remove_arena_slot(lru_slot);
                    self.stats.lru_evictions += 1;
                }
            }
        }

        let arena_slot = self.free_slots.pop().unwrap_or_else(|| {
            self.arena.push(None);
            self.arena.len() - 1
        });

        let dim = self.config.dim;
        let backend = self.config.index_backend;
        let store = self
            .scopes
            .entry(entry.scope.clone())
            .or_insert_with(|| ScopeVecStore::new(dim, backend));
        let scope_slot = store.insert_vector(arena_slot, &unit_vec, backend, &mut self.arena);
        store.exact_map.insert(exact_key.clone(), arena_slot);

        let mut tags = entry.tags;
        tags.sort();
        tags.dedup();
        for tag in &tags {
            self.tag_index
                .entry(tag.clone())
                .or_default()
                .insert(arena_slot);
        }

        let slot_data = EntrySlot {
            entry_id: entry.entry_id,
            scope: entry.scope,
            query_text: entry.query_text,
            exact_key,
            unit_embedding: unit_vec,
            completion: entry.completion,
            tags,
            usage: entry.usage,
            created_at_ms: entry.created_at_ms,
            expires_at_ms: entry.expires_at_ms,
            hits: entry.hits,
            scope_slot,
            prev: None,
            next: self.head,
        };

        self.arena[arena_slot] = Some(slot_data);
        if let Some(old_head) = self.head {
            if let Some(ref mut h) = self.arena[old_head] {
                h.prev = Some(arena_slot);
            }
        }
        self.head = Some(arena_slot);
        if self.tail.is_none() {
            self.tail = Some(arena_slot);
        }
        self.len += 1;

        self.entry_id_to_slot.insert(entry.entry_id, arena_slot);
    }

    fn is_slot_expired(&self, slot: usize, now_ms: u64) -> bool {
        self.arena[slot]
            .as_ref()
            .and_then(|e| e.expires_at_ms)
            .is_some_and(|exp| now_ms >= exp)
    }

    fn record_savings(&mut self, usage: UsageMetadata) {
        self.stats.estimated_input_tokens_saved += usage.input_tokens;
        self.stats.estimated_output_tokens_saved += usage.output_tokens;
        self.stats.estimated_cost_saved_micros += usage.cost_micros;
        self.stats.estimated_latency_saved_ms += usage.latency_ms;
    }

    fn detach(&mut self, slot: usize) {
        let (prev, next) = match self.arena[slot].as_ref() {
            Some(node) => (node.prev, node.next),
            None => return,
        };
        if let Some(p) = prev {
            if let Some(ref mut pn) = self.arena[p] {
                pn.next = next;
            }
        } else {
            self.head = next;
        }
        if let Some(n) = next {
            if let Some(ref mut nn) = self.arena[n] {
                nn.prev = prev;
            }
        } else {
            self.tail = prev;
        }
        if let Some(ref mut node) = self.arena[slot] {
            node.prev = None;
            node.next = None;
        }
    }

    fn promote_to_head(&mut self, slot: usize) {
        if self.head == Some(slot) {
            return;
        }
        self.detach(slot);
        let old_head = self.head;
        if let Some(ref mut node) = self.arena[slot] {
            node.prev = None;
            node.next = old_head;
        }
        if let Some(h) = old_head {
            if let Some(ref mut hn) = self.arena[h] {
                hn.prev = Some(slot);
            }
        }
        self.head = Some(slot);
        if self.tail.is_none() {
            self.tail = Some(slot);
        }
    }

    fn remove_arena_slot(&mut self, arena_slot: usize) -> Option<EntrySlot> {
        self.detach(arena_slot);
        let entry = self.arena[arena_slot].take()?;
        self.entry_id_to_slot.remove(&entry.entry_id);

        for tag in &entry.tags {
            if let Some(set) = self.tag_index.get_mut(tag) {
                set.remove(&arena_slot);
                if set.is_empty() {
                    self.tag_index.remove(tag);
                }
            }
        }

        if let Some(store) = self.scopes.get_mut(&entry.scope) {
            if store.exact_map.get(&entry.exact_key) == Some(&arena_slot) {
                store.exact_map.remove(&entry.exact_key);
            }
            store.remove_slot(entry.scope_slot, &mut self.arena);
            if store.live_count == 0 {
                self.scopes.remove(&entry.scope);
            }
        }

        self.free_slots.push(arena_slot);
        self.len -= 1;
        Some(entry)
    }
}

/// Thread-safe `&self` wrapper around `SemanticCache` for concurrent multi-threaded services.
pub struct ConcurrentSemanticCache {
    inner: Mutex<SemanticCache>,
}

impl ConcurrentSemanticCache {
    pub fn new(cache: SemanticCache) -> Self {
        Self {
            inner: Mutex::new(cache),
        }
    }

    fn lock(&self) -> MutexGuard<'_, SemanticCache> {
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

    pub fn insert(&self, item: CacheInsert) -> Result<u64, CacheError> {
        self.lock().insert(item)
    }

    pub fn remove(&self, entry_id: u64) -> bool {
        self.lock().remove(entry_id)
    }

    pub fn invalidate_tag(&self, tag: &str) -> usize {
        self.lock().invalidate_tag(tag)
    }

    pub fn invalidate_scope(&self, scope: &CacheScope) -> usize {
        self.lock().invalidate_scope(scope)
    }

    pub fn purge_expired(&self) -> usize {
        self.lock().purge_expired()
    }

    pub fn clear(&self) {
        self.lock().clear()
    }

    pub fn stats(&self) -> CacheStats {
        self.lock().stats()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_constructor_returns_errors_instead_of_panicking() {
        assert_eq!(
            SemanticCache::new(CacheConfig::new(0, 3, 0.9)).err(),
            Some(CacheError::InvalidCapacity)
        );
        assert!(matches!(
            SemanticCache::new(CacheConfig::new(4, 3, f32::NAN)).err(),
            Some(CacheError::InvalidThreshold(_))
        ));
        assert!(matches!(
            SemanticCache::new(CacheConfig::new(4, 3, 1.5)).err(),
            Some(CacheError::InvalidThreshold(_))
        ));
        assert!(matches!(
            SemanticCache::new(CacheConfig::new(4, 0, 0.9)).err(),
            Some(CacheError::Vector(VectorError::EmptyVector))
        ));
        assert_eq!(
            SemanticCache::new(CacheConfig::new(4, 3, 0.9).with_candidate_probe_k(0)).err(),
            Some(CacheError::InvalidCandidateProbeK)
        );
    }

    #[test]
    fn test_l1_exact_l2_semantic_and_scope_isolation() {
        let mut cache = SemanticCache::new(CacheConfig::new(8, 3, 0.92)).unwrap();
        let tenant_a = CacheScope::new("tenant-a").with_model("gpt-4o-mini");
        let tenant_b = CacheScope::new("tenant-b").with_model("gpt-4o-mini");

        cache
            .insert(
                CacheInsert::new(
                    tenant_a.clone(),
                    "How do I configure pacman mirrors?",
                    vec![0.98, 0.15, 0.05],
                    "Use reflector.",
                )
                .with_usage(UsageMetadata {
                    input_tokens: 100,
                    output_tokens: 40,
                    latency_ms: 420,
                    cost_micros: 150,
                }),
            )
            .unwrap();

        // L1 normalized exact hit (extra spaces + different case)
        let l1 = cache
            .lookup_exact(&tenant_a, "  how DO i configure   pacman mirrors? ")
            .unwrap();
        assert_eq!(l1.layer, HitLayer::L1Exact);
        assert_eq!(l1.completion, "Use reflector.");

        // L2 semantic hit in same scope
        let l2 = cache
            .lookup(
                &tenant_a,
                "Rank Arch mirrors with pacman",
                &[0.97, 0.18, 0.06],
            )
            .unwrap();
        assert_eq!(l2.hit.as_ref().unwrap().layer, HitLayer::L2Semantic);

        // Tenant B must NEVER hit Tenant A's vectors even with identical embedding
        let cross = cache
            .lookup(
                &tenant_b,
                "How do I configure pacman mirrors?",
                &[0.98, 0.15, 0.05],
            )
            .unwrap();
        assert!(cross.hit.is_none());
        assert_eq!(cross.best_similarity, None);

        let stats = cache.stats();
        assert_eq!(stats.l1_exact_hits, 1);
        assert_eq!(stats.l2_semantic_hits, 1);
        assert_eq!(stats.misses, 1);
        assert_eq!(stats.estimated_input_tokens_saved, 200);
    }

    #[test]
    fn test_safety_guard_blocks_negations_antonyms_entities_and_quotes() {
        let mut cache = SemanticCache::new(CacheConfig::new(8, 3, 0.90)).unwrap();
        let scope = CacheScope::new("support");

        cache
            .insert(CacheInsert::new(
                scope.clone(),
                "How do I cancel my subscription?",
                vec![0.99, 0.10, 0.0],
                "Open billing settings and click Cancel.",
            ))
            .unwrap();
        cache
            .insert(CacheInsert::new(
                scope.clone(),
                "Where is order #1234?",
                vec![0.0, 0.99, 0.10],
                "Order #1234 ships tomorrow.",
            ))
            .unwrap();
        cache
            .insert(CacheInsert::new(
                scope.clone(),
                "Show docs for `foo.rs`",
                vec![0.0, 0.10, 0.99],
                "foo.rs handles math.",
            ))
            .unwrap();

        let neg = cache
            .lookup(
                &scope,
                "How do I NOT cancel my subscription?",
                &[0.98, 0.12, 0.0],
            )
            .unwrap();
        assert!(neg.hit.is_none());
        assert_eq!(
            neg.guard_rejected,
            Some(GuardRejectionReason::NegationMismatch)
        );

        let id_swap = cache
            .lookup(&scope, "Where is order #5678?", &[0.0, 0.98, 0.12])
            .unwrap();
        assert!(id_swap.hit.is_none());
        assert_eq!(
            id_swap.guard_rejected,
            Some(GuardRejectionReason::NumericOrIdMismatch)
        );

        let quote_swap = cache
            .lookup(&scope, "Show docs for `bar.rs`", &[0.0, 0.12, 0.98])
            .unwrap();
        assert!(quote_swap.hit.is_none());
        assert_eq!(
            quote_swap.guard_rejected,
            Some(GuardRejectionReason::QuotedLiteralMismatch)
        );
    }

    #[test]
    fn test_ttl_expiration_and_tag_invalidation() {
        let clock = Arc::new(ManualClock::new(1_000));
        let mut cache =
            SemanticCache::new(CacheConfig::new(4, 3, 0.90).with_ttl(Duration::from_secs(60)))
                .unwrap()
                .with_clock(clock.clone());
        let scope = CacheScope::new("docs");

        cache
            .insert(
                CacheInsert::new(scope.clone(), "Q1", vec![1.0, 0.0, 0.0], "A1")
                    .with_tags(["doc:sys-01", "topic:os"]),
            )
            .unwrap();
        cache
            .insert(
                CacheInsert::new(scope.clone(), "Q2", vec![0.0, 1.0, 0.0], "A2")
                    .with_tags(["doc:db-01"]),
            )
            .unwrap();

        assert_eq!(cache.invalidate_tag("doc:sys-01"), 1);
        assert_eq!(cache.len(), 1);
        assert!(cache
            .lookup(&scope, "Q1?", &[0.99, 0.01, 0.0])
            .unwrap()
            .hit
            .is_none());

        clock.advance(Duration::from_secs(61));
        let expired = cache.lookup(&scope, "Q2?", &[0.0, 0.99, 0.01]).unwrap();
        assert!(expired.hit.is_none());
        assert_eq!(cache.len(), 0);
        assert_eq!(cache.stats().ttl_expirations, 1);
    }

    #[test]
    fn test_zero_vector_lookup_does_not_pollute_stats() {
        let mut cache = SemanticCache::new(CacheConfig::new(4, 3, 0.90)).unwrap();
        assert_eq!(
            cache.lookup(&CacheScope::default(), "zero", &[0.0, 0.0, 0.0]),
            Err(CacheError::Vector(VectorError::ZeroMagnitudeVector))
        );
        assert_eq!(cache.stats().total_lookups, 0);
    }

    #[test]
    fn test_cache_config_serde_defaults_candidate_probe_k() {
        let cfg = CacheConfig::new(16, 8, 0.92);
        let mut val = serde_json::to_value(&cfg).unwrap();
        val.as_object_mut().unwrap().remove("candidate_probe_k");
        let decoded: CacheConfig = serde_json::from_value(val).unwrap();
        assert_eq!(decoded.candidate_probe_k, DEFAULT_CANDIDATE_PROBE_K);
    }

    #[test]
    fn test_lookup_probes_past_more_than_five_guard_rejected_candidates() {
        let scope = CacheScope::new("orders");

        let seed_cache = |cfg: CacheConfig| {
            let mut cache = SemanticCache::new(cfg).unwrap();
            for i in 1..=6 {
                let eps = (i as f32) * 0.005;
                cache
                    .insert(CacheInsert::new(
                        scope.clone(),
                        format!("Status of order #{}", 1000 + i),
                        vec![1.0, eps, 0.0],
                        format!("Wrong order {}", 1000 + i),
                    ))
                    .unwrap();
            }
            cache
                .insert(CacheInsert::new(
                    scope.clone(),
                    "Status of order #9999",
                    vec![0.96, 0.28, 0.0],
                    "Order 9999 ready",
                ))
                .unwrap();
            cache
        };

        let mut default_cache = seed_cache(CacheConfig::new(16, 3, 0.90));
        let hit = default_cache
            .lookup(&scope, "Check status of order #9999", &[1.0, 0.0, 0.0])
            .unwrap();
        assert_eq!(
            hit.hit.as_ref().map(|h| h.completion.as_str()),
            Some("Order 9999 ready")
        );

        let mut tight_cache = seed_cache(CacheConfig::new(16, 3, 0.90).with_candidate_probe_k(3));
        let miss = tight_cache
            .lookup(&scope, "Check status of order #9999", &[1.0, 0.0, 0.0])
            .unwrap();
        assert!(miss.hit.is_none());
        assert_eq!(
            miss.guard_rejected,
            Some(GuardRejectionReason::NumericOrIdMismatch)
        );
    }

    #[test]
    fn test_lookup_reprobes_past_expired_entries_for_flat_and_hnsw() {
        let scope = CacheScope::new("ttl-reprobe");
        let backends = [
            CacheIndexBackend::Flat,
            CacheIndexBackend::Hnsw(HnswConfig::default()),
        ];

        for backend in backends {
            let clock = Arc::new(ManualClock::new(1_000));
            let cfg = CacheConfig::new(32, 3, 0.90)
                .with_backend(backend)
                .with_candidate_probe_k(3);
            let mut cache = SemanticCache::new(cfg).unwrap().with_clock(clock.clone());

            for i in 1..=10 {
                let eps = (i as f32) * 0.005;
                cache
                    .insert(
                        CacheInsert::new(
                            scope.clone(),
                            format!("Expired topic number {i}"),
                            vec![1.0, eps, 0.0],
                            format!("stale-{i}"),
                        )
                        .with_ttl(Duration::from_secs(10)),
                    )
                    .unwrap();
            }

            cache
                .insert(
                    CacheInsert::new(
                        scope.clone(),
                        "Live topic answer",
                        vec![0.96, 0.28, 0.0],
                        "live-answer",
                    )
                    .with_ttl(Duration::from_secs(120)),
                )
                .unwrap();

            clock.advance(Duration::from_secs(20));

            let res = cache
                .lookup(&scope, "Fresh live topic query", &[1.0, 0.0, 0.0])
                .unwrap();
            assert_eq!(
                res.hit.as_ref().map(|h| h.completion.as_str()),
                Some("live-answer")
            );
            assert_eq!(cache.len(), 1);
            assert_eq!(cache.stats().ttl_expirations, 10);
        }
    }

    #[test]
    fn test_lookup_reuses_query_norm_buffer_and_skips_norm_on_missing_scope() {
        let mut cache = SemanticCache::new(CacheConfig::new(8, 3, 0.90)).unwrap();
        let present = CacheScope::new("present");
        let missing = CacheScope::new("missing");

        // Missing scope must return early without populating unit_query_buf.
        let miss = cache.lookup(&missing, "hello", &[1.0, 0.0, 0.0]).unwrap();
        assert!(miss.hit.is_none());
        assert!(cache.unit_query_buf.is_empty());
        assert_eq!(cache.stats().total_lookups, 1);
        assert_eq!(cache.stats().misses, 1);

        cache
            .insert(CacheInsert::new(
                present.clone(),
                "How does Rust manage memory?",
                vec![0.98, 0.15, 0.05],
                "Ownership and borrowing.",
            ))
            .unwrap();

        let ptr0 = cache.unit_query_buf.as_ptr();
        let cap0 = cache.unit_query_buf.capacity();
        assert!(cap0 >= 3);

        let r1 = cache
            .lookup(&present, "Rust memory model", &[0.97, 0.18, 0.06])
            .unwrap();
        assert!(r1.hit.is_some());
        assert_eq!(cache.unit_query_buf.as_ptr(), ptr0);
        assert_eq!(cache.unit_query_buf.capacity(), cap0);

        let r2 = cache
            .lookup(&present, "How Rust owns memory", &[0.96, 0.20, 0.05])
            .unwrap();
        assert!(r2.hit.is_some());
        assert_eq!(cache.unit_query_buf.as_ptr(), ptr0);
        assert_eq!(cache.unit_query_buf.capacity(), cap0);
    }

    #[test]
    fn test_lookup_exact_reuses_key_buffer_and_matches_normalization() {
        let scope = CacheScope::new("tenant-exact")
            .with_model("gpt-4o-mini")
            .with_param("temp", "0");
        let missing = CacheScope::new("tenant-missing");

        let mut cache = SemanticCache::new(CacheConfig::new(8, 3, 0.92)).unwrap();
        cache
            .insert(CacheInsert::new(
                scope.clone(),
                "How do I configure?",
                vec![1.0, 0.0, 0.0],
                "Edit config.toml.",
            ))
            .unwrap();

        assert!(cache
            .lookup_exact(&missing, "How do I configure?")
            .is_none());
        assert!(cache.exact_key_buf.is_empty());

        let h1 = cache
            .lookup_exact(&scope, "  HOW   do i   configure?  ")
            .unwrap();
        assert_eq!(h1.layer, HitLayer::L1Exact);
        let ptr1 = cache.exact_key_buf.as_ptr();
        let cap1 = cache.exact_key_buf.capacity();
        assert!(cap1 > 0);

        let h2 = cache.lookup_exact(&scope, "how do   I configure?").unwrap();
        assert_eq!(h2.layer, HitLayer::L1Exact);
        assert_eq!(cache.exact_key_buf.as_ptr(), ptr1);
        assert_eq!(cache.exact_key_buf.capacity(), cap1);

        let mut raw_cache =
            SemanticCache::new(CacheConfig::new(8, 3, 0.92).with_normalize_exact(false)).unwrap();
        raw_cache
            .insert(CacheInsert::new(
                scope.clone(),
                "Exact Case",
                vec![1.0, 0.0, 0.0],
                "Matched raw.",
            ))
            .unwrap();
        assert_eq!(
            raw_cache
                .lookup_exact(&scope, "Exact Case")
                .map(|h| h.completion),
            Some("Matched raw.".to_string())
        );
        assert!(raw_cache.exact_key_buf.is_empty());
        assert!(raw_cache.lookup_exact(&scope, "exact case").is_none());
    }

    #[test]
    fn test_heuristic_safety_guard_bitmask_antonyms_and_fast_paths() {
        let guard = HeuristicSafetyGuard::default();

        for (q, c, expected_q, expected_c) in [
            ("allow traffic", "deny traffic", "allow", "deny"),
            ("deny traffic", "allow traffic", "deny", "allow"),
            ("ALLOW traffic", "Block traffic", "allow", "block"),
            ("block traffic", "allow traffic", "block", "allow"),
            ("service working", "service broken", "working", "broken"),
            ("service failing", "service working", "failing", "working"),
        ] {
            assert_eq!(
                guard.verify(q, c, 0.95),
                GuardVerdict::Reject {
                    reason: GuardRejectionReason::AntonymConflict {
                        query_term: expected_q.to_string(),
                        cached_term: expected_c.to_string(),
                    },
                },
                "failed for q={q:?}, c={c:?}"
            );
        }

        // Both sides mention both terms -> no conflict.
        assert_eq!(
            guard.verify(
                "difference between allow and deny",
                "how allow and deny rules interact",
                0.95
            ),
            GuardVerdict::Allow
        );

        // Mixed-case negation mismatch.
        assert_eq!(
            guard.verify("DON'T delete the bucket", "delete the bucket", 0.95),
            GuardVerdict::Reject {
                reason: GuardRejectionReason::NegationMismatch,
            }
        );

        // Disabling individual checks skips them cleanly.
        let no_neg = HeuristicSafetyGuard {
            check_negations: false,
            ..Default::default()
        };
        assert_eq!(no_neg.verify("DON'T run", "run", 0.95), GuardVerdict::Allow);

        let no_ant = HeuristicSafetyGuard {
            check_antonyms: false,
            ..Default::default()
        };
        assert_eq!(
            no_ant.verify("allow traffic", "block traffic", 0.95),
            GuardVerdict::Allow
        );

        let no_num = HeuristicSafetyGuard {
            check_numeric_tokens: false,
            ..Default::default()
        };
        assert_eq!(
            no_num.verify("order #100", "order #200", 0.95),
            GuardVerdict::Allow
        );

        let no_quote = HeuristicSafetyGuard {
            check_quoted_literals: false,
            ..Default::default()
        };
        assert_eq!(
            no_quote.verify("open `a.rs`", "open `b.rs`", 0.95),
            GuardVerdict::Allow
        );
    }
}
