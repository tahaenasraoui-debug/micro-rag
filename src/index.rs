use crate::hnsw::{HnswConfig, HnswGraph};
use crate::math::{
    cosine_unit_unchecked, dot_product_unchecked, scale_append_into_vec, scale_copy_into_slice,
    scale_copy_into_vec, squared_euclidean_unchecked, validate_nonzero_norm_sq, validate_vector,
    Metric, VectorError,
};
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, HashMap};

thread_local! {
    static QUERY_NORM_BUF: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DocumentRecord {
    pub id: String,
    pub vector: Vec<f32>,
    pub text: String,
    pub metadata: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SearchResult {
    pub id: String,
    pub score: f32,
    pub text: String,
    pub metadata: BTreeMap<String, String>,
}

/// Metadata predicate filter evaluated during vector retrieval.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum SearchFilter {
    #[default]
    None,
    Equals {
        key: String,
        value: String,
    },
    In {
        key: String,
        values: Vec<String>,
    },
    All(Vec<SearchFilter>),
    Any(Vec<SearchFilter>),
    Not(Box<SearchFilter>),
}

impl SearchFilter {
    pub fn matches(&self, metadata: &BTreeMap<String, String>) -> bool {
        match self {
            SearchFilter::None => true,
            SearchFilter::Equals { key, value } => metadata.get(key).is_some_and(|v| v == value),
            SearchFilter::In { key, values } => {
                metadata.get(key).is_some_and(|v| values.contains(v))
            }
            SearchFilter::All(filters) => filters.iter().all(|f| f.matches(metadata)),
            SearchFilter::Any(filters) => filters.iter().any(|f| f.matches(metadata)),
            SearchFilter::Not(inner) => !inner.matches(metadata),
        }
    }

    /// Deterministic string key suitable for cache-scope isolation across different filters.
    pub fn canonical_key(&self) -> String {
        match self {
            SearchFilter::None => "none".to_string(),
            SearchFilter::Equals { key, value } => {
                format!("eq({}:{}=>{}:{})", key.len(), key, value.len(), value)
            }
            SearchFilter::In { key, values } => {
                let mut sorted = values.clone();
                sorted.sort();
                sorted.dedup();
                let joined: Vec<String> = sorted
                    .iter()
                    .map(|v| format!("{}:{}", v.len(), v))
                    .collect();
                format!("in({}:{}[{}])", key.len(), key, joined.join(","))
            }
            SearchFilter::All(filters) => {
                let mut parts: Vec<String> = filters.iter().map(|f| f.canonical_key()).collect();
                parts.sort();
                format!("all([{}])", parts.join(","))
            }
            SearchFilter::Any(filters) => {
                let mut parts: Vec<String> = filters.iter().map(|f| f.canonical_key()).collect();
                parts.sort();
                format!("any([{}])", parts.join(","))
            }
            SearchFilter::Not(inner) => format!("not({})", inner.canonical_key()),
        }
    }
}

/// Min-heap wrapper on `score` so `BinaryHeap::pop()` evicts the lowest score in O(log K).
#[derive(Debug, Clone, Copy)]
struct ScoredItem {
    score: f32,
    slot_idx: usize,
}

impl PartialEq for ScoredItem {
    fn eq(&self, other: &Self) -> bool {
        self.score.to_bits() == other.score.to_bits() && self.slot_idx == other.slot_idx
    }
}
impl Eq for ScoredItem {}

impl PartialOrd for ScoredItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for ScoredItem {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| other.slot_idx.cmp(&self.slot_idx))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexType {
    /// Exact contiguous SIMD-friendly flat scan.
    Flat,
    /// Pure safe Rust HNSW approximate nearest-neighbor index with `&self` concurrent reads.
    Hnsw(HnswConfig),
}

impl Default for IndexType {
    fn default() -> Self {
        IndexType::Hnsw(HnswConfig::default())
    }
}

/// Contiguous high-dimensional vector store supporting Flat exact scan, HNSW ANN,
/// tombstoned updates/deletes, metadata filtering, and concurrent `&self` reads.
pub struct VectorIndex {
    dim: usize,
    metric: Metric,
    index_type: IndexType,
    slots: Vec<Option<DocumentRecord>>,
    raw_slab: Vec<f32>,
    /// Pre-normalized unit slab when `Metric::Cosine` is active; empty otherwise.
    norm_slab: Vec<f32>,
    id_to_slot: HashMap<String, usize>,
    live_count: usize,
    tombstone_count: usize,
    auto_compact_tombstone_ratio: Option<f32>,
    hnsw: Option<HnswGraph>,
}

impl VectorIndex {
    pub fn new(dim: usize, metric: Metric, index_type: IndexType) -> Result<Self, VectorError> {
        if dim == 0 {
            return Err(VectorError::EmptyVector);
        }
        let hnsw = match index_type {
            IndexType::Flat => None,
            IndexType::Hnsw(cfg) => Some(HnswGraph::new(dim, metric, cfg)?),
        };
        Ok(Self {
            dim,
            metric,
            index_type,
            slots: Vec::new(),
            raw_slab: Vec::new(),
            norm_slab: Vec::new(),
            id_to_slot: HashMap::new(),
            live_count: 0,
            tombstone_count: 0,
            auto_compact_tombstone_ratio: None,
            hnsw,
        })
    }

    /// Enables automatic compaction whenever `tombstones / total_slots >= ratio`.
    /// `ratio` must be finite and within `(0.0, 1.0]`.
    pub fn with_auto_compact_tombstone_ratio(mut self, ratio: f32) -> Result<Self, VectorError> {
        self.set_auto_compact_tombstone_ratio(Some(ratio))?;
        Ok(self)
    }

    /// Sets or disables automatic tombstone compaction (`Some(ratio)` in `(0.0, 1.0]`, or `None`).
    /// Immediately compacts if current tombstones already meet or exceed `ratio`.
    pub fn set_auto_compact_tombstone_ratio(
        &mut self,
        ratio: Option<f32>,
    ) -> Result<(), VectorError> {
        if let Some(r) = ratio {
            if !r.is_finite() || r <= 0.0 || r > 1.0 {
                return Err(VectorError::InvalidConfig(
                    "auto_compact_tombstone_ratio must be finite and in (0.0, 1.0]",
                ));
            }
        }
        self.auto_compact_tombstone_ratio = ratio;
        self.maybe_auto_compact();
        Ok(())
    }

    pub fn auto_compact_tombstone_ratio(&self) -> Option<f32> {
        self.auto_compact_tombstone_ratio
    }

    #[inline]
    fn should_auto_compact(&self) -> bool {
        let Some(threshold) = self.auto_compact_tombstone_ratio else {
            return false;
        };
        if self.tombstone_count == 0 || self.slots.is_empty() {
            return false;
        }
        (self.tombstone_count as f64 / self.slots.len() as f64) >= f64::from(threshold)
    }

    #[inline]
    fn maybe_auto_compact(&mut self) {
        if self.should_auto_compact() {
            self.compact();
        }
    }

    pub fn len(&self) -> usize {
        self.live_count
    }

    pub fn is_empty(&self) -> bool {
        self.live_count == 0
    }

    pub fn tombstone_count(&self) -> usize {
        self.tombstone_count
    }

    pub fn dimension(&self) -> usize {
        self.dim
    }

    pub fn metric(&self) -> Metric {
        self.metric
    }

    pub fn index_type(&self) -> IndexType {
        self.index_type
    }

    pub fn get(&self, id: &str) -> Option<&DocumentRecord> {
        let &slot = self.id_to_slot.get(id)?;
        self.slots[slot].as_ref()
    }

    pub fn documents(&self) -> impl Iterator<Item = &DocumentRecord> {
        self.slots.iter().filter_map(|s| s.as_ref())
    }

    pub fn memory_bytes_estimate(&self) -> usize {
        let slots_vec = self.slots.capacity() * std::mem::size_of::<Option<DocumentRecord>>();
        let docs_heap: usize = self
            .slots
            .iter()
            .filter_map(|s| s.as_ref())
            .map(|d| {
                d.id.capacity()
                    + d.text.capacity()
                    + d.vector.capacity() * std::mem::size_of::<f32>()
                    + d.metadata
                        .iter()
                        .map(|(k, v)| k.capacity() + v.capacity() + 48)
                        .sum::<usize>()
            })
            .sum();
        let slabs =
            (self.raw_slab.capacity() + self.norm_slab.capacity()) * std::mem::size_of::<f32>();
        let hnsw_bytes = self
            .hnsw
            .as_ref()
            .map_or(0, HnswGraph::memory_bytes_estimate);
        slots_vec + docs_heap + slabs + hnsw_bytes
    }

    #[inline]
    fn active_slab(&self) -> &[f32] {
        if self.metric == Metric::Cosine {
            &self.norm_slab
        } else {
            &self.raw_slab
        }
    }

    #[inline]
    fn slab_slice<'a>(&self, slab: &'a [f32], slot: usize) -> &'a [f32] {
        let start = slot * self.dim;
        &slab[start..start + self.dim]
    }

    /// Inserts or updates a document. Returns `Ok(true)` if an existing record was replaced,
    /// `Ok(false)` if inserted as new.
    pub fn upsert(&mut self, record: DocumentRecord) -> Result<bool, VectorError> {
        let cosine_inv_norm = if self.metric == Metric::Cosine {
            Some(1.0 / validate_nonzero_norm_sq(&record.vector, self.dim)?.sqrt())
        } else {
            validate_vector(&record.vector, self.dim, false)?;
            None
        };

        let existing_slot = self.id_to_slot.get(&record.id).copied();
        if let Some(old_slot) = existing_slot {
            match self.index_type {
                IndexType::Flat => {
                    let start = old_slot * self.dim;
                    self.raw_slab[start..start + self.dim].copy_from_slice(&record.vector);
                    if let Some(inv_norm) = cosine_inv_norm {
                        scale_copy_into_slice(
                            &record.vector,
                            inv_norm,
                            &mut self.norm_slab[start..start + self.dim],
                        );
                    }
                    self.slots[old_slot] = Some(record);
                    return Ok(true);
                }
                IndexType::Hnsw(_) => {
                    // Tombstone old HNSW slot so existing graph links remain intact without cycles.
                    self.slots[old_slot] = None;
                    self.tombstone_count += 1;
                    self.live_count -= 1;
                }
            }
        }

        let new_slot = self.slots.len();
        self.id_to_slot.insert(record.id.clone(), new_slot);
        self.raw_slab.extend_from_slice(&record.vector);
        if let Some(inv_norm) = cosine_inv_norm {
            scale_append_into_vec(&record.vector, inv_norm, &mut self.norm_slab);
        }
        self.slots.push(Some(record));
        self.live_count += 1;

        if self.should_auto_compact() {
            self.compact();
        } else if let Some(ref mut hnsw) = self.hnsw {
            let slab = if self.metric == Metric::Cosine {
                &self.norm_slab
            } else {
                &self.raw_slab
            };
            hnsw.insert(new_slot, slab);
        }

        Ok(existing_slot.is_some())
    }

    /// Validates all records upfront, then upserts the batch. Returns number of records processed.
    pub fn upsert_batch(&mut self, records: Vec<DocumentRecord>) -> Result<usize, VectorError> {
        let require_nonzero = self.metric == Metric::Cosine;
        for record in &records {
            validate_vector(&record.vector, self.dim, require_nonzero)?;
        }
        let new_count = records
            .iter()
            .filter(|r| !self.id_to_slot.contains_key(&r.id))
            .count();
        if new_count > 0 {
            self.slots.reserve(new_count);
            self.id_to_slot.reserve(new_count);
            self.raw_slab.reserve(new_count * self.dim);
            if self.metric == Metric::Cosine {
                self.norm_slab.reserve(new_count * self.dim);
            }
        }
        let count = records.len();
        for record in records {
            self.upsert(record)?;
        }
        Ok(count)
    }

    /// Tombstones a document by ID. Returns `true` if the document existed.
    pub fn delete(&mut self, id: &str) -> bool {
        let Some(slot) = self.id_to_slot.remove(id) else {
            return false;
        };
        if self.slots[slot].take().is_some() {
            self.live_count -= 1;
            self.tombstone_count += 1;
            self.maybe_auto_compact();
            true
        } else {
            false
        }
    }

    /// Drops tombstones, repacks contiguous slabs, and rebuilds HNSW if enabled.
    pub fn compact(&mut self) {
        if self.tombstone_count == 0 {
            return;
        }
        let live_docs: Vec<DocumentRecord> =
            self.slots.iter_mut().filter_map(|s| s.take()).collect();
        self.slots.clear();
        self.raw_slab.clear();
        self.norm_slab.clear();
        self.id_to_slot.clear();
        self.live_count = 0;
        self.tombstone_count = 0;
        self.hnsw = match self.index_type {
            IndexType::Flat => None,
            IndexType::Hnsw(cfg) => Some(
                HnswGraph::new(self.dim, self.metric, cfg)
                    .expect("validated HnswConfig on VectorIndex construction"),
            ),
        };
        for doc in live_docs {
            let _ = self.upsert(doc);
        }
    }

    /// Concurrent-safe (`&self`) search for the top `k` most similar live records.
    pub fn search(&self, query: &[f32], k: usize) -> Result<Vec<SearchResult>, VectorError> {
        self.search_with_predicate(query, k, |_| true)
    }

    /// Concurrent-safe (`&self`) filtered search matching `SearchFilter`.
    pub fn search_filtered(
        &self,
        query: &[f32],
        k: usize,
        filter: &SearchFilter,
    ) -> Result<Vec<SearchResult>, VectorError> {
        if matches!(filter, SearchFilter::None) {
            return self.search(query, k);
        }
        self.search_with_predicate(query, k, |doc| filter.matches(&doc.metadata))
    }

    /// Concurrent-safe (`&self`) search using an arbitrary predicate over `DocumentRecord`.
    pub fn search_with_predicate<F>(
        &self,
        query: &[f32],
        k: usize,
        predicate: F,
    ) -> Result<Vec<SearchResult>, VectorError>
    where
        F: Fn(&DocumentRecord) -> bool,
    {
        if self.metric == Metric::Cosine {
            let norm_sq = validate_nonzero_norm_sq(query, self.dim)?;
            if k == 0 || self.live_count == 0 {
                return Ok(Vec::new());
            }
            let inv_norm = 1.0 / norm_sq.sqrt();
            return QUERY_NORM_BUF.with(|cell| match cell.try_borrow_mut() {
                Ok(mut buf) => {
                    scale_copy_into_vec(query, inv_norm, &mut buf);
                    Ok(self.search_prepared(&buf, k, &predicate))
                }
                Err(_) => {
                    // Re-entrant search invoked from inside `predicate`: fall back safely.
                    let mut buf = Vec::with_capacity(query.len());
                    scale_copy_into_vec(query, inv_norm, &mut buf);
                    Ok(self.search_prepared(&buf, k, &predicate))
                }
            });
        }

        validate_vector(query, self.dim, false)?;
        if k == 0 || self.live_count == 0 {
            return Ok(Vec::new());
        }
        Ok(self.search_prepared(query, k, &predicate))
    }

    fn search_prepared<F>(&self, query_repr: &[f32], k: usize, predicate: &F) -> Vec<SearchResult>
    where
        F: Fn(&DocumentRecord) -> bool,
    {
        if let Some(ref hnsw) = self.hnsw {
            let slab = self.active_slab();
            let raw = hnsw.search(slab, query_repr, k, None, |slot| {
                self.slots[slot].as_ref().is_some_and(predicate)
            });

            if raw.len() >= k || raw.len() == self.live_count {
                return self.materialize_hnsw_results(&raw, query_repr);
            }
            // Selective filter fallback: scan live matching slots so results aren't silently truncated.
            return self.search_flat_inner(query_repr, k, predicate);
        }

        self.search_flat_inner(query_repr, k, predicate)
    }

    fn materialize_hnsw_results(
        &self,
        hits: &[(usize, f32)],
        query_repr: &[f32],
    ) -> Vec<SearchResult> {
        let slab = self.active_slab();
        let mut results: Vec<SearchResult> = Vec::with_capacity(hits.len());
        for &(slot, dist) in hits {
            let Some(doc) = self.slots[slot].as_ref() else {
                continue;
            };
            let score = match self.metric {
                Metric::Cosine => cosine_unit_unchecked(query_repr, self.slab_slice(slab, slot)),
                Metric::DotProduct => -dist,
                Metric::Euclidean => -dist.max(0.0).sqrt(),
            };
            results.push(SearchResult {
                id: doc.id.clone(),
                score,
                text: doc.text.clone(),
                metadata: doc.metadata.clone(),
            });
        }
        results.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
        results
    }

    fn scan_flat_top_k<F, S>(
        &self,
        query_repr: &[f32],
        k: usize,
        predicate: &F,
        score_fn: S,
    ) -> BinaryHeap<ScoredItem>
    where
        F: Fn(&DocumentRecord) -> bool,
        S: Fn(&[f32], &[f32]) -> f32,
    {
        let slab = self.active_slab();
        let mut heap: BinaryHeap<ScoredItem> = BinaryHeap::with_capacity(k);

        for (slot, maybe_doc) in self.slots.iter().enumerate() {
            let Some(doc) = maybe_doc.as_ref() else {
                continue;
            };
            if !predicate(doc) {
                continue;
            }
            let score = score_fn(query_repr, self.slab_slice(slab, slot));
            let item = ScoredItem {
                score,
                slot_idx: slot,
            };
            if heap.len() < k {
                heap.push(item);
            } else if let Some(mut worst) = heap.peek_mut() {
                if item < *worst {
                    *worst = item;
                }
            }
        }
        heap
    }

    fn search_flat_inner<F>(&self, query_repr: &[f32], k: usize, predicate: &F) -> Vec<SearchResult>
    where
        F: Fn(&DocumentRecord) -> bool,
    {
        let mut heap = match self.metric {
            Metric::Cosine => self.scan_flat_top_k(query_repr, k, predicate, cosine_unit_unchecked),
            Metric::DotProduct => {
                self.scan_flat_top_k(query_repr, k, predicate, dot_product_unchecked)
            }
            Metric::Euclidean => self.scan_flat_top_k(query_repr, k, predicate, |q, v| {
                -squared_euclidean_unchecked(q, v)
            }),
        };

        let mut results: Vec<SearchResult> = Vec::with_capacity(heap.len());
        while let Some(item) = heap.pop() {
            let doc = self.slots[item.slot_idx]
                .as_ref()
                .expect("live slot pushed to heap");
            let score = if self.metric == Metric::Euclidean {
                -(-item.score).max(0.0).sqrt()
            } else {
                item.score
            };
            results.push(SearchResult {
                id: doc.id.clone(),
                score,
                text: doc.text.clone(),
                metadata: doc.metadata.clone(),
            });
        }
        results.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
        results
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_docs() -> Vec<DocumentRecord> {
        vec![
            DocumentRecord {
                id: "doc_rust".into(),
                vector: vec![0.9, 0.1, 0.0, 0.0],
                text: "Rust systems programming and borrow checker".into(),
                metadata: BTreeMap::from([("lang".into(), "rust".into())]),
            },
            DocumentRecord {
                id: "doc_linux".into(),
                vector: vec![0.8, 0.2, 0.1, 0.0],
                text: "Linux kernel namespaces and seccomp filters".into(),
                metadata: BTreeMap::from([("topic".into(), "os".into())]),
            },
            DocumentRecord {
                id: "doc_cooking".into(),
                vector: vec![0.0, 0.1, 0.9, 0.2],
                text: "Spicy rice cakes tteokbokki recipe".into(),
                metadata: BTreeMap::from([("topic".into(), "food".into())]),
            },
            DocumentRecord {
                id: "doc_math".into(),
                vector: vec![0.1, 0.9, 0.1, 0.0],
                text: "Mean value theorem and analysis".into(),
                metadata: BTreeMap::from([("topic".into(), "math".into())]),
            },
        ]
    }

    #[test]
    fn test_flat_vs_hnsw_equivalence_all_metrics() {
        for metric in [Metric::Cosine, Metric::Euclidean, Metric::DotProduct] {
            let mut flat = VectorIndex::new(4, metric, IndexType::Flat).unwrap();
            let mut hnsw =
                VectorIndex::new(4, metric, IndexType::Hnsw(HnswConfig::default())).unwrap();

            for doc in sample_docs() {
                flat.upsert(doc.clone()).unwrap();
                hnsw.upsert(doc).unwrap();
            }

            let query = vec![0.85, 0.15, 0.05, 0.0];
            let flat_res = flat.search(&query, 3).unwrap();
            let hnsw_res = hnsw.search(&query, 3).unwrap();

            assert_eq!(flat_res.len(), 3);
            assert_eq!(hnsw_res.len(), 3);
            for (f, h) in flat_res.iter().zip(hnsw_res.iter()) {
                assert_eq!(f.id, h.id);
                assert!((f.score - h.score).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn test_upsert_delete_compact_and_filters() {
        let mut idx =
            VectorIndex::new(4, Metric::Cosine, IndexType::Hnsw(HnswConfig::default())).unwrap();
        idx.upsert_batch(sample_docs()).unwrap();
        assert_eq!(idx.len(), 4);

        // Update existing ID -> tombstone old slot
        assert!(idx
            .upsert(DocumentRecord {
                id: "doc_rust".into(),
                vector: vec![0.0, 0.0, 0.1, 0.99],
                text: "Updated rust doc".into(),
                metadata: BTreeMap::from([("lang".into(), "rust".into())]),
            })
            .unwrap());
        assert_eq!(idx.len(), 4);
        assert_eq!(idx.tombstone_count(), 1);
        assert_eq!(idx.get("doc_rust").unwrap().text, "Updated rust doc");

        // Delete removes from results
        assert!(idx.delete("doc_cooking"));
        assert!(!idx.delete("missing"));
        assert_eq!(idx.len(), 3);
        assert_eq!(idx.tombstone_count(), 2);

        // Filtered search works across tombstones & selective filters
        let filter = SearchFilter::Equals {
            key: "lang".into(),
            value: "rust".into(),
        };
        let filtered = idx
            .search_filtered(&[0.9, 0.1, 0.0, 0.0], 5, &filter)
            .unwrap();
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].id, "doc_rust");

        idx.compact();
        assert_eq!(idx.len(), 3);
        assert_eq!(idx.tombstone_count(), 0);
        let after_compact = idx
            .search_filtered(&[0.9, 0.1, 0.0, 0.0], 5, &filter)
            .unwrap();
        assert_eq!(after_compact.len(), 1);
        assert_eq!(after_compact[0].id, "doc_rust");
    }

    #[test]
    fn test_rejects_invalid_config_and_non_finite() {
        let bad_cfg = HnswConfig {
            m: 1,
            ..Default::default()
        };
        assert_eq!(
            VectorIndex::new(4, Metric::Cosine, IndexType::Hnsw(bad_cfg)).err(),
            Some(VectorError::InvalidConfig(
                "HNSW m must be between 2 and 256"
            ))
        );

        let mut idx = VectorIndex::new(3, Metric::Cosine, IndexType::Flat).unwrap();
        assert_eq!(
            idx.search(&[f32::NAN, 1.0, 0.0], 1),
            Err(VectorError::NonFiniteValue)
        );
        assert_eq!(
            idx.upsert(DocumentRecord {
                id: "inf".into(),
                vector: vec![1.0, f32::INFINITY, 0.0],
                text: "bad".into(),
                metadata: BTreeMap::new(),
            }),
            Err(VectorError::NonFiniteValue)
        );
    }

    #[test]
    fn test_cosine_search_reuses_thread_local_norm_buffer_and_handles_reentrancy() {
        let mut idx =
            VectorIndex::new(4, Metric::Cosine, IndexType::Hnsw(HnswConfig::default())).unwrap();
        idx.upsert_batch(sample_docs()).unwrap();

        let query = vec![0.85, 0.15, 0.05, 0.0];
        let first = idx.search(&query, 3).unwrap();
        let (ptr1, cap1) = QUERY_NORM_BUF.with(|c| (c.borrow().as_ptr(), c.borrow().capacity()));
        assert!(cap1 >= 4);

        let second = idx.search(&query, 3).unwrap();
        let (ptr2, cap2) = QUERY_NORM_BUF.with(|c| (c.borrow().as_ptr(), c.borrow().capacity()));
        assert_eq!(first, second);
        assert_eq!(ptr1, ptr2);
        assert_eq!(cap1, cap2);

        let reentered = RefCell::new(false);
        let filtered = idx
            .search_with_predicate(&query, 2, |doc| {
                if !*reentered.borrow() {
                    *reentered.borrow_mut() = true;
                    let inner = idx.search(&query, 2).unwrap();
                    assert_eq!(inner.len(), 2);
                    assert!(inner.windows(2).all(|w| w[0].score >= w[1].score));
                }
                doc.id != "doc_cooking"
            })
            .unwrap();
        assert!(*reentered.borrow());
        assert_eq!(filtered.len(), 2);
        assert!(filtered.windows(2).all(|w| w[0].score >= w[1].score));
    }

    #[test]
    fn test_auto_compact_tombstone_ratio_on_updates_and_deletes() {
        for bad in [0.0, -0.25, 1.01, f32::NAN, f32::INFINITY] {
            let err = VectorIndex::new(4, Metric::Cosine, IndexType::Flat)
                .unwrap()
                .with_auto_compact_tombstone_ratio(bad)
                .err();
            assert!(matches!(err, Some(VectorError::InvalidConfig(_))));
        }

        let mut idx = VectorIndex::new(4, Metric::Cosine, IndexType::Hnsw(HnswConfig::default()))
            .unwrap()
            .with_auto_compact_tombstone_ratio(0.25)
            .unwrap();
        assert_eq!(idx.auto_compact_tombstone_ratio(), Some(0.25));
        idx.upsert_batch(sample_docs()).unwrap();
        assert_eq!(idx.len(), 4);

        // 1st update: 1 / 5 = 0.20 < 0.25 -> no compaction yet
        idx.upsert(DocumentRecord {
            id: "doc_rust".into(),
            vector: vec![0.0, 0.0, 0.1, 0.99],
            text: "Updated rust v1".into(),
            metadata: BTreeMap::from([("lang".into(), "rust".into())]),
        })
        .unwrap();
        assert_eq!(idx.tombstone_count(), 1);
        assert_eq!(idx.len(), 4);

        // 2nd update: 2 / 6 = 0.333 >= 0.25 -> auto-compact triggers
        idx.upsert(DocumentRecord {
            id: "doc_rust".into(),
            vector: vec![0.0, 0.0, 0.2, 0.98],
            text: "Updated rust v2".into(),
            metadata: BTreeMap::from([("lang".into(), "rust".into())]),
        })
        .unwrap();
        assert_eq!(idx.tombstone_count(), 0);
        assert_eq!(idx.len(), 4);
        let hits = idx.search(&[0.0, 0.0, 0.2, 0.98], 1).unwrap();
        assert_eq!(hits[0].id, "doc_rust");
        assert_eq!(hits[0].text, "Updated rust v2");

        // Delete: 1 / 4 = 0.25 >= 0.25 -> auto-compact triggers
        assert!(idx.delete("doc_cooking"));
        assert_eq!(idx.tombstone_count(), 0);
        assert_eq!(idx.len(), 3);
        assert!(idx.get("doc_cooking").is_none());

        // Disabling and then retroactively enabling compacts immediately when above threshold
        idx.set_auto_compact_tombstone_ratio(None).unwrap();
        assert_eq!(idx.auto_compact_tombstone_ratio(), None);
        assert!(idx.delete("doc_math")); // 1 / 3 = 0.333
        assert_eq!(idx.tombstone_count(), 1);
        idx.set_auto_compact_tombstone_ratio(Some(0.25)).unwrap();
        assert_eq!(idx.tombstone_count(), 0);
        assert_eq!(idx.len(), 2);
    }

    #[test]
    fn test_flat_search_top_k_peek_mut_exact_ordering_and_ties() {
        let dim = 8;
        let query = vec![1.0, 0.5, -0.25, 0.1, 0.0, 0.2, -0.1, 0.3];
        let mut state: u64 = 0xD1B5_4A32_D192_ED03;
        let mut next_f32 = || {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let val = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
            ((val >> 40) as f32 / (1_u64 << 24) as f32) * 2.0 - 1.0
        };

        let mut docs: Vec<DocumentRecord> = Vec::with_capacity(48);
        for i in 0..45 {
            let v: Vec<f32> = (0..dim).map(|_| next_f32() * 0.6).collect();
            docs.push(DocumentRecord {
                id: format!("doc_{i:02}"),
                vector: v,
                text: String::new(),
                metadata: BTreeMap::new(),
            });
        }
        // Three identical vectors matching `query` exactly so all 3 land in top-5 and tie-break by ID.
        for tie_id in ["tie_c", "tie_a", "tie_b"] {
            docs.push(DocumentRecord {
                id: tie_id.into(),
                vector: query.clone(),
                text: String::new(),
                metadata: BTreeMap::new(),
            });
        }

        for metric in [Metric::Cosine, Metric::DotProduct, Metric::Euclidean] {
            let mut idx = VectorIndex::new(dim, metric, IndexType::Flat).unwrap();
            idx.upsert_batch(docs.clone()).unwrap();

            let got = idx.search(&query, 5).unwrap();
            let mut expected: Vec<(String, f32)> = docs
                .iter()
                .map(|d| (d.id.clone(), metric.score(&query, &d.vector).unwrap()))
                .collect();
            expected.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            expected.truncate(5);

            assert_eq!(got.len(), 5);
            assert_eq!(got[0].id, "tie_a");
            assert_eq!(got[1].id, "tie_b");
            assert_eq!(got[2].id, "tie_c");
            for (actual, (exp_id, exp_score)) in got.iter().zip(expected.iter()) {
                assert_eq!(actual.id, *exp_id, "metric={metric:?}");
                assert!(
                    (actual.score - exp_score).abs() < 1e-5,
                    "metric={metric:?}, id={exp_id}: got {}, expected {}",
                    actual.score,
                    exp_score
                );
            }
        }
    }

    #[test]
    fn test_cosine_upsert_and_batch_normalize_in_place() {
        use crate::math::l2_normalized_copy;

        let dim = 4;
        let mut idx = VectorIndex::new(dim, Metric::Cosine, IndexType::Flat).unwrap();
        let records: Vec<DocumentRecord> = (0..16)
            .map(|i| {
                let scale = (i + 1) as f32 * 3.5;
                DocumentRecord {
                    id: format!("u_{i}"),
                    vector: vec![scale, (i as f32) * 0.75, -0.5 * scale, 1.25],
                    text: format!("v1_{i}"),
                    metadata: BTreeMap::new(),
                }
            })
            .collect();

        assert_eq!(idx.upsert_batch(records.clone()).unwrap(), 16);
        for (slot, rec) in records.iter().enumerate() {
            let start = slot * dim;
            assert_eq!(&idx.raw_slab[start..start + dim], rec.vector.as_slice());
            let expected_norm = l2_normalized_copy(&rec.vector).unwrap();
            for (a, b) in idx.norm_slab[start..start + dim]
                .iter()
                .zip(expected_norm.iter())
            {
                assert!((a - b).abs() < 1e-6);
            }
        }

        // Update existing ID in place with a new unnormalized vector
        let new_vec = vec![0.0, 12.0, 0.0, 16.0];
        let expected_new_norm = l2_normalized_copy(&new_vec).unwrap();
        assert!(idx
            .upsert(DocumentRecord {
                id: "u_0".into(),
                vector: new_vec.clone(),
                text: "v2_0".into(),
                metadata: BTreeMap::new(),
            })
            .unwrap());
        assert_eq!(&idx.raw_slab[0..dim], new_vec.as_slice());
        for (a, b) in idx.norm_slab[0..dim].iter().zip(expected_new_norm.iter()) {
            assert!((a - b).abs() < 1e-6);
        }

        let top = idx.search(&[0.0, 3.0, 0.0, 4.0], 1).unwrap();
        assert_eq!(top[0].id, "u_0");
        assert_eq!(top[0].text, "v2_0");
        assert!((top[0].score - 1.0).abs() < 1e-5);
    }
}
