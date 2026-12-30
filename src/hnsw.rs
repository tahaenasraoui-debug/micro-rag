use crate::math::{dot_product_unchecked, squared_euclidean_unchecked, Metric, VectorError};
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// Configuration for the pure-safe-Rust HNSW approximate nearest-neighbor graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct HnswConfig {
    /// Maximum bidirectional neighbors per node on upper layers (`2 * m` on layer 0).
    pub m: usize,
    /// Dynamic candidate beam width during graph insertion.
    pub ef_construction: usize,
    /// Dynamic candidate beam width during search.
    pub ef_search: usize,
    /// Deterministic PRNG seed for node level assignment.
    pub seed: u64,
}

impl Default for HnswConfig {
    fn default() -> Self {
        Self {
            m: 16,
            ef_construction: 128,
            ef_search: 64,
            seed: 0x9E37_79B9_7F4A_7C15,
        }
    }
}

impl HnswConfig {
    pub fn validate(&self) -> Result<(), VectorError> {
        if self.m < 2 || self.m > 256 {
            return Err(VectorError::InvalidConfig(
                "HNSW m must be between 2 and 256",
            ));
        }
        if self.ef_construction == 0 {
            return Err(VectorError::InvalidConfig(
                "HNSW ef_construction must be at least 1",
            ));
        }
        if self.ef_search == 0 {
            return Err(VectorError::InvalidConfig(
                "HNSW ef_search must be at least 1",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct HnswNode {
    neighbors: Vec<Vec<usize>>,
}

#[derive(Clone, Copy)]
struct MinDistNode {
    dist: f32,
    id: usize,
}

impl PartialEq for MinDistNode {
    fn eq(&self, other: &Self) -> bool {
        self.dist.to_bits() == other.dist.to_bits() && self.id == other.id
    }
}

impl Eq for MinDistNode {}

impl PartialOrd for MinDistNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for MinDistNode {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .dist
            .total_cmp(&self.dist)
            .then_with(|| other.id.cmp(&self.id))
    }
}

#[derive(Clone, Copy)]
struct MaxDistNode {
    dist: f32,
    id: usize,
}

impl PartialEq for MaxDistNode {
    fn eq(&self, other: &Self) -> bool {
        self.dist.to_bits() == other.dist.to_bits() && self.id == other.id
    }
}

impl Eq for MaxDistNode {}

impl PartialOrd for MaxDistNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for MaxDistNode {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist
            .total_cmp(&other.dist)
            .then_with(|| self.id.cmp(&other.id))
    }
}

/// Compact 1-bit-per-node visited set for fast HNSW traversal with minimal L1 footprint.
struct BitVisited {
    words: Vec<u64>,
}

impl BitVisited {
    const fn empty() -> Self {
        Self { words: Vec::new() }
    }

    fn reset(&mut self, len: usize) {
        let needed = len.div_ceil(64);
        if self.words.len() < needed {
            self.words.resize(needed, 0);
        }
        self.words[..needed].fill(0);
    }

    #[inline]
    fn visit(&mut self, id: usize) -> bool {
        let word = id >> 6;
        let bit = 1_u64 << (id & 63);
        let entry = &mut self.words[word];
        if (*entry & bit) != 0 {
            false
        } else {
            *entry |= bit;
            true
        }
    }
}

struct SearchScratch {
    visited: BitVisited,
    candidates: BinaryHeap<MinDistNode>,
    beam_results: BinaryHeap<MaxDistNode>,
    valid_results: BinaryHeap<MaxDistNode>,
    build_cands: Vec<(f32, usize)>,
    nb_cands: Vec<(f32, usize)>,
    discarded: Vec<usize>,
}

impl SearchScratch {
    const fn new() -> Self {
        Self {
            visited: BitVisited::empty(),
            candidates: BinaryHeap::new(),
            beam_results: BinaryHeap::new(),
            valid_results: BinaryHeap::new(),
            build_cands: Vec::new(),
            nb_cands: Vec::new(),
            discarded: Vec::new(),
        }
    }

    fn prepare(&mut self, node_count: usize) {
        self.visited.reset(node_count);
        self.candidates.clear();
        self.beam_results.clear();
        self.valid_results.clear();
    }
}

#[inline]
fn slot_slice(slab: &[f32], dim: usize, slot: usize) -> &[f32] {
    let start = slot * dim;
    &slab[start..start + dim]
}

#[inline]
fn metric_distance(metric: Metric, a: &[f32], b: &[f32]) -> f32 {
    match metric {
        Metric::Cosine => (1.0 - dot_product_unchecked(a, b)).max(0.0),
        Metric::Euclidean => squared_euclidean_unchecked(a, b),
        Metric::DotProduct => -dot_product_unchecked(a, b),
    }
}

#[allow(clippy::too_many_arguments)]
fn select_neighbors_heuristic_into(
    dim: usize,
    metric: Metric,
    slab: &[f32],
    cands: &[(f32, usize)],
    max_conns: usize,
    out: &mut Vec<usize>,
    discarded: &mut Vec<usize>,
) {
    out.clear();
    discarded.clear();
    out.reserve(max_conns.min(cands.len()));

    for &(dist_qe, e) in cands {
        if out.len() >= max_conns {
            break;
        }
        let e_vec = slot_slice(slab, dim, e);
        let mut diverse = true;
        for &r in out.iter() {
            let dist_er = metric_distance(metric, e_vec, slot_slice(slab, dim, r));
            if dist_er < dist_qe {
                diverse = false;
                break;
            }
        }
        if diverse {
            out.push(e);
        } else {
            discarded.push(e);
        }
    }

    for &e in discarded.iter() {
        if out.len() >= max_conns {
            break;
        }
        out.push(e);
    }
}

thread_local! {
    static SEARCH_SCRATCH: RefCell<SearchScratch> = const { RefCell::new(SearchScratch::new()) };
}

#[inline]
fn with_search_scratch<R>(f: impl FnOnce(&mut SearchScratch) -> R) -> R {
    SEARCH_SCRATCH.with(|cell| match cell.try_borrow_mut() {
        Ok(mut scratch) => f(&mut scratch),
        Err(_) => {
            // Re-entrant search invoked from inside an `is_valid` predicate: fall back safely.
            let mut fallback = SearchScratch::new();
            f(&mut fallback)
        }
    })
}

#[derive(Debug, Clone)]
pub(crate) struct HnswGraph {
    config: HnswConfig,
    dim: usize,
    metric: Metric,
    nodes: Vec<HnswNode>,
    entry_point: Option<usize>,
    max_level: usize,
    rng_state: u64,
}

impl HnswGraph {
    pub(crate) fn new(dim: usize, metric: Metric, config: HnswConfig) -> Result<Self, VectorError> {
        config.validate()?;
        if dim == 0 {
            return Err(VectorError::EmptyVector);
        }
        let seed = if config.seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            config.seed
        };
        Ok(Self {
            config,
            dim,
            metric,
            nodes: Vec::new(),
            entry_point: None,
            max_level: 0,
            rng_state: seed,
        })
    }

    pub(crate) fn config(&self) -> HnswConfig {
        self.config
    }

    pub(crate) fn memory_bytes_estimate(&self) -> usize {
        let node_structs = self.nodes.capacity() * std::mem::size_of::<HnswNode>();
        let layers: usize = self
            .nodes
            .iter()
            .map(|n| {
                n.neighbors.capacity() * std::mem::size_of::<Vec<usize>>()
                    + n.neighbors
                        .iter()
                        .map(|v| v.capacity() * std::mem::size_of::<usize>())
                        .sum::<usize>()
            })
            .sum();
        node_structs + layers
    }

    #[inline]
    fn slot_slice<'a>(&self, slab: &'a [f32], slot: usize) -> &'a [f32] {
        slot_slice(slab, self.dim, slot)
    }

    /// Computes a distance to minimize during graph navigation.
    /// For `Metric::Cosine`, `slab` and `query_repr` must contain unit-normalized vectors.
    #[inline]
    fn distance(&self, query_repr: &[f32], slot_vec: &[f32]) -> f32 {
        metric_distance(self.metric, query_repr, slot_vec)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn random_level(&mut self) -> usize {
        let u = loop {
            let bits = self.next_u64() >> 11;
            let val = (bits as f64) / ((1_u64 << 53) as f64);
            if val > 0.0 {
                break val;
            }
        };
        let ml = 1.0 / (self.config.m as f64).ln();
        ((-u.ln() * ml).floor() as usize).min(32)
    }

    /// Inserts `slot` into the graph. `slot` must equal `self.node_count()`, and
    /// `slab` must already contain the vector slice for `slot`.
    pub(crate) fn insert(&mut self, slot: usize, slab: &[f32]) {
        debug_assert_eq!(slot, self.nodes.len());
        debug_assert!(slab.len() >= (slot + 1) * self.dim);

        let level = self.random_level();
        self.nodes.push(HnswNode {
            neighbors: vec![Vec::new(); level + 1],
        });

        let Some(mut curr_obj) = self.entry_point else {
            self.entry_point = Some(slot);
            self.max_level = level;
            return;
        };

        let q_vec = self.slot_slice(slab, slot);
        let mut curr_dist = self.distance(q_vec, self.slot_slice(slab, curr_obj));

        if self.max_level > level {
            for lc in ((level + 1)..=self.max_level).rev() {
                loop {
                    let mut changed = false;
                    for &nb in &self.nodes[curr_obj].neighbors[lc] {
                        let d = self.distance(q_vec, self.slot_slice(slab, nb));
                        if d < curr_dist {
                            curr_dist = d;
                            curr_obj = nb;
                            changed = true;
                        }
                    }
                    if !changed {
                        break;
                    }
                }
            }
        }

        let dim = self.dim;
        let metric = self.metric;
        let top_connect = level.min(self.max_level);
        with_search_scratch(|scratch| {
            for lc in (0..=top_connect).rev() {
                self.search_layer_build(
                    slab,
                    q_vec,
                    curr_obj,
                    self.config.ef_construction,
                    lc,
                    slot,
                    scratch,
                );
                let m_max = if lc == 0 {
                    self.config.m * 2
                } else {
                    self.config.m
                };
                select_neighbors_heuristic_into(
                    dim,
                    metric,
                    slab,
                    &scratch.build_cands,
                    m_max,
                    &mut self.nodes[slot].neighbors[lc],
                    &mut scratch.discarded,
                );
                let selected_len = self.nodes[slot].neighbors[lc].len();

                for idx in 0..selected_len {
                    let nb = self.nodes[slot].neighbors[lc][idx];
                    if nb == slot {
                        continue;
                    }
                    let nb_neighbors = &mut self.nodes[nb].neighbors[lc];
                    if !nb_neighbors.contains(&slot) {
                        nb_neighbors.push(slot);
                    }
                    if nb_neighbors.len() > m_max {
                        let nb_vec = slot_slice(slab, dim, nb);
                        scratch.nb_cands.clear();
                        scratch.nb_cands.extend(nb_neighbors.iter().map(|&other| {
                            (
                                metric_distance(metric, nb_vec, slot_slice(slab, dim, other)),
                                other,
                            )
                        }));
                        scratch
                            .nb_cands
                            .sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                        select_neighbors_heuristic_into(
                            dim,
                            metric,
                            slab,
                            &scratch.nb_cands,
                            m_max,
                            nb_neighbors,
                            &mut scratch.discarded,
                        );
                    }
                }

                if let Some(&(_, closest)) = scratch.build_cands.first() {
                    curr_obj = closest;
                }
            }
        });

        if level > self.max_level {
            self.max_level = level;
            self.entry_point = Some(slot);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn search_layer_build(
        &self,
        slab: &[f32],
        query_repr: &[f32],
        entry_id: usize,
        ef: usize,
        level: usize,
        exclude_id: usize,
        scratch: &mut SearchScratch,
    ) {
        scratch.prepare(self.nodes.len());

        scratch.visited.visit(exclude_id);
        scratch.visited.visit(entry_id);
        let entry_dist = self.distance(query_repr, self.slot_slice(slab, entry_id));
        scratch.candidates.push(MinDistNode {
            dist: entry_dist,
            id: entry_id,
        });
        scratch.beam_results.push(MaxDistNode {
            dist: entry_dist,
            id: entry_id,
        });

        while let Some(curr) = scratch.candidates.pop() {
            let worst_dist = scratch
                .beam_results
                .peek()
                .map_or(f32::INFINITY, |w| w.dist);
            if curr.dist > worst_dist && scratch.beam_results.len() >= ef {
                break;
            }

            for &nb in &self.nodes[curr.id].neighbors[level] {
                if !scratch.visited.visit(nb) {
                    continue;
                }
                let d = self.distance(query_repr, self.slot_slice(slab, nb));
                if scratch.beam_results.len() < ef {
                    scratch.candidates.push(MinDistNode { dist: d, id: nb });
                    scratch.beam_results.push(MaxDistNode { dist: d, id: nb });
                } else if let Some(mut worst) = scratch.beam_results.peek_mut() {
                    if d < worst.dist {
                        scratch.candidates.push(MinDistNode { dist: d, id: nb });
                        *worst = MaxDistNode { dist: d, id: nb };
                    }
                }
            }
        }

        scratch.build_cands.clear();
        scratch
            .build_cands
            .extend(scratch.beam_results.drain().map(|n| (n.dist, n.id)));
        scratch
            .build_cands
            .sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    }

    /// Concurrent-safe (`&self`) approximate KNN search returning `(slot_id, minimized_dist)`
    /// sorted ascending by distance for up to `k` slots satisfying `is_valid(slot_id)`.
    pub(crate) fn search(
        &self,
        slab: &[f32],
        query_repr: &[f32],
        k: usize,
        ef_override: Option<usize>,
        is_valid: impl Fn(usize) -> bool,
    ) -> Vec<(usize, f32)> {
        if k == 0 {
            return Vec::new();
        }
        let Some(mut curr_obj) = self.entry_point else {
            return Vec::new();
        };

        let mut curr_dist = self.distance(query_repr, self.slot_slice(slab, curr_obj));

        for lc in (1..=self.max_level).rev() {
            loop {
                let mut changed = false;
                for &nb in &self.nodes[curr_obj].neighbors[lc] {
                    let d = self.distance(query_repr, self.slot_slice(slab, nb));
                    if d < curr_dist {
                        curr_dist = d;
                        curr_obj = nb;
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }
        }

        let ef = ef_override.unwrap_or(self.config.ef_search).max(k * 2);
        with_search_scratch(|scratch| {
            scratch.prepare(self.nodes.len());

            scratch.visited.visit(curr_obj);
            scratch.candidates.push(MinDistNode {
                dist: curr_dist,
                id: curr_obj,
            });
            scratch.beam_results.push(MaxDistNode {
                dist: curr_dist,
                id: curr_obj,
            });
            if is_valid(curr_obj) {
                scratch.valid_results.push(MaxDistNode {
                    dist: curr_dist,
                    id: curr_obj,
                });
                if scratch.valid_results.len() > k {
                    scratch.valid_results.pop();
                }
            }

            while let Some(curr) = scratch.candidates.pop() {
                let worst_beam = scratch
                    .beam_results
                    .peek()
                    .map_or(f32::INFINITY, |w| w.dist);
                if curr.dist > worst_beam && scratch.beam_results.len() >= ef {
                    break;
                }

                for &nb in &self.nodes[curr.id].neighbors[0] {
                    if !scratch.visited.visit(nb) {
                        continue;
                    }
                    let d = self.distance(query_repr, self.slot_slice(slab, nb));
                    let accepted_in_beam = if scratch.beam_results.len() < ef {
                        scratch.candidates.push(MinDistNode { dist: d, id: nb });
                        scratch.beam_results.push(MaxDistNode { dist: d, id: nb });
                        true
                    } else if let Some(mut worst) = scratch.beam_results.peek_mut() {
                        if d < worst.dist {
                            scratch.candidates.push(MinDistNode { dist: d, id: nb });
                            *worst = MaxDistNode { dist: d, id: nb };
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    };

                    if accepted_in_beam && is_valid(nb) {
                        if scratch.valid_results.len() < k {
                            scratch.valid_results.push(MaxDistNode { dist: d, id: nb });
                        } else if let Some(mut worst) = scratch.valid_results.peek_mut() {
                            if d < worst.dist {
                                *worst = MaxDistNode { dist: d, id: nb };
                            }
                        }
                    }
                }
            }

            let mut out: Vec<(usize, f32)> = scratch
                .valid_results
                .drain()
                .map(|n| (n.id, n.dist))
                .collect();
            out.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
            out
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::l2_normalize;
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::Arc;
    use std::thread;

    fn build_test_graph(n: usize, dim: usize) -> (HnswGraph, Vec<f32>) {
        let mut graph = HnswGraph::new(dim, Metric::Cosine, HnswConfig::default()).unwrap();
        let mut slab = Vec::with_capacity(n * dim);
        let mut state: u64 = 0x1234_5678_9ABC_DEF0;
        let mut next_f32 = || {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let val = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
            ((val >> 40) as f32 / (1_u64 << 24) as f32) * 2.0 - 1.0
        };

        for slot in 0..n {
            let mut v: Vec<f32> = (0..dim).map(|_| next_f32()).collect();
            l2_normalize(&mut v).unwrap();
            slab.extend_from_slice(&v);
            graph.insert(slot, &slab);
        }
        (graph, slab)
    }

    #[test]
    fn test_search_reuses_thread_local_scratch_buffers() {
        let (graph, slab) = build_test_graph(32, 4);
        let query = &slab[0..4];

        let first = graph.search(&slab, query, 5, None, |_| true);
        assert_eq!(first.len(), 5);

        let (words_ptr, words_cap, cand_cap, beam_cap, valid_cap) = SEARCH_SCRATCH.with(|cell| {
            let s = cell.borrow();
            (
                s.visited.words.as_ptr(),
                s.visited.words.capacity(),
                s.candidates.capacity(),
                s.beam_results.capacity(),
                s.valid_results.capacity(),
            )
        });
        assert!(words_cap > 0);
        assert!(cand_cap > 0);
        assert!(beam_cap > 0);
        assert!(valid_cap > 0);

        let second = graph.search(&slab, query, 5, None, |_| true);
        assert_eq!(first, second);

        let (words_ptr2, words_cap2, cand_cap2, beam_cap2, valid_cap2) =
            SEARCH_SCRATCH.with(|cell| {
                let s = cell.borrow();
                (
                    s.visited.words.as_ptr(),
                    s.visited.words.capacity(),
                    s.candidates.capacity(),
                    s.beam_results.capacity(),
                    s.valid_results.capacity(),
                )
            });
        assert_eq!(words_ptr, words_ptr2);
        assert_eq!(words_cap, words_cap2);
        assert_eq!(cand_cap, cand_cap2);
        assert_eq!(beam_cap, beam_cap2);
        assert_eq!(valid_cap, valid_cap2);
    }

    #[test]
    fn test_search_reentrant_predicate_does_not_panic() {
        let (graph, slab) = build_test_graph(32, 4);
        let query = &slab[4..8];

        let inner_results: RefCell<Option<Vec<(usize, f32)>>> = RefCell::new(None);
        let outer_results = graph.search(&slab, query, 4, None, |slot| {
            if inner_results.borrow().is_none() {
                let inner = graph.search(&slab, query, 3, None, |_| true);
                assert_eq!(inner.len(), 3);
                assert!(inner.windows(2).all(|w| w[0].1 <= w[1].1));
                *inner_results.borrow_mut() = Some(inner);
            }
            slot % 2 == 0
        });

        assert!(inner_results.borrow().is_some());
        assert!(!outer_results.is_empty());
        assert!(outer_results.iter().all(|&(slot, _)| slot % 2 == 0));
        assert!(outer_results.windows(2).all(|w| w[0].1 <= w[1].1));
    }

    #[test]
    fn test_search_recovers_cleanly_after_predicate_panic() {
        let (graph, slab) = build_test_graph(32, 4);
        let query = &slab[8..12];
        let expected = graph.search(&slab, query, 5, None, |_| true);

        let res = catch_unwind(AssertUnwindSafe(|| {
            let _ = graph.search(&slab, query, 5, None, |slot| {
                if slot != 0 {
                    panic!("simulated predicate panic");
                }
                true
            });
        }));
        assert!(res.is_err());

        let after_panic = graph.search(&slab, query, 5, None, |_| true);
        assert_eq!(expected, after_panic);
    }

    #[test]
    fn test_search_concurrent_threads_isolated_scratch() {
        let shared = Arc::new(build_test_graph(64, 8));
        let query = shared.1[0..8].to_vec();
        let expected = shared.0.search(&shared.1, &query, 6, None, |_| true);

        let handles: Vec<_> = (0..4)
            .map(|_| {
                let shared = Arc::clone(&shared);
                let q = query.clone();
                let exp = expected.clone();
                thread::spawn(move || {
                    for _ in 0..20 {
                        let got = shared.0.search(&shared.1, &q, 6, None, |_| true);
                        assert_eq!(got, exp);
                    }
                })
            })
            .collect();

        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn test_insert_reuses_build_and_prune_scratch_buffers() {
        let cfg = HnswConfig {
            m: 4,
            ef_construction: 16,
            ef_search: 16,
            seed: 42,
        };
        let dim = 8;
        let mut graph = HnswGraph::new(dim, Metric::Cosine, cfg).unwrap();
        let mut slab = Vec::with_capacity(64 * dim);
        let mut state: u64 = 0x517C_C1B7_2722_0A95;
        let mut next_f32 = || {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let val = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
            ((val >> 40) as f32 / (1_u64 << 24) as f32) * 2.0 - 1.0
        };

        for slot in 0..48 {
            let mut v: Vec<f32> = (0..dim).map(|_| next_f32()).collect();
            l2_normalize(&mut v).unwrap();
            slab.extend_from_slice(&v);
            graph.insert(slot, &slab);
        }

        let (build_ptr, build_cap, nb_ptr, nb_cap, disc_cap) = SEARCH_SCRATCH.with(|cell| {
            let s = cell.borrow();
            (
                s.build_cands.as_ptr(),
                s.build_cands.capacity(),
                s.nb_cands.as_ptr(),
                s.nb_cands.capacity(),
                s.discarded.capacity(),
            )
        });
        assert!(build_cap >= 16);
        assert!(nb_cap >= 9);
        assert!(disc_cap > 0);

        for slot in 48..64 {
            let mut v: Vec<f32> = (0..dim).map(|_| next_f32()).collect();
            l2_normalize(&mut v).unwrap();
            slab.extend_from_slice(&v);
            graph.insert(slot, &slab);
        }

        let (build_ptr2, build_cap2, nb_ptr2, nb_cap2, disc_cap2) = SEARCH_SCRATCH.with(|cell| {
            let s = cell.borrow();
            (
                s.build_cands.as_ptr(),
                s.build_cands.capacity(),
                s.nb_cands.as_ptr(),
                s.nb_cands.capacity(),
                s.discarded.capacity(),
            )
        });
        assert_eq!(build_ptr, build_ptr2);
        assert_eq!(build_cap, build_cap2);
        assert_eq!(nb_ptr, nb_ptr2);
        assert_eq!(nb_cap, nb_cap2);
        assert!(disc_cap2 >= disc_cap);

        let hits = graph.search(&slab, &slab[0..dim], 5, None, |_| true);
        assert_eq!(hits.first().map(|&(id, _)| id), Some(0));
    }
}
