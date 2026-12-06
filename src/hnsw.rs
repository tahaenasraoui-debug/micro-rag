use crate::math::{dot_product_unchecked, squared_euclidean_unchecked, Metric, VectorError};
use serde::{Deserialize, Serialize};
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
    fn new(len: usize) -> Self {
        Self {
            words: vec![0; len.div_ceil(64)],
        }
    }

    fn reset(&mut self, len: usize) {
        let needed = len.div_ceil(64);
        if self.words.len() < needed {
            self.words.resize(needed, 0);
        }
        for w in &mut self.words[..needed] {
            *w = 0;
        }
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
        let start = slot * self.dim;
        &slab[start..start + self.dim]
    }

    /// Computes a distance to minimize during graph navigation.
    /// For `Metric::Cosine`, `slab` and `query_repr` must contain unit-normalized vectors.
    #[inline]
    fn distance(&self, query_repr: &[f32], slot_vec: &[f32]) -> f32 {
        match self.metric {
            Metric::Cosine => (1.0 - dot_product_unchecked(query_repr, slot_vec)).max(0.0),
            Metric::Euclidean => squared_euclidean_unchecked(query_repr, slot_vec),
            Metric::DotProduct => -dot_product_unchecked(query_repr, slot_vec),
        }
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

        let mut visited = BitVisited::new(self.nodes.len());
        let top_connect = level.min(self.max_level);
        for lc in (0..=top_connect).rev() {
            visited.reset(self.nodes.len());
            let candidates = self.search_layer_build(
                slab,
                q_vec,
                curr_obj,
                self.config.ef_construction,
                lc,
                slot,
                &mut visited,
            );
            let m_max = if lc == 0 {
                self.config.m * 2
            } else {
                self.config.m
            };
            let selected = self.select_neighbors_heuristic(slab, q_vec, &candidates, m_max);
            self.nodes[slot].neighbors[lc] = selected.clone();

            for &nb in &selected {
                if nb == slot {
                    continue;
                }
                if !self.nodes[nb].neighbors[lc].contains(&slot) {
                    self.nodes[nb].neighbors[lc].push(slot);
                }
                if self.nodes[nb].neighbors[lc].len() > m_max {
                    let nb_vec = self.slot_slice(slab, nb);
                    let mut nb_cands: Vec<(f32, usize)> = self.nodes[nb].neighbors[lc]
                        .iter()
                        .map(|&other| (self.distance(nb_vec, self.slot_slice(slab, other)), other))
                        .collect();
                    nb_cands.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                    let pruned = self.select_neighbors_heuristic(slab, nb_vec, &nb_cands, m_max);
                    self.nodes[nb].neighbors[lc] = pruned;
                }
            }

            if let Some(&(_, closest)) = candidates.first() {
                curr_obj = closest;
            }
        }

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
        visited: &mut BitVisited,
    ) -> Vec<(f32, usize)> {
        let mut candidates = BinaryHeap::new();
        let mut results = BinaryHeap::new();

        visited.visit(exclude_id);
        visited.visit(entry_id);
        let entry_dist = self.distance(query_repr, self.slot_slice(slab, entry_id));
        candidates.push(MinDistNode {
            dist: entry_dist,
            id: entry_id,
        });
        results.push(MaxDistNode {
            dist: entry_dist,
            id: entry_id,
        });

        while let Some(curr) = candidates.pop() {
            let worst_dist = results.peek().map_or(f32::INFINITY, |w| w.dist);
            if curr.dist > worst_dist && results.len() >= ef {
                break;
            }

            for &nb in &self.nodes[curr.id].neighbors[level] {
                if !visited.visit(nb) {
                    continue;
                }
                let d = self.distance(query_repr, self.slot_slice(slab, nb));
                let worst_dist = results.peek().map_or(f32::INFINITY, |w| w.dist);
                if results.len() < ef || d < worst_dist {
                    candidates.push(MinDistNode { dist: d, id: nb });
                    results.push(MaxDistNode { dist: d, id: nb });
                    if results.len() > ef {
                        results.pop();
                    }
                }
            }
        }

        let mut sorted: Vec<(f32, usize)> = results.into_iter().map(|n| (n.dist, n.id)).collect();
        sorted.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        sorted
    }

    fn select_neighbors_heuristic(
        &self,
        slab: &[f32],
        _query_vec: &[f32],
        cands: &[(f32, usize)],
        max_conns: usize,
    ) -> Vec<usize> {
        let mut selected: Vec<usize> = Vec::with_capacity(max_conns);
        let mut discarded: Vec<usize> = Vec::new();

        for &(dist_qe, e) in cands {
            if selected.len() >= max_conns {
                break;
            }
            let e_vec = self.slot_slice(slab, e);
            let mut diverse = true;
            for &r in &selected {
                let dist_er = self.distance(e_vec, self.slot_slice(slab, r));
                if dist_er < dist_qe {
                    diverse = false;
                    break;
                }
            }
            if diverse {
                selected.push(e);
            } else {
                discarded.push(e);
            }
        }

        for e in discarded {
            if selected.len() >= max_conns {
                break;
            }
            selected.push(e);
        }
        selected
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
        let mut visited = BitVisited::new(self.nodes.len());
        let mut candidates = BinaryHeap::new();
        let mut beam_results = BinaryHeap::new();
        let mut valid_results = BinaryHeap::new();

        visited.visit(curr_obj);
        candidates.push(MinDistNode {
            dist: curr_dist,
            id: curr_obj,
        });
        beam_results.push(MaxDistNode {
            dist: curr_dist,
            id: curr_obj,
        });
        if is_valid(curr_obj) {
            valid_results.push(MaxDistNode {
                dist: curr_dist,
                id: curr_obj,
            });
            if valid_results.len() > k {
                valid_results.pop();
            }
        }

        while let Some(curr) = candidates.pop() {
            let worst_beam = beam_results.peek().map_or(f32::INFINITY, |w| w.dist);
            if curr.dist > worst_beam && beam_results.len() >= ef {
                break;
            }

            for &nb in &self.nodes[curr.id].neighbors[0] {
                if !visited.visit(nb) {
                    continue;
                }
                let d = self.distance(query_repr, self.slot_slice(slab, nb));
                let worst_beam = beam_results.peek().map_or(f32::INFINITY, |w| w.dist);
                if beam_results.len() < ef || d < worst_beam {
                    candidates.push(MinDistNode { dist: d, id: nb });
                    beam_results.push(MaxDistNode { dist: d, id: nb });
                    if beam_results.len() > ef {
                        beam_results.pop();
                    }

                    if is_valid(nb) {
                        let worst_valid = valid_results.peek().map_or(f32::INFINITY, |w| w.dist);
                        if valid_results.len() < k || d < worst_valid {
                            valid_results.push(MaxDistNode { dist: d, id: nb });
                            if valid_results.len() > k {
                                valid_results.pop();
                            }
                        }
                    }
                }
            }
        }

        let mut out: Vec<(usize, f32)> =
            valid_results.into_iter().map(|n| (n.id, n.dist)).collect();
        out.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        out
    }
}
