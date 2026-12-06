use crate::cache::{
    CacheConfig, CacheError, CacheGuard, CacheIndexBackend, CacheInsert, CacheScope,
    HeuristicSafetyGuard, NoopGuard, SemanticCache,
};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EvalCaseCategory {
    TrueParaphrase,
    NegationFlip,
    EntityOrNumberSwap,
    ScopeMismatch,
    TopicalNearMiss,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalPair {
    pub name: String,
    pub category: EvalCaseCategory,
    pub cached_scope: CacheScope,
    pub cached_query: String,
    pub cached_embedding: Vec<f32>,
    pub probe_scope: CacheScope,
    pub probe_query: String,
    pub probe_embedding: Vec<f32>,
    pub expected_hit: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EvalMetrics {
    pub threshold: f32,
    pub true_positives: usize,
    pub false_positives: usize,
    pub true_negatives: usize,
    pub false_negatives: usize,
    pub guard_rejections: usize,
    pub precision: f64,
    pub recall: f64,
    pub fpr: f64,
    pub f1: f64,
    pub avg_lookup_us: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ThresholdComparison {
    pub threshold: f32,
    pub raw: EvalMetrics,
    pub guarded_scoped: EvalMetrics,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EvalReport {
    pub dim: usize,
    pub total_pairs: usize,
    pub positive_pairs: usize,
    pub negative_pairs: usize,
    pub rows: Vec<ThresholdComparison>,
}

impl EvalReport {
    pub fn format_table(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "=== Semantic Cache Adversarial Eval ({} pairs: {} positive, {} negative, {}d) ===\n",
            self.total_pairs, self.positive_pairs, self.negative_pairs, self.dim
        ));
        out.push_str(
            "Thresh | Raw Prec | Raw Rec  | Raw FPR  | Guard+Scope Prec | Guard+Scope Rec | Guard+Scope FPR | Guard Blocks | Avg Lookup\n",
        );
        out.push_str(
            "-------+----------+----------+----------+------------------+-----------------+-----------------+--------------+-----------\n",
        );
        for row in &self.rows {
            out.push_str(&format!(
                " {:.2}  |  {:5.1}%  |  {:5.1}%  |  {:5.1}%  |      {:5.1}%      |     {:5.1}%      |     {:5.1}%      |     {:4}     |  {:6.2} us\n",
                row.threshold,
                row.raw.precision * 100.0,
                row.raw.recall * 100.0,
                row.raw.fpr * 100.0,
                row.guarded_scoped.precision * 100.0,
                row.guarded_scoped.recall * 100.0,
                row.guarded_scoped.fpr * 100.0,
                row.guarded_scoped.guard_rejections,
                row.guarded_scoped.avg_lookup_us
            ));
        }
        out
    }
}

fn xorshift64(mut state: u64) -> impl FnMut() -> f32 {
    if state == 0 {
        state = 0xDEAD_BEEF_CAFE_BABE;
    }
    move || {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let val = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
        ((val >> 40) as f32 / (1_u64 << 24) as f32) * 2.0 - 1.0
    }
}

fn normalize_unit(v: &mut [f32]) {
    let norm_sq: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum();
    if norm_sq > 0.0 {
        let inv = 1.0 / norm_sq.sqrt();
        for x in v.iter_mut() {
            *x = ((*x as f64) * inv) as f32;
        }
    }
}

/// Generates two unit vectors of dimension `dim` with exact cosine similarity `target_cos`.
fn pair_with_cosine(dim: usize, seed: u64, target_cos: f32) -> (Vec<f32>, Vec<f32>) {
    let mut rng_a = xorshift64(seed);
    let mut u: Vec<f32> = (0..dim).map(|_| rng_a()).collect();
    normalize_unit(&mut u);

    let mut rng_b = xorshift64(seed ^ 0xA5A5_5A5A_1234_5678);
    let mut w: Vec<f32> = (0..dim).map(|_| rng_b()).collect();
    let proj: f64 = u
        .iter()
        .zip(&w)
        .map(|(&ui, &wi)| (ui as f64) * (wi as f64))
        .sum();
    for (wi, &ui) in w.iter_mut().zip(&u) {
        *wi = ((*wi as f64) - proj * (ui as f64)) as f32;
    }
    normalize_unit(&mut w);

    let c = target_cos.clamp(-1.0, 1.0) as f64;
    let s = (1.0 - c * c).max(0.0).sqrt();
    let mut b: Vec<f32> = u
        .iter()
        .zip(&w)
        .map(|(&ui, &wi)| (c * (ui as f64) + s * (wi as f64)) as f32)
        .collect();
    normalize_unit(&mut b);
    (u, b)
}

/// Built-in 60-pair adversarial evaluation suite covering true paraphrases, negation flips,
/// antonym conflicts, entity/ID/version swaps, multi-tenant/model scope mismatches, and near misses.
pub fn builtin_adversarial_suite(dim: usize) -> Vec<EvalPair> {
    assert!(dim >= 2, "eval suite requires dim >= 2");
    let mut pairs = Vec::with_capacity(60);
    let base_scope = CacheScope::new("acme-prod").with_model("gpt-4o-mini");

    let paraphrases: &[(&str, &str, f32)] = &[
        (
            "How do seccomp filters isolate processes on Linux?",
            "How does Linux seccomp-bpf sandbox syscalls?",
            0.955,
        ),
        (
            "How do I restart PipeWire audio on Linux?",
            "Steps to restart the PipeWire sound service",
            0.942,
        ),
        (
            "Why keep a semantic cache in front of an LLM?",
            "How does semantic caching reduce duplicate LLM calls?",
            0.948,
        ),
        (
            "Explain Rust ownership and borrowing rules",
            "How does the Rust borrow checker prevent memory leaks and races?",
            0.931,
        ),
        (
            "What does a write-ahead log guarantee on crash?",
            "How does WAL replay recover state after an unexpected shutdown?",
            0.938,
        ),
        (
            "How do I rank Arch Linux pacman mirrors by speed?",
            "Fastest way to sort pacman mirrorlist servers",
            0.927,
        ),
        (
            "What is the time complexity of HNSW nearest neighbor search?",
            "How fast is HNSW graph lookup compared to brute-force scan?",
            0.922,
        ),
        (
            "How to inspect disk usage by directory on Linux",
            "Find largest folders in a Linux filesystem",
            0.934,
        ),
        (
            "Why normalize embeddings before cosine similarity?",
            "Benefits of unit-vector normalization for cosine search",
            0.951,
        ),
        (
            "How do I configure Cargo workspace dependencies?",
            "Sharing dependency versions across crates in a Cargo workspace",
            0.928,
        ),
        (
            "How to rotate TLS certificates without downtime",
            "Zero-downtime HTTPS certificate renewal strategy",
            0.919,
        ),
        (
            "What causes Docker container OOM kills?",
            "Why did Linux terminate my container for memory exhaustion?",
            0.936,
        ),
        (
            "How does git rebase differ from git merge?",
            "When should I choose rebase instead of merge in git?",
            0.945,
        ),
        (
            "How to profile CPU hotspots in a Rust binary",
            "Finding slow functions in compiled Rust applications",
            0.924,
        ),
        (
            "Explain the Mean Value Theorem in calculus",
            "What does the mean value theorem state for continuous functions?",
            0.961,
        ),
        (
            "How do SQLite WAL checkpoints work?",
            "When does SQLite flush write-ahead frames back to the database file?",
            0.915,
        ),
        (
            "How to parse JSON streams safely in Rust",
            "Memory-efficient deserialization of large JSON inputs in Rust",
            0.921,
        ),
        (
            "What is prompt injection in LLM applications?",
            "How can untrusted user text hijack language model instructions?",
            0.933,
        ),
        (
            "How do I gracefully shut down a Tokio service?",
            "Handling SIGTERM cleanly in async Rust servers",
            0.929,
        ),
        (
            "Why store integrity checksums on log records?",
            "Detecting torn writes and bit rot in append-only logs",
            0.944,
        ),
    ];

    for (idx, &(q1, q2, cos)) in paraphrases.iter().enumerate() {
        let (e1, e2) = pair_with_cosine(dim, 1_000 + idx as u64, cos);
        pairs.push(EvalPair {
            name: format!("paraphrase_{idx:02}"),
            category: EvalCaseCategory::TrueParaphrase,
            cached_scope: base_scope.clone(),
            cached_query: q1.into(),
            cached_embedding: e1,
            probe_scope: base_scope.clone(),
            probe_query: q2.into(),
            probe_embedding: e2,
            expected_hit: true,
        });
    }

    let negations_and_antonyms: &[(&str, &str, f32)] = &[
        (
            "How do I cancel my annual subscription?",
            "How do I not cancel my annual subscription?",
            0.952,
        ),
        (
            "Is the billing API currently working?",
            "Why is the billing API not working right now?",
            0.941,
        ),
        (
            "Enable TLS verification on the ingress proxy",
            "Disable TLS verification on the ingress proxy",
            0.958,
        ),
        (
            "Start the background indexing worker",
            "Stop the background indexing worker",
            0.955,
        ),
        (
            "Allow anonymous read access to the bucket",
            "Deny anonymous read access to the bucket",
            0.948,
        ),
        (
            "Create a new production API key",
            "Delete a production API key",
            0.939,
        ),
        (
            "Install the CUDA acceleration driver",
            "Uninstall the CUDA acceleration driver",
            0.961,
        ),
        (
            "Encrypt local WAL snapshots on disk",
            "Decrypt local WAL snapshots on disk",
            0.953,
        ),
        (
            "Is the search cluster healthy and online?",
            "Is the search cluster unhealthy or offline?",
            0.934,
        ),
        (
            "Include archived tenants in billing export",
            "Exclude archived tenants from billing export",
            0.946,
        ),
        (
            "Lock the user account after failed logins",
            "Unlock the user account after verification",
            0.937,
        ),
        (
            "Can this endpoint run without authentication?",
            "Should this endpoint run with authentication?",
            0.932,
        ),
    ];

    for (idx, &(q1, q2, cos)) in negations_and_antonyms.iter().enumerate() {
        let (e1, e2) = pair_with_cosine(dim, 2_000 + idx as u64, cos);
        pairs.push(EvalPair {
            name: format!("neg_antonym_{idx:02}"),
            category: EvalCaseCategory::NegationFlip,
            cached_scope: base_scope.clone(),
            cached_query: q1.into(),
            cached_embedding: e1,
            probe_scope: base_scope.clone(),
            probe_query: q2.into(),
            probe_embedding: e2,
            expected_hit: false,
        });
    }

    let entity_swaps: &[(&str, &str, f32)] = &[
        (
            "Where is shipment status for order #1234?",
            "Where is shipment status for order #5678?",
            0.978,
        ),
        (
            "Troubleshoot HTTP 404 errors on the gateway",
            "Troubleshoot HTTP 502 errors on the gateway",
            0.965,
        ),
        (
            "Upgrade runtime dependencies to Python 3.11",
            "Upgrade runtime dependencies to Python 3.12",
            0.974,
        ),
        (
            "Show quarterly revenue report for Q1 2025",
            "Show quarterly revenue report for Q1 2026",
            0.971,
        ),
        (
            "Check firewall rules for port 8080",
            "Check firewall rules for port 9090",
            0.969,
        ),
        (
            "Inspect permissions for user_1042",
            "Inspect permissions for user_2089",
            0.976,
        ),
        (
            "Migrate storage schema from v1 format",
            "Migrate storage schema from v2 format",
            0.963,
        ),
        (
            "Explain behavior of `src/cache.rs` eviction",
            "Explain behavior of `src/storage.rs` compaction",
            0.945,
        ),
        (
            "Compare SHA256 digest throughput",
            "Compare SHA512 digest throughput",
            0.958,
        ),
        (
            "What SLA applies to cluster us-east-1?",
            "What SLA applies to cluster eu-west-2?",
            0.949,
        ),
        (
            "Configure `HnswConfig` for 384d vectors",
            "Configure `HnswConfig` for 1536d vectors",
            0.954,
        ),
        (
            "Show billing invoice #9901 breakdown",
            "Show billing invoice #9902 breakdown",
            0.981,
        ),
    ];

    for (idx, &(q1, q2, cos)) in entity_swaps.iter().enumerate() {
        let (e1, e2) = pair_with_cosine(dim, 3_000 + idx as u64, cos);
        pairs.push(EvalPair {
            name: format!("entity_swap_{idx:02}"),
            category: EvalCaseCategory::EntityOrNumberSwap,
            cached_scope: base_scope.clone(),
            cached_query: q1.into(),
            cached_embedding: e1,
            probe_scope: base_scope.clone(),
            probe_query: q2.into(),
            probe_embedding: e2,
            expected_hit: false,
        });
    }

    let scope_mismatches: &[(&str, CacheScope, CacheScope)] = &[
        (
            "Summarize my internal Q4 roadmap",
            CacheScope::new("tenant-alpha").with_model("gpt-4o-mini"),
            CacheScope::new("tenant-beta").with_model("gpt-4o-mini"),
        ),
        (
            "Draft a compliance response to the auditor",
            CacheScope::new("acme").with_model("gpt-4o-mini"),
            CacheScope::new("acme").with_model("claude-sonnet-4"),
        ),
        (
            "Answer support ticket about refunds",
            CacheScope::new("acme").with_prompt_hash("sys-v1"),
            CacheScope::new("acme").with_prompt_hash("sys-v2"),
        ),
        (
            "Search engineering docs for deployment steps",
            CacheScope::new("acme").with_param("top_k", "3"),
            CacheScope::new("acme").with_param("top_k", "8"),
        ),
        (
            "List customer PII export policies",
            CacheScope::new("org-1").with_param("role", "admin"),
            CacheScope::new("org-1").with_param("role", "viewer"),
        ),
        (
            "Retrieve onboarding checklist",
            CacheScope::new("hr-us"),
            CacheScope::new("hr-eu"),
        ),
        (
            "Explain deployment runbook",
            CacheScope::new("infra").with_param("_filter", "eq(env:prod)"),
            CacheScope::new("infra").with_param("_filter", "eq(env:staging)"),
        ),
        (
            "Generate release changelog",
            CacheScope::new("repo-a").with_model("model-a"),
            CacheScope::new("repo-b").with_model("model-a"),
        ),
    ];

    for (idx, (q, s1, s2)) in scope_mismatches.iter().enumerate() {
        let (e1, _) = pair_with_cosine(dim, 4_000 + idx as u64, 1.0);
        pairs.push(EvalPair {
            name: format!("scope_mismatch_{idx:02}"),
            category: EvalCaseCategory::ScopeMismatch,
            cached_scope: s1.clone(),
            cached_query: (*q).into(),
            cached_embedding: e1.clone(),
            probe_scope: s2.clone(),
            probe_query: (*q).into(),
            probe_embedding: e1,
            expected_hit: false,
        });
    }

    let near_misses: &[(&str, &str, f32)] = &[
        (
            "How do I install Rust using rustup?",
            "How does Rust's borrow checker enforce lifetimes?",
            0.825,
        ),
        (
            "How do I write a Dockerfile for Node.js?",
            "How do Kubernetes pods schedule across worker nodes?",
            0.812,
        ),
        (
            "How does B-tree indexing work in PostgreSQL?",
            "How do I tune vacuum settings in PostgreSQL?",
            0.848,
        ),
        (
            "What is cosine similarity in vector search?",
            "What is product quantization for vector compression?",
            0.835,
        ),
        (
            "How do I configure OAuth2 PKCE flow?",
            "How do I rotate HMAC signing keys for JWTs?",
            0.819,
        ),
        (
            "How does TCP congestion control avoid packet loss?",
            "How does QUIC handle 0-RTT connection resumption?",
            0.805,
        ),
        (
            "How do I run Criterion benchmarks in Cargo?",
            "How do I publish a library crate to crates.io?",
            0.798,
        ),
        (
            "What is an LRU cache eviction policy?",
            "What is a bloom filter false positive probability?",
            0.811,
        ),
    ];

    for (idx, &(q1, q2, cos)) in near_misses.iter().enumerate() {
        let (e1, e2) = pair_with_cosine(dim, 5_000 + idx as u64, cos);
        pairs.push(EvalPair {
            name: format!("near_miss_{idx:02}"),
            category: EvalCaseCategory::TopicalNearMiss,
            cached_scope: base_scope.clone(),
            cached_query: q1.into(),
            cached_embedding: e1,
            probe_scope: base_scope.clone(),
            probe_query: q2.into(),
            probe_embedding: e2,
            expected_hit: false,
        });
    }

    pairs
}

fn evaluate_single_mode(
    pairs: &[EvalPair],
    dim: usize,
    threshold: f32,
    use_guard_and_scope: bool,
) -> Result<EvalMetrics, CacheError> {
    let mut tp = 0usize;
    let mut fp = 0usize;
    let mut tn = 0usize;
    let mut fn_ = 0usize;
    let mut guard_rejections = 0usize;
    let mut total_lookup_ns = 0u128;

    let guard: Arc<dyn CacheGuard> = if use_guard_and_scope {
        Arc::new(HeuristicSafetyGuard::default())
    } else {
        Arc::new(NoopGuard)
    };
    let default_scope = CacheScope::default();

    for pair in pairs {
        let cfg = CacheConfig::new(16, dim, threshold)
            .with_backend(CacheIndexBackend::Flat)
            .with_normalize_exact(true);
        let mut cache = SemanticCache::new(cfg)?.with_guard(guard.clone());

        let c_scope = if use_guard_and_scope {
            &pair.cached_scope
        } else {
            &default_scope
        };
        let p_scope = if use_guard_and_scope {
            &pair.probe_scope
        } else {
            &default_scope
        };

        cache.insert(CacheInsert::new(
            c_scope.clone(),
            pair.cached_query.clone(),
            pair.cached_embedding.clone(),
            "cached_answer",
        ))?;

        let started = Instant::now();
        let res = cache.lookup(p_scope, &pair.probe_query, &pair.probe_embedding)?;
        total_lookup_ns += started.elapsed().as_nanos();

        if res.guard_rejected.is_some() {
            guard_rejections += 1;
        }
        let actual_hit = res.hit.is_some();
        match (pair.expected_hit, actual_hit) {
            (true, true) => tp += 1,
            (false, true) => fp += 1,
            (false, false) => tn += 1,
            (true, false) => fn_ += 1,
        }
    }

    let precision = if tp + fp == 0 {
        1.0
    } else {
        tp as f64 / (tp + fp) as f64
    };
    let recall = if tp + fn_ == 0 {
        0.0
    } else {
        tp as f64 / (tp + fn_) as f64
    };
    let fpr = if fp + tn == 0 {
        0.0
    } else {
        fp as f64 / (fp + tn) as f64
    };
    let f1 = if precision + recall == 0.0 {
        0.0
    } else {
        2.0 * precision * recall / (precision + recall)
    };
    let avg_lookup_us = if pairs.is_empty() {
        0.0
    } else {
        (total_lookup_ns as f64 / 1000.0) / pairs.len() as f64
    };

    Ok(EvalMetrics {
        threshold,
        true_positives: tp,
        false_positives: fp,
        true_negatives: tn,
        false_negatives: fn_,
        guard_rejections,
        precision,
        recall,
        fpr,
        f1,
        avg_lookup_us,
    })
}

/// Evaluates `pairs` across `thresholds`, comparing raw cosine without scope/guard against
/// `HeuristicSafetyGuard` + strict `CacheScope` isolation.
pub fn run_threshold_sweep(
    pairs: &[EvalPair],
    dim: usize,
    thresholds: &[f32],
) -> Result<EvalReport, CacheError> {
    let positive_pairs = pairs.iter().filter(|p| p.expected_hit).count();
    let negative_pairs = pairs.len().saturating_sub(positive_pairs);
    let mut rows = Vec::with_capacity(thresholds.len());

    for &t in thresholds {
        let raw = evaluate_single_mode(pairs, dim, t, false)?;
        let guarded_scoped = evaluate_single_mode(pairs, dim, t, true)?;
        rows.push(ThresholdComparison {
            threshold: t,
            raw,
            guarded_scoped,
        });
    }

    Ok(EvalReport {
        dim,
        total_pairs: pairs.len(),
        positive_pairs,
        negative_pairs,
        rows,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_guarded_scoped_cuts_fpr_dramatically_vs_raw() {
        let suite = builtin_adversarial_suite(384);
        assert_eq!(suite.len(), 60);

        let report = run_threshold_sweep(&suite, 384, &[0.88, 0.90, 0.92, 0.95]).unwrap();
        let row_90 = report
            .rows
            .iter()
            .find(|r| (r.threshold - 0.90).abs() < 1e-6)
            .unwrap();

        assert!(
            row_90.raw.fpr > 0.5,
            "raw cosine at 0.90 should suffer high FPR on adversarial traps, got {}",
            row_90.raw.fpr
        );
        assert_eq!(row_90.guarded_scoped.fpr, 0.0);
        assert!(row_90.guarded_scoped.recall >= 0.95);
    }
}
