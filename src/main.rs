#![forbid(unsafe_code)]

use clap::{Parser, Subcommand, ValueEnum};
use micro_rag::cache::{
    CacheConfig, CacheIndexBackend, CacheInsert, CacheScope, HitLayer, UsageMetadata,
};
use micro_rag::eval::{builtin_adversarial_suite, run_threshold_sweep, EvalPair};
use micro_rag::hnsw::HnswConfig;
use micro_rag::index::{DocumentRecord, IndexType, SearchFilter, VectorIndex};
use micro_rag::math::{l2_normalize, Metric};
use micro_rag::storage::{RecoveryMode, SyncPolicy, WalOptions, WalStorage};
use micro_rag::{ComputeResult, MicroRagEngine, RagResponse, SemanticCacheEngine};
use std::collections::{BTreeMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
#[command(
    name = "micro-rag",
    version = env!("CARGO_PKG_VERSION"),
    about = "Pure safe Rust layered semantic cache and embedded high-dimensional vector engine"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Clone, Copy, ValueEnum)]
enum CliMetric {
    Cosine,
    Dot,
    Euclidean,
}

impl From<CliMetric> for Metric {
    fn from(m: CliMetric) -> Self {
        match m {
            CliMetric::Cosine => Metric::Cosine,
            CliMetric::Dot => Metric::DotProduct,
            CliMetric::Euclidean => Metric::Euclidean,
        }
    }
}

#[derive(Subcommand)]
enum Commands {
    /// End-to-end demonstration of L1/L2 caching, safety guards, scope isolation, invalidation, and WAL repair
    Demo {
        #[arg(short, long, default_value = "micro_rag_demo.wal")]
        wal_path: PathBuf,
        #[arg(short, long, default_value_t = 0.92)]
        threshold: f32,
    },
    /// Benchmark Contiguous Flat vs HNSW on clustered high-dimensional embeddings and semantic cache lookup
    Bench {
        #[arg(short, long, default_value_t = 10_000)]
        num_vectors: usize,
        #[arg(short, long, default_value_t = 384)]
        dim: usize,
        #[arg(short, long, default_value_t = 10)]
        top_k: usize,
        #[arg(short, long, default_value_t = 200)]
        queries: usize,
        #[arg(long, default_value_t = 64)]
        clusters: usize,
        #[arg(long, default_value_t = 16)]
        m: usize,
        #[arg(long, default_value_t = 128)]
        ef_construction: usize,
        #[arg(long, default_value_t = 64)]
        ef_search: usize,
    },
    /// Run adversarial semantic cache threshold sweep comparing raw cosine vs guarded+scoped
    Eval {
        #[arg(short, long, default_value_t = 384)]
        dim: usize,
        #[arg(long)]
        dataset: Option<PathBuf>,
    },
    /// Inspect, compact, or repair Binary WAL v2 files
    Wal {
        #[command(subcommand)]
        action: WalCommands,
    },
}

#[derive(Subcommand)]
enum WalCommands {
    /// Inspect WAL header, frame breakdown, and corruption status without mutating disk
    Inspect { path: PathBuf },
    /// Replay and atomically compact a WAL file down to live documents and cache entries
    Compact {
        path: PathBuf,
        #[arg(long)]
        dim: Option<usize>,
        #[arg(long)]
        metric: Option<CliMetric>,
    },
    /// Repair a torn trailing frame at EOF using TruncateTornTail recovery
    Repair {
        path: PathBuf,
        #[arg(long)]
        dim: Option<usize>,
        #[arg(long)]
        metric: Option<CliMetric>,
    },
}

struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0xDEAD_BEEF_CAFE_BABE
            } else {
                seed
            },
        }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn next_f32(&mut self) -> f32 {
        let val = self.next_u64();
        ((val >> 40) as f32 / (1_u64 << 24) as f32) * 2.0 - 1.0
    }

    fn next_unit_vec(&mut self, dim: usize) -> Vec<f32> {
        let mut v: Vec<f32> = (0..dim).map(|_| self.next_f32()).collect();
        let _ = l2_normalize(&mut v);
        v
    }
}

fn generate_clustered_corpus(
    num_vectors: usize,
    dim: usize,
    clusters: usize,
    seed: u64,
) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let mut rng = XorShift64::new(seed);
    let cluster_count = clusters.max(1);
    let centroids: Vec<Vec<f32>> = (0..cluster_count).map(|_| rng.next_unit_vec(dim)).collect();

    let vectors: Vec<Vec<f32>> = (0..num_vectors)
        .map(|i| {
            let c = &centroids[i % cluster_count];
            let mut v: Vec<f32> = c.iter().map(|&ci| ci + 0.18 * rng.next_f32()).collect();
            let _ = l2_normalize(&mut v);
            v
        })
        .collect();
    (centroids, vectors)
}

fn percentile(sorted: &[f64], pct: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((pct / 100.0) * ((sorted.len() - 1) as f64)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn run_demo(wal_path: PathBuf, threshold: f32) -> Result<(), Box<dyn std::error::Error>> {
    let _ = std::fs::remove_file(&wal_path);
    let _ = std::fs::remove_file(format!("{}.lock", wal_path.display()));

    println!("=== micro-rag v0.2.0 Semantic Cache & Vector Engine Demo ===");

    let dim = 8;
    let cache_cfg = CacheConfig::new(64, dim, threshold);
    let mut engine = MicroRagEngine::new(
        dim,
        Metric::Cosine,
        IndexType::Hnsw(HnswConfig::default()),
        cache_cfg,
        Some(&wal_path),
        WalOptions::default(),
    )?;

    let docs = vec![
        DocumentRecord {
            id: "sec-01".into(),
            vector: vec![0.95, 0.20, 0.05, 0.01, 0.0, 0.0, 0.0, 0.0],
            text: "Linux namespaces and seccomp-bpf restrict syscall surfaces in sandboxes.".into(),
            metadata: BTreeMap::from([("domain".into(), "security".into())]),
        },
        DocumentRecord {
            id: "ord-1234".into(),
            vector: vec![0.05, 0.95, 0.15, 0.02, 0.0, 0.0, 0.0, 0.0],
            text: "Order #1234 shipped via express courier on 2026-12-01.".into(),
            metadata: BTreeMap::from([("domain".into(), "orders".into())]),
        },
        DocumentRecord {
            id: "sub-01".into(),
            vector: vec![0.02, 0.10, 0.95, 0.15, 0.0, 0.0, 0.0, 0.0],
            text: "Open billing settings and confirm cancellation to stop auto-renewal.".into(),
            metadata: BTreeMap::from([("domain".into(), "billing".into())]),
        },
    ];
    engine.ingest_batch(docs)?;
    println!(
        "[1] Ingested {} documents into HNSW + Binary WAL v2 ({:?}).",
        engine.index().len(),
        wal_path
    );

    let tenant_a = CacheScope::new("tenant-a").with_model("gpt-4o-mini");
    let tenant_b = CacheScope::new("tenant-b").with_model("gpt-4o-mini");

    let q1 = "How do seccomp filters isolate processes on Linux?";
    let v1 = vec![0.94, 0.22, 0.04, 0.01, 0.0, 0.0, 0.0, 0.0];
    match engine.query_with::<std::convert::Infallible, _>(
        &tenant_a,
        q1,
        &v1,
        2,
        &SearchFilter::None,
        |ctx| {
            Ok(
                ComputeResult::new(format!("[{}] {}", ctx[0].id, ctx[0].text)).with_usage(
                    UsageMetadata {
                        input_tokens: 180,
                        output_tokens: 45,
                        latency_ms: 480,
                        cost_micros: 210,
                    },
                ),
            )
        },
    )? {
        RagResponse::Retrieved {
            completion, cached, ..
        } => println!("[2] Cold query (MISS, cached={cached}): {completion}"),
        RagResponse::CacheHit(_) => return Err("expected cold miss".into()),
    }

    // L1 exact repeat
    match engine.query_with::<std::convert::Infallible, _>(
        &tenant_a,
        "  how do seccomp filters isolate processes on linux? ",
        &v1,
        2,
        &SearchFilter::None,
        |_| unreachable!("L1 exact hit skips generation"),
    )? {
        RagResponse::CacheHit(hit) => println!(
            "[3] Normalized repeat -> {:?} HIT (entry_id={}, sim={:.4})",
            hit.layer, hit.entry_id, hit.similarity
        ),
        _ => return Err("expected L1 exact hit".into()),
    }

    // L2 semantic paraphrase hit
    let v_para = vec![0.96, 0.18, 0.05, 0.01, 0.0, 0.0, 0.0, 0.0];
    match engine.query_with::<std::convert::Infallible, _>(
        &tenant_a,
        "Explain Linux seccomp syscall sandboxing",
        &v_para,
        2,
        &SearchFilter::None,
        |_| unreachable!("L2 semantic hit skips generation"),
    )? {
        RagResponse::CacheHit(hit) => println!(
            "[4] Paraphrase -> {:?} HIT (matched='{}', sim={:.4})",
            hit.layer, hit.matched_query, hit.similarity
        ),
        _ => return Err("expected L2 semantic hit".into()),
    }

    // Cross-tenant isolation check
    match engine.query_with::<std::convert::Infallible, _>(
        &tenant_b,
        q1,
        &v1,
        2,
        &SearchFilter::None,
        |ctx| Ok(ComputeResult::new(format!("tenant-b fresh: {}", ctx[0].id))),
    )? {
        RagResponse::Retrieved { completion, .. } => {
            println!("[5] Cross-tenant query isolated (MISS): {completion}");
        }
        RagResponse::CacheHit(_) => return Err("cross-tenant hit violated isolation".into()),
    }

    // L3 safety guard checks: entity swap & negation flip
    let mut sc = SemanticCacheEngine::new(
        CacheConfig::new(16, dim, threshold),
        None,
        WalOptions::default(),
    )?;
    let ord_vec = vec![0.05, 0.95, 0.15, 0.02, 0.0, 0.0, 0.0, 0.0];
    sc.insert(CacheInsert::new(
        tenant_a.clone(),
        "Where is order #1234?",
        ord_vec.clone(),
        "Order #1234 shipped.",
    ))?;
    let id_swap = sc.lookup(&tenant_a, "Where is order #5678?", &ord_vec)?;
    println!(
        "[6] Entity swap guard check ('#1234' vs '#5678'): hit={}, rejected={:?}",
        id_swap.hit.is_some(),
        id_swap.guard_rejected
    );

    let sub_vec = vec![0.02, 0.10, 0.95, 0.15, 0.0, 0.0, 0.0, 0.0];
    sc.insert(CacheInsert::new(
        tenant_a.clone(),
        "How do I cancel my subscription?",
        sub_vec.clone(),
        "Click Cancel in billing.",
    ))?;
    let neg_flip = sc.lookup(&tenant_a, "How do I NOT cancel my subscription?", &sub_vec)?;
    println!(
        "[7] Negation flip guard check ('cancel' vs 'NOT cancel'): hit={}, rejected={:?}",
        neg_flip.hit.is_some(),
        neg_flip.guard_rejected
    );

    // Document update automatically invalidates tagged cache entries
    engine.ingest(DocumentRecord {
        id: "sec-01".into(),
        vector: vec![0.95, 0.20, 0.05, 0.01, 0.0, 0.0, 0.0, 0.0],
        text: "Updated seccomp v2 guidance.".into(),
        metadata: BTreeMap::from([("domain".into(), "security".into())]),
    })?;
    let stats_after_update = engine.stats();
    println!(
        "[8] Auto-invalidated {} stale cache entries on doc update (live cache entries: {}).",
        stats_after_update.tag_invalidations, stats_after_update.live_entries
    );

    // Drop engine, append torn tail bytes, reopen with TruncateTornTail recovery
    drop(engine);
    {
        let mut f = std::fs::OpenOptions::new().append(true).open(&wal_path)?;
        f.write_all(&[64, 0, 0, 0, 0x12, 0x34, 0x56, 0x78, 1, 2, 3])?;
    }
    let reopened = MicroRagEngine::new(
        dim,
        Metric::Cosine,
        IndexType::Hnsw(HnswConfig::default()),
        CacheConfig::new(64, dim, threshold),
        Some(&wal_path),
        WalOptions::default(),
    )?;
    let rep = reopened.last_replay_report().unwrap();
    println!(
        "[9] WAL crash recovery: replayed {} frames, truncated {} torn tail bytes (repaired={}).",
        rep.frames_replayed, rep.truncated_bytes, rep.corrupt_tail_repaired
    );
    let _ = std::fs::remove_file(&wal_path);
    let _ = std::fs::remove_file(format!("{}.lock", wal_path.display()));
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_bench(
    num_vectors: usize,
    dim: usize,
    top_k: usize,
    queries: usize,
    clusters: usize,
    m: usize,
    ef_construction: usize,
    ef_search: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    println!(
        "=== micro-rag Clustered Benchmark ({} vectors, {}d, {} clusters, top-{}, {} queries) ===",
        num_vectors, dim, clusters, top_k, queries
    );
    let (centroids, vectors) = generate_clustered_corpus(num_vectors, dim, clusters, 42);
    let mut query_rng = XorShift64::new(9_999);
    let query_vecs: Vec<Vec<f32>> = (0..queries)
        .map(|i| {
            let c = &centroids[i % centroids.len()];
            let mut q: Vec<f32> = c
                .iter()
                .map(|&ci| ci + 0.16 * query_rng.next_f32())
                .collect();
            let _ = l2_normalize(&mut q);
            q
        })
        .collect();

    let mut flat = VectorIndex::new(dim, Metric::Cosine, IndexType::Flat)?;
    let hnsw_cfg = HnswConfig {
        m,
        ef_construction,
        ef_search,
        seed: 0x9E37_79B9_7F4A_7C15,
    };
    let mut hnsw = VectorIndex::new(dim, Metric::Cosine, IndexType::Hnsw(hnsw_cfg))?;

    let flat_build_t0 = Instant::now();
    for (i, v) in vectors.iter().enumerate() {
        flat.upsert(DocumentRecord {
            id: format!("doc_{i}"),
            vector: v.clone(),
            text: String::new(),
            metadata: BTreeMap::new(),
        })?;
    }
    let flat_build_ms = flat_build_t0.elapsed().as_secs_f64() * 1000.0;

    let hnsw_build_t0 = Instant::now();
    for (i, v) in vectors.into_iter().enumerate() {
        hnsw.upsert(DocumentRecord {
            id: format!("doc_{i}"),
            vector: v,
            text: String::new(),
            metadata: BTreeMap::new(),
        })?;
    }
    let hnsw_build_ms = hnsw_build_t0.elapsed().as_secs_f64() * 1000.0;

    // Warmup
    for q in query_vecs.iter().take(10) {
        let _ = flat.search(q, top_k)?;
        let _ = hnsw.search(q, top_k)?;
    }

    let mut flat_latencies_us = Vec::with_capacity(queries);
    let mut flat_sets: Vec<HashSet<String>> = Vec::with_capacity(queries);
    let flat_t0 = Instant::now();
    for q in &query_vecs {
        let qt = Instant::now();
        let res = flat.search(q, top_k)?;
        flat_latencies_us.push(qt.elapsed().as_secs_f64() * 1e6);
        flat_sets.push(res.into_iter().map(|r| r.id).collect());
    }
    let flat_total_s = flat_t0.elapsed().as_secs_f64();

    let mut hnsw_latencies_us = Vec::with_capacity(queries);
    let mut hnsw_sets: Vec<HashSet<String>> = Vec::with_capacity(queries);
    let hnsw_t0 = Instant::now();
    for q in &query_vecs {
        let qt = Instant::now();
        let res = hnsw.search(q, top_k)?;
        hnsw_latencies_us.push(qt.elapsed().as_secs_f64() * 1e6);
        hnsw_sets.push(res.into_iter().map(|r| r.id).collect());
    }
    let hnsw_total_s = hnsw_t0.elapsed().as_secs_f64();

    flat_latencies_us.sort_by(f64::total_cmp);
    hnsw_latencies_us.sort_by(f64::total_cmp);

    let mut recall_sum = 0.0_f64;
    for (fset, hset) in flat_sets.iter().zip(&hnsw_sets) {
        if fset.is_empty() {
            continue;
        }
        let overlap = fset.intersection(hset).count();
        recall_sum += overlap as f64 / fset.len() as f64;
    }
    let set_recall = (recall_sum / queries as f64) * 100.0;

    println!(
        "Flat (exact) : build {:7.1} ms | {:6.1} MB | {:8.0} QPS | p50 {:6.1} us | p95 {:6.1} us | p99 {:6.1} us | Recall@{} 100.0%",
        flat_build_ms,
        flat.memory_bytes_estimate() as f64 / (1024.0 * 1024.0),
        queries as f64 / flat_total_s,
        percentile(&flat_latencies_us, 50.0),
        percentile(&flat_latencies_us, 95.0),
        percentile(&flat_latencies_us, 99.0),
        top_k
    );
    println!(
        "HNSW (m={:<2})  : build {:7.1} ms | {:6.1} MB | {:8.0} QPS | p50 {:6.1} us | p95 {:6.1} us | p99 {:6.1} us | Recall@{} {:5.1}%",
        m,
        hnsw_build_ms,
        hnsw.memory_bytes_estimate() as f64 / (1024.0 * 1024.0),
        queries as f64 / hnsw_total_s,
        percentile(&hnsw_latencies_us, 50.0),
        percentile(&hnsw_latencies_us, 95.0),
        percentile(&hnsw_latencies_us, 99.0),
        top_k,
        set_recall
    );

    // Semantic cache L1 exact vs L2 semantic lookup benchmark (1000 cached entries)
    let cache_entries = 1_000.min(num_vectors.max(100));
    let mut cache_flat = SemanticCacheEngine::new(
        CacheConfig::new(cache_entries, dim, 0.92).with_backend(CacheIndexBackend::Flat),
        None,
        WalOptions::default(),
    )?;
    let mut cache_hnsw = SemanticCacheEngine::new(
        CacheConfig::new(cache_entries, dim, 0.92).with_backend(CacheIndexBackend::Hnsw(hnsw_cfg)),
        None,
        WalOptions::default(),
    )?;
    let scope = CacheScope::new("bench");
    let (_, cache_vecs) = generate_clustered_corpus(cache_entries, dim, clusters, 77);
    for (i, v) in cache_vecs.iter().enumerate() {
        cache_flat.insert(CacheInsert::new(
            scope.clone(),
            format!("cached question number {i}"),
            v.clone(),
            "cached completion",
        ))?;
        cache_hnsw.insert(CacheInsert::new(
            scope.clone(),
            format!("cached question number {i}"),
            v.clone(),
            "cached completion",
        ))?;
    }

    let l1_t0 = Instant::now();
    for i in 0..queries {
        let q = format!("cached question number {}", i % cache_entries);
        let hit = cache_flat.lookup_exact(&scope, &q);
        assert!(matches!(hit.map(|h| h.layer), Some(HitLayer::L1Exact)));
    }
    let l1_us = (l1_t0.elapsed().as_secs_f64() * 1e6) / queries as f64;

    let mut l2_flat_rng = XorShift64::new(555);
    let cache_probes: Vec<Vec<f32>> = (0..queries)
        .map(|i| {
            let base = &cache_vecs[i % cache_entries];
            let mut v: Vec<f32> = base
                .iter()
                .map(|&x| x + 0.02 * l2_flat_rng.next_f32())
                .collect();
            let _ = l2_normalize(&mut v);
            v
        })
        .collect();

    let l2_flat_t0 = Instant::now();
    for (i, p) in cache_probes.iter().enumerate() {
        let _ = cache_flat.lookup(
            &scope,
            &format!("paraphrase probe {}", i % cache_entries),
            p,
        )?;
    }
    let l2_flat_us = (l2_flat_t0.elapsed().as_secs_f64() * 1e6) / queries as f64;

    let l2_hnsw_t0 = Instant::now();
    for (i, p) in cache_probes.iter().enumerate() {
        let _ = cache_hnsw.lookup(
            &scope,
            &format!("paraphrase probe {}", i % cache_entries),
            p,
        )?;
    }
    let l2_hnsw_us = (l2_hnsw_t0.elapsed().as_secs_f64() * 1e6) / queries as f64;

    println!(
        "SemanticCache ({cache_entries} entries, {dim}d): L1 Exact {l1_us:.2} us/q | L2 Flat {l2_flat_us:.2} us/q | L2 HNSW {l2_hnsw_us:.2} us/q"
    );

    Ok(())
}

fn load_jsonl_eval(path: &PathBuf) -> Result<(usize, Vec<EvalPair>), Box<dyn std::error::Error>> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut pairs = Vec::new();
    for (idx, line_res) in reader.lines().enumerate() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let pair: EvalPair = serde_json::from_str(trimmed)
            .map_err(|e| format!("Failed parsing JSONL line {}: {}", idx + 1, e))?;
        pairs.push(pair);
    }
    let dim = pairs
        .first()
        .map(|p| p.cached_embedding.len())
        .ok_or("Eval JSONL dataset is empty")?;
    Ok((dim, pairs))
}

fn run_eval(dim: usize, dataset: Option<PathBuf>) -> Result<(), Box<dyn std::error::Error>> {
    let (resolved_dim, pairs) = match dataset {
        Some(path) => load_jsonl_eval(&path)?,
        None => (dim, builtin_adversarial_suite(dim)),
    };
    let report = run_threshold_sweep(&pairs, resolved_dim, &[0.85, 0.88, 0.90, 0.92, 0.94, 0.96])?;
    print!("{}", report.format_table());
    Ok(())
}

fn run_wal_command(action: WalCommands) -> Result<(), Box<dyn std::error::Error>> {
    match action {
        WalCommands::Inspect { path } => {
            let r = WalStorage::inspect(&path)?;
            println!("WAL File       : {}", path.display());
            println!("Format Version : v{}", r.version);
            println!("Dimension      : {}", r.dim);
            println!("Metric         : {:?}", r.metric);
            println!("Size (bytes)   : {}", r.file_bytes);
            println!("Total Frames   : {}", r.total_frames);
            println!("  Doc Upserts  : {}", r.doc_upserts);
            println!("  Doc Deletes  : {}", r.doc_deletes);
            println!("  Cache Puts   : {}", r.cache_puts);
            println!("  Cache Inval  : {}", r.cache_invalidations);
            println!("Has Torn Tail  : {}", r.has_torn_tail);
            if let Some(off) = r.first_corrupt_offset {
                println!("Corrupt Offset : byte {off}");
            }
        }
        WalCommands::Compact { path, dim, metric } => {
            let info = WalStorage::inspect(&path)?;
            let use_dim = dim.unwrap_or(info.dim);
            let use_metric = metric.map(Metric::from).unwrap_or(info.metric);
            let before_bytes = info.file_bytes;

            let mut idx = VectorIndex::new(use_dim, use_metric, IndexType::Flat)?;
            let mut cache = micro_rag::cache::SemanticCache::new(CacheConfig::new(
                info.cache_puts.max(16),
                use_dim,
                0.92,
            ))?;
            let mut wal = WalStorage::open_with_options(
                &path,
                use_dim,
                use_metric,
                WalOptions {
                    sync_policy: SyncPolicy::Always,
                    recovery_mode: RecoveryMode::TruncateTornTail,
                    force_unlock: false,
                },
            )?;
            let rep = wal.replay(Some(&mut idx), Some(&mut cache))?;
            wal.compact(Some(&idx), Some(&cache))?;
            drop(wal);

            let after = WalStorage::inspect(&path)?;
            println!(
                "Compacted {}: replayed {} frames -> {} live docs, {} live cache entries ({} -> {} bytes).",
                path.display(),
                rep.frames_replayed,
                idx.len(),
                cache.len(),
                before_bytes,
                after.file_bytes
            );
        }
        WalCommands::Repair { path, dim, metric } => {
            let info = WalStorage::inspect(&path)?;
            let use_dim = dim.unwrap_or(info.dim);
            let use_metric = metric.map(Metric::from).unwrap_or(info.metric);

            let mut idx = VectorIndex::new(use_dim, use_metric, IndexType::Flat)?;
            let mut cache = micro_rag::cache::SemanticCache::new(CacheConfig::new(
                info.cache_puts.max(16),
                use_dim,
                0.92,
            ))?;
            let mut wal = WalStorage::open_with_options(
                &path,
                use_dim,
                use_metric,
                WalOptions {
                    sync_policy: SyncPolicy::Always,
                    recovery_mode: RecoveryMode::TruncateTornTail,
                    force_unlock: false,
                },
            )?;
            let rep = wal.replay(Some(&mut idx), Some(&mut cache))?;
            println!(
                "Repaired {}: replayed {} valid frames, truncated {} trailing bytes (corrupt_tail_repaired={}).",
                path.display(),
                rep.frames_replayed,
                rep.truncated_bytes,
                rep.corrupt_tail_repaired
            );
        }
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Demo {
            wal_path,
            threshold,
        } => run_demo(wal_path, threshold)?,
        Commands::Bench {
            num_vectors,
            dim,
            top_k,
            queries,
            clusters,
            m,
            ef_construction,
            ef_search,
        } => run_bench(
            num_vectors,
            dim,
            top_k,
            queries,
            clusters,
            m,
            ef_construction,
            ef_search,
        )?,
        Commands::Eval { dim, dataset } => run_eval(dim, dataset)?,
        Commands::Wal { action } => run_wal_command(action)?,
    }
    Ok(())
}
