# micro-rag

[![CI](https://github.com/tahaenasraoui-debug/micro-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/tahaenasraoui-debug/micro-rag/actions/workflows/ci.yml)
[![Rust Edition](https://img.shields.io/badge/rust-2021-orange.svg)](https://doc.rust-lang.org/edition-guide/rust-2021/index.html)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Pure safe Rust (`#![forbid(unsafe_code)]`) layered **semantic caching engine** and **embedded high-dimensional vector index** with a crash-safe Binary WAL (`MRAGWAL2`).

Zero external vector-database servers. Minimal core dependencies (`serde` and `thiserror` with `--no-default-features`; `clap` and `serde_json` gated behind the optional `cli` feature).

---

## Why "micro-rag"?

Most semantic caches treat caching as `cosine(q, cached) >= 0.92` inside one flat global list. In production that fails silently:

- **Negation & antonym flips** (`"cancel subscription"` vs `"do not cancel subscription"`, `"enable TLS"` vs `"disable TLS"`) score `> 0.93` cosine and return opposite answers.
- **Entity & ID swaps** (`"order #1234"` vs `"order #5678"`, `"HTTP 404"` vs `"HTTP 502"`) score `> 0.96` cosine and leak or corrupt responses.
- **Cross-tenant / model collisions** happen when tenant IDs, system prompt hashes, `top_k`, or retrieval filters share one vector table.
- **Stale answers outlive updated documents** when document mutations do not invalidate dependent cache entries.
- **High-dimensional slowdowns & crashes** happen when naive spatial trees (like KD-trees) collapse at 384d–1536d or JSON WALs lose tail frames without recovery.

`micro-rag` fixes these directly in an embeddable pure-Rust library:

| Layer | Responsibility | Key Mechanism |
| --- | --- | --- |
| **L1 Exact Cache** | Skip embedding inference on repeats | `O(1)` normalized whitespace/case key lookup (`lookup_exact`) |
| **L2 Scoped Vector Store** | High-recall paraphrase retrieval | Per-`CacheScope` contiguous `f32` slab + auto-promoted HNSW (`2,048` entries/scope) |
| **L3 Safety Guard** | Block false-positive semantic hits | Pluggable `CacheGuard` + built-in `HeuristicSafetyGuard` (negations, antonyms, numeric/ID tokens, quoted literals) |
| **Freshness & Isolation** | Prevent stale or cross-tenant leaks | `CacheScope` partitioning, `Clock` TTL, `"doc:<id>"` tag invalidation, `SearchFilter` scope binding |
| **Binary WAL v2 (`MRAGWAL2`)** | Crash-safe persistence | Table-driven CRC32 over raw payload bytes, `SyncPolicy`, `TruncateTornTail`, `.lock` guard, Windows-safe compaction |

---

## Competitive Positioning

| Tool / Crate | What it covers | What `micro-rag` owns instead |
| --- | --- | --- |
| `moka` / `http-cache` | Exact-key in-memory / HTTP caching | Paraphrase matching (`L1 -> L2 -> L3`) with semantic safety guards |
| `lcp` | Local LLM caching proxy (exact prompt hash) | Embeddable Rust library with scoped cosine matching, TTL, and tag invalidation |
| `fastembed` | Local ONNX embedding generation | Downstream semantic cache + filtered vector index + WAL (bring any embedder: `fastembed`, OpenAI, Ollama) |
| `qdrant` / `lancedb` | Full vector databases / client-server stacks | Zero-server, minimal-dependency (`serde` + `thiserror`), `#![forbid(unsafe_code)]` semantic cache engine |
| `GPTCache` / `RedisVL` | Python semantic cache frameworks | Sub-microsecond L1 / sub-millisecond L2 Rust engine with deterministic adversarial FPR evaluation built in |

---

## Measured Benchmarks & Adversarial Evals

All measurements below were run on **Linux (`Intel(R) Core(TM) i5-9300H CPU @ 2.40GHz`, 8 hardware threads, `rustc 1.99.0`)**. Re-run the exact commands on your machine to verify.

### 1. Clustered 384d Retrieval (`10,000` vectors, `64` clusters, `top-10`, `200` queries)

```bash
cargo run --release -- bench --num-vectors 10000 --dim 384 --top-k 10 --queries 200
```

| Index | Build Time | Est. RAM | Throughput | p50 Latency | p95 Latency | p99 Latency | Set Recall@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Contiguous Flat** | 39.1 ms | 64.2 MB | 771 QPS | 1256.0 µs | 1645.3 µs | 1775.3 µs | 100.0% |
| **HNSW (`m=16, ef=64`)** | 10958.2 ms | 67.4 MB | 5914 QPS | 165.0 µs | 207.2 µs | 259.9 µs | 100.0% |

* Note: On `1,000` cached 384d entries in the same run, `SemanticCache` averaged **0.53 µs/q** for L1 exact hits, **60.07 µs/q** for L2 Flat, and **79.44 µs/q** for L2 HNSW — which is why `CacheIndexBackend::Auto` promotes a scope from Flat to HNSW at `2,048` entries.

### 2. Criterion Microbenchmark Medians (`--warm-up-time 1 --measurement-time 2 --sample-size 20`)

```bash
cargo bench --bench cache_and_index -- --warm-up-time 1 --measurement-time 2 --sample-size 20
```

| Benchmark | Flat / Baseline Median | HNSW / Optimized Median | Notes |
| --- | ---: | ---: | --- |
| `index_search_384d` (`2,000` vecs, top-10) | 169.71 µs | **110.57 µs** | 1.5× faster |
| `index_search_384d` (`10,000` vecs, top-10) | 2.0786 ms | **221.70 µs** | 9.4× faster |
| `index_search_768d` (`5,000` vecs, top-10) | 1.2317 ms | **403.48 µs** | 3.1× faster |
| `semantic_cache_384d` (`l1_exact_hit_1000`) | — | **572.27 ns** | Before embedding needed |
| `semantic_cache_384d` (`1,000` entries, L2) | **75.72 µs** | 102.96 µs | Flat wins `< 2,048` |
| `semantic_cache_384d` (`5,000` entries, L2) | 522.95 µs | **323.73 µs** | HNSW wins at scale |
| `semantic_cache_384d` (`l3_heuristic_guard_verify`) | — | **8.03 µs** | Per-candidate guard check |
| `binary_wal_384d` (`crc32_1mib`) | — | **3.41 ms** (`293.4 MiB/s`) | Table-driven IEEE CRC32 |
| `binary_wal_384d` (`append_buffered_single`) | — | **5.32 µs** | `SyncPolicy::None` |
| `binary_wal_384d` (`replay_1000_docs`) | — | **8.35 ms** | Full CRC verification |

### 3. Adversarial Semantic Cache FPR Evaluation (`60` pairs: `20` positive, `40` negative, `384d`)

```bash
cargo run --release -- eval
```

Tests true paraphrases against calibrated adversarial negation flips, antonym conflicts, numeric/ID/code-literal swaps, multi-tenant/model/prompt scope mismatches, and topical near-misses:

| Threshold | Raw Prec | Raw Rec | Raw FPR | Guard+Scope Prec | Guard+Scope Rec | Guard+Scope FPR | Guard Blocks | Avg Lookup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.85` | 38.5% | 100.0% | 80.0% | **100.0%** | 95.0% | **0.0%** | 25 | 5.69 µs |
| `0.88` | 38.5% | 100.0% | 80.0% | **100.0%** | 95.0% | **0.0%** | 25 | 5.40 µs |
| `0.90` | 38.5% | 100.0% | 80.0% | **100.0%** | 95.0% | **0.0%** | 25 | 5.58 µs |
| `0.92` | 36.0% | 90.0% | 80.0% | **100.0%** | 90.0% | **0.0%** | 24 | 5.39 µs |
| `0.94` | 20.0% | 35.0% | 70.0% | **100.0%** | 35.0% | **0.0%** | 20 | 4.08 µs |
| `0.96` | 5.6% | 5.0% | 42.5% | **100.0%** | 5.0% | **0.0%** | 9 | 2.96 µs |

You can also evaluate your own real embeddings (e.g. from `fastembed`, OpenAI, or Ollama) via JSONL:

```bash
cargo run --release -- eval --dataset ./my_pairs.jsonl
```

Each line is one JSON object. All embeddings must have the same length:

```json
{"name": "cancel-negation", "category": "NegationFlip", "cached_scope": {"namespace": "docs", "model": "", "prompt_hash": "", "params": {}}, "cached_query": "cancel my plan", "cached_embedding": [0.9, 0.1, 0.2], "probe_scope": {"namespace": "docs", "model": "", "prompt_hash": "", "params": {}}, "probe_query": "do not cancel my plan", "probe_embedding": [0.89, 0.12, 0.2], "expected_hit": false}
```

`category` is one of `TrueParaphrase`, `NegationFlip`, `EntityOrNumberSwap`, `ScopeMismatch` or `TopicalNearMiss`. `expected_hit` says whether the cache should return the stored answer.

---

## Use It as a Library

Needs Rust 1.88 or newer. The crate is not on crates.io yet, so add it from GitHub. Turning off the default features leaves out `clap` and `serde_json`:

```toml
[dependencies]
micro-rag = { git = "https://github.com/tahaenasraoui-debug/micro-rag", default-features = false }
```

### 1. Standalone Semantic Cache (`SemanticCacheEngine`)

```rust
use micro_rag::cache::{CacheConfig, CacheScope, UsageMetadata};
use micro_rag::storage::WalOptions;
use micro_rag::{CacheOutcome, ComputeResult, SemanticCacheEngine};
use std::path::Path;
use std::time::Duration;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let config = CacheConfig::new(4096, 384, 0.92)
        .with_ttl(Duration::from_secs(3600));

    let mut cache = SemanticCacheEngine::new(
        config,
        Some(Path::new("semantic_cache.wal")),
        WalOptions::default(),
    )?;

    let scope = CacheScope::new("acme-prod")
        .with_model("gpt-4o-mini")
        .with_prompt_hash("support-v3");

    let query = "How do I cancel my annual subscription?";

    // Optional pre-embedding L1 exact check
    if let Some(hit) = cache.lookup_exact(&scope, query) {
        println!("L1 exact hit: {}", hit.completion);
        return Ok(());
    }

    let query_vec = vec![0.1_f32; 384]; // supply your embedding model output
    match cache.get_or_compute::<std::convert::Infallible, _>(
        &scope,
        query,
        &query_vec,
        || {
            Ok(ComputeResult::new("Open Billing -> Cancel Plan.")
                .with_tags(["billing", "faq"])
                .with_usage(UsageMetadata {
                    input_tokens: 220,
                    output_tokens: 48,
                    latency_ms: 450,
                    cost_micros: 190,
                }))
        },
    )? {
        CacheOutcome::Hit(hit) => println!("{:?} hit: {}", hit.layer, hit.completion),
        CacheOutcome::Computed { completion, .. } => println!("computed: {completion}"),
    }

    // Invalidate stale responses by tag or scope
    cache.invalidate_tag("billing")?;
    cache.compact()?;
    Ok(())
}
```

For multi-threaded servers, wrap `SemanticCacheEngine` in `ConcurrentSemanticCacheEngine` (or `SemanticCache` in `ConcurrentSemanticCache`), and `VectorIndex::search(&self)` / `search_filtered(&self)` natively support concurrent shared reads.

### 2. Embedded Vector Store + Auto-Invalidating Cache (`MicroRagEngine`)

```rust
use micro_rag::cache::{CacheConfig, CacheScope};
use micro_rag::hnsw::HnswConfig;
use micro_rag::index::{DocumentRecord, IndexType, SearchFilter};
use micro_rag::math::Metric;
use micro_rag::storage::WalOptions;
use micro_rag::{ComputeResult, MicroRagEngine, RagResponse};
use std::collections::BTreeMap;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut engine = MicroRagEngine::new(
        4,
        Metric::Cosine,
        IndexType::Hnsw(HnswConfig::default()),
        CacheConfig::new(256, 4, 0.92),
        None,
        WalOptions::default(),
    )?;

    engine.ingest(DocumentRecord {
        id: "arch-01".into(),
        vector: vec![0.91, 0.22, 0.10, 0.05],
        text: "Use pacman -Syu to synchronize and update packages.".into(),
        metadata: BTreeMap::from([("distro".into(), "arch".into())]),
    })?;

    let scope = CacheScope::new("docs").with_model("local-llm");
    let filter = SearchFilter::Equals {
        key: "distro".into(),
        value: "arch".into(),
    };

    // Different `top_k` or `filter` automatically isolates the cache scope.
    // Returned context docs automatically tag the cached answer with `doc:<id>`,
    // so subsequent `ingest` updates or `delete("arch-01")` invalidate it.
    match engine.query_with::<std::convert::Infallible, _>(
        &scope,
        "How do I update Arch Linux?",
        &[0.90, 0.25, 0.08, 0.04],
        3,
        &filter,
        |ctx| Ok(ComputeResult::new(format!("Answer from {}", ctx[0].id))),
    )? {
        RagResponse::CacheHit(hit) => println!("cache hit: {}", hit.completion),
        RagResponse::Retrieved { context, completion, .. } => {
            println!("retrieved {} docs -> {completion}", context.len());
        }
    }
    Ok(())
}
```

---

## Operational CLI

```bash
# End-to-end semantic cache, guard, scope isolation, doc invalidation & WAL repair demo
cargo run --release -- demo

# Clustered high-dimensional retrieval + cache benchmark
cargo run --release -- bench --num-vectors 10000 --dim 384 --top-k 10 --queries 200

# Adversarial FPR threshold sweep (built-in 60 pairs or custom JSONL)
cargo run --release -- eval
cargo run --release -- eval --dataset ./pairs.jsonl

# Binary WAL v2 operations
cargo run --release -- wal inspect ./semantic_cache.wal
cargo run --release -- wal repair ./semantic_cache.wal
cargo run --release -- wal compact ./semantic_cache.wal
```

There are no prebuilt binaries yet. To install the CLI from source:

```bash
cargo install --git https://github.com/tahaenasraoui-debug/micro-rag
```

---

## What You Do Not Get (Honest Boundaries)

- **No bundled embedding model or LLM:** You compute query/document embeddings (e.g. via `fastembed`, OpenAI, or Ollama) and supply your own generation callback.
- **No HTTP/gRPC server:** `micro-rag` is an embedded Rust library and local maintenance CLI.
- **Lexical heuristic guard:** `HeuristicSafetyGuard` catches negation parity flips, curated action/state antonyms, numeric/ID/version substitutions, and quoted literal mismatches in ~8 µs; subtle semantic paraphrases with differing surface digits can require a custom `CacheGuard` (such as a cross-encoder).
- **WAL v2 binary format:** Files use `MRAGWAL2` binary framing (v0.1.0 NDJSON WALs are not automatically migrated).
- **`studio/` directory:** `studio/` is a legacy standalone TypeScript/React web playground (using an in-browser JS approximation, not backed by the Rust crate) preserved for reference and excluded from GitHub language statistics via `.gitattributes`.

---

## Layout

```text
micro-rag/
├── .github/workflows/
│   ├── ci.yml                     # Ubuntu, Windows, macOS test/clippy/bench-compile + Studio
│   └── release.yml                # Multi-platform release builds + SHA256SUMS
├── benches/
│   └── cache_and_index.rs         # Criterion 384d/768d HNSW, Cache, and Binary WAL benchmarks
├── src/
│   ├── lib.rs                     # SemanticCacheEngine, ConcurrentSemanticCacheEngine, MicroRagEngine
│   ├── main.rs                    # Feature-gated CLI: demo, bench, eval, wal inspect/compact/repair
│   ├── math.rs                    # f64-validated norms & as_chunks::<8>() distance kernels
│   ├── hnsw.rs                    # Pure safe Rust HNSW graph (&self concurrent search)
│   ├── index.rs                   # Contiguous slabs, tombstones/compaction, SearchFilter
│   ├── cache.rs                   # L1 Exact -> L2 Scoped HNSW/Flat -> L3 Guard, TTL, tag invalidation
│   ├── storage.rs                 # Binary WAL v2 (MRAGWAL2), CRC32, lock, torn-tail recovery, atomic compact
│   └── eval.rs                    # Adversarial FPR & recall threshold-sweep harness
├── tests/
│   └── integration_and_props.rs   # proptest state-machine, exhaustive torn-tail byte fuzzing, concurrency
└── studio/                        # Legacy standalone TypeScript playground (linguist-vendored)
```

---

## Verification

```bash
cargo fmt --all -- --check
cargo check --no-default-features
cargo clippy --all-targets --all-features -- -D warnings
cargo test --all-targets --all-features
cargo test --release --all-targets --all-features
cargo bench --no-run
```

## License

MIT. Copyright (c) 2026 Mohamed Taha Enasraoui. See [LICENSE](LICENSE).
