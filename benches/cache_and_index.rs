use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use micro_rag::cache::{
    CacheConfig, CacheGuard, CacheIndexBackend, CacheInsert, CacheScope, HeuristicSafetyGuard,
    SemanticCache,
};
use micro_rag::hnsw::HnswConfig;
use micro_rag::index::{DocumentRecord, IndexType, VectorIndex};
use micro_rag::math::{l2_normalize, Metric};
use micro_rag::storage::{crc32_ieee, SyncPolicy, WalOptions, WalStorage};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

static BENCH_SEQ: AtomicU64 = AtomicU64::new(0);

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

    fn next_f32(&mut self) -> f32 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        let val = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
        ((val >> 40) as f32 / (1_u64 << 24) as f32) * 2.0 - 1.0
    }

    fn next_unit_vec(&mut self, dim: usize) -> Vec<f32> {
        let mut v: Vec<f32> = (0..dim).map(|_| self.next_f32()).collect();
        let _ = l2_normalize(&mut v);
        v
    }
}

fn clustered_data(
    num_vectors: usize,
    dim: usize,
    clusters: usize,
    seed: u64,
) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let mut rng = XorShift64::new(seed);
    let centroids: Vec<Vec<f32>> = (0..clusters.max(1))
        .map(|_| rng.next_unit_vec(dim))
        .collect();
    let vectors: Vec<Vec<f32>> = (0..num_vectors)
        .map(|i| {
            let c = &centroids[i % centroids.len()];
            let mut v: Vec<f32> = c.iter().map(|&ci| ci + 0.18 * rng.next_f32()).collect();
            let _ = l2_normalize(&mut v);
            v
        })
        .collect();
    let queries: Vec<Vec<f32>> = (0..64)
        .map(|i| {
            let c = &centroids[i % centroids.len()];
            let mut q: Vec<f32> = c.iter().map(|&ci| ci + 0.16 * rng.next_f32()).collect();
            let _ = l2_normalize(&mut q);
            q
        })
        .collect();
    (vectors, queries)
}

fn bench_index_search_384d(c: &mut Criterion) {
    let mut group = c.benchmark_group("index_search_384d");
    for &n in &[2_000usize, 10_000usize] {
        let (vecs, queries) = clustered_data(n, 384, 64, 42 + n as u64);
        let mut flat = VectorIndex::new(384, Metric::Cosine, IndexType::Flat).unwrap();
        let mut hnsw =
            VectorIndex::new(384, Metric::Cosine, IndexType::Hnsw(HnswConfig::default())).unwrap();

        for (i, v) in vecs.into_iter().enumerate() {
            let doc = DocumentRecord {
                id: format!("d_{i}"),
                vector: v,
                text: String::new(),
                metadata: BTreeMap::new(),
            };
            flat.upsert(doc.clone()).unwrap();
            hnsw.upsert(doc).unwrap();
        }

        let mut qi = 0usize;
        group.bench_with_input(BenchmarkId::new("flat", n), &n, |b, _| {
            b.iter(|| {
                let q = &queries[qi % queries.len()];
                qi = qi.wrapping_add(1);
                black_box(flat.search(black_box(q), 10).unwrap())
            })
        });

        let mut qi_h = 0usize;
        group.bench_with_input(BenchmarkId::new("hnsw", n), &n, |b, _| {
            b.iter(|| {
                let q = &queries[qi_h % queries.len()];
                qi_h = qi_h.wrapping_add(1);
                black_box(hnsw.search(black_box(q), 10).unwrap())
            })
        });
    }
    group.finish();
}

fn bench_index_search_768d(c: &mut Criterion) {
    let mut group = c.benchmark_group("index_search_768d");
    let n = 5_000usize;
    let (vecs, queries) = clustered_data(n, 768, 64, 768);
    let mut flat = VectorIndex::new(768, Metric::Cosine, IndexType::Flat).unwrap();
    let mut hnsw =
        VectorIndex::new(768, Metric::Cosine, IndexType::Hnsw(HnswConfig::default())).unwrap();

    for (i, v) in vecs.into_iter().enumerate() {
        let doc = DocumentRecord {
            id: format!("d_{i}"),
            vector: v,
            text: String::new(),
            metadata: BTreeMap::new(),
        };
        flat.upsert(doc.clone()).unwrap();
        hnsw.upsert(doc).unwrap();
    }

    let mut qi = 0usize;
    group.bench_function("flat_5000", |b| {
        b.iter(|| {
            let q = &queries[qi % queries.len()];
            qi = qi.wrapping_add(1);
            black_box(flat.search(black_box(q), 10).unwrap())
        })
    });

    let mut qi_h = 0usize;
    group.bench_function("hnsw_5000", |b| {
        b.iter(|| {
            let q = &queries[qi_h % queries.len()];
            qi_h = qi_h.wrapping_add(1);
            black_box(hnsw.search(black_box(q), 10).unwrap())
        })
    });
    group.finish();
}

fn bench_semantic_cache_384d(c: &mut Criterion) {
    let mut group = c.benchmark_group("semantic_cache_384d");
    let scope = CacheScope::new("bench");
    let guard = HeuristicSafetyGuard::default();

    for &n in &[1_000usize, 5_000usize] {
        let (vecs, _) = clustered_data(n, 384, 64, 100 + n as u64);
        let mut flat_cache = SemanticCache::new(
            CacheConfig::new(n + 16, 384, 0.92).with_backend(CacheIndexBackend::Flat),
        )
        .unwrap();
        let mut hnsw_cache = SemanticCache::new(
            CacheConfig::new(n + 16, 384, 0.92)
                .with_backend(CacheIndexBackend::Hnsw(HnswConfig::default())),
        )
        .unwrap();

        for (i, v) in vecs.iter().enumerate() {
            flat_cache
                .insert(CacheInsert::new(
                    scope.clone(),
                    format!("how do i configure option_{i} safely?"),
                    v.clone(),
                    "answer",
                ))
                .unwrap();
            hnsw_cache
                .insert(CacheInsert::new(
                    scope.clone(),
                    format!("how do i configure option_{i} safely?"),
                    v.clone(),
                    "answer",
                ))
                .unwrap();
        }

        if n == 1_000 {
            let mut idx = 0usize;
            group.bench_function("l1_exact_hit_1000", |b| {
                b.iter(|| {
                    let q = format!("how do i configure option_{} safely?", idx % n);
                    idx = idx.wrapping_add(1);
                    black_box(flat_cache.lookup_exact(&scope, black_box(&q)))
                })
            });
        }

        let mut rng = XorShift64::new(777);
        let probes: Vec<Vec<f32>> = (0..64)
            .map(|i| {
                let mut v: Vec<f32> = vecs[i % n]
                    .iter()
                    .map(|&x| x + 0.01 * rng.next_f32())
                    .collect();
                let _ = l2_normalize(&mut v);
                v
            })
            .collect();

        let mut qi_f = 0usize;
        group.bench_with_input(BenchmarkId::new("l2_flat", n), &n, |b, _| {
            b.iter(|| {
                let j = qi_f % probes.len();
                let p = &probes[j];
                let q = format!("paraphrase to safely tune option_{j}");
                qi_f = qi_f.wrapping_add(1);
                black_box(flat_cache.lookup(&scope, &q, black_box(p)).unwrap())
            })
        });

        let mut qi_h = 0usize;
        group.bench_with_input(BenchmarkId::new("l2_hnsw", n), &n, |b, _| {
            b.iter(|| {
                let j = qi_h % probes.len();
                let p = &probes[j];
                let q = format!("paraphrase to safely tune option_{j}");
                qi_h = qi_h.wrapping_add(1);
                black_box(hnsw_cache.lookup(&scope, &q, black_box(p)).unwrap())
            })
        });
    }

    group.bench_function("l3_heuristic_guard_verify", |b| {
        b.iter(|| {
            black_box(guard.verify(
                black_box("Where is shipment status for order #1234 in `prod`?"),
                black_box("Where is shipment status for order #5678 in `prod`?"),
                0.97,
            ))
        })
    });
    group.finish();
}

fn bench_binary_wal_384d(c: &mut Criterion) {
    let mut group = c.benchmark_group("binary_wal_384d");
    let crc_buf = vec![0xA5_u8; 1024 * 1024];
    group.throughput(Throughput::Bytes(crc_buf.len() as u64));
    group.bench_function("crc32_1mib", |b| {
        b.iter(|| black_box(crc32_ieee(black_box(&crc_buf))))
    });

    let (vecs, _) = clustered_data(1_000, 384, 32, 333);
    let docs: Vec<DocumentRecord> = vecs
        .into_iter()
        .enumerate()
        .map(|(i, v)| DocumentRecord {
            id: format!("wal_{i}"),
            vector: v,
            text: "Sample 384d passage stored in binary WAL v2.".into(),
            metadata: BTreeMap::from([("domain".into(), "bench".into())]),
        })
        .collect();

    group.bench_function("append_buffered_single", |b| {
        let seq = BENCH_SEQ.fetch_add(1, Ordering::Relaxed);
        let mut path = std::env::temp_dir();
        path.push(format!(
            "micro_rag_crit_app_{}_{}.wal",
            std::process::id(),
            seq
        ));
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(format!("{}.lock", path.display()));
        let mut wal = WalStorage::open_with_options(
            &path,
            384,
            Metric::Cosine,
            WalOptions {
                sync_policy: SyncPolicy::None,
                ..Default::default()
            },
        )
        .unwrap();
        let mut idx = 0usize;
        b.iter(|| {
            wal.append_upsert(&docs[idx % docs.len()]).unwrap();
            idx = idx.wrapping_add(1);
        });
        drop(wal);
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(format!("{}.lock", path.display()));
    });

    let seq = BENCH_SEQ.fetch_add(1, Ordering::Relaxed);
    let mut replay_path = std::env::temp_dir();
    replay_path.push(format!(
        "micro_rag_crit_rep_{}_{}.wal",
        std::process::id(),
        seq
    ));
    let _ = std::fs::remove_file(&replay_path);
    let _ = std::fs::remove_file(format!("{}.lock", replay_path.display()));
    {
        let mut wal = WalStorage::open_with_options(
            &replay_path,
            384,
            Metric::Cosine,
            WalOptions {
                sync_policy: SyncPolicy::None,
                ..Default::default()
            },
        )
        .unwrap();
        for doc in &docs {
            wal.append_upsert(doc).unwrap();
        }
        wal.sync().unwrap();
    }
    group.bench_function("replay_1000_docs", |b| {
        b.iter(|| {
            let mut idx = VectorIndex::new(384, Metric::Cosine, IndexType::Flat).unwrap();
            let mut wal = WalStorage::open(&replay_path, 384, Metric::Cosine).unwrap();
            let rep = wal.replay_into(&mut idx).unwrap();
            black_box(rep);
        })
    });
    let _ = std::fs::remove_file(&replay_path);
    let _ = std::fs::remove_file(format!("{}.lock", replay_path.display()));

    group.finish();
}

criterion_group!(
    benches,
    bench_index_search_384d,
    bench_index_search_768d,
    bench_semantic_cache_384d,
    bench_binary_wal_384d
);
criterion_main!(benches);
