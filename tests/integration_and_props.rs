use micro_rag::cache::{CacheConfig, CacheInsert, CacheScope, ManualClock, SemanticCache};
use micro_rag::eval::{builtin_adversarial_suite, run_threshold_sweep};
use micro_rag::hnsw::HnswConfig;
use micro_rag::index::{DocumentRecord, IndexType, SearchFilter, VectorIndex};
use micro_rag::math::{l2_normalize, Metric};
use micro_rag::storage::{RecoveryMode, StorageError, SyncPolicy, WalOptions, WalStorage};
use micro_rag::{CacheOutcome, ComputeResult, ConcurrentSemanticCacheEngine, SemanticCacheEngine};
use proptest::prelude::*;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

static PROP_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_wal(label: &str) -> std::path::PathBuf {
    let seq = PROP_SEQ.fetch_add(1, Ordering::Relaxed);
    let mut p = std::env::temp_dir();
    p.push(format!(
        "micro_rag_prop_{}_{}_{}.wal",
        label,
        std::process::id(),
        seq
    ));
    let _ = std::fs::remove_file(&p);
    let _ = std::fs::remove_file(format!("{}.lock", p.display()));
    p
}

fn cleanup_wal(path: &Path) {
    let _ = std::fs::remove_file(path);
    let _ = std::fs::remove_file(format!("{}.lock", path.display()));
}

fn det_vec(dim: usize, seed: u64) -> Vec<f32> {
    let mut s = if seed == 0 {
        0xCAFE_BABE_1234_5678
    } else {
        seed
    };
    let mut v = Vec::with_capacity(dim);
    for _ in 0..dim {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        let val = s.wrapping_mul(0x2545_F491_4F6C_DD1D);
        v.push(((val >> 40) as f32 / (1_u64 << 24) as f32) * 2.0 - 1.0);
    }
    let _ = l2_normalize(&mut v);
    v
}

#[derive(Debug, Clone)]
enum IndexOp {
    Upsert { id_slot: u8, seed: u64, ver: u16 },
    Delete { id_slot: u8 },
    Compact,
    ReopenAndReplay,
}

fn arb_index_op() -> impl Strategy<Value = IndexOp> {
    prop_oneof![
        4 => (0u8..16, 1u64..10_000, 0u16..1000).prop_map(|(id_slot, seed, ver)| IndexOp::Upsert {
            id_slot,
            seed,
            ver
        }),
        2 => (0u8..16).prop_map(|id_slot| IndexOp::Delete { id_slot }),
        1 => Just(IndexOp::Compact),
        1 => Just(IndexOp::ReopenAndReplay),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    #[test]
    fn prop_wal_index_state_machine_matches_reference_model(
        ops in prop::collection::vec(arb_index_op(), 1..40),
        use_hnsw in any::<bool>(),
    ) {
        let dim = 8;
        let path = temp_wal("idx_sm");
        let idx_type = if use_hnsw {
            IndexType::Hnsw(HnswConfig::default())
        } else {
            IndexType::Flat
        };

        let mut model: HashMap<String, DocumentRecord> = HashMap::new();
        let mut idx = VectorIndex::new(dim, Metric::Cosine, idx_type).unwrap();
        let mut wal = Some(
            WalStorage::open_with_options(
                &path,
                dim,
                Metric::Cosine,
                WalOptions {
                    sync_policy: SyncPolicy::None,
                    recovery_mode: RecoveryMode::TruncateTornTail,
                    force_unlock: false,
                },
            )
            .unwrap(),
        );

        for op in ops {
            match op {
                IndexOp::Upsert { id_slot, seed, ver } => {
                    let id = format!("id_{id_slot}");
                    let rec = DocumentRecord {
                        id: id.clone(),
                        vector: det_vec(dim, seed),
                        text: format!("text_v{ver}_{seed}"),
                        metadata: BTreeMap::from([("slot".into(), id_slot.to_string())]),
                    };
                    wal.as_mut().unwrap().append_upsert(&rec).unwrap();
                    idx.upsert(rec.clone()).unwrap();
                    model.insert(id, rec);
                }
                IndexOp::Delete { id_slot } => {
                    let id = format!("id_{id_slot}");
                    let deleted_model = model.remove(&id).is_some();
                    let deleted_idx = idx.delete(&id);
                    prop_assert_eq!(deleted_idx, deleted_model);
                    if deleted_idx {
                        wal.as_mut().unwrap().append_delete_doc(&id).unwrap();
                    }
                }
                IndexOp::Compact => {
                    idx.compact();
                    wal.as_mut().unwrap().compact(Some(&idx), None).unwrap();
                }
                IndexOp::ReopenAndReplay => {
                    drop(wal.take());
                    let mut replayed = VectorIndex::new(dim, Metric::Cosine, idx_type).unwrap();
                    let mut opened = WalStorage::open(&path, dim, Metric::Cosine).unwrap();
                    opened.replay_into(&mut replayed).unwrap();
                    prop_assert_eq!(replayed.len(), model.len());
                    for (k, expected_doc) in &model {
                        prop_assert_eq!(replayed.get(k), Some(expected_doc));
                    }
                    idx = replayed;
                    wal = Some(opened);
                }
            }
            prop_assert_eq!(idx.len(), model.len());
        }

        drop(wal.take());
        let mut final_idx = VectorIndex::new(dim, Metric::Cosine, idx_type).unwrap();
        let mut final_wal = WalStorage::open(&path, dim, Metric::Cosine).unwrap();
        final_wal.replay_into(&mut final_idx).unwrap();
        prop_assert_eq!(final_idx.len(), model.len());
        for (k, expected_doc) in &model {
            prop_assert_eq!(final_idx.get(k), Some(expected_doc));
        }
        drop(final_wal);
        cleanup_wal(&path);
    }
}

#[test]
fn test_wal_exhaustive_byte_boundary_torn_tail_recovery() {
    let dim = 8;
    let src_path = temp_wal("torn_src");
    let expected_docs: Vec<DocumentRecord> = (0..5)
        .map(|i| DocumentRecord {
            id: format!("doc-{i}"),
            vector: det_vec(dim, 500 + i as u64),
            text: format!("record payload number {i}"),
            metadata: BTreeMap::from([("idx".into(), i.to_string())]),
        })
        .collect();

    {
        let mut wal = WalStorage::open_with_options(
            &src_path,
            dim,
            Metric::Cosine,
            WalOptions {
                sync_policy: SyncPolicy::None,
                ..Default::default()
            },
        )
        .unwrap();
        for doc in &expected_docs {
            wal.append_upsert(doc).unwrap();
        }
    }

    let full_bytes = std::fs::read(&src_path).unwrap();
    cleanup_wal(&src_path);
    assert!(full_bytes.len() > 64);

    // Every truncation point from 16 (empty valid header) through full_bytes.len() must recover cleanly
    // to a valid prefix of `expected_docs` without panicking.
    let mut prev_recovered = 0usize;
    for cut in 16..=full_bytes.len() {
        let trial_path = temp_wal("torn_cut");
        std::fs::write(&trial_path, &full_bytes[..cut]).unwrap();

        let mut idx = VectorIndex::new(dim, Metric::Cosine, IndexType::Flat).unwrap();
        let mut wal = WalStorage::open(&trial_path, dim, Metric::Cosine).unwrap();
        let rep = wal.replay_into(&mut idx).unwrap();

        assert!(rep.frames_replayed >= prev_recovered);
        assert!(rep.frames_replayed <= expected_docs.len());
        prev_recovered = rep.frames_replayed;

        assert_eq!(idx.len(), rep.frames_replayed);
        for expected in expected_docs.iter().take(rep.frames_replayed) {
            assert_eq!(idx.get(&expected.id), Some(expected));
        }

        drop(wal);
        cleanup_wal(&trial_path);
    }
    assert_eq!(prev_recovered, expected_docs.len());

    // Mid-file payload byte flip must always return ChecksumMismatch
    let mid_path = temp_wal("mid_corrupt");
    let mut tampered = full_bytes.clone();
    tampered[26] ^= 0x55;
    std::fs::write(&mid_path, &tampered).unwrap();
    let mut idx = VectorIndex::new(dim, Metric::Cosine, IndexType::Flat).unwrap();
    let mut wal = WalStorage::open(&mid_path, dim, Metric::Cosine).unwrap();
    let err = wal.replay_into(&mut idx).unwrap_err();
    assert!(matches!(err, StorageError::ChecksumMismatch { .. }));
    drop(wal);
    cleanup_wal(&mid_path);
}

#[derive(Debug, Clone)]
enum CachePropOp {
    Insert {
        ns: u8,
        q_idx: u16,
        tag_idx: u8,
        ttl_secs: u64,
    },
    Lookup {
        ns: u8,
        q_idx: u16,
    },
    InvalidateTag {
        tag_idx: u8,
    },
    InvalidateScope {
        ns: u8,
    },
    AdvanceSecs {
        secs: u64,
    },
}

fn arb_cache_op() -> impl Strategy<Value = CachePropOp> {
    prop_oneof![
        4 => (0u8..3, 0u16..30, 0u8..4, 10u64..120).prop_map(|(ns, q_idx, tag_idx, ttl_secs)| {
            CachePropOp::Insert { ns, q_idx, tag_idx, ttl_secs }
        }),
        4 => (0u8..3, 0u16..30).prop_map(|(ns, q_idx)| CachePropOp::Lookup { ns, q_idx }),
        1 => (0u8..4).prop_map(|tag_idx| CachePropOp::InvalidateTag { tag_idx }),
        1 => (0u8..3).prop_map(|ns| CachePropOp::InvalidateScope { ns }),
        1 => (1u64..90).prop_map(|secs| CachePropOp::AdvanceSecs { secs }),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(40))]

    #[test]
    fn prop_semantic_cache_invariants(
        ops in prop::collection::vec(arb_cache_op(), 1..60),
        capacity in 2usize..12,
    ) {
        let dim = 8;
        let clock = Arc::new(ManualClock::new(10_000));
        let mut cache = SemanticCache::new(CacheConfig::new(capacity, dim, 0.94))
            .unwrap()
            .with_clock(clock.clone());

        let mut active_tags_per_entry: HashMap<u64, String> = HashMap::new();
        let mut invalidated_tags: HashSet<String> = HashSet::new();

        for op in ops {
            match op {
                CachePropOp::Insert { ns, q_idx, tag_idx, ttl_secs } => {
                    let scope = CacheScope::new(format!("ns_{ns}"));
                    let tag = format!("tag_{tag_idx}");
                    let q = format!("topic_{q_idx}");
                    let v = det_vec(dim, 10_000 + q_idx as u64);
                    let id = cache
                        .insert(
                            CacheInsert::new(scope, q, v, format!("ans_{ns}_{q_idx}"))
                                .with_tags([tag.clone()])
                                .with_ttl(Duration::from_secs(ttl_secs)),
                        )
                        .unwrap();
                    invalidated_tags.remove(&tag);
                    active_tags_per_entry.insert(id, tag);
                }
                CachePropOp::Lookup { ns, q_idx } => {
                    let scope = CacheScope::new(format!("ns_{ns}"));
                    let q = format!("probe_{q_idx}");
                    let v = det_vec(dim, 10_000 + q_idx as u64);
                    let res = cache.lookup(&scope, &q, &v).unwrap();
                    if let Some(hit) = res.hit {
                        // Must belong to same namespace prefix and never come from an invalidated tag
                        let expected_prefix = format!("ans_{ns}_");
                        prop_assert!(hit.completion.starts_with(&expected_prefix));
                        for t in &hit.tags {
                            prop_assert!(!invalidated_tags.contains(t));
                        }
                    }
                }
                CachePropOp::InvalidateTag { tag_idx } => {
                    let tag = format!("tag_{tag_idx}");
                    cache.invalidate_tag(&tag);
                    invalidated_tags.insert(tag);
                }
                CachePropOp::InvalidateScope { ns } => {
                    let scope = CacheScope::new(format!("ns_{ns}"));
                    cache.invalidate_scope(&scope);
                }
                CachePropOp::AdvanceSecs { secs } => {
                    clock.advance(Duration::from_secs(secs));
                }
            }
            prop_assert!(cache.len() <= capacity);
            let hr = cache.stats().hit_rate();
            prop_assert!((0.0..=1.0).contains(&hr));
        }
    }
}

#[test]
fn test_hnsw_clustered_384d_recall_and_selective_filtered_search() {
    let num_vectors = 2_000;
    let dim = 384;
    let clusters = 32;
    let k = 10;

    let centroids: Vec<Vec<f32>> = (0..clusters)
        .map(|i| det_vec(dim, 1_000 + i as u64))
        .collect();

    let mut flat = VectorIndex::new(dim, Metric::Cosine, IndexType::Flat).unwrap();
    let mut hnsw =
        VectorIndex::new(dim, Metric::Cosine, IndexType::Hnsw(HnswConfig::default())).unwrap();

    let mut noise_seed = 7777_u64;
    let mut next_noise = || {
        noise_seed ^= noise_seed >> 12;
        noise_seed ^= noise_seed << 25;
        noise_seed ^= noise_seed >> 27;
        let val = noise_seed.wrapping_mul(0x2545_F491_4F6C_DD1D);
        ((val >> 40) as f32 / (1_u64 << 24) as f32) * 2.0 - 1.0
    };

    for i in 0..num_vectors {
        let c = &centroids[i % clusters];
        let mut vec: Vec<f32> = c.iter().map(|&x| x + 0.18 * next_noise()).collect();
        l2_normalize(&mut vec).unwrap();
        let tier = if i % 20 == 0 { "vip" } else { "std" };
        let doc = DocumentRecord {
            id: format!("doc_{i}"),
            vector: vec,
            text: format!("doc {i}"),
            metadata: BTreeMap::from([("tier".into(), tier.into())]),
        };
        flat.upsert(doc.clone()).unwrap();
        hnsw.upsert(doc).unwrap();
    }

    let mut recall_sum = 0.0_f64;
    let queries = 40;
    for q_idx in 0..queries {
        let c = &centroids[q_idx % clusters];
        let mut q: Vec<f32> = c.iter().map(|&x| x + 0.16 * next_noise()).collect();
        l2_normalize(&mut q).unwrap();

        let flat_ids: HashSet<String> = flat
            .search(&q, k)
            .unwrap()
            .into_iter()
            .map(|r| r.id)
            .collect();
        let hnsw_ids: HashSet<String> = hnsw
            .search(&q, k)
            .unwrap()
            .into_iter()
            .map(|r| r.id)
            .collect();
        recall_sum += flat_ids.intersection(&hnsw_ids).count() as f64 / k as f64;
    }
    let avg_recall = recall_sum / queries as f64;
    assert!(
        avg_recall >= 0.95,
        "expected HNSW Recall@10 >= 0.95 on clustered 384d, got {avg_recall:.3}"
    );

    // 5% selectivity filter must still return full k = 10 matching results
    let filter = SearchFilter::Equals {
        key: "tier".into(),
        value: "vip".into(),
    };
    let filtered = hnsw.search_filtered(&centroids[0], k, &filter).unwrap();
    assert_eq!(filtered.len(), k);
    for item in filtered {
        assert_eq!(item.metadata.get("tier").map(String::as_str), Some("vip"));
    }
}

#[test]
fn test_concurrent_reads_on_index_and_semantic_cache_engine() {
    let dim = 128;
    let mut idx =
        VectorIndex::new(dim, Metric::Cosine, IndexType::Hnsw(HnswConfig::default())).unwrap();
    for i in 0..500 {
        idx.upsert(DocumentRecord {
            id: format!("d_{i}"),
            vector: det_vec(dim, 2_000 + i as u64),
            text: format!("doc {i}"),
            metadata: BTreeMap::new(),
        })
        .unwrap();
    }
    let shared_idx = Arc::new(idx);

    let sc = Arc::new(ConcurrentSemanticCacheEngine::new(
        SemanticCacheEngine::new(
            CacheConfig::new(128, dim, 0.92),
            None,
            WalOptions::default(),
        )
        .unwrap(),
    ));

    let mut handles = Vec::new();
    for tid in 0..8 {
        let idx_ref = Arc::clone(&shared_idx);
        let sc_ref = Arc::clone(&sc);
        handles.push(thread::spawn(move || {
            let scope = CacheScope::new(format!("tenant_{}", tid % 2));
            for step in 0..25 {
                let q = det_vec(dim, 2_000 + ((step + tid) % 50) as u64);
                let hits = idx_ref.search(&q, 5).unwrap();
                assert_eq!(hits.len(), 5);

                let out = sc_ref
                    .get_or_compute::<std::convert::Infallible, _>(
                        &scope,
                        &format!("question_{}", (step + tid) % 10),
                        &q,
                        || Ok(ComputeResult::new(format!("answer_{step}")).with_tags(["conc"])),
                    )
                    .unwrap();
                match out {
                    CacheOutcome::Hit(_) | CacheOutcome::Computed { .. } => {}
                }
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    let stats = sc.stats();
    assert!(stats.total_lookups >= 200);
}

#[test]
fn test_eval_suite_regression_threshold_sweep() {
    let suite = builtin_adversarial_suite(384);
    let report = run_threshold_sweep(&suite, 384, &[0.90, 0.92]).unwrap();
    let r90 = &report.rows[0];
    assert!(r90.raw.fpr > 0.50);
    assert!(r90.guarded_scoped.fpr < 0.05);
    assert!(r90.guarded_scoped.recall >= 0.90);
}
