import assert from "node:assert/strict";
import test from "node:test";
import { SemanticCache } from "./cache.ts";
import { Engine } from "./engine.ts";
import { VectorIndex } from "./index.ts";
import { cosineSimilarity, dotProduct, l2Normalize, squaredEuclidean, VectorError } from "./math.ts";
import { runScriptedDemo } from "./scripted.ts";
import { corruptFrame, crc32Ieee, frameFromRecord, verifyFrame } from "./wal.ts";

test("math kernels handle dot, cosine, L2, and zero-magnitude rejection", () => {
  assert.equal(dotProduct([1, 2, 3, 4, 5], [2, 0, 1, 0, 1]), 10);
  assert.equal(squaredEuclidean([0, 0], [3, 4]), 25);
  assert.ok(Math.abs(cosineSimilarity([1, 0, 0], [1, 0, 0]) - 1) < 1e-9);
  assert.ok(Math.abs(cosineSimilarity([1, 0, 0], [0, 1, 0])) < 1e-9);
  const norm = [3, 4];
  l2Normalize(norm);
  assert.ok(Math.abs(norm[0] - 0.6) < 1e-9 && Math.abs(norm[1] - 0.8) < 1e-9);
  assert.throws(() => cosineSimilarity([0, 0, 0], [1, 0, 0]), VectorError);
  assert.throws(() => dotProduct([1, 2], [1]), VectorError);
});

test("VectorIndex KD-tree matches flat scan on exact top-k recall", () => {
  const flat = new VectorIndex(3, "flat");
  const kd = new VectorIndex(3, "kdtree");
  const docs = [
    { id: "a", vector: [1, 0.1, 0], text: "alpha", metadata: { domain: "d1" } },
    { id: "b", vector: [0.1, 1, 0], text: "beta", metadata: { domain: "d2" } },
    { id: "c", vector: [0, 0.2, 1], text: "gamma", metadata: { domain: "d3" } },
    { id: "d", vector: [0.9, 0.3, 0.1], text: "delta", metadata: { domain: "d1" } },
  ];
  for (const doc of docs) {
    flat.upsert(doc);
    kd.upsert(doc);
  }
  kd.rebuildIndex();
  const query = [0.95, 0.2, 0.05];
  const rFlat = flat.search(query, 2);
  const rKd = kd.search(query, 2);
  assert.deepEqual(
    rKd.hits.map((h) => h.id),
    rFlat.hits.map((h) => h.id),
  );
  assert.equal(rFlat.hits[0]?.id, "a");
});

test("SemanticCache evicts LRU entries and triggers semantic paraphrase hits", () => {
  const cache = new SemanticCache(2, 3, 0.9);
  cache.put("q1", [1, 0, 0], "a1");
  cache.put("q2", [0, 1, 0], "a2");
  // Touch q1 so q2 becomes LRU, then insert q3 to evict q2
  const hit = cache.get([0.99, 0.05, 0]);
  assert.equal(hit.hit?.matchedQuery, "q1");
  cache.put("q3", [0, 0, 1], "a3");
  assert.equal(cache.get([0, 1, 0]).hit, null);
  assert.equal(cache.get([0, 0, 1]).hit?.matchedQuery, "q3");
});

test("WAL frames verify IEEE CRC32 integrity and detect corruption", () => {
  const frame = frameFromRecord(1, {
    id: "doc-1",
    vector: [0.5, 0.5],
    text: "wal test",
    metadata: { domain: "storage" },
  });
  assert.equal(verifyFrame(frame).ok, true);
  const corrupted = corruptFrame(frame);
  assert.equal(verifyFrame(corrupted).ok, false);
  assert.equal(crc32Ieee(new TextEncoder().encode("123456789")), 0xcbf43926);
});

test("Engine executes cold search, paraphrase cache hit, and WAL replay/compaction", () => {
  const engine = Engine.boot();
  const initialDocs = engine.snapshot().docs.length;
  assert.ok(initialDocs > 0);

  engine.query("How do seccomp filters isolate processes on Linux?", null);
  const firstSnap = engine.snapshot();
  assert.equal(firstSnap.trace?.outcome, "miss");
  assert.equal(firstSnap.lookups, 1);

  engine.query("How do seccomp filters isolate processes on Linux?", null);
  const secondSnap = engine.snapshot();
  assert.equal(secondSnap.trace?.outcome, "hit");
  assert.equal(secondSnap.cacheHits, 1);

  engine.addNote("Rust forbids unsafe code with #![forbid(unsafe_code)].");
  assert.equal(engine.snapshot().docs.length, initialDocs + 1);

  engine.corruptLast();
  engine.replay();
  assert.ok(engine.snapshot().replayError !== null);

  engine.compact();
  assert.equal(engine.snapshot().replayError, null);
});

test("runScriptedDemo reproduces 3-step miss then semantic cache hit", () => {
  const lines = runScriptedDemo(0.92);
  assert.equal(lines.length, 4);
  assert.equal(lines[2]?.kind, "miss");
  assert.equal(lines[3]?.kind, "hit");
});
