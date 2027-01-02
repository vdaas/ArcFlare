import assert from "node:assert/strict";
import test from "node:test";
import { Filter, Metric, Quantization, initArcFlare } from "../dist/index.js";

function makeVectors(n, dim, seed = 1337) {
  let s = seed >>> 0;
  const rand = () => {
    s = (Math.imul(1664525, s) + 1013904223) >>> 0;
    return s / 0xffffffff;
  };
  const out = new Float32Array(n * dim);
  for (let i = 0; i < out.length; i++) out[i] = rand() * 2 - 1;
  return out;
}

function makeBinary(n, dimBits, seed = 42) {
  let s = seed >>> 0;
  const rowBytes = dimBits >> 3;
  const out = new Uint8Array(n * rowBytes);
  for (let i = 0; i < out.length; i++) {
    s = (Math.imul(1664525, s) + 1013904223) >>> 0;
    out[i] = (s >>> 24) & 0xff;
  }
  return out;
}

const af = await initArcFlare();

test("runtime reports SIMD128 enabled and single-threaded mode", () => {
  assert.equal(af.hasSimd128, true);
  assert.equal(af.hasPthreads, false);
});

test("dense L2 build, search, searchBatch across quantizations", () => {
  const n = 256;
  const dim = 32;
  const data = makeVectors(n, dim, 101);
  for (const quant of [Quantization.Auto, Quantization.Sq4u, Quantization.PerDimSq8, Quantization.Fp16]) {
    const idx = new af.Index({ dimension: dim, metric: Metric.L2, m: 16, efConstruction: 100, quantization: quant });
    try {
      idx.build(data);
      assert.equal(idx.size, n);
      const q = data.subarray(5 * dim, 6 * dim);
      const hits = idx.search(q, { k: 5, ef: 64 });
      assert.equal(hits.length, 5);
      assert.equal(hits[0].id, 5);
      assert.ok(hits[0].distance < 1e-2);

      const batch = idx.searchBatch(data.subarray(0, 4 * dim), 4, { k: 3, ef: 64 });
      assert.equal(batch.length, 4);
      for (let i = 0; i < 4; i++) {
        assert.equal(batch[i][0].id, i);
      }
    } finally {
      idx.close();
    }
  }
});

test("cosine and inner product metrics work accurately", () => {
  const n = 200;
  const dim = 24;
  const data = makeVectors(n, dim, 202);
  for (const metric of [Metric.Cosine, Metric.InnerProduct]) {
    const idx = new af.Index({ dimension: dim, metric, m: 16, efConstruction: 100 });
    try {
      idx.build(data);
      assert.equal(idx.size, n);
      const q = data.subarray(7 * dim, 8 * dim);
      const hits = idx.search(q, { k: 5, ef: 64 });
      assert.equal(hits.length, 5);
      assert.equal(hits[0].id, 7);
    } finally {
      idx.close();
    }
  }
});

test("binary Hamming build, insert, update, remove, search", () => {
  const n = 128;
  const dimBits = 128;
  const rowBytes = dimBits >> 3;
  const data = makeBinary(n, dimBits, 303);
  const idx = new af.Index({ dimension: dimBits, metric: Metric.Hamming, m: 16, efConstruction: 100 });
  try {
    idx.buildBinary(data);
    assert.equal(idx.size, n);
    const q = data.subarray(11 * rowBytes, 12 * rowBytes);
    const hits = idx.searchBinary(q, { k: 4, ef: 64 });
    assert.equal(hits.length, 4);
    assert.equal(hits[0].id, 11);
    assert.equal(hits[0].distance, 0);

    const extra = makeBinary(1, dimBits, 999);
    const newId = idx.insertBinary(extra);
    assert.equal(idx.size, n + 1);
    const h2 = idx.searchBinary(extra, { k: 1, ef: 64 });
    assert.equal(h2[0].id, newId);
    assert.equal(h2[0].distance, 0);

    const repl = makeBinary(1, dimBits, 1000);
    idx.updateBinary(newId, repl);
    const h3 = idx.searchBinary(repl, { k: 1, ef: 64 });
    assert.equal(h3[0].id, newId);

    idx.remove(newId);
    const batch = idx.searchBinaryBatch(data.subarray(0, 3 * rowBytes), 3, { k: 2, ef: 64 });
    assert.equal(batch.length, 3);
    assert.equal(batch[0][0].id, 0);
  } finally {
    idx.close();
  }
});

test("dynamic insert, insertBatch, update, remove, flush, rebalance", () => {
  const dim = 16;
  const n = 64;
  const data = makeVectors(n, dim, 404);
  const idx = new af.Index({ dimension: dim, metric: Metric.L2, m: 12, efConstruction: 80 });
  try {
    idx.build(data);
    const extra = makeVectors(1, dim, 405);
    const id = idx.insert(extra);
    assert.equal(idx.size, n + 1);
    const hits = idx.search(extra, { k: 1, ef: 64 });
    assert.equal(hits[0].id, id);

    idx.insertBatch(makeVectors(4, dim, 406));
    assert.equal(idx.size, n + 5);

    const repl = makeVectors(1, dim, 407);
    idx.update(id, repl);
    assert.equal(idx.search(repl, { k: 1, ef: 64 })[0].id, id);

    idx.remove(id);
    assert.ok(!idx.search(repl, { k: 5, ef: 64 }).some((r) => r.id === id));

    idx.flush();
    idx.rebalance(12, 80);
    assert.equal(idx.search(data.subarray(0, dim), { k: 1, ef: 64 })[0].id, 0);
  } finally {
    idx.close();
  }
});

test("metadata attributes, declarative Filter AST, and BitsetFilter", () => {
  const dim = 16;
  const n = 100;
  const data = makeVectors(n, dim, 505);
  const idx = new af.Index({ dimension: dim, metric: Metric.L2, m: 16, efConstruction: 100 });
  try {
    idx.build(data);
    for (let i = 0; i < n; i++) {
      idx.setAttrs(i, {
        cat: i % 2 === 0 ? "even" : "odd",
        score: i * 10,
        weight: i + 0.5,
      });
    }
    const f = Filter.eq("cat", "even")
      .and(Filter.between("score", 200, 400))
      .and(Filter.ne("score", 300));
    const hits = idx.search(data.subarray(0, dim), { k: 10, ef: 64, filter: f });
    assert.ok(hits.length > 0);
    for (const h of hits) {
      assert.equal(h.id % 2, 0);
      assert.ok(h.id >= 20 && h.id <= 40 && h.id !== 30);
    }

    const fIn = Filter.in("cat", ["odd"]).and(Filter.gt("weight", 90.0));
    const hitsIn = idx.search(data.subarray(0, dim), { k: 5, ef: 64, filter: fIn });
    assert.ok(hitsIn.length > 0);
    for (const h of hitsIn) {
      assert.equal(h.id % 2, 1);
      assert.ok(h.id >= 90);
    }

    const words = new BigUint64Array(Math.ceil(n / 64));
    words[0] = (1n << 3n) | (1n << 7n) | (1n << 9n);
    const bitHits = idx.search(data.subarray(0, dim), { k: 5, ef: 64, bitset: { words, nBits: n } });
    assert.equal(bitHits.length, 3);
    for (const h of bitHits) assert.ok([3, 7, 9].includes(h.id));

    const invHits = idx.search(data.subarray(0, dim), { k: 5, ef: 64, bitset: { words, nBits: n, invert: true } });
    assert.ok(invHits.every((h) => ![3, 7, 9].includes(h.id)));

    idx.removeAttrs(20);
    const afterRemove = idx.search(data.subarray(20 * dim, 21 * dim), {
      k: 5,
      ef: 64,
      filter: Filter.eq("cat", "even").and(Filter.between("score", 200, 220)),
    });
    assert.ok(afterRemove.every((h) => h.id !== 20));
  } finally {
    idx.close();
  }
});

test("SetIndex Jaccard build and search", () => {
  const sIdx = new af.SetIndex({ R: 16, nnK: 10, sigBits: 64, nLandmark: 16, seed: 7 });
  try {
    const sets = [
      [1, 2, 3, 4],
      [1, 2, 3, 5],
      [10, 11, 12, 13],
      [10, 11, 12, 14],
      [20, 21, 22, 23],
      [20, 21, 22, 24],
    ];
    const offsets = new BigUint64Array(sets.length + 1);
    const flat = [];
    for (let i = 0; i < sets.length; i++) {
      offsets[i] = BigInt(flat.length);
      flat.push(...sets[i]);
    }
    offsets[sets.length] = BigInt(flat.length);
    sIdx.build(offsets, new Uint32Array(flat), 1);
    assert.equal(sIdx.size, sets.length);
    const hits = sIdx.search(new Uint32Array([10, 11, 12, 13]), 2, 16, 16, 2);
    assert.equal(hits.length, 2);
    assert.equal(hits[0].id, 2);
  } finally {
    sIdx.close();
  }
});

test("in-memory saveToBytes / fromBytes round-trip", () => {
  const dim = 16;
  const n = 64;
  const data = makeVectors(n, dim, 606);
  const idx = new af.Index({ dimension: dim, metric: Metric.L2, m: 12, efConstruction: 80 });
  idx.build(data);
  idx.setAttrString(4, "tag", "persisted");
  const snapshot = idx.saveToBytes();
  idx.close();
  assert.ok(snapshot.byteLength > 12);

  const restored = af.Index.fromBytes(snapshot);
  try {
    assert.equal(restored.size, n);
    assert.equal(restored.dimension, dim);
    const q = data.subarray(4 * dim, 5 * dim);
    assert.equal(restored.search(q, { k: 3, ef: 64 })[0].id, 4);
    const fh = restored.search(q, { k: 3, ef: 64, filter: Filter.eq("tag", "persisted") });
    assert.equal(fh.length, 1);
    assert.equal(fh[0].id, 4);
  } finally {
    restored.close();
  }
});

test("negative tests: invalid inputs, closed index, corrupted/traversal archives", () => {
  assert.throws(() => new af.Index({ dimension: 0 }), RangeError);
  assert.throws(() => new af.Index({ dimension: 10, metric: Metric.Hamming }), RangeError);

  const idx = new af.Index({ dimension: 8, metric: Metric.L2 });
  assert.throws(() => idx.build(new Float32Array(7)), RangeError);
  assert.throws(() => idx.search(new Float32Array(4)), RangeError);
  idx.close();
  assert.throws(() => idx.search(new Float32Array(8)), /closed/);

  assert.throws(() => af.Index.fromBytes(new Uint8Array(0)), RangeError);
  assert.throws(() => af.Index.fromBytes(new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])), /magic/);

  // Path traversal archive: "AFWM0001" + count=1 + name_len=9 + "../escape" + data_len=1 + byte
  const magic = new TextEncoder().encode("AFWM0001");
  const badName = new TextEncoder().encode("../escape");
  const buf = new Uint8Array(8 + 4 + 4 + badName.length + 8 + 1);
  const dv = new DataView(buf.buffer);
  buf.set(magic, 0);
  dv.setUint32(8, 1, true);
  dv.setUint32(12, badName.length, true);
  buf.set(badName, 16);
  dv.setBigUint64(16 + badName.length, 1n, true);
  buf[buf.length - 1] = 0x41;
  assert.throws(() => af.Index.fromBytes(buf), /unsafe|invalid/);

  // Duplicate archive entry rejection
  const dupName = new TextEncoder().encode("dup.bin");
  const entryLen = 4 + dupName.length + 8 + 1;
  const dupBuf = new Uint8Array(8 + 4 + entryLen * 2);
  const dupDv = new DataView(dupBuf.buffer);
  dupBuf.set(magic, 0);
  dupDv.setUint32(8, 2, true);
  let off = 12;
  for (let i = 0; i < 2; i++) {
    dupDv.setUint32(off, dupName.length, true);
    off += 4;
    dupBuf.set(dupName, off);
    off += dupName.length;
    dupDv.setBigUint64(off, 1n, true);
    off += 8;
    dupBuf[off++] = 0x42;
  }
  assert.throws(() => af.Index.fromBytes(dupBuf), /duplicate/);

  // SetIndex empty sets and invalid offsets
  const sIdx = new af.SetIndex({ R: 16, nnK: 10, sigBits: 64, nLandmark: 16, seed: 7 });
  try {
    sIdx.build(new BigUint64Array([0n, 0n]), new Uint32Array(0), 1);
    assert.throws(() => sIdx.build(new BigUint64Array([1n, 1n]), new Uint32Array(0), 1), RangeError);
    assert.throws(() => sIdx.build(new BigUint64Array([0n, 2n, 1n]), new Uint32Array([1, 2]), 1), RangeError);
    assert.throws(() => sIdx.build(new BigUint64Array([0n, 3n]), new Uint32Array([1, 2]), 1), RangeError);
  } finally {
    sIdx.close();
  }

  // buildOod learn / learnNbrs dimension and length mismatches
  const oodIdx = new af.Index({ dimension: 8, metric: Metric.L2 });
  try {
    assert.throws(
      () => oodIdx.buildOod(new Float32Array(8), new Float32Array(7), new Int32Array(0), 1),
      RangeError,
    );
    assert.throws(
      () => oodIdx.buildOod(new Float32Array(8), new Float32Array(8), new Int32Array(1), 2),
      RangeError,
    );
    assert.throws(
      () => oodIdx.buildOod(new Float32Array(8), new Float32Array(8), new Int32Array(0), -1),
      RangeError,
    );
  } finally {
    oodIdx.close();
  }

  // bitset nBits validation (no fail-open fallback), searchBatch nq integer check, safe-int attr routing
  const vIdx = new af.Index({ dimension: 8, metric: Metric.L2 });
  try {
    vIdx.build(makeVectors(16, 8, 707));
    const q = new Float32Array(8);
    const words = new BigUint64Array(1);
    words[0] = 1n;
    assert.throws(() => vIdx.search(q, { k: 1, bitset: { words, nBits: 0 } }), RangeError);
    assert.throws(() => vIdx.search(q, { k: 1, bitset: { words, nBits: -1 } }), RangeError);
    assert.throws(() => vIdx.search(q, { k: 1, bitset: { words, nBits: 65 } }), RangeError);
    assert.throws(() => vIdx.searchBatch(new Float32Array(16), 1.5, { k: 1 }), RangeError);
    vIdx.setAttr(0, "huge", 1e25);
    const hugeHits = vIdx.search(q, { k: 5, ef: 32, filter: Filter.eq("huge", 1e25) });
    assert.equal(hugeHits.length, 1);
    assert.equal(hugeHits[0].id, 0);
  } finally {
    vIdx.close();
  }
});
