import assert from "node:assert/strict";
import test from "node:test";
import { Metric, initArcFlareThreads } from "../dist/threads.js";

function makeVectors(n, dim, seed = 2027) {
  let s = seed >>> 0;
  const rand = () => {
    s = (Math.imul(1664525, s) + 1013904223) >>> 0;
    return s / 0xffffffff;
  };
  const out = new Float32Array(n * dim);
  for (let i = 0; i < out.length; i++) out[i] = rand() * 2 - 1;
  return out;
}

const af = await initArcFlareThreads();

test("pthreads runtime reports SIMD128 and pthreads enabled", () => {
  assert.equal(af.hasSimd128, true);
  assert.equal(af.hasPthreads, true);
});

test("pthreads build and parallel searchBatch produce exact self-matches", () => {
  const n = 256;
  const dim = 32;
  const data = makeVectors(n, dim, 777);
  const idx = new af.Index({
    dimension: dim,
    metric: Metric.L2,
    m: 16,
    efConstruction: 100,
    advanced: { nThreads: 2 },
  });
  try {
    idx.build(data);
    assert.equal(idx.size, n);
    const nq = 16;
    const res = idx.searchBatch(data.subarray(0, nq * dim), nq, { k: 5, ef: 64, nThreads: 2 });
    assert.equal(res.length, nq);
    for (let i = 0; i < nq; i++) {
      assert.equal(res[i].length, 5);
      assert.equal(res[i][0].id, i);
    }
  } finally {
    idx.close();
  }
});

test("pthreads saveToBytes / fromBytes round-trip", () => {
  const dim = 16;
  const n = 64;
  const data = makeVectors(n, dim, 888);
  const idx = new af.Index({ dimension: dim, metric: Metric.L2, m: 12, efConstruction: 80 });
  idx.build(data);
  const bytes = idx.saveToBytes();
  idx.close();

  const restored = af.Index.fromBytes(bytes);
  try {
    assert.equal(restored.size, n);
    const hits = restored.search(data.subarray(3 * dim, 4 * dim), { k: 3, ef: 64 });
    assert.equal(hits[0].id, 3);
  } finally {
    restored.close();
  }
});
