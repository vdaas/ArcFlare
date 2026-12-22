import { describe, expect, test } from "bun:test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { Filter, Index, Metric, Quantization } from "../src/index.ts";

describe("ArcFlare TypeScript SDK (Bun FFI)", () => {
  test("dense build, search, batch, insertBatch, save/load, and dispose", () => {
    const n = 300;
    const dim = 32;
    const data = new Float32Array(n * dim);
    let s = 42n;
    for (let i = 0; i < data.length; i++) {
      s = (s * 6364136223846793005n + 1442695040888963407n) & ((1n << 64n) - 1n);
      data[i] = Number(s >> 33n) * 1e-9;
    }

    const dir = mkdtempSync(join(tmpdir(), "af_ts_dense_"));
    try {
      using idx = new Index({
        dimension: dim,
        metric: Metric.L2,
        m: 16,
        efConstruction: 100,
        quantization: Quantization.Auto,
        advanced: { nThreads: 1 },
      });
      idx.build(data);
      expect(idx.size).toBe(n);

      const hits = idx.search(data.subarray(0, dim), { k: 5, ef: 64 });
      expect(hits.length).toBe(5);
      expect(hits[0]!.id).toBe(0);

      const batch = idx.searchBatch(data.subarray(0, 2 * dim), 2, { k: 5, ef: 64 });
      expect(batch.length).toBe(2);
      expect(batch[1]![0]!.id).toBe(1);

      const extra = new Float32Array(8 * dim).fill(0.25);
      idx.insertBatch(extra, 2);
      expect(idx.size).toBe(n + 8);

      idx.save(dir);
      using loaded = Index.load(dir);
      expect(loaded.size).toBe(n + 8);
      expect(loaded.search(data.subarray(0, dim), { k: 5, ef: 64 })[0]!.id).toBe(0);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  test("dense string/numeric Filter AST and BitsetFilter", () => {
    const n = 300;
    const dim = 32;
    const data = new Float32Array(n * dim);
    for (let i = 0; i < data.length; i++) data[i] = ((i * 17) % 97) / 97.0;

    using idx = new Index({ dimension: dim, metric: Metric.L2, m: 16, efConstruction: 80 });
    idx.build(data);

    for (let i = 0; i < n; i++) {
      idx.setAttrs(i, {
        env: i % 2 === 0 ? "prod" : "dev",
        tenant: i % 5,
        score: i * 1.0,
      });
    }

    const expr = Filter.in("env", ["prod"])
      .and(Filter.between("score", 20.0, 200.0))
      .and(Filter.eq("tenant", 4).not());

    const hits = idx.search(data.subarray(0, dim), { k: 5, ef: 64, filter: expr });
    expect(hits.length).toBe(5);
    for (const h of hits) {
      expect(h.id % 2).toBe(0);
      expect(h.id).toBeGreaterThanOrEqual(20);
      expect(h.id).toBeLessThanOrEqual(200);
      expect(h.id % 5).not.toBe(4);
    }

    const bhits = idx.searchBatch(data.subarray(0, 2 * dim), 2, { k: 5, ef: 64, filter: expr });
    expect(bhits.length).toBe(2);
    for (const row of bhits) {
      for (const h of row) {
        expect(h.id % 2).toBe(0);
      }
    }

    const words = new BigUint64Array(Math.ceil(n / 64));
    for (let i = 0; i < n; i += 2) words[i >> 6]! |= 1n << BigInt(i & 63);
    const bitHits = idx.search(data.subarray(0, dim), { k: 5, ef: 64, bitset: { words, nBits: n } });
    expect(bitHits.length).toBe(5);
    for (const h of bitHits) expect(h.id % 2).toBe(0);
  });

  test("hamming build, single/batch search, and filtered parity", () => {
    const n = 250;
    const bits = 128;
    const rowBytes = bits / 8;
    const data = new Uint8Array(n * rowBytes);
    for (let i = 0; i < data.length; i++) data[i] = (i * 73 + 5) % 251;

    using idx = new Index({ dimension: bits, metric: Metric.Hamming, m: 16, efConstruction: 80 });
    idx.buildBinary(data);

    const q3 = data.subarray(3 * rowBytes, 4 * rowBytes);
    const hits = idx.searchBinary(q3, { k: 5, ef: 64 });
    expect(hits[0]!.id).toBe(3);
    expect(hits[0]!.distance).toBe(0);

    const words = new BigUint64Array(Math.ceil(n / 64));
    for (let i = 0; i < n; i += 2) {
      words[i >> 6]! |= 1n << BigInt(i & 63);
      idx.setAttrString(i, "tag", "even");
    }

    const bf = { words, nBits: n };
    const hf = idx.searchBinary(data.subarray(0, rowBytes), { k: 5, ef: 64, bitset: bf });
    expect(hf.every((h) => h.id % 2 === 0)).toBe(true);

    const hbf = idx.searchBinaryBatch(data.subarray(0, 2 * rowBytes), 2, { k: 5, ef: 64, bitset: bf });
    expect(hbf.length).toBe(2);
    expect(hbf.flat().every((h) => h.id % 2 === 0)).toBe(true);

    const expr = Filter.eq("tag", "even");
    const hast = idx.searchBinary(data.subarray(0, rowBytes), { k: 5, ef: 64, filter: expr });
    expect(hast.every((h) => h.id % 2 === 0)).toBe(true);

    const hbast = idx.searchBinaryBatch(data.subarray(0, 2 * rowBytes), 2, { k: 5, ef: 64, filter: expr });
    expect(hbast.length).toBe(2);
    expect(hbast.flat().every((h) => h.id % 2 === 0)).toBe(true);
  });
});
