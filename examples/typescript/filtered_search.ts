import { Filter, Index, Metric } from "../../sdks/typescript/src/index.ts";

const n = 500;
const dim = 64;
const data = new Float32Array(n * dim);
let state = 42n;
for (let i = 0; i < data.length; i++) {
  state = (state * 6364136223846793005n + 1442695040888963407n) & ((1n << 64n) - 1n);
  data[i] = Number(state >> 33n) * 1e-9;
}

using idx = new Index({ dimension: dim, metric: Metric.L2 });
idx.build(data);

// 1. String & numeric attribute Filter AST
for (let i = 0; i < n; i++) {
  idx.setAttrs(i, { env: i % 2 === 0 ? "prod" : "dev", score: i * 1.0 });
}
const expr = Filter.eq("env", "prod").and(Filter.between("score", 100.0, 400.0));
const astHits = idx.search(data.subarray(0, dim), { k: 5, ef: 64, filter: expr });
console.log(`ts filtered_search (AST) top-1 id=${astHits[0]!.id} dist=${astHits[0]!.distance.toFixed(4)}`);

// 2. External bitset filter
const words = new BigUint64Array(Math.ceil(n / 64));
for (let i = 0; i < n; i += 2) words[i >> 6]! |= 1n << BigInt(i & 63);
const bitHits = idx.search(data.subarray(0, dim), { k: 5, ef: 64, bitset: { words, nBits: n } });
console.log(`ts filtered_search (bitset) top-1 id=${bitHits[0]!.id} dist=${bitHits[0]!.distance.toFixed(4)}`);

const batchHits = idx.searchBatch(data.subarray(0, 2 * dim), 2, { k: 5, ef: 64, bitset: { words, nBits: n } });
console.log(`ts batch_filtered queries=${batchHits.length} q0_top1=${batchHits[0]![0]!.id}`);
