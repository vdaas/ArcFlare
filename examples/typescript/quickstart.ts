import { Index, Metric } from "../../sdks/typescript/src/index.ts";

const n = 500;
const dim = 64;
const data = new Float32Array(n * dim);
let state = 42n;
for (let i = 0; i < data.length; i++) {
  state = (state * 6364136223846793005n + 1442695040888963407n) & ((1n << 64n) - 1n);
  data[i] = Number(state >> 33n) * 1e-9;
}

using index = new Index({ dimension: dim, metric: Metric.Cosine, m: 24, efConstruction: 200 });
index.build(data);

const hits = index.search(data.subarray(0, dim), { k: 10, ef: 64 });
console.log(`ts quickstart top-1 id=${hits[0]!.id} dist=${hits[0]!.distance.toFixed(4)}`);

// Unified Hamming example
const bits = 256;
const rowBytes = bits / 8;
const binData = new Uint8Array(n * rowBytes);
for (let i = 0; i < binData.length; i++) {
  state = (state * 6364136223846793005n + 1442695040888963407n) & ((1n << 64n) - 1n);
  binData[i] = Number((state >> 56n) & 0xffn);
}

using bIdx = new Index({ dimension: bits, metric: Metric.Hamming });
bIdx.buildBinary(binData);
const bhits = bIdx.searchBinary(binData.subarray(3 * rowBytes, 4 * rowBytes), { k: 5, ef: 64 });
console.log(`ts hamming top-1 id=${bhits[0]!.id} dist=${bhits[0]!.distance.toFixed(0)}`);
