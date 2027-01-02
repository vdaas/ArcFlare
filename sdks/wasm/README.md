# `@vdaas/arcflare-wasm`

Universal WebAssembly SIMD128 SDK for [ArcFlare](https://github.com/vdaas/ArcFlare), targeting browsers, Node.js, Bun, Deno, and Web Workers.

## Dual Build Architecture

| Entry                          | Target               | Threading                                 | Cross-Origin Isolation         |
| ------------------------------ | -------------------- | ----------------------------------------- | ------------------------------ |
| `@vdaas/arcflare-wasm`         | `dist/wasm/`         | Single-threaded (default)                 | **Not required**               |
| `@vdaas/arcflare-wasm/threads` | `dist/wasm-threads/` | Emscripten pthreads (`SharedArrayBuffer`) | COOP/COEP required in browsers |

Both targets are compiled with `-O3 -msimd128` using dedicated WASM SIMD128 kernels isolated under `#elif defined(__wasm_simd128__)`, with zero impact on native x86-64 / ARM64 builds.

## Build & Test

<!-- doctest: skip requires Emscripten toolchain (not installed in default doctest image) -->

```bash
# Requires Emscripten (or: nix shell nixpkgs#emscripten)
cd sdks/wasm
./scripts/build.sh
node --test tests/index.test.mjs
node --test tests/threads.test.mjs
```

## Quick Start

```text
import { initArcFlare, Metric, Filter } from "@vdaas/arcflare-wasm";

const af = await initArcFlare();
const dim = 32;
const data = new Float32Array(200 * dim);
for (let i = 0; i < data.length; i++) data[i] = Math.random();

const idx = new af.Index({ dimension: dim, metric: Metric.L2, m: 16, efConstruction: 100 });
idx.build(data);
idx.setAttrs(0, { category: "news", score: 95 });

const hits = idx.search(data.subarray(0, dim), { k: 5, ef: 64 });
const filtered = idx.search(data.subarray(0, dim), {
  k: 5,
  filter: Filter.eq("category", "news").and(Filter.ge("score", 50)),
});

const snapshot = idx.saveToBytes();
const restored = af.Index.fromBytes(snapshot);

restored.close();
idx.close();
```
