# Benchmarks

## Official ANN-Benchmarks (Dedicated Zen 5 AVX-512)

Full [ANN-Benchmarks](https://github.com/erikbern/ann-benchmarks) evaluation (`run.py --parallelism 1 --count 10 --runs 3 --timeout 3600`, `Recall@10` with `epsilon = 1e-3`) on a dedicated **AMD Ryzen AI MAX+ 395** host (Zen 5 AVX-512, 16 cores / 32 threads, 64 MiB L3, 121 GiB RAM, Linux `7.3.8-zen1`; `2,532` `.hdf5` result files in [`results.json`](benchmarks/ann-benchmarks-zen5-avx512/results.json)).

See the full per-dataset breakdown and Pareto SVG charts in [benchmarks/ann-benchmarks-zen5-avx512/README.md](benchmarks/ann-benchmarks-zen5-avx512/README.md).

## CI Multi-Engine Quick Sweep

The `Benchmark` GitHub Actions workflow ([`benchmark.yml`](../.github/workflows/benchmark.yml)) compares eight engines (`ArcFlare`, `Glass`, `NGT-QG`, `ScaNN`, `USearch`, `FAISS-HNSW`, `HNSWlib`, `NMSLIB`) across nine [ANN-Benchmarks](https://ann-benchmarks.com) datasets (`Recall@10` with `epsilon = 1e-3`) in **Solo 1T** (pinned single thread) and **Batch** (4 vCPUs) modes.

Each cell reports ArcFlare's QPS speedup over the fastest competing engine that reached the recall threshold (ArcFlare led in all 54/54 cells):

| Dataset | >= 0.99 Solo / Batch | >= 0.95 Solo / Batch | >= 0.90 Solo / Batch |
| --- | --- | --- | --- |
| `fashion-mnist-784-euclidean` | 2.34x / 2.26x | 2.36x / 2.07x | 2.64x / 2.28x |
| `mnist-784-euclidean` | 3.98x / 3.90x | 4.21x / 4.00x | 4.70x / 4.41x |
| `lastfm-64-dot` | 2.13x / 2.13x | 1.99x / 1.97x | 2.28x / 1.82x |
| `nytimes-256-angular` | 4.40x / 2.79x | 2.71x / 2.49x | 3.80x / 3.54x |
| `sift-128-euclidean` | 2.44x / 2.57x | 1.50x / 1.52x | 1.20x / 1.25x |
| `glove-100-angular` | 8.40x / 5.23x | 6.60x / 3.91x | 6.39x / 6.62x |
| `glove-25-angular` | 1.81x / 3.17x | 1.89x / 2.55x | 1.54x / 2.03x |
| `gist-960-euclidean` | 14.41x / 12.35x | 5.36x / 6.85x | 4.75x / 6.39x |
| `kosarak-jaccard` | 7.12x / 6.61x | 5.99x / 5.26x | 5.26x / 4.47x |

Reproduce via GitHub Actions: `gh workflow run benchmark.yml -f isa=avx512 -f profile=quick`.

## Local ISA Benchmark (`make bench`)

`make bench` runs a self-contained ArcFlare sweep (defaulting to `fashion-mnist-784-euclidean`) with ISA codegen verification via `objdump`:

<!-- doctest: skip runs the ISA benchmark launcher (full Release build, dataset download, long sweep); exercised by the benchmark workflow -->
```bash
make bench
make bench ISA=avx2 BENCH_ARGS='--jobs 4 --data-dir ./data'
python3 scripts/bench_isa.py --isa avx2 --check   # CPU probe only
python3 scripts/bench_isa.py --isa avx2 --dataset fashion-mnist-784-euclidean
```

- **Profiles**: `auto` (default), `avx2` (`haswell`), `avx512` (`icelake-server`), `neon` (`armv8-a+simd`), `non-simd`.
- **Requirements**: Python 3.10+, CMake, Make, C++23 GCC/Clang, HDF5 dev headers, GNU `objdump`, `taskset`, `numpy`, `h5py`, and `hnswlib`.
- **Outputs**: Published atomically to `build-bench-<isa>/results/<run-id>/<dataset>.{json,md}`.
