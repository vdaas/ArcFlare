# T5: insert+search ping-pong, search setup and seed descent (2026-12-09)

Host: AMD Ryzen Threadripper 3990X (Zen 2, 512 KB L2 per core, 16 MB L3 per CCX), AVX2 only (no AVX-512), 128 logical CPUs, one pinned core (`taskset -c 5`) under `flock -x /tmp/dig5_bench.lock`, every
other CPU idle during the runs (`busy_other` max 3 of 127, usually 0). All numbers are same-machine, same index directories, interleaved
arms, medians of n=3 unless noted. Subsets (sift 800k = 80 % of train, fashion 48k) are directional only.

## 1. Part A confirmation (mixed insert + search, `tests/bench_mixed`, one thread, hs = hnsw_seed + sq4u + pf2hop beam)

Arms: `base` = 3673bac library (the HEAD before T5; `bench_mixed.cpp` taken from e433e66 because 3673bac has no such driver),
`new` = 1d7a0f7 (e433e66 raw-store/cluster-table extension + the dense upper-view patch). Same 100 (sift) / 400 (fashion) insert+search
cycles after 3 untimed warm-up cycles. `hash` = FNV-1a over every result id and distance bit: **equal between the arms in all 5 configs, n=3 each**.

| dataset, index, insert candidates | arm | ops/s (insert + 1 search) | insert p50 us | post-insert search p50 / p99 us |
|---|---|---|---|---|
| sift 800k, grafted_u, sq4u | base | 5.2 | 143 | 386391 / 390249 |
| | new | 13825 (13790-13872) | 84 | 57 / 80 |
| sift 800k, native_u, sq4u | base | 5.2 | 145 | 386326 / 390313 |
| | new | 10964 (9684-10964) | 92 | 59 / 102 |
| sift 800k, native_u, route | base | 5.2 | 799 | 386052 / 390158 |
| | new | 2638 (2619-2649) | 578 | 63 / 128 |
| fashion 48k, grafted_u, sq4u | base | 11.0 | 405 | 182070 / 185545 |
| | new | 7032 (7031-7046) | 196 | 74 / 113 |
| fashion 48k, native_u, sq4u | base | 11.0 | 406 | 181817 / 185654 |
| | new | 6784 (6774-6823) | 197 | 74 / 122 |

The base ratios are dominated by the per-insert O(N) lazy-store rebuild that the first following search paid (386 ms sift, 182 ms fashion);
they are not a steady-state search speed-up. Steady-state Search (section 3) is unchanged.

Dense-patch gate (commit 1d7a0f7): `ctest` 33/33 passed (rc 0); `test_insert_concurrent` x50 (6 in parallel) 50 x PASSED, rc 0 each;
`test_lazy_stores` L7 fails (2 failures) when the dirty mark of a written upper segment is removed (mutation check), passes when restored.

## 2. Part B: where the solo search time goes (hs_u_pf2 = sq4u + hnsw_seed + pf2hop, grafted_u, k=10, 1 thread)

rdtsc markers on a scratch copy of the tree (not committed; `AF_PROFILE` does not exist in the tree), per query, TSC 2.895 GHz, 10 000 queries.
The measured thread owns its `SearchContext` (the CLI path); the C and Python SDKs now also use a `thread_local` context
(`sdks/c/src/arcflare_c.cpp:269`, `sdks/python/src/arcflare_binding.cpp:362`), so there is no per-query context construction left to remove.

| segment (us / query) | sift ef=24 (R 0.917) | sift ef=48 (R 0.974) | fashion ef=24 (R 0.991) | sift ef=48, 30 contenders | sift ef=96, 30 contenders |
|---|---|---|---|---|---|
| lock + checks + flag reset | 0.025 | 0.028 | 0.048 | 0.046 | 0.052 |
| query normalise/pad (`prepare_query_norm_pad`) | 0.024 | 0.026 | 0.400 | 0.082 | 0.090 |
| SRHT rotation (`srht_->apply`) | 0.184 | 0.171 | 0.861 | 0.430 | 0.401 |
| `ensureRawU8` check + u8 query quantisation | 0.045 | 0.045 | 0.553 | 0.048 | 0.062 |
| coarse-routing skip, once_flag ensures, pdsq8, lp_ef/reserve | 0.049 | 0.050 | 0.056 | 0.064 | 0.074 |
| visited-set reset (lazy clear of `vis_list`) | 0.068 | 0.101 | 0.157 | 0.195 | 0.329 |
| `lp.reset`, routing-LUT guard, seed-misc | 0.028 | 0.029 | 0.028 | 0.029 | 0.040 |
| `sq4uProjectQuery` (no PCA projection on these indexes) | 0 | 0 | 0 | 0 | 0 |
| `sq4u::prepare_query` | 0.092 | 0.092 | 0.721 | 0.106 | 0.154 |
| **setup total** | **0.52** | **0.54** | **2.82** | **1.00** | **1.20** |
| seed descent + mark/insert (`post-seed`) | 2.10 | 2.31 | 2.83 | 4.18 | 5.15 |
| beam | 14.80 | 27.02 | 32.38 | 77.91 | 151.87 |
| rerank + tail | 1.91 | 2.97 | 3.97 | 7.01 | 11.70 |
| final_results copy into the returned vector | 0.06 | 0.05 | 0.05 | 0.31 | 0.29 |
| **total** | **19.37** | **32.89** | **42.05** | **90.41** | **170.21** |
| setup share / seed share | 2.6 % / 10.8 % | 1.6 % / 7.0 % | 6.7 % / 6.7 % | 1.1 % / 4.6 % | 0.7 % / 3.0 % |

(The contended columns use `--contend=30`: the measured thread plus 30 background searchers on cores 5-35 of the same host.) The CONTEXT.md D6
split (setup 9.4, seed 12.3, beam 52.0, rerank 3.0 = 77 us) does not reproduce under any of these conditions: in every column setup is
0.5-1.2 us on sift and the seed is 2.1-5.2 us. The rerank column (3.0 us at ef=48) is the only part of that split that matches.

Seed descent per level (sift, solo, ef-independent; `descendDenseBatch` timers):

| level | us | distance evals | distN batches | expansions |
|---|---|---|---|---|
| entry | 0.009 | 1 | - | - |
| 4 | 0.010 | 0 | 0 | 1.00 |
| 3 | 0.24 | 27.0 | 1.0 | 1.93 |
| 2 | 0.50-0.57 | 40.7 | 2.7 | 2.68 |
| 1 | 1.29-1.36 | 62.5 | 2.7 | 2.72 |
| sum | 2.05-2.17 | 130 | | |

Level 1 costs 21 ns per evaluation (about an L3 hit on this CPU), i.e. one L2/L3 line (the 64 B SQ4U code of a uid) plus the neighbour-list segment per dependent hop;
the descent already dedups per level, batches 4/8 candidates and prefetches every neighbour before `distN`.

## 3. Decision (rule: keep only if >= +3 % equal-recall QPS on >= 3 of 4 sift bands, no fashion regression)

No Part B change is kept. The upper bound of any setup change is the whole setup segment, and the bound is below the +3 % bar on sift:

| bound if the item were free | sift ef=24 (band 0.90-0.92) | sift ef=48 (0.97) | sift ef=96 (0.99) | fashion ef=24 |
|---|---|---|---|---|
| all of setup | +2.7 % | +1.7 % | ~+0.9 % (est.: 0.55 us of the 62.5 us solo query at 16009 QPS; setup is ef-independent) | +7.2 % |
| seed descent, level 1 only | +7.2 % (1.3 us) | +4.1 % | +2.1 % (est.) | +4.5 % |
| seed descent halved (not achievable without changing the hierarchy) | +5.7 % | +3.6 % | +1.9 % (est.) | +3.5 % |

* Setup: the largest sift items are the SRHT rotation (0.17 us, needed for the SQ4U query because no PCA projection is active) and the
  visited-set reset (0.07-0.10 us, 0.33 us at ef=96 contended because `vis_list` grows with the visited count). Removing both entirely would
  give < 1 % at ef=48; the exact-equivalent micro-fixes considered (int16 `madd` for the `sq4u::prepare_query` square sum, copy-then-zero-tail in
  `prepare_query_norm_pad`, vectorised u8 integer check) only matter on 784-D (fashion: 0.72 + 0.40 + 0.55 us) and are worth about 1 us there
  (~2.4 %), below the bar and below what n=9 could resolve. Not implemented.
* Seed descent: 130 evaluations in ~7 dependent hops are already latency-bound at ~21 ns each; the only way below ~1 us saved is fewer levels or
  a different entry structure (the S1 / N arms of D7), which the G-oracle gate must clear first. At ef >= 48 even a free seed is < 7 %.
* Not a setup item but larger than setup + seed together on sift ef=48: rerank + tail = 2.97 us (9 %), contended ef=96 11.7 us (6.9 %). The
  rerank already prefetches 16-24 rows ahead (`rerankRawExactPool`); a profile of that tail is the next candidate.

## 4. Main-relative Search at equal recall (b97e276 vs 1d7a0f7, same index directories, interleaved, n=3 medians, 1 thread solo)

QPS at the band recall by log-linear interpolation between the sweep points (sift ef 20..96, fashion ef 10..32; fashion ef must be >= k=10, so
fashion bands 0.90 and, for main default, 0.95 are below the reachable range: the 0.95 main-default row uses the ef=10 point R=0.954, an upper bound for main).

| dataset | band | main hs_u_pf2 QPS | now hs_u_pf2 QPS | now / main hs_u_pf2 | main default (`beam=auto`) QPS | now hs_u_pf2 / main default |
|---|---|---|---|---|---|---|
| sift | 0.90 | 55248 | 55274 | 1.00x | 14188 | 3.90x |
| sift | 0.95 | 40249 | 40360 | 1.00x | 11529 | 3.50x |
| sift | 0.97 | 32009 | 31982 | 1.00x | 9932 | 3.22x |
| sift | 0.99 | 19280 | 19310 | 1.00x | 7265 | 2.66x |
| fashion | 0.90 | not reachable (ef>=10 gives R 0.913) | | | | |
| fashion | 0.95 | 35807 | 35991 | 1.01x | 20360 (ef 10, R 0.954) | 1.77x |
| fashion | 0.97 | 32638 | 32795 | 1.00x | 18735 | 1.75x |
| fashion | 0.99 | 24149 | 24206 | 1.00x | 15160 | 1.60x |

The branch has not changed the steady-state search path (all T5 changes are in insert/maintenance), so "now / main hs_u_pf2" is 1.00x by
construction and shows that nothing regressed (recall identical per ef).

## 5. Open risks

* The dense patch keeps `dense_pool` growing by one segment per changed node until the garbage exceeds half the pool (then `syncDense` declines and the
  next search rebuilds); a workload that rewrites the same upper nodes very often pays the rebuild periodically, not per insert.
* Mixed numbers are one thread, one insert + one search per cycle; with concurrent searchers the exclusive section of `insert()` (T4) still bounds throughput.
* The profile build is a scratch copy; its rdtsc markers cost ~20 cycles each, so segments below 0.02 us are upper bounds.
