# Main-index integrity trailer: format and save/load cost

- **Date:** 2026-12-09
- **Branch:** `swarm/t-fixture-checksum-20261209`
- **Host:** AMD Ryzen Threadripper 3990X (Zen 2, AVX2, no AVX-512), 251 GiB RAM, clang 22.1.8, Release (`-O3 -march=native`). The host was shared and heavily loaded during every run (load average 16 to 280 on 128 threads), so absolute times are noisy; the A/B pairs below were interleaved to cancel drift.
- **Scope:** correctness and save/load cost only. The search path is untouched (all `src/Index.cpp` hunks are inside the persistence block plus one `#include <streambuf>`).

## Format (CONTEXT.md D6/D8: no version bump)

`ArcFlareIndex::save()` now appends 16 bytes after `raw_flat_`:

```text
[8 bytes] "AFIXSUM1"      optional trailer magic
[8 bytes] digest          StreamHash of every byte before this field, magic included
```

- A file without the trailer is a valid pre-checksum file. The golden fixture `tests/data/golden_index_n160_d64.afidx` was written by the code before this change and still loads unchanged (no verification possible).
- `load()` accepts after the body either nothing (pre-checksum file) or exactly one trailer. A digest mismatch, a trailer cut short, a damaged trailer magic, or any other trailing bytes are refused with a specific message.
- The old reader ignores trailing bytes, so new files still load in old code (checked with a binary linked against the pre-change library: it loaded a new-format 142 MB file written by the final writer).
- Known limit: a truncation exactly at the trailer boundary yields a byte-identical pre-checksum file and loads as one. Pinned in `tests/test_index_checksum.cpp` (`trailer_boundaries`).
- A new behaviour on legacy files: stray bytes after a pre-checksum body are now refused (no shipped writer ever produced them).
- The prop_size forward-compatibility skip now reads (and hashes) the excess instead of seeking over it, so a newer writer's extra Property bytes are covered by the digest.

## Hash design iterations (a recorded negative result)

| Variant | Hash speed (cache-hot, this host) | save / load overhead on a 142 MB index |
|---|---|---|
| A. SetIndex `Hash64` as is (one 64-bit chain) | ~3 GB/s expected from its ~6-cycle dependency chain (not run) | not run: would exceed the budget by construction |
| B. 8 interleaved 64-bit lanes | 19 GB/s | save +17% to +26%, load +9% to +12% (min of 21), over the 5% budget |
| C. 16 interleaved 32-bit lanes, 64-bit final fold (shipped) | 36 GB/s | save +4.6% to +8.9%, load +4.4% to +5.6% (min of 21) |

Variant C trades collision resistance for speed: a single-word change is always detected (every step is a bijection), a random multi-word corruption is missed with probability about 2^-32 (variant B / SetIndex: 2^-64). That is judged adequate for bit rot and truncation detection, which is the goal; it is not a security MAC.

## Measurement of the shipped design

`tests/bench_save_load.cpp` (`n == 0` loads an existing file, so both binaries time the same index). Baseline binary = same bench source linked against the pre-change `libarcflare.a`. Warm page cache, interleaved base/new, 3 rounds; min and median of N repetitions per round.

142 MB index (500k x 128, raw_flat 128 MB), N = 21:

| Round | save base | save new | load base | load new |
|---|---|---|---|---|
| 1 | 44.5 / 45.8 | 46.6 / 47.4 | 141.6 / 142.9 | 147.8 / 149.0 |
| 2 | 43.3 / 46.2 | 45.3 / 46.6 | 140.3 / 142.7 | 147.1 / 147.9 |
| 3 | 42.7 / 44.3 | 46.5 / 47.2 | 140.5 / 142.6 | 148.3 / 150.0 |

(ms, min / median.) Overhead of min: save +4.7%, +4.6%, +8.9%; load +4.4%, +4.8%, +5.6%.

769 MB index (1M x 128 with a 513 MB graph section), N = 11:

| Round | save base | save new | load base | load new |
|---|---|---|---|---|
| 1 | 255.3 / 259.2 | 244.6 / 254.4 | 477.5 / 484.7 | 494.8 / 504.8 |
| 2 | 249.8 / 261.3 | 253.2 / 259.7 | 479.2 / 483.8 | 500.8 / 507.8 |
| 3 | 256.6 / 269.7 | 252.5 / 261.1 | 471.8 / 474.9 | 501.7 / 510.5 |

Overhead of min: save -4.2%, +1.4%, -1.6% (within noise); load +3.6%, +4.5%, +6.3%.

Conclusion: load costs about +4 to +6% on large indexes and save about 0 to +9%, i.e. at or slightly over the 5% report threshold on this contended host. The cost is the extra pass over the bytes (it is hashed in 256 KiB pieces right after each piece is copied, so it runs on cache-hot data). Options if this must go lower: an AVX-512 `vpmullq` or AVX2 explicit-intrinsic kernel with a scalar fallback of identical output, or hashing blocks in parallel (digest defined over fixed-size stream blocks).

Not measured: AVX-512 machines, cold page cache (I/O bound, the hash is then hidden behind read latency), mmap.
