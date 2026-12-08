# B3 Phase 3 — Extended (multi-bit) RaBitQ: NEGATIVE result (honest close)

**Verdict: Phase 3 (Extended multi-bit RaBitQ) is closed as a negative result at the stage(ii)
Step A recall-per-byte kill-gate — before any SIMD integration or mass rebuild.** Multi-bit RaBitQ
(B∈{3,4}) does not achieve ≥ +10% recall-per-scanned-byte vs PQ4 at iso-recall, under every metric
interpretation, on both synthetic Gaussian and the design's target data (glove-100). No production
code was changed. The stage(i) codec (`RabitqExtended.hpp`) and the kill-gate bench
(`tests/bench_rabitq_ext.cpp`) are retained as reference (merged, not wired into any scan path),
mirroring the B1 4-bit-fast-scan kernel disposition.

- Date: 2026-07-14 · Owner: b1-fastscan · Branch: `feat/b3-phase3-exrabitq`
- Gate authority: team-lead (Step A hard gate = recall-per-byte ≥ +10% vs PQ4; QPS informational,
  deferred to the Step B.3.5 real-kernel checkpoint which is now moot).
- Design reference: `docs/superpowers/specs/2026-07-07-b3-rabitq-design.md` §4 (Phase 3) + §4.6 go/no-go.

## 1. What was tested

`tests/bench_rabitq_ext.cpp` (standalone, no HDF5, no production-code changes): a codec-quality
micro-bench. For each codec, rank every node by its distance ESTIMATE and measure recall@k of the
estimate-ranked top-m vs the exact top-k, alongside each codec's per-node code size. From these we
read the recall-vs-bytes frontier ⇒ recall-per-scanned-byte.

- Codecs: Extended RaBitQ B∈{1,2,3,4} (per-dim, `RabitqExtended.hpp`); PQ4 global (PQ of x_rot,
  matches `routingPQDistL2`) and PQ4 residual/IVFPQ (PQ of r_x), swept over M∈{8,16,32,64,128}.
- Pipeline: SRHT rotate (d_eff=128) → KMeans IVF (K=64) → per-node residual. ext-RaBitQ estimate
  `d̂ = ‖r_q‖² + ‖r_x‖² − 2‖r_q‖·x_over_x0·⟨q̂,ō⟩` (same form as the shipped 1-bit tier-1).
- Bytes/node: ext-RaBitQ = B·D/8 (per-dim); PQ4 = M/2 (4-bit per subspace).
- Two datasets: synthetic Gaussian (N=10000, D=128) and glove-100-angular slice (10000 train / 200
  test, native D=100 unit-normalized + zero-padded to 128). k=10, Q=200.

## 2. Results — recall-per-byte gate FAILS for B∈{3,4}

recall/byte ratio of ext-B vs the best-M PQ4 (higher = ext better; gate needs ≥ +10%):

| dataset | metric | ext-B3 (48B) | ext-B4 (64B) |
|---|---|---|---|
| Gaussian | frontier (m=100) | −42.5% / −56.4% | −56.9% / −67.3% |
| Gaussian | pure estimator (m=k) | +2.0% / −1.4% | −8.5% / −11.6% |
| Gaussian | matched-64B raw recall@m=10 | — | +6.7% / +8.2% |
| **glove-100** | frontier (m=100) | **−81.0% / −83.9%** | **−85.7% / −87.9%** |
| **glove-100** | pure estimator (m=k) | −46.9% / −61.2% | −55.5% / −67.5% |
| **glove-100** | matched-64B raw recall@m=10 | — | +5.8% / +4.1% |

(Two numbers = vs PQ4-global / vs PQ4-residual.) The gate (≥ +10%) is not met under ANY
interpretation on either dataset. Full per-codec recall@k(m) tables are reproducible via the bench.

Raw recall@10 (estimate top-10) at matched byte budgets — glove-100:
- 64B: ext-B4 0.8930 vs PQ4-M128 0.8440 (glob) / 0.8575 (res) → +5.8% / +4.1% (< +10%).
- 32B: ext-B2 0.5905 vs PQ4-M64 0.6345 (glob) / 0.6520 (res) → ext LOSES.

## 3. Structural reason (data-independent)

RaBitQ is a **per-dim** code: adding bits grows bytes **linearly** while recall **saturates** early
(B=3 already reaches ~1.0 recall by m=50). PQ4 is a **per-subspace** code whose k-means centroids
exploit **inter-dimensional correlation**, so it packs far more ranking information per byte at low
budgets. Consequently recall-per-byte **decreases monotonically** B=1→B=4 (Gaussian m=k:
0.0185→0.0131→0.0149→0.0134). This matches the general RaBitQ-family finding: RaBitQ's strength is
its tight error bound at **low** bit-rates, not raw recall/byte at **high** bit-rates where PQ wins.

## 4. Why glove is even more unfavorable (prediction confirmed)

Real embeddings (glove) have inter-dim correlation; synthetic Gaussian is isotropic. PQ4's subspace
clustering exploits that correlation — its recall/byte roughly **triples** on glove vs Gaussian
(m=10k frontier: global 0.0363→0.1094, residual 0.0478→0.1290). Per-dim RaBitQ cannot exploit it
(ext-B1 only 0.0492→0.0573). So on the design's actual target data the gap widens: the negative is
strongest exactly where Phase 3 was supposed to help (glove mid vs ScaNN). Team-lead's a-priori
prediction ("if the structural explanation holds, glove is even more unfavorable to ext-RaBitQ")
is confirmed.

## 5. Validity / conservativeness of the kill

- **Bench sanity (B=1 reproduces known behavior):** B=1 = the shipped Phase-1 1-bit tier. On
  Gaussian it is +26–36% recall/byte vs PQ4 (at equal 16B, B=1 recall 0.2955 vs PQ4-M32 0.1865,
  +58%) — i.e. 1-bit RaBitQ IS byte-efficient, correctly reproduced. So the "multi-bit erodes that
  efficiency" negative is trustworthy, not a harness artifact. (On glove even B=1 trails PQ4 because
  correlation so favors subspace PQ — but B=1 is not the Phase-3 proposition; its value is the
  tier-1 ADC + error-bound gate, evaluated in Phase 1.)
- **Conservative baseline:** the bench's PQ4 is a *clean* reference PQ (no BAPQ variance-permutation,
  no SAQ rotation). ArcFlare's real `routing_pq` adds both and is therefore *stronger* — ext-RaBitQ
  loses to a deliberately weakened PQ4, so it loses to the production baseline by more. The kill is
  conservative (guards against false-GO).
- **QPS not used to kill (per gate):** recall-per-byte is an estimator-quality property, independent
  of SIMD optimization, so a reference (non-SIMD) estimator is a valid basis for this gate. QPS was
  recorded informationally only; the real-kernel QPS checkpoint (Step B.3.5) is moot given the
  recall-per-byte failure.

## 6. Alignment with the design's go/no-go

`2026-07-07-b3-rabitq-design.md` §4.6 makes Phase 3 an explicit go/no-go with full-rebuild cost, to
be held if Phase 1/2 already closed the gap. Phase 2 (implicit rerank) was adopted with a large win
(main `5c07e77`: nyt +5–13% 1T / +6–12% 80T iso-recall). Phase 3's marginal (indeed negative)
recall-per-byte does not justify the meta_version→6 format break + mass rebuild. **No-go.**

## 7. Disposition

- **Production code: unchanged** (Index.cpp / sidecars / rebuild untouched) — nothing to revert.
- **Retained as reference (merged, not wired in):** `include/arcflare/RabitqExtended.hpp` (stage(i)
  codec + unit tests) and `tests/bench_rabitq_ext.cpp` (this kill-gate). Same disposition as the B1
  4-bit fast-scan kernel.
- **AF_INDEX_PER_NODE_STORES was NOT extended** — no new `ext_rabitq_codes_` per-node store was
  added (Step B was not entered), so the task#1/#3 registry is untouched and the "4th recurrence"
  risk never materialized.
- B3 three-phase outcome: Phase 1 (per-vector x₀) mixed → Phase 2 (implicit rerank) adopted (large
  win) → **Phase 3 (Extended RaBitQ) negative, closed here**. B3 mission Definition-of-Done reached.
