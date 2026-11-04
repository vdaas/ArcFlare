# D2 step 1: ONNG graft × QCB A/B — negative (native reconstruct not justified)

Date: 2026-11-04. Decision rule (CONTEXT.md D2): ONNG/hnsw >= +10% at BOTH recall_annb 0.95 and 0.99
justifies native reconstruct (D2 step 2). Result: not met.

## Setup
- Binary: mission HEAD d023735, build-avx2, TR 3990X (Zen2, AVX2 only).
- glove-100-angular with corrected distances (d²/2), 10k queries, k=10, recall_annb (k-th GT + 1e-3).
- Contended 1T (`--contend=30`, taskset, flock-serialized, busy <= 2.88 on all runs), QPS = n=3 median,
  log-linear interpolation on the Pareto envelope.
- ONNG graph: NGT ONNG-100-64-120 exported to `.adj` and grafted onto the same rpq64 / sq4 bases as the
  hnsw graph. Grafting does not re-encode, so only the graph differs. gorder was NOT reapplied after the
  ONNG graft (confound).

## Result (QPS at recall_annb 0.90 / 0.95 / 0.99)

| mode | hnsw | ONNG | ONNG/hnsw |
|---|---|---|---|
| QCB (`beam_mode=rpq`) | 2348 / 1479 / 378 | 1913 / 1314 / 442 | -18% / -11% / +17% |
| sq4 beam | 2001 / 898 / 292 | >=1102@0.9436 / 894 / 270 | n/a / -0.4% / -7.5% |
| fp16 beam | lower bound only / 185 @0.99 | lower bound only / 149 @0.99 | -19.5% @0.99 |

- ONNG wins only in the QCB high-recall band (>= 0.985). Its higher recall at equal ef (0.9741 vs 0.9562 at
  np16 ef256 re20) is eaten by per-hop cost: mean degree 86, ~1.6x edges, max degree 2680.
- The +17% at 0.99 is coarse: interpolation spacing ~0.003 and some ONNG points vary 25-45% across runs.
- A degree-capped native reconstruct is untested; it is the remaining open variant of D2.

## D3 sweep (term_eps x result_expansion), np16 ncs64 rpq M=64
- term_eps < 0.05 breaks recall (ef256: eps=0 -> 0.8775 vs off 0.9741). eps=0.2 helps 0.95-0.975
  (ONNG 0.9753 @ 916 QPS vs ~600 with eps off). No gain at 0.99. At 0.90: +46% (ONNG) / +15% (hnsw).
- result_expansion 2 / 4 cap recall at 0.79 / 0.90. 16-32 is best for >= 0.95; >= 32 needed for 0.99.
- Best QCB configs (hnsw graph): 0.90 np16 ef128 eps0.1 re16; 0.95 np16 ef256 eps0.2 re16;
  0.99 np32 ef1024 eps off re80.

## Open anomaly
QCB at np16 has recall independent of ef for ef <= 96 (hnsw 0.9129, ONNG 0.9349). Not investigated here.

Raw data: session scratchpad `d2s1-ab.md`, `d2/resA.jsonl`, `d2/resD3.jsonl`, `d2/resD3c.jsonl`.
