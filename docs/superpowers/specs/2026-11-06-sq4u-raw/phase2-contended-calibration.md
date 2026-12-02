# T-sq4u contended rule calibration (pf2hop raw, no new measurement)

Rule (CONTEXT.md D6): 40 paired ratios (10/band), pooled median >= 1.05 AND every band median >= 1.00.
Null data: pf2hop raw `hs_off` contended runs (`raw/{sift,fashion}-cont*.jsonl`, evidence dir
/tmp/claude-1000/-home-kpango-go-src-github-com-vdaas-ArcFlare--claude-worktrees-mission-arcflare-annb-top-20261103-110228/810ee6be-8289-4e59-bb75-3f344276cbc0/scratchpad).
Bands = off ef nearest to recall 0.90/0.95/0.97/0.99 (sift ef 20/32/48/96, n=5/10/10/10; fashion ef 6/12/16/24, n=5).
Pairs = two distinct random off runs of the same ef (NOT adjacent runs, so noisier than the real paired design → conservative).

| quantity | sift | fashion |
|---|---|---|
| null false-pass rate (20000 sims) | 0.0024 | 0.0000 |
| null pooled median 2.5/50/97.5% | 0.967 / 1.000 / 1.034 | 0.982 / 1.000 / 1.018 |

Power on sift (numerator scaled by true effect, 10000 sims): 1.05 → 0.41, 1.08 → 0.83, 1.10 → 0.91, 1.15 → 0.99.
Reading: the rule rarely passes a null change; a true contended gain must be about +8% or more to pass reliably.
