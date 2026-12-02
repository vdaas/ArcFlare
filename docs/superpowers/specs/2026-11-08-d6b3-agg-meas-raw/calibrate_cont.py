#!/usr/bin/env python3
# Contended rule calibration (no new measurement). Null data = same-arm hs_u contended runs (ef 24/40/48/128, 10 each)
# from 2026-11-06-sq4u-raw/phase2-sift-cont.jsonl (copied as null-phase2-sift-cont.jsonl). Pairs = two distinct random runs
# of the same ef (NOT adjacent runs => noisier than the real paired design, conservative). Rule: 40 ratios (10/band),
# pooled median >= 1.03 AND every band median >= 1.00. Power: numerator scaled by the true effect.
import json, random, statistics as st, collections
q = collections.defaultdict(list)
for l in open('null-phase2-sift-cont.jsonl'):
    r = json.loads(l)
    if r['fam'] == 'hs_u' and r['result_block']: q[r['ef']].append(r['qps'])
EF = [24, 40, 48, 128]
for e in EF: print('ef', e, 'n=', len(q[e]), 'median qps', st.median(q[e]))
rng = random.Random(20261108)
def sim(eff, N=20000):
    ok = 0; pools = []
    for _ in range(N):
        allr = []; bm = []
        for e in EF:
            rs = []
            for _ in range(10):
                a, b = rng.sample(q[e], 2); rs.append(a * eff / b)
            bm.append(st.median(rs)); allr += rs
        pm = st.median(allr); pools.append(pm)
        ok += (pm >= 1.03 and min(bm) >= 1.00)
    pools.sort()
    return ok / N, pools[int(.025 * N)], pools[N // 2], pools[int(.975 * N)]
for eff in (1.00, 1.03, 1.05, 1.08):
    p, lo, md, hi = sim(eff)
    print('true effect %.2f: pass rate %.4f  pooled median 2.5/50/97.5%% %.3f/%.3f/%.3f' % (eff, p, lo, md, hi))
