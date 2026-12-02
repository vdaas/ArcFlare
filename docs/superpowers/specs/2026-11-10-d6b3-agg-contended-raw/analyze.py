#!/usr/bin/env python3
# usage: analyze.py <jsonl> [<jsonl> ...]   (run from anywhere; deterministic: bootstrap seed fixed)
# Pair = runs of one (band, rnd) group. Baseline = arm 'T1' (or 'T1a' in the A/A nulls, where the ratio is T1b/T1a);
# ratio = qps(arm) / qps(baseline) for each non-baseline arm. Per (arm, band): median ratio + 95% bootstrap CI of the
# median (10000 resamples, seed 20261110), min/max, n; pooled over bands likewise. Run accounting (rc, missing result
# block, BEAM_NOT_TAKEN, exact_trav probe on agg arms) is printed first; no run is dropped.
import json, random, statistics as st, sys, collections
def boot(xs, rng, n=10000):
    m = len(xs); ms = sorted(st.median([xs[rng.randrange(m)] for _ in range(m)]) for _ in range(n))
    return ms[int(.025 * n)], ms[int(.975 * n)]
for path in sys.argv[1:]:
    rows = [json.loads(l) for l in open(path)]
    print('=== %s  runs=%d' % (path, len(rows)))
    rc = collections.Counter(r['rc'] for r in rows)
    print('rc:', dict(rc), ' no_result_block:', sum(1 for r in rows if not r['result_block']),
          ' beam_not_taken:', sum(1 for r in rows if r['beam_not_taken']),
          ' agg_inert:', sum(1 for r in rows if r['d6b3_line'] and r['exact_trav_probe'] not in (0, None)))
    g = collections.defaultdict(dict)
    for r in rows: g[(r['band'], r['rnd'])][r['arm']] = r
    rat = collections.defaultdict(list); rec = collections.defaultdict(list)
    for (b, rnd), d in sorted(g.items()):
        base = 'T1' if 'T1' in d else 'T1a' if 'T1a' in d else None
        if base is None or not d[base]['result_block']: continue
        for a, r in d.items():
            rec[(a, b)].append(r['recall_annb'])
            if a == base or not r['result_block']: continue
            rat[(a, b)].append(r['qps'] / d[base]['qps'])
    rng = random.Random(20261110)
    for arm in sorted({a for a, _ in rat}):
        allr = []
        for b in sorted({b for a, b in rat if a == arm}):
            x = rat[(arm, b)]; allr += x; lo, hi = boot(x, rng)
            rc_ = st.mean(rec[(arm, b)]); print('%-12s band %3d n=%2d median %.4f CI[%.4f,%.4f] min %.3f max %.3f  recall_annb %.4f' %
                                                (arm, b, len(x), st.median(x), lo, hi, min(x), max(x), rc_))
        lo, hi = boot(allr, rng)
        print('%-12s POOLED   n=%2d median %.4f CI[%.4f,%.4f] min %.3f max %.3f' % (arm, len(allr), st.median(allr), lo, hi, min(allr), max(allr)))
    allx = [x for v in rat.values() for x in v]
    if allx:
        lo, hi = boot(allx, rng)
        print('%-12s POOLED   n=%2d median %.4f CI[%.4f,%.4f]  (all non-baseline arms/bands in this file)' % ('ALL-ARMS', len(allx), st.median(allx), lo, hi))
