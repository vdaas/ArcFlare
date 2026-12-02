#!/usr/bin/env python3
# Paired analysis. Pair = the two runs of one (band, rnd) group; statistic = QPS ratio NUM/DEN per pair, per-band median,
# bootstrap 95% CI of the median (10000 resamples, percentile, seed 1), pooled median over all pairs, recall of both arms.
# usage: analyze_pair.py <jsonl> <NUM arm regex> <DEN arm regex> [thr_band=1.05] [rule]
#   rule: solo   -> >= thr in >=3 of 4 bands ("boundary" if CI contains thr)
#         cont   -> pooled median >= 1.03 AND every band median >= 1.00
#         floor  -> every band median >= thr (fashion no-regression, thr=0.97)
#         none   -> report only
import json, re, random, statistics as st, collections, sys
f, num, den = sys.argv[1], re.compile(sys.argv[2]), re.compile(sys.argv[3])
thr = float(sys.argv[4]) if len(sys.argv) > 4 else 1.05
rule = sys.argv[5] if len(sys.argv) > 5 else 'none'
g = collections.defaultdict(dict); bad = []
for l in open(f):
    r = json.loads(l)
    if not r['result_block'] or r['rc'] not in (0, 1): bad.append((r['arm'], r['ef'], r['rc'])); continue
    k = (r['band'], r['rnd'])
    if num.fullmatch(r['arm']): g[k]['num'] = r
    elif den.fullmatch(r['arm']): g[k]['den'] = r
rng = random.Random(1)
print('file', f, 'num=%s den=%s' % (num.pattern, den.pattern), 'problem runs:', bad)
bands = sorted({k[0] for k in g}, key=lambda x: float(x))
allr = []; meds = {}; cis = {}
for b in bands:
    pr = [(v['num'], v['den']) for (bb, rnd), v in sorted(g.items()) if bb == b and len(v) == 2]
    rs = [n['qps'] / d['qps'] for n, d in pr]; allr += rs
    bs = sorted(st.median(rng.choices(rs, k=len(rs))) for _ in range(10000))
    meds[b] = st.median(rs); cis[b] = (bs[250], bs[9749])
    mm = sum(1 for n, d in pr if n['core'] != d['core'])
    rn = sorted({n['recall_annb'] for n, d in pr}); rd = sorted({d['recall_annb'] for n, d in pr})
    print('band %-5s n=%2d ef(num)=%s ef(den)=%s  median %.4f CI95 [%.4f, %.4f] min %.4f max %.4f  recall num %s den %s  core-mismatch %d  num arms %s' % (
        b, len(rs), sorted({n['ef'] for n, d in pr}), sorted({d['ef'] for n, d in pr}), meds[b], cis[b][0], cis[b][1], min(rs), max(rs), rn, rd, mm,
        sorted({n['arm'] for n, d in pr})))
pm = st.median(allr); print('pooled median %.4f over %d pairs' % (pm, len(allr)))
if rule == 'solo':
    npass = sum(1 for b in bands if meds[b] >= thr)
    print('RULE solo: bands with median >= %.2f: %d/%d -> %s' % (thr, npass, len(bands), 'PASS' if npass >= 3 else 'FAIL'))
    for b in bands:
        if cis[b][0] <= thr <= cis[b][1]: print('  boundary band %s (CI contains %.2f)' % (b, thr))
elif rule == 'cont':
    ok = pm >= 1.03 and all(meds[b] >= 1.00 for b in bands)
    print('RULE cont: pooled %.4f >= 1.03 and all band medians >= 1.00 (%s) -> %s' % (pm, ' '.join('%s:%.4f' % (b, meds[b]) for b in bands), 'PASS' if ok else 'FAIL'))
elif rule == 'floor':
    ok = all(meds[b] >= thr for b in bands)
    print('RULE floor: all band medians >= %.2f (%s) -> %s' % (thr, ' '.join('%s:%.4f' % (b, meds[b]) for b in bands), 'PASS' if ok else 'FAIL'))
