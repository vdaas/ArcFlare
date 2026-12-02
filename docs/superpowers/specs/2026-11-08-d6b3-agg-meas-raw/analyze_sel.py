#!/usr/bin/env python3
# Selection rule (pre-registered, spec 1.2 step 2): per band, among AGG(ef,R) points with median recall_annb >= the T1 recall
# at ef_T1, choose the highest median QPS. Writes frozen.json (band -> {ef, R, ...}); "none" if no point qualifies.
# usage: analyze_sel.py sel.jsonl frozen.json
import json, statistics as st, collections, sys
BANDS = [24, 40, 48, 128]
d = collections.defaultdict(list); bad = 0
for l in open(sys.argv[1]):
    r = json.loads(l)
    if not r['result_block'] or r['rc'] not in (0, 1): bad += 1; continue
    d[(r['arm'], r['ef'])].append(r)
print('runs with problems (excluded from stats, listed):', bad)
def med(k, f): return st.median(x[f] for x in d[k])
frozen = {}
for b in BANDS:
    t1r = med(('T1', b), 'recall_annb'); t1q = med(('T1', b), 'qps')
    print('\nband ef_T1=%d  T1 recall %.4f  median QPS %.0f (n=%d)' % (b, t1r, t1q, len(d[('T1', b)])))
    best = None
    for (arm, ef), rs in sorted(d.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        if arm == 'T1': continue
        rc = st.median(x['recall_annb'] for x in rs); q = st.median(x['qps'] for x in rs)
        ok = rc >= t1r
        print('  %-14s ef=%3d n=%d recall %.4f QPS %.0f  qps/T1(band) %.3f %s' % (arm, ef, len(rs), rc, q, q / t1q, 'Q' if ok else ''))
        if ok and (best is None or q > best[0]): best = (q, ef, rs[0]['R'], rc)
    if best: frozen[str(b)] = dict(ef=best[1], R=best[2], sel_qps=best[0], sel_recall=best[3], t1_recall=t1r, t1_qps=t1q)
    else: frozen[str(b)] = None
    print('  => chosen:', frozen[str(b)])
json.dump(frozen, open(sys.argv[2], 'w'), indent=1)
