#!/usr/bin/env python3
# A/A: per band, paired ratio new/base (pair = adjacent runs of the same round & ef, same core). median + bootstrap 95% CI.
import json, random, statistics as st, collections, sys
f = sys.argv[1] if len(sys.argv) > 1 else 'aa.jsonl'
d = collections.defaultdict(dict)
bad = 0
for l in open(f):
    r = json.loads(l)
    if not r['result_block'] or r['rc'] not in (0, 1): bad += 1
    d[(r['band_ef'], r['rnd'])][r['bin']] = r
rng = random.Random(1)
print('file', f, 'runs with problems:', bad)
for ef in (24, 40, 48, 128):
    rs = [v['new']['qps'] / v['base']['qps'] for (e, rnd), v in sorted(d.items()) if e == ef and len(v) == 2]
    cores = sum(1 for (e, rnd), v in d.items() if e == ef and v['new']['core'] != v['base']['core'])
    bs = sorted(st.median(rng.choices(rs, k=len(rs))) for _ in range(10000))
    rec = {v['new']['recall_annb'] for (e, rnd), v in d.items() if e == ef} | {v['base']['recall_annb'] for (e, rnd), v in d.items() if e == ef}
    print('ef %3d n=%d median new/base %.4f  CI95 [%.4f, %.4f]  min %.4f max %.4f  core-mismatch pairs %d  recall set %s%s' %
          (ef, len(rs), st.median(rs), bs[250], bs[9749], min(rs), max(rs), cores, sorted(rec), '  **<0.98**' if st.median(rs) < 0.98 else ''))
