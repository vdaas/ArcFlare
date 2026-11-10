#!/usr/bin/env python3
# fashion T1 ef sweep: per ef recall_annb set and median QPS (used to pick the 4 bands, spec 1.2 step 7).
import json, statistics as st, collections, sys
d = collections.defaultdict(list)
for l in open(sys.argv[1]):
    r = json.loads(l); d[r['ef']].append(r)
for ef in sorted(d):
    print('fsweep ef', ef, 'n', len(d[ef]), 'recall', sorted({x['recall_annb'] for x in d[ef]}), 'median qps', st.median(x['qps'] for x in d[ef]))
