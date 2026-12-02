#!/usr/bin/env python3
# Run counts, rc distribution, runs without a result block, and BEAM-PATH-NOT-TAKEN count per jsonl (nothing dropped).
import json, collections
for f in ['aa', 'aa2', 'sel-aborted-timeout', 'sel', 'conf', 'pf', 'cont', 'contpf', 'fsweep', 'fconf']:
    rs = [json.loads(l) for l in open(f + '.jsonl')]
    print(f, len(rs), 'rc', dict(collections.Counter(r['rc'] for r in rs)), 'no-result-block', sum(1 for r in rs if not r['result_block']),
          'beam_not_taken', sum(1 for r in rs if r['beam_not_taken']))
