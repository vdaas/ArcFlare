#!/usr/bin/env python3
# ANALYSIS (reads raw jsonl; not a bench).
#  analyze_sq4u.py solo <a.jsonl> [more.jsonl]        per-ef table + equal-recall interpolation + solo verdict (sift: hs_u_pf2/hs_pf2)
#  analyze_sq4u.py pairs <a.jsonl> <out_pairs.json>   choose contended ef pairs (rule below), write json
#  analyze_sq4u.py cont <cont.jsonl>                  per-band / pooled median of QPS(hs_u)/QPS(hs) + verdict
#  analyze_sq4u.py rc <a.jsonl> [more...]             rc histogram, rc not in {0,1}, runs without result block, beam_not_taken
# Pair rule (fixed before the contended runs): per band t: ef_cur = smallest hs ef whose recall_annb >= t;
#   ef_u = smallest hs_u ef whose recall_annb >= recall_annb(hs, ef_cur); if none, largest hs_u ef (flagged).
import json, statistics as st, sys, collections, math
BANDS = (0.90, 0.95, 0.97, 0.99)
def load(files): return [json.loads(l) for f in files for l in open(f)]
def interp(p, t):
    p = sorted(p)
    for (r0, q0), (r1, q1) in zip(p, p[1:]):
        if r0 <= t <= r1 and r1 > r0:
            w = (t - r0) / (r1 - r0); return math.exp(math.log(q0) * (1 - w) + math.log(q1) * w)
    return None
def table(rows):
    g = collections.defaultdict(list)
    for r in rows:
        if r['qps'] is not None and r['mode'] == 'solo': g[(r['fam'], r['ef'])].append(r)
    return g
def cmd_solo(files):
    rows = load(files); g = table(rows)
    fams = sorted({k[0] for k in g}, key=['hs', 'hs_u', 'hs_pf2', 'hs_u_pf2'].index)
    efs = sorted({k[1] for k in g})
    print('ef  ' + '  '.join(f'{f:>30}' for f in fams)); print('    ' + '  '.join(f'{"recall_annb  QPS med [min-max] n":>30}' for f in fams))
    pts = {f: [] for f in fams}
    for ef in efs:
        cells = []
        for f in fams:
            a = g.get((f, ef), [])
            if not a: cells.append(f'{"-":>30}'); continue
            q = [x['qps'] for x in a]; rc = sorted({x['recall_annb'] for x in a})
            pts[f].append((rc[0], st.median(q)))
            cells.append(f'{rc[0]:.4f}{"*" if len(rc) > 1 else " "} {st.median(q):>7.0f} [{min(q):.0f}-{max(q):.0f}] {len(q)}'.rjust(30))
        print(f'{ef:>3} ' + '  '.join(cells))
    print('(* = recall_annb differed between repeats)')
    print('equal-recall QPS (log-linear interp of per-ef medians):')
    res = {}
    for f in fams:
        res[f] = {t: interp(pts[f], t) for t in BANDS}
    def ratio(num, den, label):
        n_pass = 0
        print(f' {label}')
        for t in BANDS:
            a, b = res[den][t], res[num][t]
            rr = (b / a) if a and b else None
            if rr is not None and rr >= 1.07: n_pass += 1
            print(f'   recall_annb {t:.2f}: {den} {a and round(a)}  {num} {b and round(b)}  ratio {rr and round(rr, 3)}')
        return n_pass
    if 'hs_u_pf2' in fams:
        n = ratio('hs_u_pf2', 'hs_pf2', 'hs_u_pf2 / hs_pf2  (PRIMARY solo criterion: >= +7% in >= 3 of 4 bands)')
        print(f' bands >= 1.07: {n}/4  -> solo criterion {"PASS" if n >= 3 else "FAIL"}')
        ratio('hs_u', 'hs', 'hs_u / hs  (reference)'); ratio('hs_pf2', 'hs', 'hs_pf2 / hs  (reference)')
    else:
        ratio('hs_u', 'hs', 'hs_u / hs  (fashion no-regression check, no gate)')
    print('per-ef QPS ratio hs_u/hs (median/median) and recall delta (hs_u - hs):')
    for ef in efs:
        a, b = g.get(('hs', ef)), g.get(('hs_u', ef))
        if a and b:
            ma, mb = st.median(x['qps'] for x in a), st.median(x['qps'] for x in b)
            print(f'  ef {ef:>3}: ratio {mb/ma:.3f}  recall hs {a[0]["recall_annb"]:.4f} hs_u {b[0]["recall_annb"]:.4f}  recall@10 (id) hs {a[0]["recall_id"]:.4f} hs_u {b[0]["recall_id"]:.4f}')
def cmd_pairs(f, out):
    g = table(load([f])); pts = {}
    for (fam, ef), a in g.items():
        if fam in ('hs', 'hs_u'): pts.setdefault(fam, {})[ef] = min(x['recall_annb'] for x in a)
    res = {}
    for t in BANDS:
        c = [ef for ef in sorted(pts['hs']) if pts['hs'][ef] >= t]
        if not c: print(f'band {t}: no hs ef reaches it'); continue
        efc = c[0]; rc = pts['hs'][efc]
        u = [ef for ef in sorted(pts['hs_u']) if pts['hs_u'][ef] >= rc]
        efu = u[0] if u else max(pts['hs_u']); flag = '' if u else ' (NO hs_u ef reaches hs recall; largest used)'
        res[f'{t:.2f}'] = dict(ef_cur=efc, ef_u=efu, recall_cur=rc, recall_u=pts['hs_u'][efu])
        print(f'band {t:.2f}: ef_cur={efc} recall {rc:.4f}  ef_u={efu} recall {pts["hs_u"][efu]:.4f}{flag}')
    json.dump(res, open(out, 'w'), indent=1)
def cmd_cont(f):
    rows = [r for r in load([f]) if r['qps'] is not None]
    g = collections.defaultdict(dict)
    for r in rows: g[(r['band'], r['rnd'])][r['fam']] = r['qps']
    per = collections.defaultdict(list)
    for (b, rnd), d in sorted(g.items()):
        if 'hs' in d and 'hs_u' in d: per[b].append(d['hs_u'] / d['hs'])
    allr = []
    for b in sorted(per):
        v = per[b]; allr += v
        print(f'band {b}: n={len(v)} median ratio {st.median(v):.4f}  min {min(v):.3f} max {max(v):.3f}  ratios ' + ' '.join(f'{x:.3f}' for x in v))
    pm = st.median(allr)
    ok_b = all(st.median(v) >= 1.00 for v in per.values())
    print(f'pooled: n={len(allr)} median {pm:.4f}')
    print(f'criteria: pooled median >= 1.05: {pm >= 1.05}; every band median >= 1.00: {ok_b}  -> contended {"PASS" if pm >= 1.05 and ok_b and len(allr) == 40 else "FAIL"}')
def cmd_rc(files):
    rows = load(files)
    print('runs:', len(rows), ' rc histogram:', dict(collections.Counter(r['rc'] for r in rows)))
    print('rc not in {0,1}:', [(r['ds'], r['mode'], r['fam'], r['ef'], r['rc']) for r in rows if r['rc'] not in (0, 1)])
    print('no result block:', sum(1 for r in rows if not r['result_block']))
    print('sq4u variants with beam_not_taken or beam_evals==0:', sum(1 for r in rows if '--sq4u=1' in r['cmd'] and (r['beam_not_taken'] or not r['sq4u_beam_evals'])), 'of', sum(1 for r in rows if '--sq4u=1' in r['cmd']))
    print('non-sq4u variants with sq4u_evals present:', sum(1 for r in rows if '--sq4u=1' not in r['cmd'] and r['sq4u_evals'] is not None))
    print('hnsw_warn:', sum(1 for r in rows if r['hnsw_warn']))
c = sys.argv[1]
{'solo': lambda: cmd_solo(sys.argv[2:]), 'pairs': lambda: cmd_pairs(sys.argv[2], sys.argv[3]),
 'cont': lambda: cmd_cont(sys.argv[2]), 'rc': lambda: cmd_rc(sys.argv[2:])}[c]()
