#!/usr/bin/env python3
# Recompute F / G0 / G0' / G1 for D6/B3 step0 from solo.jsonl, phase2-pairs.json and profile/*.txt (all in this dir / sibling raw dir).
# Gates are the fixed CONTEXT.md D6 criteria: G0 KILL if F<8% in >=3 of 4 bands; G0' KILL(案2) if equal-recall envelope gain <=2% in ALL bands;
# G1: dead setup (lut + enc) share <3% => no 案3.
import json, glob, math, os, re, statistics as st, collections
D = os.path.dirname(os.path.abspath(__file__))
pairs = json.load(open(D + '/../2026-11-06-sq4u-raw/phase2-pairs.json'))
rows = [json.loads(l) for l in open(D + '/solo.jsonl')]
G = collections.defaultdict(list)
for r in rows: G[(r['var'], r['ef'])].append(r)
def med(v, f):
    xs = [r[f] for r in G[(v, ef_)] if r[f] is not None]; return st.median(xs) if xs else None
print('== run census'); print('total runs', len(rows), ' result_block false:', sum(1 for r in rows if not r['result_block']),
      ' beam_not_taken:', sum(1 for r in rows if r['beam_not_taken']), ' rc counts:', dict(collections.Counter(r['rc'] for r in rows)))
print('\n== per (var, ef): n, median QPS, [min..max], recall_annb(min..max), recall_id')
S = {}
for (v, ef_), rs in sorted(G.items(), key=lambda x: (x[0][0], x[0][1])):
    q = [r['qps'] for r in rs if r['qps']]; ra = [r['recall_annb'] for r in rs if r['recall_annb'] is not None]; ri = [r['recall_id'] for r in rs if r['recall_id'] is not None]
    S[(v, ef_)] = (st.median(q), st.median(ra), st.median(ri))
    print('%-6s ef=%-3d n=%d qps=%8.0f [%6.0f..%6.0f] (spread %4.1f%%) recall_annb=%.4f (%.4f..%.4f) recall_id=%.4f' % (
        v, ef_, len(q), S[(v, ef_)][0], min(q), max(q), 100 * (max(q) - min(q)) / S[(v, ef_)][0], S[(v, ef_)][1], min(ra), max(ra), S[(v, ef_)][2]))
bands = sorted(pairs)
print('\n== T1 band efs (ef_u of phase2-pairs.json, hs_u_pf2 shares hs_u ids)')
bef = {b: pairs[b]['ef_u'] for b in bands}
print(bef)
print('\n== F(band) = (T1_time - T0n_time)/T1_time at same ef (time bound, NOT equal recall)')
Fs = {}
for b in bands:
    e = bef[b]; q1 = S[('T1', e)][0]; qn = S[('T0n', e)][0]; t1 = 1e6 / q1; tn = 1e6 / qn
    Fs[b] = (t1 - tn) / t1
    print('band %s ef=%-3d T1 %6.0f qps (%5.2f us/q, recall %.4f) | T0n %6.0f qps (%5.2f us/q, recall %.4f) | T0g %6.0f qps | F=%5.1f%%  (T1-T0g)/T1=%5.1f%%' % (
        b, e, q1, t1, S[('T1', e)][1], qn, tn, S[('T0n', e)][1], S[('T0g', e)][0], 100 * Fs[b], 100 * (t1 - 1e6 / S[('T0g', e)][0]) / t1))
nlow = sum(1 for b in bands if Fs[b] < 0.08)
print('G0: F<8%% in %d of 4 bands => %s' % (nlow, 'KILL (案1/案2 stop)' if nlow >= 3 else 'PASS (not killed)'))
print("\n== G0': equal-recall envelope of T0 configs (T0g, T0R16..96) vs T1 at the band recall (interp ln(QPS) vs recall_annb over the ef sweep)")
efs = sorted({e for (_, e) in S})
def at(v, tgt):
    pts = sorted((S[(v, e)][1], S[(v, e)][0], e) for e in efs if (v, e) in S)
    if pts[-1][0] < tgt: return None, 'NA(max recall %.4f<target)' % pts[-1][0]
    if pts[0][0] >= tgt: return pts[0][1], 'lowest-ef pt (recall %.4f>=target, no interpolation)' % pts[0][0]
    for (r0, q0, e0), (r1, q1_, e1) in zip(pts, pts[1:]):
        if r0 <= tgt <= r1:
            w = 0 if r1 == r0 else (tgt - r0) / (r1 - r0); return math.exp((1 - w) * math.log(q0) + w * math.log(q1_)), 'interp ef %d..%d' % (e0, e1)
T0 = ['T0g'] + ['T0R%d' % r for r in (16, 32, 48, 64, 96)]
gains = {}
for b in bands:
    tgt = S[('T1', bef[b])][1]; q1 = S[('T1', bef[b])][0]; best = (None, None)
    print('band %s target recall_annb=%.4f  T1 qps=%.0f' % (b, tgt, q1))
    for v in T0:
        q, why = at(v, tgt); print('   %-6s %s  %s' % (v, ('%8.0f qps (%+5.1f%%)' % (q, 100 * (q / q1 - 1))) if q else '   n/a            ', why))
        if q and (best[0] is None or q > best[0]): best = (q, v)
    gains[b] = best[0] / q1 - 1 if best[0] else None
    print('   envelope best=%s  gain=%s' % (best[1], '%+.1f%%' % (100 * gains[b]) if best[0] else 'n/a'))
ok = all(g is not None and g <= 0.02 for g in gains.values())
print("G0': envelope gain <= +2%% in ALL bands => %s" % ('KILL 案2' if ok else 'PASS (案2 not killed)'))
print('\n== paired per-round ratio (same round, same core): QPS(variant)/QPS(T1) at band ef, min / median / max over 5 rounds')
P = collections.defaultdict(dict)
for r in rows: P[(r['var'], r['ef'], r['rnd'])] = r['qps']
for b in bands:
    e = bef[b]
    for v in ['T0g', 'T0n', 'T0R32', 'T0R64']:
        x = sorted(P[(v, e, k)] / P[('T1', e, k)] for k in range(5))
        print('band %s ef=%-3d %-6s ratio min=%.3f med=%.3f max=%.3f  (rounds with ratio>1: %d/5)' % (b, e, v, x[0], x[2], x[-1], sum(1 for y in x if y > 1)))
print('\n== G1: AF_PROFILE setup breakdown (us/query), T1 variant, profile build')
for f in sorted(glob.glob(D + '/profile/*.txt')):
    o = open(f).read(); m = re.search(r'\[AF_PROFILE\] n=(\d+) setup=([\d.]+) \(srht=([\d.]+) 2lv=([\d.]+) enc=([\d.]+) lut=([\d.]+)\) seed=([\d.]+) \(.*?\) dabs=([\d.]+) refine=([\d.]+) expand=([\d.]+) rerank=([\d.]+)', o)
    if not m: print(os.path.basename(f), 'NO PROFILE LINE'); continue
    n = int(m.group(1)); setup, srht, lv, enc, lut, seed, dabs, refine, expand, rerank = map(float, m.groups()[1:])
    tot = setup + seed + dabs + refine + expand + rerank   # AF_ADD laps are consecutive; sum = profiled per-query time
    q = re.search(r'agg_QPS\s*=\s*([\d.]+)', o); g = re.search(r'\[AF_GATHER\][^\n]*', o)
    print('%-22s n=%d setup=%.2f (srht=%.2f 2lv=%.2f enc=%.2f lut=%.2f) seed=%.2f dabs=%.2f refine=%.2f expand=%.2f rerank=%.2f | sum=%.2f us | (enc+lut)/sum=%.1f%%  agg_QPS(prof build)=%s  %s' % (
        os.path.basename(f), n, setup, srht, lv, enc, lut, seed, dabs, refine, expand, rerank, tot, 100 * (enc + lut) / tot, q.group(1) if q else '?', g.group(0)[:70] if g else ''))
