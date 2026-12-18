#!/usr/bin/env python3
"""dd_analyze.py (dedup task; the plain name analyze.py is used by another agent in this shared scratchpad)
  sweep <jsonl> <armA> <armB>  equal-recall envelope ratio B/A (log-linear interp of per-ef medians)
  recall <jsonl> <armA> <armB> print recall per ef for both arms
  pick  <recall.jsonl> <ref_arm> <new_arm>  per band: ef_ref (smallest ef with recall>=band) and ef_new (smallest ef with recall >= recall_ref-0.0005)
  multi <jsonl>...             per (ds,mode,band): per-role pair ratios vs reference role 'A', null bootstrap from role 'A2'
"""
import json, sys, math, random, statistics as st
from collections import defaultdict

BANDS = [0.90, 0.95, 0.97, 0.99]


def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def per_ef(rows, arm):
    by = defaultdict(list)
    for r in rows:
        if r["arm"] == arm and r["qps"] is not None:
            by[(r["ef"], r["rn"])].append(r)
    return {k: (st.median(x["recall"] for x in v), st.median(x["qps"] for x in v), len(v), max(x["recall"] for x in v) - min(x["recall"] for x in v)) for k, v in by.items()}


def envelope(pe):
    pts = sorted((v[0], v[1]) for v in pe.values())
    out = []
    for p in sorted(pts, key=lambda t: -t[0]):
        if not out or p[1] > out[-1][1]:
            out.append(p)
    return sorted(out)


def interp(pts, b):
    xs = [(r, math.log(q)) for r, q in pts]
    for (r0, q0), (r1, q1) in zip(xs, xs[1:]):
        if r0 <= b <= r1 and r1 > r0:
            return math.exp(q0 + (q1 - q0) * (b - r0) / (r1 - r0))
    return None


def cmd_sweep(p, a, b):
    rows = load(p)
    pa, pb = per_ef(rows, a), per_ef(rows, b)
    for nm, pp in ((a, pa), (b, pb)):
        for k in sorted(pp):
            r, q, n, sp = pp[k]
            print(f"  {nm:8s} ef={k[0]:5d} rn={k[1]:3d} recall={r:.4f} qps={q:9.1f} n={n} spread={sp:.5f}")
    ea, eb = envelope(pa), envelope(pb)
    for band in BANDS:
        qa, qb = interp(ea, band), interp(eb, band)
        print(f"  band {band:.2f}: {a}={qa and round(qa)} {b}={qb and round(qb)} ratio={qb / qa if qa and qb else None}")


def cmd_pick(p, ref, new):
    rows = load(p)
    pr, pn = per_ef(rows, ref), per_ef(rows, new)
    res = {}
    for band in BANDS:
        cand = sorted((k for k, v in pr.items() if v[0] >= band), key=lambda k: k[0])
        if not cand:
            print(band, "ref arm never reaches band"); continue
        kr = cand[0]; rr = pr[kr][0]
        cn = sorted((k for k, v in pn.items() if v[0] >= rr - 0.0005), key=lambda k: k[0])
        kn = cn[0] if cn else None
        res[band] = (kr, rr, kn, pn[kn][0] if kn else None)
        print(f"band {band:.2f}: ref ef={kr[0]} rn={kr[1]} recall={rr:.4f} | new ef={kn[0] if kn else None} rn={kn[1] if kn else None} recall={res[band][3]}")
    return res


def boot(vals, n, B=4000, seed=1):
    rnd = random.Random(seed)
    m = sorted(st.median(rnd.choices(vals, k=n)) for _ in range(B))
    return m[int(0.025 * B)], m[int(0.975 * B)]


def cmd_multi(paths):
    rows = []
    for p in paths:
        rows += load(p)
    by = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        if r["qps"] is not None:
            by[(r["ds"], r["mode"], r["band"])][r["pair"]][r["role"]] = r
    for key in sorted(by):
        pairs = by[key]
        roles = sorted({ro for v in pairs.values() for ro in v} - {"A"})
        line = f"{key}: n={len(pairs)}"
        null = [v["A2"]["qps"] / v["A"]["qps"] for v in pairs.values() if "A" in v and "A2" in v]
        L = U = None
        if len(null) >= 5:
            L, U = boot(null, min(10, len(null)))
        for ro in roles:
            rs = [v[ro]["qps"] / v["A"]["qps"] for v in pairs.values() if "A" in v and ro in v]
            if not rs:
                continue
            med = st.median(rs)
            rec = sorted({v[ro]["recall"] for v in pairs.values() if ro in v})
            line += f"\n    {ro}: median={med:.4f} min={min(rs):.4f} max={max(rs):.4f} n={len(rs)} recall={rec}"
            if ro != "A2" and L is not None:
                line += f"  null[L={L:.4f},U={U:.4f}] {'>=L' if med >= L else 'BELOW_L'} {'>=1.0' if med >= 1.0 else '<1.0'}"
        recA = sorted({v["A"]["recall"] for v in pairs.values() if "A" in v})
        line += f"\n    A recall={recA}"
        print(line)


def main():
    c = sys.argv[1]
    if c == "sweep":
        cmd_sweep(*sys.argv[2:5])
    elif c == "pick":
        cmd_pick(*sys.argv[2:5])
    elif c == "multi":
        cmd_multi(sys.argv[2:])


main()
