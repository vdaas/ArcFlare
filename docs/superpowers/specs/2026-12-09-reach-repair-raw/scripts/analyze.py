import json, statistics, sys, collections
import numpy as np

def load(path):
    rows = [json.loads(l) for l in open(path)]
    d = collections.defaultdict(dict)  # (rep, band) -> arm -> (qps, recall)
    for r in rows:
        d[(r["rep"], r["band"])][r["arm"]] = (r["qps"], r["recall"])
    return d

def analyze(path):
    d = load(path)
    bands = sorted({b for _, b in d})
    out = {}
    null_all = []
    for b in bands:
        reps = [k for k in d if k[1] == b and len(d[k]) == 3]
        rb = [d[k]["B"][0] / d[k]["A"][0] for k in reps]
        rn = [d[k]["A2"][0] / d[k]["A"][0] for k in reps]
        null_all += rn
        recA = {d[k]["A"][1] for k in reps}; recA2 = {d[k]["A2"][1] for k in reps}; recB = {d[k]["B"][1] for k in reps}
        qa = [d[k]["A"][0] for k in reps]; qa2 = [d[k]["A2"][0] for k in reps]; qb = [d[k]["B"][0] for k in reps]
        out[b] = dict(n=len(reps), med_B=statistics.median(rb), min_B=min(rb), max_B=max(rb), med_null=statistics.median(rn),
                      min_null=min(rn), max_null=max(rn), recA=sorted(recA), recA2=sorted(recA2), recB=sorted(recB),
                      best_B_over_A=max(qb) / max(qa), best_A2_over_A=max(qa2) / max(qa), medQ_A=statistics.median(qa),
                      medQ_A2=statistics.median(qa2), medQ_B=statistics.median(qb), rb=rb)
    lo5 = float(np.percentile(null_all, 5)) if null_all else float("nan")
    lo_min = min(null_all) if null_all else float("nan")
    return out, lo5, lo_min

if __name__ == "__main__":
    for path in sys.argv[1:]:
        out, lo5, lo_min = analyze(path)
        print(f"== {path}  (null pooled over bands: p5={lo5:.4f} min={lo_min:.4f})")
        allpass = True
        for b, o in out.items():
            ok_med = o["med_B"] >= 1.0
            ok_null = o["med_B"] >= lo5
            rec_ok = abs(o["recB"][0] - o["recA"][0]) <= 1e-4 and o["recA"] == o["recA2"]
            allpass &= ok_med and ok_null and rec_ok
            print(f" band {b}: n={o['n']} B/A med={o['med_B']:.4f} [{o['min_B']:.4f},{o['max_B']:.4f}]  null A2/A med={o['med_null']:.4f} [{o['min_null']:.4f},{o['max_null']:.4f}]"
                  f"  best-of B/A={o['best_B_over_A']:.4f} A2/A={o['best_A2_over_A']:.4f}  medQPS A={o['medQ_A']:.0f} A2={o['medQ_A2']:.0f} B={o['medQ_B']:.0f}"
                  f"  recall A={o['recA']} B={o['recB']}  rule: med>=1.0 {ok_med} med>=null_p5 {ok_null} recall_ok {rec_ok}")
        print(" RULE (all bands) :", "PASS" if allpass else "FAIL")
