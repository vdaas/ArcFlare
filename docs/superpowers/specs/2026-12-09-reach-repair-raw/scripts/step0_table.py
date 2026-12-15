import re, sys
ds = ["fashion-mnist-784-euclidean", "mnist-784-euclidean", "lastfm-64-dot", "nytimes-256-angular",
      "glove-25-angular", "sift-128-euclidean", "gist-960-euclidean"]
d0 = sys.argv[1]
print("| dataset | live | avg deg | zero in-deg | unreached from entry_points_ | unreached from seed union (frac) | top-10 GT pairs unreached | pairs |")
print("|---|---|---|---|---|---|---|---|")
for d in ds:
    t = open(f"{d0}/{d}.txt").read()
    f = lambda pat: re.search(pat, t, re.M).groups()
    live = f(r"^live = (\d+)")[0]
    deg = f(r"^avg_deg = ([\d.]+)")[0]
    zi = f(r"^zero_indeg_live = (\d+)")[0]
    ue = f(r"unreached\[entry_points_\] = (\d+)")[0]
    uu, fr = f(r"unreached\[union_seed_set\] = (\d+)  frac = ([\d.]+)")
    gu, gf = f(r"gt_pairs_unreached_from_seeds = (\d+)  frac = ([\d.]+)")
    gp = f(r"^gt_pairs = (\d+)")[0]
    print(f"| {d} | {live} | {deg} | {zi} | {ue} | {uu} ({float(fr)*100:.4f} %) | {gu} ({float(gf):.1e}) | {gp} |")
