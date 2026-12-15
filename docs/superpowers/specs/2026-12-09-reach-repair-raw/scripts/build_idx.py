"""Build benchmark-path indices exactly as scripts/ci_compare_bench.py benchmark_arcflare() does
(build_index M=0 -> hnswlib graft with graft_reorder -> sq4u-build), then run bench_reach_probe."""
import subprocess, sys, time
from pathlib import Path

WT = Path("/tmp/reach-bb").resolve().parent  # worktree root
sys.path.insert(0, str(WT / "scripts"))
import ci_compare_bench as C

BUILD = Path("/tmp/reach-bb")
DATA = Path("/tmp/reach-data")
import os
OUT = Path(os.environ.get("REACH_OUT", "/tmp/reach-idx"))
NTHR = int(os.environ.get("REACH_NTHR", "24"))
cli = BUILD / "cmd" / "arcflare"
bidx = BUILD / "tests" / "build_index"
graft = BUILD / "tests" / "graft_hnsw_graph"
probe = BUILD / "tests" / "bench_reach_probe"

for ds in sys.argv[1:]:
    cfg = C.DATASETS[ds]["af"]
    h5 = DATA / C.DATASETS[ds]["hdf5"]
    idx = OUT / ds
    idx.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if not (idx / "aqindex").exists():
        subprocess.run([str(bidx), str(h5), str(idx), "0", str(cfg["K"]), str(cfg["alpha"]),
                        cfg["metric"], "none", "0", str(NTHR), "50000"], check=True)
    hnsw_m = int(cfg.get("hnsw_m", 24 if cfg["M"] == 48 else 32))
    C.build_hnsw_graft_if_needed(graft, idx, h5, cfg["metric"], NTHR, hnsw_m=hnsw_m,
                                 ef_construction=int(cfg.get("ef_construction", 400)),
                                 graft_reorder=str(cfg.get("graft_reorder", "none")))
    if cfg["mode"] == "sq4u" and not (idx / "mt_sq4u.bin").exists():
        pca = int(cfg.get("pca_dim", 0))
        subprocess.run([str(cli), "sq4u-build", str(idx)] + ([f"--pca-dim={pca}"] if pca > 0 else []), check=True)
    print(f"[build] {ds} done in {time.time()-t0:.0f}s", flush=True)
    with open(os.environ.get("REACH_PROBE_DIR", "/tmp/reach-sp/s0") + f"/{ds}.txt", "w") as f:
        subprocess.run([str(probe), str(idx), str(h5), cfg["mode"], "64"], stdout=f, stderr=subprocess.STDOUT, check=True)
    print(f"[probe] {ds} -> /tmp/reach-sp/s0/{ds}.txt", flush=True)
