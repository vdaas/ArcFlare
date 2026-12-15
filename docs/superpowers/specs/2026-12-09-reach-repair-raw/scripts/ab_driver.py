"""Interleaved same-index A/B/A2 driver (solo 1T, taskset-pinned, flock-serialized).
arms: A = unrepaired index, A2 = same index again (A/A null), B = repaired copy.
usage: ab_driver.py calib <ds> | ab_driver.py run <ds> <reps> [contend_n]"""
import json, os, random, re, statistics, subprocess, sys, time
WT = os.path.realpath("/tmp/reach-bb/..")
sys.path.insert(0, os.path.join(WT, "scripts"))
import ci_compare_bench as C

CLI = os.path.join(WT, "build-new/cmd/arcflare")
CORE = os.environ.get("AB_CORE", "81")
DATA = "/tmp/reach-data"
IDX = {"A": "/tmp/reach-idx/{ds}", "A2": "/tmp/reach-idx/{ds}", "B": "/tmp/reach-idx-rep/{ds}"}
OUT = "/tmp/reach-sp/s1"
os.makedirs(OUT, exist_ok=True)


def cfg_cmd(ds, ef, rn, idx, contend=0):
    af = C.DATASETS[ds]["af"]
    h5 = f"{DATA}/{C.DATASETS[ds]['hdf5']}"
    if af["mode"] == "sq4u":
        flags = ["--hnsw-seed=1", "--sq4u=1", "--pf2hop=1", f"--rerank-n={rn}"]
        pos = C.make_arcflare_pos(np_=1, ef=ef, threads=1, beam_mode="sq4u", teps=-1.0)
    else:
        flags = ["--hnsw-seed=1", "--perdim-sq8=1", f"--rerank-n={int(af.get('rerank_n', 0))}"]
        pos = C.make_arcflare_pos(np_=1, ef=ef, ncs=64, psm=24, threads=1, beam_mode="fp16")
    if contend:
        flags.append(f"--contend={contend}")
    return ["flock", "/tmp/arcflare-bench.lock", "taskset", "-c", CORE, CLI, "bench"] + flags + [idx, h5] + pos


def run1(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    txt = p.stdout + "\n" + p.stderr
    q = re.search(r"agg_QPS\s*=\s*([0-9.]+)", txt)
    r = re.search(r"recall_annb\s*=\s*([0-9.]+)", txt)
    if p.returncode not in (0, 1) or not q or not r:
        raise RuntimeError(txt[-800:])
    return float(q.group(1)), float(r.group(1))


def sweeps(ds):
    af = C.DATASETS[ds]["af"]
    out = []
    for sw in af["sweeps_full"]:
        if isinstance(sw, (tuple, list)):
            out.append((int(sw[0]), int(sw[1])))
        else:
            out.append((int(sw), int(af.get("rerank_n", 0))))
    return out


if sys.argv[1] == "calib":
    ds = sys.argv[2]
    rows = []
    for ef, rn in sweeps(ds):
        q, r = run1(cfg_cmd(ds, ef, rn, IDX["A"].format(ds=ds)))
        rows.append({"ef": ef, "rn": rn, "qps": q, "recall": r})
        print(json.dumps(rows[-1]), flush=True)
    json.dump(rows, open(f"{OUT}/{ds}.calib.json", "w"))
else:
    ds, reps = sys.argv[2], int(sys.argv[3])
    contend = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    bands = json.load(open(f"{OUT}/{ds}.bands.json"))  # {"0.90": {"ef":..,"rn":..}, ...}
    raw = []
    tag = f"{ds}.contend{contend}" if contend else ds
    with open(f"{OUT}/{tag}.raw.jsonl", "w") as f:
        for rep in range(reps):
            for band, c in bands.items():
                arms = ["A", "A2", "B"]
                random.shuffle(arms)
                for arm in arms:
                    q, r = run1(cfg_cmd(ds, c["ef"], c["rn"], IDX[arm].format(ds=ds), contend))
                    rec = {"rep": rep, "band": band, "arm": arm, "qps": q, "recall": r, "t": time.time()}
                    f.write(json.dumps(rec) + "\n"); f.flush()
                    raw.append(rec)
    print("done", len(raw))
