#!/usr/bin/env python3
"""ab.py : flock-serialized interleaved A/B driver for arcflare bench (sq4u champion path).

arm spec: name=bin,idx,hdf5[,ENV=VAL;ENV=VAL]
  ab.py sweep  <out.jsonl> <ds> <mode> <reps> arm...        # per-ef recall+QPS for every arm (round-robin)
  ab.py pairs  <out.jsonl> <ds> <mode> <npairs> <A_name:ef_a:rn_a> <B_name:ef_b:rn_b> [band] arm...
"""
import json, os, re, subprocess, sys, time

LOCK = "/tmp/arcflare-bench.lock"
GRID = {
    "sift": [(16, 20), (20, 20), (22, 20), (28, 24), (34, 32), (48, 40), (64, 48), (85, 48), (110, 64), (128, 80), (160, 80), (220, 80)],
    "nytimes": [(32, 32), (40, 32), (50, 32), (56, 32), (70, 48), (96, 48), (130, 48), (170, 48), (240, 64), (320, 64), (450, 80), (600, 80), (800, 96), (960, 96), (1300, 96)],
    "fashion": [(10, 24), (12, 24), (13, 28), (16, 24), (20, 28), (26, 32), (29, 32), (32, 36), (40, 48)],
}


def busy_cores(lo, hi, dt=0.5):
    def snap():
        out = {}
        for ln in open("/proc/stat"):
            m = re.match(r"cpu(\d+) (.*)", ln)
            if m:
                v = list(map(int, m.group(2).split()))
                out[int(m.group(1))] = (sum(v), v[3] + v[4])
        return out
    a = snap(); time.sleep(dt); b = snap()
    util = {}
    for c in a:
        t = b[c][0] - a[c][0]
        util[c] = 0.0 if t <= 0 else 1.0 - (b[c][1] - a[c][1]) / t
    return util


def pick_solo_core():
    u = busy_cores(0, 0)
    cands = [c for c in range(32, 64) if u.get(c, 1) < 0.05]
    return (cands[int(time.time()) % len(cands)] if cands else 40), sum(1 for c in u if u[c] > 0.5)


def run(arm, ef, rn, mode, core, extra_env=None):
    name, (binp, idx, hdf5, env) = arm
    pos = ["10", "1", str(ef), "128", "24", "1", "sq4u", "0.0", "-1", "0", "-1.0", "-1.0"]
    flags = ["--hnsw-seed=1", "--sq4u=1", "--pf2hop=1", f"--rerank-n={rn}"]
    if mode == "cont":
        flags.append("--contend=30")
        cpus = "0-31"
    else:
        cpus = str(core)
    if "FLAGS" in env:
        flags += env["FLAGS"].split()
    cmd = ["flock", "-x", LOCK, "taskset", "-c", cpus, binp, "bench"] + flags + [idx, hdf5] + pos
    e = os.environ.copy()
    e.update({k: v for k, v in env.items() if k != "FLAGS"})
    if extra_env:
        e.update(extra_env)
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, env=e)
    txt = p.stdout + p.stderr
    q = re.search(r"agg_QPS\s*=\s*([0-9.]+)", txt)
    r = re.search(r"recall_annb\s*=\s*([0-9.]+)", txt)
    warn = ("BEAM PATH NOT TAKEN" in txt) or ("hnsw_seed" in txt and "falling back" in txt.lower())
    return dict(arm=name, ef=ef, rn=rn, mode=mode, core=core, qps=float(q.group(1)) if q else None,
                recall=float(r.group(1)) if r else None, rc=p.returncode, warn=warn, wall=round(time.time() - t0, 1),
                busy=sum(1 for c, v in busy_cores(0, 0, 0.3).items() if v > 0.5) if False else None)


def parse_arms(specs):
    arms = {}
    for s in specs:
        n, rest = s.split("=", 1)
        parts = rest.split(",")
        env = {}
        if len(parts) > 3:
            for kv in parts[3].split(";"):
                k, v = kv.split(":", 1)
                env[k] = v
        arms[n] = (parts[0], parts[1], parts[2], env)
    return arms


def main():
    cmd, out, ds, mode, n = sys.argv[1:6]
    n = int(n)
    if cmd == "sweep":
        arms = list(parse_arms(sys.argv[6:]).items())
        with open(out, "a") as fo:
            for rep in range(n):
                for ef, rn in (json.loads(os.environ["GRID_JSON"]) if "GRID_JSON" in os.environ else GRID[ds]):
                    order = arms if rep % 2 == 0 else arms[::-1]
                    core, nb = pick_solo_core()
                    for arm in order:
                        r = run(arm, ef, rn, mode, core)
                        r.update(rep=rep, ds=ds, busy_cores=nb, load=os.getloadavg()[0])
                        fo.write(json.dumps(r) + "\n"); fo.flush()
                        print(r, flush=True)
    elif cmd == "multi":
        # multi <out> <ds> <mode> <n> <band> role=arm:ef:rn ... -- arm specs ; first role is the reference
        band = sys.argv[6]
        sep = sys.argv.index("--")
        roles = [r.split("=") for r in sys.argv[7:sep]]
        arms = parse_arms(sys.argv[sep + 1:])
        spec = []
        for role, v in roles:
            nm, ef, rn = v.split(":")
            spec.append((role, nm, int(ef), int(rn)))
        with open(out, "a") as fo:
            for i in range(n):
                core, nb = pick_solo_core()
                k = i % len(spec)
                seq = spec[k:] + spec[:k]          # rotate start so every arm leads equally often
                if (i // len(spec)) % 2: seq = seq[::-1]
                for role, nm, ef, rn in seq:
                    r = run((nm, arms[nm]), ef, rn, mode, core)
                    r.update(pair=i, band=band, ds=ds, busy_cores=nb, load=os.getloadavg()[0], role=role)
                    fo.write(json.dumps(r) + "\n"); fo.flush()
    elif cmd == "pairs":
        a_spec, b_spec = sys.argv[6], sys.argv[7]
        band = sys.argv[8]
        arms = parse_arms(sys.argv[9:])
        an, aef, arn = a_spec.split(":")
        bn, bef, brn = b_spec.split(":")
        with open(out, "a") as fo:
            for i in range(n):
                core, nb = pick_solo_core()
                seq = [("A", an, int(aef), int(arn)), ("B", bn, int(bef), int(brn))]
                if i % 2: seq = seq[::-1]
                for role, nm, ef, rn in seq:
                    r = run((nm, arms[nm]), ef, rn, mode, core)
                    r.update(pair=i, band=band, ds=ds, busy_cores=nb, load=os.getloadavg()[0], role=role)
                    fo.write(json.dumps(r) + "\n"); fo.flush()
                    print(r, flush=True)


main()
