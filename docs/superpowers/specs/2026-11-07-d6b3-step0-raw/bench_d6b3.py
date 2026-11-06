#!/usr/bin/env python3
# BENCH DRIVER (not a recompute command): D6/B3 step0, sift solo 1T. Adapted from 2026-11-06-sq4u-raw/phase2-bench_sq4u.py.
# usage: BIN=<ann_bench> IDX=<dir containing sift-b1/ with mt_sq4u.bin> bench_d6b3.py <out.jsonl> [runs=5]
#   1T pinned to one idle core in 16..63 (taskset), flock-serialised (/tmp/dig5_bench.lock), rounds interleaved over ef,
#   variant order rotated per round. rc recorded for EVERY run (rc=1 only means recall<0.99, cmd/sub_bench.hpp). Nothing dropped.
# base path hs_u_pf2 = --hnsw-seed=1 --sq4u=1 --pf2hop=1
import fcntl, json, os, re, subprocess, sys, time
BIN = os.environ['BIN']; IDX = os.environ['IDX']
H5 = '/home/kpango/go/src/github.com/vdaas/ann-benchmarks/data/sift-128-euclidean.hdf5'
LOCK = '/tmp/dig5_bench.lock'
EF = [24, 32, 40, 48, 64, 96, 128, 192]
BASEF = ['--hnsw-seed=1', '--sq4u=1', '--pf2hop=1']
VAR = {'T1': ('1', []), 'T0n': ('0', ['--rerank-factor=-1']), 'T0g': ('0', [])}
for r in (16, 32, 48, 64, 96): VAR['T0R%d' % r] = ('0', ['--rerank-n=%d' % r])

def util():
    r = {}
    for l in open('/proc/stat'):
        if l.startswith('cpu') and l[3].isdigit():
            f = l.split(); v = list(map(int, f[1:])); r[int(f[0][3:])] = (sum(v), v[3] + v[4])
    return r
def busy_and_idle(lo, hi):
    a = util(); time.sleep(1.0); b = util()
    u = {c: 1 - (b[c][1]-a[c][1]) / max(1, b[c][0]-a[c][0]) for c in a if lo <= c <= hi}
    return sum(1 for x in u.values() if x > 0.5), [c for c, x in sorted(u.items()) if x < 0.05]

def parse(o, p, rec):
    q = re.search(r'agg_QPS\s*=\s*([\d.]+)', o); r = re.search(r'recall_id\s*=\s*([\d.]+)\s+recall_annb\s*=\s*([\d.]+)', o)
    pr = re.search(r'sq4u_evals=(\d+) sq4u_beam_evals=(\d+)', o)
    rec.update(qps=float(q.group(1)) if q else None, recall_id=float(r.group(1)) if r else None,
               recall_annb=float(r.group(2)) if r else None, rc=p.returncode,
               sq4u_evals=int(pr.group(1)) if pr else None, sq4u_beam_evals=int(pr.group(2)) if pr else None,
               beam_not_taken=('BEAM PATH NOT TAKEN' in o), result_block=bool(q and r))
    if p.returncode not in (0, 1) or not (q and r):
        rec['stderr'] = p.stderr[-4000:]; rec['stdout_tail'] = p.stdout[-2000:]

def run_once(vname, ef, pref_core=None):
    imp, extra = VAR[vname]
    cmd = [BIN, IDX + '/sift-b1', H5, '10', '1', str(ef), '128', '8', '-1', '-1.0', '-1.0', '1', 'sq4'] + BASEF + extra
    env = dict(os.environ, AF_IMPLICIT_RERANK=imp)
    while True:
        with open(LOCK, 'a') as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            nb, idle = busy_and_idle(16, 63); ok = nb <= 4 and bool(idle)
            core = pref_core if (ok and pref_core in idle) else (idle[0] if ok else -1)
            if ok:
                p = subprocess.run(['taskset', '-c', str(core)] + cmd, capture_output=True, text=True, env=env); break
        time.sleep(20)
    rec = dict(var=vname, ef=ef, core=core, busy=nb, implicit=imp, cmd=' '.join(cmd[1:]), t=time.time())
    parse(p.stdout + p.stderr, p, rec)
    return rec

out = sys.argv[1]; runs = int(sys.argv[2]) if len(sys.argv) > 2 else 5
names = list(VAR)
with open(out, 'a') as fo:
    for rnd in range(runs):
        for ef in EF:
            core = None
            for i in range(len(names)):
                v = names[(i + rnd) % len(names)]
                rec = run_once(v, ef, core); rec['rnd'] = rnd; core = rec['core']
                fo.write(json.dumps(rec) + '\n'); fo.flush()
print('done')
