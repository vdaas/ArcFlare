#!/usr/bin/env python3
# BENCH DRIVER (not a recompute command): T-sq4u phase 2. Adapted from bench_pf2hop.py.
# usage: bench_sq4u.py solo <sift|fashion> <out.jsonl> [runs=5]
#        bench_sq4u.py cont <pairs.json> <out.jsonl> [pairs_per_band=10]
#  solo: 1T pinned to one idle core in 16..63, flock-serialised, rounds interleaved over ef, variant order rotated per round.
#  cont: taskset -c 0-31 + --contend=30, hs/hs_u adjacent, order alternated per pair, bands interleaved per round.
# rc is recorded for EVERY run. NOTE: ann_bench returns (recall>=0.99 ? 0 : 1) (cmd/sub_bench.hpp:368), so rc=1 means only
# "recall<0.99". Anything else (no result block, rc not in {0,1}) keeps stderr in the record. Nothing is dropped or retried.
import fcntl, json, os, re, subprocess, sys, time
W = os.path.dirname(os.path.abspath(__file__))
IDX = W + '/idx'
AB = '/home/kpango/go/src/github.com/vdaas/ann-benchmarks'
BIN = os.environ['BIN']
LOCK = '/tmp/dig5_bench.lock'
H5 = {'sift': AB + '/data/sift-128-euclidean.hdf5', 'fashion': AB + '/data/fashion-mnist-784-euclidean.hdf5'}
EF = {'sift': [16, 20, 24, 32, 40, 48, 64, 96, 128, 192, 256],
      'fashion': [12, 16, 24, 32, 48, 64, 96, 128, 192]}
VAR = {'hs': ['--hnsw-seed=1'], 'hs_u': ['--hnsw-seed=1', '--sq4u=1'],
       'hs_pf2': ['--hnsw-seed=1', '--pf2hop=1'], 'hs_u_pf2': ['--hnsw-seed=1', '--sq4u=1', '--pf2hop=1']}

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
               beam_not_taken=('BEAM PATH NOT TAKEN' in o), hnsw_warn=('hnsw_seed requested but not applicable' in o),
               result_block=bool(q and r))
    if p.returncode not in (0, 1) or not (q and r):
        rec['stderr'] = p.stderr[-4000:]; rec['stdout_tail'] = p.stdout[-2000:]

def run_once(ds, vname, ef, mode, pref_core=None):
    cmd = [BIN, IDX + '/' + ds + '-b1', H5[ds], '10', '1', str(ef), '128', '8', '-1', '-1.0', '-1.0', '1', 'sq4'] + VAR[vname]
    if mode == 'cont': cmd += ['--contend=30']
    while True:
        with open(LOCK, 'a') as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            if mode == 'cont':
                nb, idle = busy_and_idle(0, 31); ok = nb <= 4; core = 0; pre = ['taskset', '-c', '0-31']
            else:
                nb, idle = busy_and_idle(16, 63); ok = nb <= 4 and bool(idle)
                core = pref_core if (ok and pref_core in idle) else (idle[0] if ok else -1)
                pre = ['taskset', '-c', str(core)] if ok else []
            if ok:
                p = subprocess.run(pre + cmd, capture_output=True, text=True); break
        time.sleep(20)
    rec = dict(ds=ds, mode=mode, fam=vname, ef=ef, core=core, busy=nb, cmd=' '.join(cmd[1:]), t=time.time())
    parse(p.stdout + p.stderr, p, rec)
    return rec

if sys.argv[1] == 'solo':
    ds, out = sys.argv[2], sys.argv[3]; runs = int(sys.argv[4]) if len(sys.argv) > 4 else 5
    names = ['hs', 'hs_u', 'hs_pf2', 'hs_u_pf2'] if ds == 'sift' else ['hs', 'hs_u']
    with open(out, 'a') as fo:
        for rnd in range(runs):
            for ef in EF[ds]:
                core = None
                for i in range(len(names)):
                    v = names[(i + rnd) % len(names)]
                    rec = run_once(ds, v, ef, 'solo', core); rec['rnd'] = rnd; core = rec['core']
                    fo.write(json.dumps(rec) + '\n'); fo.flush()
else:
    pairs = json.load(open(sys.argv[2])); out = sys.argv[3]; n = int(sys.argv[4]) if len(sys.argv) > 4 else 10
    with open(out, 'a') as fo:
        for rnd in range(n):
            for b in sorted(pairs):
                efc, efu = pairs[b]['ef_cur'], pairs[b]['ef_u']
                seq = [('hs', efc), ('hs_u', efu)] if rnd % 2 == 0 else [('hs_u', efu), ('hs', efc)]
                for v, ef in seq:
                    rec = run_once('sift', v, ef, 'cont'); rec.update(rnd=rnd, band=b)
                    fo.write(json.dumps(rec) + '\n'); fo.flush()
print('done')
