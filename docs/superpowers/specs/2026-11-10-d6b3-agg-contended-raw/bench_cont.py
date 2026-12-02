#!/usr/bin/env python3
# BENCH DRIVER (not a recompute command): D6/B3 agg contended investigation (2026-11-10). Style follows
# 2026-11-08-d6b3-agg-meas-raw/bench_d6b3agg.py: flock /tmp/dig5_bench.lock, `taskset -c 0-31` + --contend=30 (measured core 0),
# busy<=4 on cores 0..31, order alternated per round, rc recorded for EVERY run, nothing dropped or retried.
# env: BIN=<ann_bench> IDX=<dir containing sift-b1/>
# usage: bench_cont.py <exp> <out.jsonl> [pairs_per_band=10] [bands=24,40,48,128]
#   null  T1 vs T1 (same binary, same design)                      -> A/A null for the contended paired design
#   q1    T1 vs AGG(frozen ef,R, pf=1)
#   t0g   T1 vs T0g (AF_IMPLICIT_RERANK=0, full gather, no new code)
#   pf0   T1 vs AGG(frozen R, pf=0)
#   rsm   T1 vs AGG R=16 vs AGG R=32 (3-arm group, rotated)       (recall differs: recorded)
#   bg    T1 vs AGG(frozen R), background threads forced to T1 (--contend-bg-t1=1)  (needs the bench-flag binary)
#   bgnull T1 vs T1 both with --contend-bg-t1=1
import fcntl, json, os, re, subprocess, sys, time
BIN = os.environ['BIN']; IDX = os.environ['IDX']
H5 = '/home/kpango/go/src/github.com/vdaas/ann-benchmarks/data/sift-128-euclidean.hdf5'
LOCK = '/tmp/dig5_bench.lock'
HERE = os.path.dirname(os.path.abspath(__file__))
FZ = json.load(open(os.path.join(HERE, 'frozen.json')))
BASEF = ['--hnsw-seed=1', '--sq4u=1', '--pf2hop=1']

def T1(ef, tag='T1', bg=False): return dict(name=tag, ef=ef, flags=BASEF, impl='1', bg=bg)
def T0g(ef): return dict(name='T0g', ef=ef, flags=BASEF, impl='0', bg=False)
def AGG(ef, R, pf=1, bg=False):
    return dict(name='AGG_R%d_pf%d' % (R, pf), ef=ef, R=R, pf=pf, impl='1', bg=bg,
                flags=BASEF + ['--d6b3-agg=1', '--rerank-n=%d' % R, '--d6b3-pf=%d' % pf])

def util():
    r = {}
    for l in open('/proc/stat'):
        if l.startswith('cpu') and l[3].isdigit():
            f = l.split(); v = list(map(int, f[1:])); r[int(f[0][3:])] = (sum(v), v[3] + v[4])
    return r
def busy(lo, hi):
    a = util(); time.sleep(1.0); b = util()
    u = {c: 1 - (b[c][1]-a[c][1]) / max(1, b[c][0]-a[c][0]) for c in a if lo <= c <= hi}
    return sum(1 for x in u.values() if x > 0.5)

def run_once(arm):
    cmd = [BIN, IDX + '/sift-b1', H5, '10', '1', str(arm['ef']), '128', '8', '-1', '-1.0', '-1.0', '1', 'sq4'] + arm['flags'] + ['--contend=30']
    if arm['bg']: cmd.append('--contend-bg-t1=1')
    env = dict(os.environ, AF_IMPLICIT_RERANK=arm['impl'])
    while True:
        with open(LOCK, 'a') as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            nb = busy(0, 31)
            if nb <= 4:
                p = subprocess.run(['taskset', '-c', '0-31'] + cmd, capture_output=True, text=True, env=env); break
        time.sleep(20)
    o = p.stdout + p.stderr
    q = re.search(r'agg_QPS\s*=\s*([\d.]+)', o); r = re.search(r'recall_id\s*=\s*([\d.]+)\s+recall_annb\s*=\s*([\d.]+)', o)
    pr = re.search(r'sq4u_evals=(\d+) sq4u_beam_evals=(\d+)', o); ex = re.search(r'exact_trav=(\d+)', o)
    rec = dict(arm=arm['name'], ef=arm['ef'], R=arm.get('R'), pf=arm.get('pf'), impl=arm['impl'], bg_t1=arm['bg'], busy=nb,
               cmd=' '.join(cmd[1:]), t=time.time(), rc=p.returncode,
               qps=float(q.group(1)) if q else None, recall_id=float(r.group(1)) if r else None,
               recall_annb=float(r.group(2)) if r else None,
               sq4u_beam_evals=int(pr.group(2)) if pr else None, beam_not_taken=('BEAM PATH NOT TAKEN' in o),
               d6b3_line=('[D6b3]' in o), exact_trav_probe=int(ex.group(1)) if ex else None, result_block=bool(q and r))
    if p.returncode not in (0, 1) or not (q and r):
        rec['stderr'] = p.stderr[-4000:]; rec['stdout_tail'] = p.stdout[-2000:]
    return rec

def groups(exp, b, rnd):
    f = FZ[str(b)]; ef, R = f['ef'], f['R']
    if exp == 'null': g = [T1(b, 'T1a'), T1(b, 'T1b')]
    elif exp == 'q1': g = [T1(b), AGG(ef, R)]
    elif exp == 't0g': g = [T1(b), T0g(b)]
    elif exp == 'pf0': g = [T1(b), AGG(ef, R, 0)]
    elif exp == 'rsm': g = [T1(b), AGG(ef, 16), AGG(ef, 32)]
    elif exp == 'bg': g = [T1(b, 'T1', True), AGG(ef, R, 1, True)]
    elif exp == 'bgnull': g = [T1(b, 'T1a', True), T1(b, 'T1b', True)]
    else: sys.exit('unknown exp')
    return g if rnd % 2 == 0 else g[::-1] if len(g) == 2 else g[rnd % len(g):] + g[:rnd % len(g)]

def main():
    exp, out = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    bands = [int(x) for x in sys.argv[4].split(',')] if len(sys.argv) > 4 else [24, 40, 48, 128]
    with open(out, 'a') as fo:
        for rnd in range(n):
            for b in bands:
                for pos, arm in enumerate(groups(exp, b, rnd)):
                    rec = run_once(arm); rec.update(exp=exp, band=b, rnd=rnd, pos=pos)
                    fo.write(json.dumps(rec) + '\n'); fo.flush()
    print('done')
main()
