#!/usr/bin/env python3
# BENCH DRIVER (not a recompute command): D6/B3 agg measurement. Style follows 2026-11-07-d6b3-step0-raw/bench_d6b3.py and
# 2026-11-06-sq4u-raw/phase2-bench_sq4u.py (flock /tmp/dig5_bench.lock, taskset pin, idle core 16..63 with busy<=4,
# arm order rotated/alternated, rc recorded for EVERY run; rc=1 only means recall<0.99; nothing dropped or retried here).
# env: BIN=<new ann_bench> BASEBIN=<base 7275381 ann_bench (aa only)> IDX=<dir containing sift-b1/ and fashion-b1/>
# usage:
#   aa    <out> [rounds=10]                        base vs new binary, flag off, T1 at the 4 band ef (same core per pair)
#   sel   <out> [rounds=5]                         sweep T1 + AGG(ef,R) over SEL_EF x SEL_R
#   conf  <frozen.json> <out> [rounds=10] [pf=1]   paired T1(ef_T1) vs AGG(ef,R,pf) per band
#   pf    <frozen.json> <out> [rounds=10]          paired AGG pf=1 vs pf=0 at the chosen (ef,R) per band
#   cont  <frozen.json> <out> [pairs_per_band=10] [pf=1]  --contend=30, taskset 0-31, T1 vs AGG alternated per pair
#   contpf <frozen.json> <out> [pairs_per_band=10]        contended AGG pf=1 vs pf=0 (secondary)
#   fsweep <out> [rounds=3]                        fashion T1 ef sweep (to pick bands)
#   fconf <fbands.json> <out> [rounds=5]           fashion paired T1(ef) vs AGG(ef,R=0)
import fcntl, json, os, re, subprocess, sys, time
BIN = os.environ['BIN']; BASEBIN = os.environ.get('BASEBIN'); IDX = os.environ['IDX']
AB = '/home/kpango/go/src/github.com/vdaas/ann-benchmarks/data/'
H5 = {'sift': AB + 'sift-128-euclidean.hdf5', 'fashion': AB + 'fashion-mnist-784-euclidean.hdf5'}
LOCK = '/tmp/dig5_bench.lock'
BAND_EF = [24, 40, 48, 128]              # T1 band points (Step 0: recall 0.9179/0.9640/0.9743/0.9969)
SEL_EF = [24, 32, 40, 48, 64, 96, 128, 192]
SEL_R = [0, 16, 32, 48, 64, 96]
FSWEEP_EF = [6, 8, 12, 16, 24, 32, 48, 64, 96, 128]
BASEF = ['--hnsw-seed=1', '--sq4u=1', '--pf2hop=1']

def T1(ef, binkey='new'): return dict(name='T1', ef=ef, flags=BASEF, bin=binkey)
def AGG(ef, R, pf=1): return dict(name='AGG_R%d_pf%d' % (R, pf), ef=ef, R=R, pf=pf, bin='new',
                                  flags=BASEF + ['--d6b3-agg=1', '--rerank-n=%d' % R, '--d6b3-pf=%d' % pf])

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
    ex = re.search(r'exact_trav=(\d+)', o)
    rec.update(qps=float(q.group(1)) if q else None, recall_id=float(r.group(1)) if r else None,
               recall_annb=float(r.group(2)) if r else None, rc=p.returncode,
               sq4u_evals=int(pr.group(1)) if pr else None, sq4u_beam_evals=int(pr.group(2)) if pr else None,
               beam_not_taken=('BEAM PATH NOT TAKEN' in o), d6b3_line=('[D6b3]' in o),
               exact_trav_probe=int(ex.group(1)) if ex else None, result_block=bool(q and r))
    if p.returncode not in (0, 1) or not (q and r):
        rec['stderr'] = p.stderr[-4000:]; rec['stdout_tail'] = p.stdout[-2000:]

def run_once(ds, arm, mode='solo', pref_core=None):
    binp = BASEBIN if arm['bin'] == 'base' else BIN
    cmd = [binp, IDX + '/' + ds + '-b1', H5[ds], '10', '1', str(arm['ef']), '128', '8', '-1', '-1.0', '-1.0', '1', 'sq4'] + arm['flags']
    if mode == 'cont': cmd += ['--contend=30']
    env = dict(os.environ, AF_IMPLICIT_RERANK='1')
    while True:
        with open(LOCK, 'a') as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            if mode == 'cont':
                nb, idle = busy_and_idle(0, 31); ok = nb <= 4; core = 0; pre = ['taskset', '-c', '0-31']
            else:
                nb, idle = busy_and_idle(16, 63); ok = nb <= 4 and bool(idle)
                core = pref_core if (ok and pref_core in idle) else (idle[0] if ok else -1)
                pre = ['taskset', '-c', str(core)]
            if ok:
                p = subprocess.run(pre + cmd, capture_output=True, text=True, env=env); break
        time.sleep(20)
    rec = dict(ds=ds, mode=mode, arm=arm['name'], bin=arm['bin'], ef=arm['ef'], R=arm.get('R'), pf=arm.get('pf'),
               core=core, busy=nb, cmd=' '.join(cmd[1:]), t=time.time())
    parse(p.stdout + p.stderr, p, rec)
    return rec

def emit(fo, ds, group, mode, rnd, **extra):
    core = None
    for arm in group:
        rec = run_once(ds, arm, mode, core); rec['rnd'] = rnd; rec.update(extra); core = rec['core']
        fo.write(json.dumps(rec) + '\n'); fo.flush()

def pair(rnd, a, b): return [a, b] if rnd % 2 == 0 else [b, a]   # order alternated per round

def main():
    m = sys.argv[1]
    if m == 'aa':
        out = sys.argv[2]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 10
        with open(out, 'a') as fo:
            for rnd in range(n):
                for ef in BAND_EF:
                    emit(fo, 'sift', pair(rnd, T1(ef, 'base'), T1(ef, 'new')), 'solo', rnd, band_ef=ef)
    elif m == 'sel':
        out = sys.argv[2]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 5
        with open(out, 'a') as fo:
            for rnd in range(n):
                for ef in SEL_EF:
                    arms = [T1(ef)] + [AGG(ef, R) for R in SEL_R]
                    arms = arms[rnd % len(arms):] + arms[:rnd % len(arms)]
                    emit(fo, 'sift', arms, 'solo', rnd)
    elif m in ('conf', 'pf', 'cont', 'contpf'):
        fz = json.load(open(sys.argv[2])); out = sys.argv[3]
        n = int(sys.argv[4]) if len(sys.argv) > 4 else 10
        pfv = int(sys.argv[5]) if len(sys.argv) > 5 else 1
        mode = 'cont' if m.startswith('cont') else 'solo'
        with open(out, 'a') as fo:
            for rnd in range(n):
                for b in BAND_EF:
                    c = fz[str(b)]
                    if m in ('conf', 'cont'): g = pair(rnd, T1(b), AGG(c['ef'], c['R'], pfv))
                    else: g = pair(rnd, AGG(c['ef'], c['R'], 1), AGG(c['ef'], c['R'], 0))
                    emit(fo, 'sift', g, mode, rnd, band=b)
    elif m == 'fsweep':
        out = sys.argv[2]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 3
        with open(out, 'a') as fo:
            for rnd in range(n):
                for ef in FSWEEP_EF: emit(fo, 'fashion', [T1(ef)], 'solo', rnd)
    elif m == 'fconf':
        fb = json.load(open(sys.argv[2])); out = sys.argv[3]; n = int(sys.argv[4]) if len(sys.argv) > 4 else 5
        with open(out, 'a') as fo:
            for rnd in range(n):
                for b in sorted(fb):
                    ef = fb[b]['ef']
                    emit(fo, 'fashion', pair(rnd, T1(ef), AGG(ef, 0)), 'solo', rnd, band=b)
    else: sys.exit('unknown mode')
    print('done')
main()
