#!/bin/bash
# Regenerates every number in docs/superpowers/specs/2026-11-08-d6b3-agg-meas.md from the jsonl files here. Run from the repo root.
set -e
cd docs/superpowers/specs/2026-11-08-d6b3-agg-meas-raw
{
python3 -I calibrate_cont.py
echo "=== A/A before remedy (aa.jsonl)";  python3 -I analyze_aa.py aa.jsonl
echo "=== A/A after remedy (aa2.jsonl)";  python3 -I analyze_aa.py aa2.jsonl
echo "=== selection (frozen.json is rewritten identically)"
python3 -I analyze_sel.py sel.jsonl /tmp/frozen-recompute.json > /dev/null
cmp /tmp/frozen-recompute.json frozen.json && echo "frozen.json identical"
echo "=== solo confirmation";     python3 -I analyze_pair.py conf.jsonl 'AGG_.*' 'T1' 1.05 solo
echo "=== prefetch solo pf1/pf0"; python3 -I analyze_pair.py pf.jsonl 'AGG_R\d+_pf1' 'AGG_R\d+_pf0' 1.0 none
echo "=== contended";             python3 -I analyze_pair.py cont.jsonl 'AGG_.*' 'T1' 1.05 cont
echo "=== contended prefetch pf1/pf0"; python3 -I analyze_pair.py contpf.jsonl 'AGG_R\d+_pf1' 'AGG_R\d+_pf0' 1.0 none
echo "=== fashion"
python3 -I analyze_fsweep.py fsweep.jsonl
python3 -I analyze_pair.py fconf.jsonl 'AGG_R0_pf1' 'T1' 0.97 floor
echo "=== run counts / rc / problem runs"
python3 -I analyze_counts.py
} | tee recompute-output.txt
