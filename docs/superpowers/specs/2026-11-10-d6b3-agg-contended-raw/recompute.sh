#!/bin/sh
# Run from the repo root. Recomputes every table in 2026-11-10-d6b3-agg-contended.md from the raw jsonl (bootstrap seed fixed).
R=docs/superpowers/specs/2026-11-10-d6b3-agg-contended-raw
python3 -I $R/analyze.py $R/null.jsonl $R/q1.jsonl docs/superpowers/specs/2026-11-08-d6b3-agg-meas-raw/cont.jsonl
