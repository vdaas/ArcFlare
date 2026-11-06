#!/bin/bash
# Regenerates every number in docs/superpowers/specs/2026-11-07-d6b3-step0.md from the raw files in this directory.
cd "$(dirname "$0")" && python3 -I analyze_d6b3.py | tee analysis.txt
