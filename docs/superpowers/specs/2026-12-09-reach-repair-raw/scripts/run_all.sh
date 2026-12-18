#!/bin/sh
export PYTHONPATH=/tmp/reach-annb/local_packages
PY=/tmp/reach-annb/venv/bin/python
cd /tmp/reach-sp
$PY ab_driver.py run fashion-mnist-784-euclidean 10 > s1/run_fashion.log 2>&1
$PY ab_driver.py run lastfm-64-dot 10 > s1/run_lastfm.log 2>&1
$PY ab_driver.py run nytimes-256-angular 5 > s1/run_nytimes.log 2>&1
$PY ab_driver.py run gist-960-euclidean 6 > s1/run_gist.log 2>&1
echo ALLDONE > s1/run_all.done
