#!/bin/sh
# usage: ddrun_multi.sh <solo|cont> <npairs> [datasets...]   (every timing run is flock-serialized inside ab.py)
. "$(dirname "$0")/env.sh"
mode=$1; n=$2; shift 2
dss=${*:-"sift nytimes fashion"}
BB="$SP/build-base/cmd/arcflare"; NB="$SP/build-new/cmd/arcflare"
mkdir -p "$SP/raw"
for ds in $dss; do
  case $ds in nytimes) f=nytimes-256-angular;; sift) f=sift-128-euclidean;; fashion) f=fashion-mnist-784-euclidean;; esac
  ARMS="base=$BB,$SP/idx/$f.orig,$DATA/$f.hdf5 newoff=$NB,$SP/idx/$f.orig,$DATA/$f.hdf5"
  case $ds in
    sift)    BANDS="0.90:22:20:22:20 0.95:34:32:34:32 0.97:48:40:48:40 0.99:85:48:85:48";;
    nytimes) BANDS="0.90:46:32:40:32 0.95:170:48:150:48 0.97:320:64:280:64 0.99:960:96:800:96";;
    fashion) BANDS="0.90:13:28:13:28 0.95:16:24:16:24 0.97:20:28:20:28 0.99:29:32:29:32";;
  esac
  for b in $BANDS; do
    IFS=: read band ef rn efn rnn <<EOF2
$b
EOF2
    if [ $ds = fashion ]; then
      python3 -s "$SP/ab.py" multi "$SP/raw/dd-$ds-$mode.jsonl" $ds $mode $n $band "A=base:$ef:$rn" "A2=base:$ef:$rn" "B=newoff:$ef:$rn" -- $ARMS
    else
      python3 -s "$SP/ab.py" multi "$SP/raw/dd-$ds-$mode.jsonl" $ds $mode $n $band "A=base:$ef:$rn" "A2=base:$ef:$rn" "B=newoff:$ef:$rn" "C=newon:$efn:$rnn" -- $ARMS "newon=$NB,$SP/idx/$f.dedup,$DATA/$f.hdf5,FLAGS:--dedup=1"
    fi
    echo "done $ds $mode $band"
  done
done
echo MULTI_DONE
