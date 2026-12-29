#!/bin/bash
# exp35: end-to-end training with smooth right-hand sides, six problems x two losses, four processes at a time.
# Usage (from the directory with exp35.py, dlhim.py, nnlib.py):   caffeinate -i bash run_exp35.sh
# Logs: exp35_<loss>_<kind>_<kappa>.txt.   DATA, ELL, SEEDS are passed on; STEPS is set per problem as in exp17.
export PY=${PY:-python3}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for loss in error residual; do
  printf '%s\n' "50000 R2 12 32 32" "50000 D2 12 31 32" "50000 D1 64 255 64" "100000 D1 32 127 32" "100000 R1 16 64 16" "100000 D1 16 63 16" | sed "s/^/$loss /"
done |
xargs -P 4 -L 1 bash -c 'f=exp35_$1_$3_$4.txt; echo "start $* $(date +%H:%M)"; LOSS=$1 STEPS=$2 $PY exp35.py $3 $4 $5 $6 > $f 2>&1; rc=$?; echo "done  $* $(date +%H:%M) (exit $rc)"' _
