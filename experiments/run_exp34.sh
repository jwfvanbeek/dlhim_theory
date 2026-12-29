#!/bin/bash
# Runs exp34, four processes at a time.
#   bash run_exp34.sh one      the four problems at kappa = 24 (minutes)
#   bash run_exp34.sh range    the four problems on the range, sep and joint (hours)
# Run from the directory with exp34.py, exp27.py, nnlib.py and the exp27 .npz files.
# By default the objective is EXACT (EXACT=1) and the separate runs read exp27_*_exact.npz, so run it in the folder of
# the exact exp27 run.  EXACT=0 bash run_exp34.sh ... gives the minibatch version (reads exp27_*.npz without suffix).
# Logs: exp34_<exact|minibatch>_<part>_<kind>_<medium>.txt.  Other environment variables of exp34.py are passed on.
export PY=${PY:-python3}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
if [ "${EXACT:-1}" = "1" ]; then export TAG=exact; else export TAG=minibatch; fi
if [ "${1:-one}" = "one" ]; then parts="one"; else parts="joint sep"; fi
for part in $parts; do printf '%s\n' "H1 smooth" "H1 layered" "H1 strong" "R1 const" | sed "s/^/$part /"; done |
xargs -P 4 -L 1 bash -c 'f=exp34_${TAG}_$1_$2_$3.txt; echo "start $* $(date +%H:%M)"; $PY exp34.py $1 $2 $3 > $f 2>&1; rc=$?; echo "done  $* $(date +%H:%M) (exit $rc)"' _
