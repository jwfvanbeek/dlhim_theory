#!/bin/bash
# Runs the nine exp27 cases behind the tables of the paper, several at a time.
#
#   bash run_exp27.sh          four at a time (default)
#   bash run_exp27.sh 6        six at a time
#
# Each case writes its log to exp27_<medium>_<mode>.txt and its trunks to exp27_<kind>_<medium>_<mode>.npz.
# The long cases (param, fixed) are started first.  STEPS, SEEDS, BATCH and EXACT are passed on to exp27.py.
# Every process is limited to one thread, so that the processes do not compete for the cores.
# The interpreter is python3; set PYTHON to use another one.

NPAR=${1:-4}
PY=${PYTHON:-python3}
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

printf '%s\n' \
  "H1 strong param" "H1 strong fixed" "H1 smooth param" "H1 layered param" "R1 const param" \
  "H1 strong single" "H1 smooth single" "H1 layered single" "R1 const single" |
xargs -P "$NPAR" -I {} bash -c '
  set -- {}
  start=$(date +%H:%M:%S)
  "$0" exp27.py "$1" "$2" "$3" > "exp27_$2_$3.txt" 2>&1
  rc=$?
  echo "finished: $1 $2 $3   (started $start, ended $(date +%H:%M:%S), exit code $rc)"
' "$PY"
echo "all nine cases done"
