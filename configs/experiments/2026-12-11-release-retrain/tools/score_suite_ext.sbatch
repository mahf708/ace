#!/bin/bash
#SBATCH -A e3sm -q debug -C cpu -N 1 -t 00:30:00 -J jext -L scratch
#SBATCH -o /pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/pool/logs/score-suite-ext-%j.log
# check: rescore December's reductions, must equal the stored scores. new: reduce finished suite-ext1980 runs (skips existing), then score.
cd /pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain || exit 1
export PYTHONNOUSERSITE=1 HDF5_USE_FILE_LOCKING=FALSE OMP_NUM_THREADS=1
PY="/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/.venv/bin/python -I"
REF=$PWD/eval/ref/extremes
if [ "${1:-check}" = check ]; then
  export EXT_RUNS=$REF/ens-extremes EXT_OUT=$REF/check
  $PY eval/ext/score.py & a=$!; $PY eval/ext/score25.py & b=$!
  wait $a && wait $b && $PY eval/ext/known_answer.py $REF/check $REF/ens-extremes
else
  set -o pipefail
  runs=$(for d in eval/runs/suite-ext1980-rc3-*; do [ -e "$d/DONE" ] && basename "$d" | sed 's/^suite-/run:/'; done)
  [ -n "$runs" ] || { echo "no finished runs"; exit 1; }
  for r in $runs; do for s in reduce reduce25; do echo "$s.py $r"; done; if [ -e "eval/runs/suite-${r#run:}/atmosphere/tc6h.nc" ]; then echo "tc_ens.py $r"; fi; done \
    | xargs -P 10 -L 1 sh -c "$PY eval/ext/\$0 \$1 || { echo FAILED \$0 \$1; exit 1; }" || exit 1
  $PY eval/ext/score.py & a=$!; $PY eval/ext/score25.py & b=$!
  wait $a; ra=$?; wait $b && [ $ra = 0 ]
fi
