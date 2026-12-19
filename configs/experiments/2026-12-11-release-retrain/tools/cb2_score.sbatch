#!/bin/bash
#SBATCH -A e3sm -q debug -C cpu -N 1 -t 00:30:00 -J jcbs -L scratch
#SBATCH -o /pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/pool/logs/cb2-score-%j.log
# ClimateBench v2 scores for rc3; the four parts are independent and run side by side.
cd /pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 HDF5_USE_FILE_LOCKING=FALSE PYTHONPATH=/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/../../..
declare -A pid
for s in tier1 tier2_scorecard tier3 eof_scores; do
  /pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/../../../.venv/bin/python -u eval/diag/cb2/$s.py > pool/logs/cb2-score-$SLURM_JOB_ID.$s.log 2>&1 & pid[$s]=$!
done
rc=0
for s in "${!pid[@]}"; do wait ${pid[$s]}; r=$?; echo "$s exit $r"; [ $r = 0 ] || rc=1; done
exit $rc
