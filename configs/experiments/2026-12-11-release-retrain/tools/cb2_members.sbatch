#!/bin/bash
#SBATCH -A e3sm -q debug -C cpu -N 1 -t 00:30:00 -J jcbm -L scratch
#SBATCH -o /pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/pool/logs/cb2-members-%j.log
cd /pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain
export OMP_NUM_THREADS=1 HDF5_USE_FILE_LOCKING=FALSE PYTHONPATH=/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/../../..
exec /pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/../../../.venv/bin/python -u eval/diag/cb2/reduce_members.py 64
