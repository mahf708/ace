#!/bin/bash
#SBATCH -A e3sm -q debug -C cpu -N 3 -t 00:30:00 -J jf02m -L scratch
#SBATCH -o /pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/pool/logs/fig02-members-%j.log
# Manuscript Figure 2 against six E3SMv3 simulations (eval/diag/manuscript/fig02_members.py); needs eval/diag/manuscript/e3sm_monthly.py first
cd /pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain
set -eo pipefail
source /global/common/software/e3sm/anaconda_envs/load_latest_e3sm_unified_pm-cpu.sh >/dev/null 2>&1
export PYTHONDONTWRITEBYTECODE=1 HDF5_USE_FILE_LOCKING=FALSE
F=eval/diag/manuscript/fig02_members.py
srun -N 1 -n 1 -c 256 python -u $F climo
srun -N 3 -n 3 --ntasks-per-node=1 -c 256 python -u $F diags
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/.venv/bin/python -I $F table
