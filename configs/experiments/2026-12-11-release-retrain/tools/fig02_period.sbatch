#!/bin/bash
#SBATCH -A e3sm -q debug -C cpu -N 1 -t 00:30:00 -J jf02 -L scratch
#SBATCH -o /pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/pool/logs/fig02-period-%j.log
# Manuscript Fig. 2 on 1979-2014. Resumable: the monthly E3SM cache is kept between attempts.
cd /pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain
set -eo pipefail
source /global/common/software/e3sm/anaconda_envs/load_latest_e3sm_unified_pm-cpu.sh >/dev/null 2>&1
export PYTHONDONTWRITEBYTECODE=1 HDF5_USE_FILE_LOCKING=FALSE MS_WIN=1979-2014
F=eval/diag/manuscript/fig02_mean_climate.py
python -u $F climo 32
python -u $F diags 128
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/.venv/bin/python -I $F table
