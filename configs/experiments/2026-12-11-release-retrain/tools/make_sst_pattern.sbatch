#!/bin/bash
#SBATCH -A e3sm -q debug -C cpu -N 1 -t 00:20:00 -J jpat -L scratch
#SBATCH -o /pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/pool/logs/sst-pattern-%j.log
exec /pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/.venv/bin/python -I /pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/make_sst_pattern.py
