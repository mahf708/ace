#!/bin/bash
#SBATCH -A e3sm -q debug -C cpu -N 1 -t 00:30:00 -J jsar -L scratch
#SBATCH -o /pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/pool/logs/score-suite-s2s-ar-%j.log
cd /pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain
PYTHONPATH=/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo exec /pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/.venv/bin/python eval/suite_s2s_ar.py
