#!/bin/bash
# Seed-to-seed reference for the torch comparison: rc3 inference, 73 coupled steps, seed 1 (and 2), torch 2.10 and 2.14.1.
cd "$(dirname "$0")/rc3"
run() { CUDA_VISIBLE_DEVICES=$4 HDF5_USE_FILE_LOCKING=FALSE PYTHONWARNINGS=ignore $1/bin/python -m fme.coupled.inference configs/inference.yaml \
  --override experiment_dir=../out/$2-73-seed$3 n_coupled_steps=73 seed=$3 deterministic=true > ../out/$2-73-seed$3.log 2>&1; echo "$2 seed$3 rc=$?"; }
run /pscratch/sd/m/mahf708/ace/.venv t210 1 0 & run /pscratch/sd/m/mahf708/ace/.venv t210 2 1 &
run /pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/.venv t2141 1 2 & run /pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/.venv t2141 2 3 &
wait
