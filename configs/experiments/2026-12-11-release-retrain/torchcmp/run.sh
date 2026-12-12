#!/bin/bash
# torch 2.10.0+cu128 (old venv, fme @ 190f4ab3f) vs 2.14.1+cu132 (new venv, same fme code): rc3 inference,
# seed 0, deterministic, from 1985-01-01, for 2 coupled steps and 73 (1 year). One GPU each, run concurrently.
set -u
cd "$(dirname "$0")/rc3"
run() {  # <venv> <tag> <steps> <gpu>
  CUDA_VISIBLE_DEVICES=$4 HDF5_USE_FILE_LOCKING=FALSE PYTHONWARNINGS=ignore $1/bin/python -m fme.coupled.inference configs/inference.yaml \
    --override experiment_dir=../out/$2-$3 n_coupled_steps=$3 seed=0 deterministic=true > ../out/$2-$3.log 2>&1
  echo "$2-$3 rc=$?"
}
mkdir -p ../out
run /pscratch/sd/m/mahf708/ace/.venv t210 2 0 & run /pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/.venv t2141 2 1 &
run /pscratch/sd/m/mahf708/ace/.venv t210 73 2 & run /pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/.venv t2141 73 3 &
wait
