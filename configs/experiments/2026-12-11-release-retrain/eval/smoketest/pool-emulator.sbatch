#!/bin/bash
# Run one eval pool task (eval/pending-tasks/*.sh) inside a short batch job, as a pool would: POOL_* env, the task's
# own srun across the allocation. For smoke tests on gpu_debug (30 min, 1 node):
#   sbatch -q gpu_debug -C gpu -A m5451_g -N 1 -t 00:30:00 -J j<hex> -o <log> eval/smoketest/pool-emulator.sbatch <task.sh>
set -u
export POOL_NODES=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd,) POOL_NNODES=$SLURM_JOB_NUM_NODES
export POOL_JOBID=$SLURM_JOB_ID POOL_TASK=$(basename "$1") POOL_DIR=$(dirname "$1")
echo "pool-emulator $(date -Is) job=$SLURM_JOB_ID nodes=$POOL_NODES task=$1"
bash "$1"; rc=$?
echo "pool-emulator $(date -Is) task rc=$rc"
