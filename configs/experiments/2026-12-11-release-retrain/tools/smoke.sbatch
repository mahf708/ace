#!/bin/bash
# Run one generated task script the way a pool would, on a debug allocation:
#   TASK_DIR=smoke/tasks tools/make_task.sh 0 smoke-atm-s1 4 ; sbatch -N 4 tools/smoke.sbatch smoke/tasks/0-smoke-atm-s1.sh
#SBATCH -A e3sm_g
#SBATCH -q debug
#SBATCH -C gpu
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH -t 00:30:00
#SBATCH -o /pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/smoke/logs/%x-%j.out
set -u
T=${1:?task script}
export POOL_NODES=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd,) POOL_NNODES=$SLURM_JOB_NUM_NODES
export POOL_JOBID=$SLURM_JOB_ID POOL_TASK=$(basename "$T") POOL_DIR=$(dirname "$T")
bash "$T"; rc=$?
echo "SMOKE first run rc=$rc"
# second start of the same task: must resume from ckpt.tar (training already at max_epochs, so it ends quickly)
bash "$T"; echo "SMOKE resume run rc=$?"
