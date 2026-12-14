#!/bin/bash
# Per-node payload, one torchrun per node:
#     srun -N <n> -w <nodes> --ntasks-per-node=1 --gpus-per-node=4 <run>/job/node-train.sh <run dir> <port>
# Adapted from the release campaign's sbatch/node-train.sh (same signal handling, rendezvous and module choice).
# Runs the frozen code in <run>/src and the frozen config <run>/job/train.yaml.
set -uo pipefail
pid=""; stop=0
trap 'stop=1; [ -n "$pid" ] && kill -TERM "$pid" 2>/dev/null' TERM INT
OUT=${1:?usage: node-train.sh <run dir> <port>}; PORT=${2:?port}
JOB=$OUT/job
export ACE_SRC=$OUT/src
# shellcheck disable=SC1091
source "$JOB/env.sh"
export FME_DIST_TIMEOUT_MINUTES=${FME_DIST_TIMEOUT_MINUTES:-180}
# Init-time only: the log shows which network NCCL picked; "NET/Socket" means the plugin did not load.
export NCCL_DEBUG=${NCCL_DEBUG:-INFO} NCCL_DEBUG_SUBSYS=${NCCL_DEBUG_SUBSYS:-INIT,NET}
export WANDB_MODE=disabled

NNODES=${SLURM_STEP_NUM_NODES:?run under srun}
NPROC=${NPROC:-4}
MASTER=$(scontrol show hostnames "$SLURM_STEP_NODELIST" | head -1)
cd "$OUT"
# TRAIN_MODULE (env, e.g. from make_task.sh MODULE=...) wins; otherwise a config with n_coupled_steps (coupled
# training, e.g. cft/make_cft_configs.py) runs fme.coupled.train and every other config fme.ace.train.
if [ -z "${TRAIN_MODULE:-}" ]; then
  TRAIN_MODULE=fme.ace.train; grep -q '^ *n_coupled_steps:' "$JOB/train.yaml" && TRAIN_MODULE=fme.coupled.train
fi
echo "node-train $(date -Is) host=$(hostname) job=${SLURM_JOB_ID} nnodes=$NNODES nproc=$NPROC rdzv=$MASTER:$PORT" \
     "commit=$(cat "$OUT/src/COMMIT") module=$TRAIN_MODULE" \
     "ckpt=$([ -f "$OUT/training_checkpoints/ckpt.tar" ] && echo resume || echo none)" >&2
[ "$stop" = 1 ] && { echo "REAL_EXIT=143 (SIGTERM before launch) host=$(hostname)" >&2; exit 143; }
"$FME_VENV/bin/torchrun" --nnodes "$NNODES" --nproc-per-node "$NPROC" \
    --rdzv-backend c10d --rdzv-endpoint "$MASTER:$PORT" --rdzv-id "${SLURM_JOB_ID}-${PORT}" \
    -m "$TRAIN_MODULE" "$JOB/train.yaml" --override "experiment_dir=$OUT" &
pid=$!
[ "$stop" = 1 ] && kill -TERM "$pid" 2>/dev/null
# Collect torchrun's own exit code even when a trapped signal interrupts `wait` (see the release copy).
wait "$pid"; rc=$?
while kill -0 "$pid" 2>/dev/null; do wait "$pid"; rc=$?; done
wait "$pid" 2>/dev/null; r=$?; [ "$r" != 127 ] && rc=$r
echo "REAL_EXIT=$rc host=$(hostname) $(date -Is)" >&2
exit "$rc"
