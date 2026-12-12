#!/bin/bash
# Per-node payload of an eval task (eval/make_task.py): one srun task per node runs this script, which starts one
# worker per GPU. Workers pull configs from the list in order and claim each with an atomic mkdir, so a node never
# runs a config another node (or a later worker) already has, and the configs spread over all GPUs of the task.
#     node-eval.sh <frozen code dir> <config list file> [gpus per node]
# Per config (run dir = the config's experiment_dir):
#   <run>/DONE               written when the run exits 0: later tasks skip the config (idempotent)
#   <run>/.claim/            held while it runs (owner job/host/gpu inside); stale claims are cleared by the task
#   <run>/job.yaml           the config as it was when the run (re)started; fme also writes <run>/config.yaml
#   <run>/launch.log         stdout+stderr, ends with REAL_EXIT=<rc> (what eval/metrics.py run_done() reads)
#   <run>/timing.txt         start/end/host/gpu/seconds of every attempt
# A run that dies (pool walltime, node failure) has no DONE: the next start of the task deletes its partial output
# and runs it again from the start (fme inference does not restart mid-run).
set -u
CODE=${1:?code dir}; LIST=${2:?config list}; NGPU=${3:-4}
# shellcheck disable=SC1091
ACE_SRC=$CODE/src source "$CODE/env.sh"
export WANDB_MODE=disabled PYTHONWARNINGS=ignore
# fme reads SLURM_* only with FME_USE_SRUN=1; drop them anyway so a worker is a plain single-GPU process
for v in $(env | grep -o '^SLURM_[A-Z_]*' | grep -v '^SLURM_JOB_ID$'); do unset "$v"; done
HOST=$(hostname)

worker() {  # <gpu>
  local gpu=$1 cfg run name rc t0
  while read -r cfg; do
    [ -n "$cfg" ] || continue
    name=$(basename "$cfg" .yaml)
    run=$(awk -F': ' '/^experiment_dir:/ {print $2; exit}' "$cfg")
    [ -n "$run" ] || { echo "$(date -Is) $HOST gpu$gpu $name: no experiment_dir" >&2; continue; }
    [ -e "$run/DONE" ] && continue
    mkdir -p "$run"
    mkdir "$run/.claim" 2>/dev/null || continue
    echo "job=${POOL_JOBID:-$SLURM_JOB_ID} host=$HOST gpu=$gpu $(date -Is)" > "$run/.claim/owner"
    # partial output of an earlier, interrupted attempt
    if [ -e "$run/launch.log" ]; then
      n=$(ls "$run"/launch.log.* 2>/dev/null | wc -l); mv "$run/launch.log" "$run/launch.log.$n"
      rm -rf "$run/ocean" "$run/atmosphere" "$run"/*.nc "$run/selection_reduce.npz"
    fi
    cp "$cfg" "$run/job.yaml"
    module=fme.ace.evaluator; grep -q '^n_coupled_steps:' "$cfg" && module=fme.coupled.evaluator
    # S2D hindcasts (eval/s2d/make_s2d.py): free-running coupled inference from given ICs with forcing only, no target
    grep -q '^forcing_loader:' "$cfg" && module=fme.coupled.inference
    t0=$(date +%s)
    echo "$(date -Is) $HOST gpu$gpu START $name ($module)"
    ( cd "$run" && CUDA_VISIBLE_DEVICES=$gpu exec python -m $module "$run/job.yaml" ) > "$run/launch.log" 2>&1
    rc=$?
    echo "REAL_EXIT=$rc host=$HOST gpu=$gpu $(date -Is)" >> "$run/launch.log"
    echo "start=$t0 end=$(date +%s) seconds=$(( $(date +%s) - t0 )) host=$HOST gpu=$gpu rc=$rc job=${POOL_JOBID:-${SLURM_JOB_ID:-}}" >> "$run/timing.txt"
    [ "$rc" = 0 ] && date -Is > "$run/DONE"
    rm -rf "$run/.claim"
    echo "$(date -Is) $HOST gpu$gpu END $name rc=$rc $(( $(date +%s) - t0 )) s"
  done < "$LIST"
}

for g in $(seq 0 $((NGPU - 1))); do worker "$g" & done
wait
echo "$(date -Is) $HOST node-eval finished"
