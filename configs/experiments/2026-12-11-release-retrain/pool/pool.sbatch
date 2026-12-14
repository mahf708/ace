#!/bin/bash
# Standing GPU pool for the 2026-12-11 release retrain. The driver below IS the batch script: it runs on the
# allocation's first node, so it lives exactly as long as the job (no cron, no login node, no agent session).
# See OPERATING.md next to this file. Submit: bash submit.sh <nodes>  (neutral random job name).
#SBATCH -A e3sm_g
#SBATCH -q regular
#SBATCH -C gpu
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH -L scratch   # 12-14 user: no CFS license (NERSC CFS outage); our data, code and outputs are all on $PSCRATCH
#SBATCH -t 48:00:00
#SBATCH -o /pscratch/sd/m/mahf708/ace/configs/experiments/2026-12-11-release-retrain/pool/logs/pool-%j.out
set -u
POOL=${POOL:-/pscratch/sd/m/mahf708/ace/configs/experiments/2026-12-11-release-retrain/pool}
J=$SLURM_JOB_ID; ST=$POOL/state/$J; mkdir -p "$ST" "$POOL"/{tasks,claims,done,logs}
NODES=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
declare -A BUSY=()      # node -> task name
declare -A PID=() TNODES=()   # task name -> pid / "n1 n2 ..."
log() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a "$ST/events.log"; }
log "pool start job $J nodes ${#NODES[@]}: ${NODES[*]}"
printf '%s\n' "${NODES[@]}" > "$ST/nodes"

release_stale_claims() {  # a claim whose owner job is no longer running and that has no done marker -> runnable again
  for c in "$POOL"/claims/*; do
    [ -d "$c" ] || continue; local t; t=$(basename "$c")
    [ -e "$POOL/done/$t" ] && continue
    local o; o=$(awk '{print $1; exit}' "$c/owner" 2>/dev/null)
    [ -z "$o" ] && continue
    [ "$o" = "$J" ] && continue
    if ! squeue -h -j "$o" -t R,CG 2>/dev/null | grep -q .; then rm -rf "$c"; log "released stale claim $t (owner job $o gone)"; fi
  done
}
nfree() { local n=0; for x in "${NODES[@]}"; do [ -z "${BUSY[$x]:-}" ] && n=$((n + 1)); done; echo $n; }

release_stale_claims
while true; do
  # reap finished tasks
  for t in "${!PID[@]}"; do
    if ! kill -0 "${PID[$t]}" 2>/dev/null; then
      wait "${PID[$t]}"; rc=$?
      printf 'rc=%s job=%s end=%s nodes=%s\n' "$rc" "$J" "$(date -Is)" "${TNODES[$t]}" > "$POOL/done/$t"
      for x in ${TNODES[$t]}; do unset "BUSY[$x]"; done
      unset "PID[$t]" "TNODES[$t]"; log "task $t finished rc=$rc"
    fi
  done
  drain=0; [ -e "$POOL/DRAIN" ] || [ -e "$ST/DRAIN" ] && drain=1
  if [ $drain = 1 ] && [ ${#PID[@]} = 0 ] && { [ -e "$POOL/EXIT" ] || [ -e "$ST/EXIT" ]; }; then
    log "drained and EXIT present: exiting"; printf 'time %s\njob %s EXITED (drained)\n' "$(date -Is)" "$J" > "$ST/heartbeat"; break; fi
  # launch tasks in name order (prefix names with a priority, e.g. 10-..., 20-...)
  # strict priority: once a task does not fit, later tasks start only if marked '#POOL backfill=yes'
  if [ $drain = 0 ]; then
    blocked=0
    for f in $(ls "$POOL"/tasks/*.sh 2>/dev/null | sort); do
      t=$(basename "$f"); [ -e "$POOL/done/$t" ] && continue; [ -n "${PID[$t]:-}" ] && continue
      need=$(sed -n 's/^#POOL nodes=\([0-9]*\).*/\1/p' "$f" | head -1); need=${need:-1}
      minp=$(sed -n 's/^#POOL min_pool_nodes=\([0-9]*\).*/\1/p' "$f" | head -1); minp=${minp:-0}
      [ "${#NODES[@]}" -lt "$minp" ] && continue
      [ "$need" -gt "${#NODES[@]}" ] && continue   # never fits this pool: leave it for a bigger one
      if [ $blocked = 1 ] && ! grep -q '^#POOL backfill=yes' "$f"; then continue; fi
      if [ "$(nfree)" -lt "$need" ]; then blocked=1; continue; fi
      mkdir "$POOL/claims/$t" 2>/dev/null || continue
      echo "$J $(date -Is) $(hostname)" > "$POOL/claims/$t/owner"
      pick=(); for x in "${NODES[@]}"; do [ -z "${BUSY[$x]:-}" ] && pick+=("$x"); [ ${#pick[@]} = "$need" ] && break; done
      for x in "${pick[@]}"; do BUSY[$x]=$t; done
      nl=$(IFS=,; echo "${pick[*]}")
      POOL_NODES=$nl POOL_NNODES=$need POOL_JOBID=$J POOL_TASK=$t POOL_DIR=$POOL \
        bash "$f" > "$POOL/logs/$t.$J.log" 2>&1 &
      PID[$t]=$!; TNODES[$t]="${pick[*]}"; log "task $t started on $nl (pid ${PID[$t]})"
    done
  fi
  { echo "time $(date -Is)"; echo "job $J nodes ${#NODES[@]} free $(nfree) drain $drain"
    for t in "${!PID[@]}"; do echo "running $t on ${TNODES[$t]}"; done; } > "$ST/heartbeat.tmp" && mv "$ST/heartbeat.tmp" "$ST/heartbeat"
  sleep "${POOL_POLL:-60}"
done
