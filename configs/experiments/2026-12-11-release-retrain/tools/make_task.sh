#!/bin/bash
# Queue a training run in the pools:  tools/make_task.sh <priority> <config name> <nodes> [extra #POOL lines]
#   MODULE=fme.coupled.train tools/make_task.sh ...  pins the training module (default: node-train.sh picks
#   fme.coupled.train for a config with n_coupled_steps, e.g. configs/cpl-cft-*.yaml, else fme.ace.train)
#   e.g. tools/make_task.sh 10 atm-s1 4      -> pool/tasks/10-atm-s1.sh, trains configs/atm-s1.yaml on 4 nodes
# The task records the current commit; the config and tools must be committed (checked here).
# On first start the task freezes code (git archive of that commit), config and launch scripts into runs/<name>/;
# on later starts (pool walltime, requeue) it resumes from runs/<name>/training_checkpoints/ckpt.tar.
# Walltime: 12 min before the pool job ends the task sends SIGTERM to its srun step's tasks (fme writes ckpt.tar), then waits for the pool
# to end, so no done/ marker is written and the next pool re-queues it. A task that ends on its own writes done/.
set -euo pipefail
PRIO=${1:?priority}; NAME=${2:?config name}; NODES=${3:?nodes}; shift 3
C=$(cd "$(dirname "$0")/.." && pwd -P)
REPO=$(git -C "$C" rev-parse --show-toplevel)
CFG=$C/configs/$NAME.yaml
[ -f "$CFG" ] || { echo "no config $CFG"; exit 1; }
git -C "$REPO" diff --quiet HEAD -- "$CFG" "$C/tools" && git -C "$REPO" ls-files --error-unmatch "$CFG" >/dev/null \
  || { echo "commit $CFG and tools/ first"; exit 1; }
COMMIT=$(git -C "$REPO" rev-parse HEAD)
PORT=$((29500 + $(echo "$NAME" | cksum | cut -d' ' -f1) % 2000))
T=${TASK_DIR:-$C/pool/tasks}/$PRIO-$NAME.sh
[ -e "$T" ] && { echo "exists: $T"; exit 1; }
TMP=$(mktemp "$C/pool/.task.XXXXXX")
cat > "$TMP" <<EOF
#!/bin/bash
#POOL nodes=$NODES
$(for l in "$@"; do echo "#POOL $l"; done)
# GENERATED $(date -Is) by tools/make_task.sh: $NAME on $NODES node(s), code $COMMIT
set -u
RUN=$C/runs/$NAME; REPO=$REPO; COMMIT=$COMMIT
mkdir -p "\$RUN/job"
if [ ! -f "\$RUN/src/COMMIT" ]; then
  rm -rf "\$RUN/src"; mkdir -p "\$RUN/src"
  git -C "\$REPO" archive "\$COMMIT" fme | tar -x -C "\$RUN/src" && echo "\$COMMIT" > "\$RUN/src/COMMIT" || exit 1
  cp "$CFG" "\$RUN/job/train.yaml"; cp "$C/tools/env.sh" "$C/tools/node-train.sh" "\$RUN/job/"
fi
echo "task \$(date -Is) pool=\$POOL_JOBID nodes=\$POOL_NODES commit=\$(cat "\$RUN/src/COMMIT")" >> "\$RUN/job/starts.log"
${MODULE:+export TRAIN_MODULE=$MODULE}
srun -J "$NAME" -N "\$POOL_NNODES" -w "\$POOL_NODES" --ntasks-per-node=1 --gpus-per-node=4 --cpus-per-task=128 \\
     bash "\$RUN/job/node-train.sh" "\$RUN" $PORT &
spid=\$!
left=\$(squeue -h -j "\$POOL_JOBID" -o %L)   # [d-]hh:mm:ss
secs=\$(echo "\$left" | awk -F'[-:]' '{n=NF; s=\$n; if(n>=2) s+=60*\$(n-1); if(n>=3) s+=3600*\$(n-2); if(n==4) s+=86400*\$1; print s}')
( sleep \$((secs > 900 ? secs - 720 : 60)); echo "walltime: SIGTERM \$(date -Is)" >> "\$RUN/job/starts.log"
  touch "\$RUN/job/.walltime-\$POOL_JOBID"
  # signal the step's tasks without ending the step (fme writes ckpt.tar and exits 143); SIGTERM to srun itself
  # would make srun kill the step about a second later, before the checkpoint is written
  # (squeue inside the job does not list srun steps; sacct does)
  step=\$(sacct -n -P -s R -j "\$POOL_JOBID" -o JobID,JobName | awk -F'|' '\$2 == "$NAME" {print \$1}' | tail -1)
  if [ -n "\$step" ]; then scancel --signal=TERM "\$step"; echo "walltime: scancel --signal=TERM \$step" >> "\$RUN/job/starts.log"
  else kill -TERM \$spid; fi ) &
wpid=\$!
wait \$spid; rc=\$?
if [ -e "\$RUN/job/.walltime-\$POOL_JOBID" ]; then
  echo "end rc=\$rc (walltime; waiting for the pool to end so this task re-queues)" >> "\$RUN/job/starts.log"; sleep 7200
fi
kill \$wpid 2>/dev/null
echo "end rc=\$rc \$(date -Is)" >> "\$RUN/job/starts.log"
exit \$rc
EOF
chmod +x "$TMP"; mv "$TMP" "$T"; echo "queued $T (commit ${COMMIT:0:9}, port $PORT)"
