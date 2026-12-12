#!/bin/bash
#POOL nodes=1
#POOL backfill=yes
# GENERATED 2026-12-12T06:32:27 by eval/make_task.py: 10 eval config(s) on 1 node(s),
# one per GPU, code dc5a368fa1aab541f26c1c742d998ad122c78c1f. Idempotent: configs whose run has DONE are skipped (eval/README.md).
set -u
E=/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval; REPO=/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo; COMMIT=dc5a368fa1aab541f26c1c742d998ad122c78c1f; NAME=00-smoke-rc3-1node
CODE=$E/code/$COMMIT
mkdir -p "$E/code" "$E/logs/tasks"
(
  flock 9
  if [ ! -f "$CODE/COMMIT" ]; then
    rm -rf "$CODE"; mkdir -p "$CODE/src"
    git -C "$REPO" archive "$COMMIT" fme | tar -x -C "$CODE/src" && cp /pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/tools/env.sh "$CODE/env.sh" \
      && cp "$E/node-eval.sh" "$CODE/node-eval.sh" && echo "$COMMIT" > "$CODE/COMMIT"
  fi
) 9> "$E/code/.lock"
[ -f "$CODE/COMMIT" ] || { echo "code freeze failed"; exit 1; }
LIST=$E/logs/tasks/$NAME.list
cat > "$LIST" <<'LIST_EOF'
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/smoketest/ens3y/configs/ens-rc3-1990-m1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/smoketest/ens1y/configs/ens-rc3-1990-m1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/smoketest/gates/configs/cpl-rc3-10y.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/smoketest/gates/configs/gate-o1e7-alone-10y.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/smoketest/gates/configs/l6-a1e1-co2x1.0.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/smoketest/gates/configs/l6-a1e1-co2x1.2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/smoketest/gates/configs/sstprobe-a1e1-p0.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/smoketest/gates/configs/sstprobe-a1e1-p1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/smoketest/gates/configs/sstprobe-a1e1-m1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/smoketest/gates/configs/gate-a1e1-alone-10y.yaml
LIST_EOF
# claims left by a pool job that is gone (walltime, node failure) would block their configs forever
while read -r cfg; do
  run=$(awk -F': ' '/^experiment_dir:/ {print $2; exit}' "$cfg")
  [ -f "$run/.claim/owner" ] || continue
  owner=$(sed -n 's/^job=\([0-9]*\).*/\1/p' "$run/.claim/owner")
  if [ -z "$owner" ] || [ -z "$(squeue -h -j "$owner" 2>/dev/null)" ] || [ "$owner" = "${POOL_JOBID:-}" ]; then
    rm -rf "$run/.claim"
  fi
done < "$LIST"
echo "task $NAME $(date -Is) pool=${POOL_JOBID:-} nodes=${POOL_NODES:-} commit=$COMMIT" >> "$E/logs/tasks/$NAME.starts"
srun -J "$NAME" -N "$POOL_NNODES" -w "$POOL_NODES" --ntasks-per-node=1 --gpus-per-node=4 --cpus-per-task=128 \
     bash "$CODE/node-eval.sh" "$CODE" "$LIST" 4
rc=$?
left=0
while read -r cfg; do
  run=$(awk -F': ' '/^experiment_dir:/ {print $2; exit}' "$cfg"); [ -e "$run/DONE" ] || left=$((left + 1))
done < "$LIST"
echo "end rc=$rc unfinished=$left $(date -Is)" >> "$E/logs/tasks/$NAME.starts"
[ "$left" = 0 ] || exit 1
exit $rc
