#!/bin/bash
#POOL nodes=8
#POOL backfill=yes
# GENERATED 2026-12-12T13:00:10 by eval/make_task.py: 78 eval config(s) on 8 node(s),
# one per GPU, code 4502ad75e28254d3438353a18dc61c77e7ae7c46. Idempotent: configs whose run has DONE are skipped (eval/README.md).
set -u
E=/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval; REPO=/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo; COMMIT=4502ad75e28254d3438353a18dc61c77e7ae7c46; NAME=50-s2d-rc3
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
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/198005.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/198011.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/198105.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/198111.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/198205.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/198211.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/198305.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/198311.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/198405.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/198411.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/198505.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/198511.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/198605.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/198611.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/198705.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/198711.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/198805.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/198811.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/198905.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/198911.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/199005.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/199011.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/199105.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/199111.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/199205.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/199211.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/199305.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/199311.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/199405.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/199411.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/199505.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/199511.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/199605.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/199611.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/199705.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/199711.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/199805.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/199811.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/199905.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/199911.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/200005.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/200011.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/200105.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/200111.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/200205.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/200211.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/200305.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/200311.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/200405.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/200411.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/200505.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/200511.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/200605.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/200611.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/200705.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/200711.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/200805.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/200811.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/200905.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/200911.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/201005.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/201011.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/201105.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/201111.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/201205.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/201211.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/201305.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/201311.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/201405.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/201411.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/201505.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/201511.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/201605.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/201611.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/201705.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/201711.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/201805.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/s2d/configs/rc3/201811.yaml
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
