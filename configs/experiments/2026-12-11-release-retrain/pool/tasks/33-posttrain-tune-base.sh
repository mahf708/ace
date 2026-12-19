#!/bin/bash
#POOL nodes=8
#POOL backfill=yes
# GENERATED 2026-12-19T09:36:38 by eval/make_task.py: 64 eval config(s) on 8 node(s),
# one per GPU, code 9ae346b528e042202aa8df3dcd23edb37108072f. Idempotent: configs whose run has DONE are skipped (eval/README.md).
set -u
E=/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval; REPO=/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo; COMMIT=9ae346b528e042202aa8df3dcd23edb37108072f; NAME=33-posttrain-tune-base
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
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-inrt-arc3-lo-s1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-inrt-arc3-hi-s1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-inrt-arc3-lo-s2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-inrt-arc3-hi-s2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-inrt-arc3-lo-s3.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-inrt-arc3-hi-s3.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-inrt-arc3-lo-s4.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-inrt-arc3-hi-s4.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-inrt-axS1e4-lo-s1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-inrt-axS1e4-hi-s1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-inrt-axS1e4-lo-s2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-inrt-axS1e4-hi-s2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-inrt-axS1e4-lo-s3.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-inrt-axS1e4-hi-s3.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-inrt-axS1e4-lo-s4.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-inrt-axS1e4-hi-s4.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-inrt-axS2e4-lo-s1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-inrt-axS2e4-hi-s1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-inrt-axS2e4-lo-s2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-inrt-axS2e4-hi-s2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-inrt-axS2e4-lo-s3.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-inrt-axS2e4-hi-s3.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-inrt-axS2e4-lo-s4.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-inrt-axS2e4-hi-s4.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-inrt-a5e6-lo-s1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-inrt-a5e6-hi-s1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-inrt-a5e6-lo-s2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-inrt-a5e6-hi-s2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-inrt-a5e6-lo-s3.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-inrt-a5e6-hi-s3.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-inrt-a5e6-lo-s4.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-inrt-a5e6-hi-s4.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4kt-arc3-p0-s1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4kt-arc3-p4-s1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4kt-arc3-p0-s2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4kt-arc3-p4-s2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4kt-arc3-p0-s3.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4kt-arc3-p4-s3.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4kt-arc3-p0-s4.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4kt-arc3-p4-s4.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4kt-axS1e4-p0-s1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4kt-axS1e4-p4-s1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4kt-axS1e4-p0-s2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4kt-axS1e4-p4-s2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4kt-axS1e4-p0-s3.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4kt-axS1e4-p4-s3.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4kt-axS1e4-p0-s4.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4kt-axS1e4-p4-s4.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4kt-axS2e4-p0-s1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4kt-axS2e4-p4-s1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4kt-axS2e4-p0-s2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4kt-axS2e4-p4-s2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4kt-axS2e4-p0-s3.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4kt-axS2e4-p4-s3.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4kt-axS2e4-p0-s4.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4kt-axS2e4-p4-s4.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4kt-a5e6-p0-s1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4kt-a5e6-p4-s1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4kt-a5e6-p0-s2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4kt-a5e6-p4-s2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4kt-a5e6-p0-s3.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4kt-a5e6-p4-s3.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4kt-a5e6-p0-s4.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4kt-a5e6-p4-s4.yaml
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
