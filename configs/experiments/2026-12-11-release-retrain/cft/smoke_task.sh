#!/bin/bash
# Body of the CFT smoke pool tasks (pool/tasks/58-cft-smoke-<arm>.sh), 1 node:
#     bash cft/smoke_task.sh <arm> <recipe B|C> <atm parent ckpt> <ocn parent ckpt> <port> <commit>
# Config: runs/.cft-smoke/<arm>.yaml (cft/make_cft_configs.py train <arm> ... --smoke). Steps: train epoch 1; raise
# max_epochs to 2 and relaunch (resumes from ckpt.tar); cft/smoke_check.py (finite losses, frozen-ocean bit
# identity, component extraction); a 30-day coupled evaluator run of the extracted components in our eval settings.
# Training runs node-train.sh with TRAIN_MODULE=cft_gradnorm (cft/gradnorm_train.py: per-module grad norms and the
# sampled windows -> <run>/gradnorms.jsonl). Outputs: runs/.cft-smoke/<arm>/ (scratch), logs: logs/cft-smoke/.
set -u
ARM=${1:?arm}; RECIPE=${2:?recipe}; ATM=${3:?atm}; OCN=${4:?ocn}; PORT=${5:?port}; COMMIT=${6:?commit}
C=$(cd "$(dirname "$0")/.." && pwd -P)
REPO=$(git -C "$C" rev-parse --show-toplevel)
RUN=$C/runs/.cft-smoke/$ARM; L=$C/logs/cft-smoke
mkdir -p "$RUN/job" "$RUN/src" "$L"
if [ ! -f "$RUN/src/COMMIT" ]; then
  git -C "$REPO" archive "$COMMIT" fme | tar -x -C "$RUN/src" || exit 1
  git -C "$REPO" show "$COMMIT:configs/experiments/2026-12-11-release-retrain/cft/gradnorm_train.py" \
    > "$RUN/src/cft_gradnorm.py" || exit 1
  echo "$COMMIT" > "$RUN/src/COMMIT"
  cp "$C/runs/.cft-smoke/$ARM.yaml" "$RUN/job/train.yaml"; cp "$C/tools/env.sh" "$C/tools/node-train.sh" "$RUN/job/"
fi
export TRAIN_MODULE=cft_gradnorm GRADNORM_LOG=$RUN/gradnorms.jsonl REPO_ROOT=$REPO
S=(srun -N 1 -w "$POOL_NODES" --ntasks-per-node=1 --gpus-per-node=4 --cpus-per-task=128)
say() { echo "smoke $(date -Is) $*" | tee -a "$L/$ARM.summary"; }
say "start pool=${POOL_JOBID:-} node=$POOL_NODES commit=$COMMIT"
t0=$(date +%s); "${S[@]}" bash "$RUN/job/node-train.sh" "$RUN" "$PORT" > "$L/$ARM.train1.log" 2>&1; rc=$?
say "train1 (epoch 1) rc=$rc $(( $(date +%s) - t0 )) s"; [ "$rc" = 0 ] || exit "$rc"
sed -i 's/^max_epochs: 1$/max_epochs: 2/' "$RUN/job/train.yaml"
t0=$(date +%s); "${S[@]}" bash "$RUN/job/node-train.sh" "$RUN" "$PORT" > "$L/$ARM.train2.log" 2>&1; rc=$?
say "train2 (resume to epoch 2) rc=$rc $(( $(date +%s) - t0 )) s"; [ "$rc" = 0 ] || exit "$rc"
ENV="export ACE_SRC=$RUN/src; source $RUN/job/env.sh"
"${S[@]}" --ntasks=1 bash -c "$ENV; python -W ignore $C/cft/smoke_check.py $RUN $RECIPE $ATM $OCN $RUN/extract" \
  > "$L/$ARM.check.log" 2>&1; rc=$?
say "check rc=$rc: $(grep -E '^(SMOKE|FAIL|ocean|atmosphere|ckpt)' "$L/$ARM.check.log" | tr '\n' ';')"
t0=$(date +%s)
"${S[@]}" --ntasks=1 bash -c "$ENV; python -W ignore $C/cft/make_cft_configs.py eval --atm $RUN/extract/atmosphere.tar \
  --ocn $RUN/extract/ocean.tar --out $RUN/eval.yaml --exp-dir $RUN/eval --days 30 \
  && python -W ignore -m fme.coupled.evaluator $RUN/eval.yaml" > "$L/$ARM.eval.log" 2>&1; rc2=$?
say "eval 30 d rc=$rc2 $(( $(date +%s) - t0 )) s"
exit $(( rc || rc2 ))
