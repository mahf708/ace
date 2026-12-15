#!/bin/bash
# Run the configs of an eval pool task (eval/make_task.py format) as one-GPU jobs on QOS shared.
#     tools/shared_submit.sh <pool task .sh> <walltime H:MM:SS> [max jobs]
# Why: on 12-15 full-node regular jobs sat on Priority for hours while QOS shared 1-GPU jobs started in minutes.
# Each job runs ONE config through the task's frozen node-eval.sh; the per-run .claim/DONE (eval/node-eval.sh) keep
# a shared job and a pool copy of the same task from running a config twice. The pool task is left in place:
# a pool that starts it later skips DONE/claimed configs (it may then end rc=1 "unfinished" while shared jobs hold
# claims; that marker is harmless, retire it if the task must rerun).
set -u
T=${1:?task}; WT=${2:?walltime}; MAX=${3:-1000}
N=/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain
E=$N/eval; REPO=/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo; D=$E/logs/standalone/shared; mkdir -p "$D"
COMMIT=$(grep -oE 'COMMIT=[0-9a-f]{40}' "$T" | head -1 | cut -d= -f2); [ -n "$COMMIT" ] || { echo "no COMMIT in $T"; exit 1; }
CODE=$E/code/$COMMIT
( flock 9
  if [ ! -f "$CODE/COMMIT" ]; then
    rm -rf "$CODE"; mkdir -p "$CODE/src"
    git -C "$REPO" archive "$COMMIT" fme | tar -x -C "$CODE/src" && cp "$N/tools/env.sh" "$CODE/env.sh" \
      && cp "$E/node-eval.sh" "$CODE/node-eval.sh" && echo "$COMMIT" > "$CODE/COMMIT"
  fi ) 9> "$E/code/.lock"
[ -f "$CODE/COMMIT" ] || { echo "code freeze failed"; exit 1; }
W=$D/one-config.sbatch
Q=" $(squeue -u "$USER" -h -o %i | tr '\n' ' ') "
n=0
for c in $(awk '/<<.LIST_EOF/{f=1;next} /^LIST_EOF/{f=0} f' "$T"); do
  [ "$n" -ge "$MAX" ] && break
  b=$(basename "$(dirname "$c")")-$(basename "$c" .yaml); jn=j$(echo "$c" | md5sum | cut -c1-6); r=$(awk -F': ' '/^experiment_dir:/{print $2; exit}' "$c")
  [ -e "$r/DONE" ] && continue
  if [ -f "$r/.claim/owner" ]; then
    o=$(sed -n 's/^job=\([0-9]*\).*/\1/p' "$r/.claim/owner")
    case "$Q" in *" $o "*) continue;; esac
    rm -rf "$r/.claim"
  fi
  # a queued shared job for this config already?
  pend=$(squeue -u "$USER" -h -o "%i %j" | awk -v j="$jn" '$2==j' | head -1)
  [ -n "$pend" ] && continue
  id=$(sbatch --parsable -t "$WT" -J "$jn" -o "$D/$b-%j.out" "$W" "$CODE" "$c") || continue
  echo "$id $b $(basename "$T")" >> "$D/jobs.tsv"; n=$((n + 1))
done
echo "$(basename "$T"): submitted $n"
