#!/bin/bash
# Queue halves b of the split coupled runs once every half a in the same task is DONE. Stop: touch pool/STOP-SPLIT-WATCH
cd /pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain || exit 1
H=eval/pending-tasks
while [ ! -e pool/STOP-SPLIT-WATCH ] && [ -e $H/split-hold/31-suite-split-core-b.sh -o -e $H/split-hold/31-suite-split-rest-b.sh ]; do
  for t in core rest; do
    b=$H/split-hold/31-suite-split-$t-b.sh; [ -e "$b" ] || continue
    ok=1
    for c in $(grep -o '/[^ ]*-segb.yaml' "$b"); do
      r=$(awk -F': ' '/^experiment_dir:/ {print $2; exit}' "$c"); [ -e "${r%segment_b}segment_a/DONE" ] || { ok=0; break; }
    done
    [ $ok = 1 ] && mv "$b" $H/suite-hold/ && echo "$(date -Is) halves a of $t done: parked $t-b for the next pool with enough time"
  done
  read -t 60 <> <(:) || true
done
echo "$(date -Is) ended"
