#!/bin/bash
# Login-node helper for the rc4 and exploratory runs (notes/RC4.md, notes/EXPLORE-SEEDS.md). Stop: touch pool/STOP-RC4-WATCH
#  1. when a fresh big pool (63418820 24n / 63426427 16n) is running, queue the parked long runs from $H
#  2. release the task claims that a finished pool job left on MY tasks only (name patterns below); never touches other tasks
cd /pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain || exit 1
H=eval/pending-tasks/rc4-hold
while [ ! -e pool/STOP-RC4-WATCH ]; do
  if jobs=$(timeout 60 squeue -h -u "$USER" -o '%i %T' 2>/dev/null) && [ -n "$jobs" ]; then
    if grep -qE '^(63418820|63426427) RUNNING' <<< "$jobs"; then
      for f in "$H"/[0-9]*.sh; do
        [ -f "$f" ] || continue; t=$(basename "$f"); [ "$t" = 36-score-s2d-rc4-oos.sh ] && continue
        if [ -e "pool/done/$t" ] || [ -e "pool/claims/$t" ]; then echo "$(date -Is) $t has an old marker: not queued"; continue; fi
        mv "$f" pool/tasks/ && echo "$(date -Is) queued $t"
      done
    fi
    for o in pool/claims/{35-s2d-rc4-oos-p,34-diag-,36-score-s2d-rc4-oos,52-diag-,52-co2-,53-x-,80-x-,37-x-,81-x-}*/owner; do
      [ -f "$o" ] || continue; d=$(dirname "$o"); t=$(basename "$d"); j=$(awk '{print $1; exit}' "$o")
      [[ "$j" =~ ^[0-9]+$ ]] || continue
      [ -e "pool/done/$t" ] && continue
      grep -q "^$j " <<< "$jobs" && continue
      rm -r "$d" && echo "$(date -Is) released $t (pool $j is gone)"
    done
  fi
  sleep 60
done
echo "$(date -Is) stopped"
