#!/bin/bash
# Login-node helper for the rc3 suite (notes/RC3-SUITE.md). Stop: touch pool/STOP-SUITE-WATCH
#  1. queue a parked task (eval/pending-tasks/suite-hold) once a running pool of pool/jobs.tsv has >= its #SUITE_HOURS left
#     and at least its node count; 2. release claims that a finished pool job left on 3[12]-suite-* tasks only
cd /pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain || exit 1
H=eval/pending-tasks/suite-hold
while [ ! -e pool/STOP-SUITE-WATCH ]; do
  if jobs=$(timeout 60 squeue -h -u "$USER" -o '%i %T %D %L' 2>/dev/null) && [ -n "$jobs" ]; then
    while read -r j st n left; do
      [ "$st" = RUNNING ] && grep -q "^$j	" pool/jobs.tsv || continue
      h=$(awk -F'[-:]' '{d=0; if ($0 ~ /-/) {d=$1; $1=""; $0=$0; n=split($0,a," ")} else n=split($0,a,":"); s=0; for(i=1;i<=n;i++) s=s*60+a[i]; print int((d*86400+s)/3600)}' <<< "$left")
      for f in "$H"/[0-9]*.sh; do
        [ -f "$f" ] || continue; t=$(basename "$f")
        need=$(sed -n 's/^#SUITE_HOURS //p' "$f"); nn=$(sed -n 's/^#POOL nodes=//p' "$f")
        [ "$h" -ge "$need" ] && [ "$n" -ge "$nn" ] || continue
        if [ -e "pool/done/$t" ] || [ -e "pool/claims/$t" ]; then echo "$(date -Is) $t has an old marker: not queued"; continue; fi
        mv "$f" pool/tasks/ && echo "$(date -Is) queued $t (pool $j, $left left)"
      done
    done <<< "$jobs"
    for o in pool/claims/3[12]-suite-*/owner; do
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
