#!/bin/bash
# One-screen pool status: jobs, per-pool heartbeat, tasks (queued / claimed / done with rc).
POOL=${POOL:-/pscratch/sd/m/mahf708/ace/configs/experiments/2026-12-11-release-retrain/pool}
echo "== pool jobs (from jobs.tsv)"; [ -f "$POOL/jobs.tsv" ] && while read -r j n rest; do
  s=$(squeue -h -j "$j" -o "%T %M %L" 2>/dev/null); echo "  $j nodes=$n ${s:-ENDED ($(sacct -j "$j" -X -n -o State 2>/dev/null | head -1 | xargs))}"; done < "$POOL/jobs.tsv"
echo "== heartbeats"; for h in "$POOL"/state/*/heartbeat; do [ -f "$h" ] || continue
  age=$(( $(date +%s) - $(stat -c %Y "$h") )); echo "  $(sed -n 2p "$h") (age ${age}s)"; sed -n '3,$p' "$h" | sed 's/^/    /'; done
echo "== tasks"; for f in $(ls "$POOL"/tasks/*.sh 2>/dev/null | sort); do t=$(basename "$f")
  if [ -e "$POOL/done/$t" ]; then st="done $(cut -d' ' -f1-2 "$POOL/done/$t")"
  elif [ -d "$POOL/claims/$t" ]; then st="claimed by $(cut -d' ' -f1 "$POOL/claims/$t/owner")"
  else st="queued (nodes=$(sed -n 's/^#POOL nodes=\([0-9]*\).*/\1/p' "$f" | head -1))"; fi; echo "  $t: $st"; done
for f in DRAIN EXIT; do [ -e "$POOL/$f" ] && echo "!! $POOL/$f present"; done; true
