#!/bin/bash
# keep 2 interactive 4-node pools running (QOS limit 2/user); stop by: touch pool/STOP-REGRAB
# and reap login-node pool loops whose allocation has ended (salloc does not stop them: 12-14 18:17 incident)
cd /pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain || exit 1
while [ ! -e pool/STOP-REGRAB ]; do
  for p in $(pgrep -u $USER -f '^bash pool/pool.sbatch'); do
    j=$(tr '\0' '\n' < /proc/$p/environ 2>/dev/null | sed -n 's/^SLURM_JOB_ID=//p')
    [ -n "$j" ] || continue
    if ! timeout 60 squeue -h -j "$j" -t R 2>/dev/null | grep -q .; then
      echo "$(date -Is) job $j gone: killing its login-node pool loop $p and children"
      pkill -TERM -P $p; kill -TERM $p
    fi
  done
  n=$(timeout 60 squeue -u $USER -h -o %q 2>/dev/null | grep -c interactive)
  if [ "$n" -lt 2 ] && [ ! -e pool/STOP-REGRAB ]; then
    echo "$(date -Is) $n interactive: grabbing one"
    nohup salloc -A e3sm_g -q interactive -C gpu -N 4 --gpus-per-node=4 --exclusive -L scratch -t 04:00:00 \
      bash -c 'printf "%s\t4\t%s\tinteractive salloc -t 04:00:00 (login, pool.sbatch, regrab-loop)\n" "$SLURM_JOB_ID" "$(date -Is)" >> pool/jobs.tsv; exec bash pool/pool.sbatch' \
      > pool/logs/interactive-regrab-$(date +%m%d%H%M%S).out 2>&1 < /dev/null &
  fi
  read -t 60 < /dev/zero 2>/dev/null || true
done
echo "$(date -Is) stopped"
