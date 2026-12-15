#!/bin/bash
#POOL nodes=1
#POOL backfill=yes
# CPU: after the LE runs (50-diag-le-rc3, 50-diag-le-abD2e4-orc3 (renamed from 58- 12-15 02:30): le-<SYS>-m1..25, 1950-2064 from 0101) are DONE:
# eval/diag/collect.py on every DONE le run (the 0101 target once per system, from m1), then the manuscript figs 3/5/6
# (+ SI le_nino34_members) via eval/diag/manuscript/rerun_figs_3_5_6.sh le-rc3 le-abD2e4-orc3.
# Idempotent: runs whose cache is newer than DONE are skipped; runs without DONE are reported and left out (the scorer
# then prints which members are missing). No janitor.
R=/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo
C=$R/configs/experiments/2026-12-11-release-retrain
cd $C
RUNS=(); TGT=(); MISS=()
for s in rc3 abD2e4-orc3; do
  for k in $(seq 1 25); do
    r=le-$s-m$k; d=eval/runs/$r; c=eval/diag/cache/$r.npz
    [ -e $d/DONE ] || { MISS+=($r); continue; }
    if [ $k = 1 ]; then
      { [ -e eval/diag/cache/$r.target.npz ] && [ eval/diag/cache/$r.target.npz -nt $d/DONE ]; } || TGT+=($r)
    fi
    { [ -e $c ] && [ $c -nt $d/DONE ]; } || RUNS+=($r)
  done
done
echo "not DONE (left out): ${MISS[*]:-none}"
echo "collect: ${RUNS[*]:-none} | with target: ${TGT[*]:-none}"
srun -N 1 -w "$POOL_NODES" --ntasks=1 --cpus-per-task=128 env PYTHONPATH=$R bash -c "
  pids=\"\"
  if [ ${#TGT[@]} -gt 0 ]; then $R/.venv/bin/python -I eval/diag/collect.py --nproc 4 --target ${TGT[*]} & pids=\"\$pids \$!\"; fi
  rest=\"\"; for r in ${RUNS[*]}; do case \" ${TGT[*]} \" in *\" \$r \"*) ;; *) rest=\"\$rest \$r\";; esac; done
  if [ -n \"\$rest\" ]; then $R/.venv/bin/python -I eval/diag/collect.py --nproc 32 \$rest & pids=\"\$pids \$!\"; fi
  rc=0; for p in \$pids; do wait \$p || rc=1; done
  [ \$rc = 0 ] || { echo collect failed; exit 1; }
  bash eval/diag/manuscript/rerun_figs_3_5_6.sh le-rc3 le-abD2e4-orc3
"
