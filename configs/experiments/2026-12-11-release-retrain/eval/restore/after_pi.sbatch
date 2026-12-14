#!/bin/bash
# After restore_pi.sbatch (afterok): write the piControl landfrac5d (eval/ref/make_landfrac_pi.py), check that it covers
# 0500-0570, then queue the reviewed piControl diagnostics tasks (eval/pending-tasks/56-diag-pi-*.sh -> pool/tasks/).
#SBATCH -q xfer
#SBATCH -A e3sm
#SBATCH -C cron
#SBATCH -t 02:00:00
#SBATCH -J jpiafter
#SBATCH -o /pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/restore/after-pi-%j.out
set -u
N=/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain
D=/pscratch/sd/m/mahf708/e3sm-members/v3.LR.piControl.aigo.pm-trintbilin
[ -f $D/RESTORED ] || { echo "no RESTORED marker"; exit 1; }
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/.venv/bin/python -I $N/eval/ref/make_landfrac_pi.py || exit 1
n=$(ls $N/eval/ref/landfrac5d-pi/landfrac5d.0[5][0-7][0-9].nc | wc -l)
echo "landfrac files 0500-0579: $n"
[ "$n" -ge 71 ] || exit 1
for t in 56-diag-pi-rc3.sh 56-diag-pi-a3e6-orc3.sh; do
  [ -f $N/eval/pending-tasks/$t ] && mv $N/eval/pending-tasks/$t $N/pool/tasks/$t && echo "$(date -Is) queued $t"
done
