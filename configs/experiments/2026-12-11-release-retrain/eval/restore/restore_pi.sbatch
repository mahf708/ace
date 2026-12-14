#!/bin/bash
# Restore the take-2 E3SM piControl (Perlmutter re-run with the training remap, "pm-trintbilin") from HPSS, for the
# coupled piControl diagnostics runs (eval/make_long.py --kind pi, notes/DIAG-PORT-PLAN.md R4 / open point 3).
# The CFS copy (e3smdata/simulations/v3.LR.piControl.aigo) is a different run with a different EAM remap (LANDFRAC
# differs in 17k cells, checked 12-13), so it cannot drive the emulator.
# Tars run_0500s..run_0570s hold only eam.h0 + fmeDepthCoarsening5D + fmeDerivedFields5D + fmeSeaiceDerivedFields5D,
# 0500-01 .. 0571-01 (2.08 TB; manifest O/notes/archive-survey/hpss-manifests/aig-picontrol-pm-trintbilin.MANIFEST.txt).
# All 8 tars stream in parallel; sizes are checked against the manifest at the end (md5 of 2 TB is skipped).
#SBATCH -q xfer
#SBATCH -A e3sm
#SBATCH -C cron
#SBATCH -t 12:00:00
#SBATCH -J jrestpi
#SBATCH -o /pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/restore/restore-pi-%j.out
set -uo pipefail
DEST=/pscratch/sd/m/mahf708/e3sm-members/v3.LR.piControl.aigo.pm-trintbilin
M=/pscratch/sd/m/mahf708/ace/configs/experiments/2026-10-30-e3sm-hist-v2026.10.0/notes/archive-survey/hpss-manifests/aig-picontrol-pm-trintbilin.MANIFEST.txt
H=/home/m/mahf708/E3SMv3_aigo/v3.LR.piControl.aigo.pm-trintbilin
mkdir -p "$DEST"; cd "$DEST"
for t in 0500s 0510s 0520s 0530s 0540s 0550s 0560s 0570s; do
  (
    if [ -f ".done-run_$t" ]; then echo "$(date -Is) run_$t already done"; exit 0; fi
    echo "$(date -Is) start run_$t"
    hsi -q "get - : $H/run_$t.tar" | tar -xf -
    rc=$?
    echo "$(date -Is) end run_$t rc=$rc"
    [ $rc = 0 ] && touch ".done-run_$t"
  ) &
done
wait
echo "$(date -Is) check sizes against the manifest"
bad=0; n=0
while IFS=$'\t' read -r tar path bytes rest; do
  case "$tar" in run_05*) ;; *) continue ;; esac
  n=$((n + 1))
  s=$(stat -c %s "$path" 2>/dev/null || echo missing)
  [ "$s" = "$bytes" ] || { bad=$((bad + 1)); echo "BAD $path $s != $bytes"; }
done < <(grep -v '^#' "$M")
echo "checked $n files, bad $bad"
[ "$bad" = 0 ] && date -Is > "$DEST/RESTORED"
