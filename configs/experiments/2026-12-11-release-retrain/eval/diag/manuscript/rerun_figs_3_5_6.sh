#!/bin/bash
# Manuscript figs 3, 5, 6 (+ SI le_nino34_members) on the retrain campaign, from the collect.py caches (npz only:
# login node is fine, ~2 min and ~3 GB RAM per set). Usage:
#     bash eval/diag/manuscript/rerun_figs_3_5_6.sh [SET ...]        default: le-rc3 le-abD2e4-orc3
# A SET is a run-name prefix with caches eval/diag/cache/<SET>-m<k>.npz (collect them first: eval/pending-tasks/
# 56-ms-le.sh does collect + this script). Labels starting with SMOKE- are stamped as smoke tests:
#     LABEL_PREFIX=SMOKE- bash eval/diag/manuscript/rerun_figs_3_5_6.sh roll-rc3 roll-a3e6-orc3
# Outputs: eval/diag/out/manuscript/{ens25/<label>/*, fig06_ensemble_<label>.*, variability_<label>.*, fig05_physics.*}
set -eu
R=/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo
C=$R/configs/experiments/2026-12-11-release-retrain
PY="$R/.venv/bin/python -I"
cd "$C"
SETS=("$@")
[ ${#SETS[@]} -gt 0 ] || SETS=(le-rc3 le-abD2e4-orc3)
for s in "${SETS[@]}"; do
  label="${LABEL_PREFIX:-}$s"
  n=$(ls eval/diag/cache/"$s"-m*.npz 2>/dev/null | grep -vc target || true)
  if [ "$n" -lt 3 ]; then echo "skip $s: only $n member caches"; continue; fi
  exp=""; case "$s" in le-*) exp="--expect 25";; roll-*|ens-*) exp="--expect 8";; esac
  $PY eval/diag/manuscript/ens25.py --set "$s" --label "$label" $exp
  $PY eval/diag/manuscript/fig06_ensemble.py --set "$s" --label "$label"
done
$PY eval/diag/manuscript/fig05_physics.py
