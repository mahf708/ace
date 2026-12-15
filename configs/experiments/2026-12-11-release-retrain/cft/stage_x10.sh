#!/bin/bash
# X10 (user OK 12-14): CFT recipe B of the chosen atm-2m checkpoint against frozen 2-member oceans, full 1940-2040 span,
# independent noise per data-parallel rank. Arms (training seeds 100, 200):
#   Se50    : vs the shipped stochastic ocean (release-recipe arm)
#   Se50sn  : same, the frozen ocean's noise shared across the 2 CFT ensemble members (X13 mechanism)
#   De50    : vs the deterministic 2-member ocean (exception arm, X14 question on clean members)
# usage: bash cft/stage_x10.sh <atm-2m seed> <epoch> [--dry-run]   (dry-run: write configs, then delete them)
set -euo pipefail
S=${1:?atm-2m seed}; E=${2:?epoch}; DRY=${3:-}
C=$(cd "$(dirname "$0")/.." && pwd -P); cd "$C"
PY="/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/.venv/bin/python -W ignore"
ATM=runs/atm-2m-s$S/training_checkpoints/ema_ckpt_$(printf %04d "$E").tar
[ -f "$ATM" ] || { echo "missing $ATM"; exit 1; }
made=()
for seed in 100 200; do
  for arm in Se50 Se50sn De50; do
    case $arm in
      Se50)   ocn=torchcmp/rc3/checkpoints/ocean.tar; extra=() ;;
      Se50sn) ocn=torchcmp/rc3/checkpoints/ocean.tar; extra=(--share-ocean-noise) ;;
      De50)   ocn=De50; extra=() ;;
    esac
    name=B-a2m${S}e${E}-$arm-s$seed
    $PY cft/make_cft_configs.py train "$name" --recipe B --atm "$ATM" --ocn "$ocn" --seed $seed \
        --full-span --rank-noise "${extra[@]}" | tail -1
    made+=("configs/cpl-cft-$name.yaml")
  done
done
if [ "$DRY" = --dry-run ]; then
  for f in "${made[@]}"; do echo "== $f"; grep -nE 'seed:|share_ocean|decorrelate_noise|1940-01-06|2040-01-01|ema_ckpt' "$f" | head -8; done
  rm -f "${made[@]}"; echo "dry run: removed ${#made[@]} configs"; exit 0
fi
git add "${made[@]}" && git commit -q -m "retrain: X10 CFT configs for atm-2m-s$S e$E (Se50, Se50sn, De50 x seeds 100/200)"
for f in "${made[@]}"; do n=$(basename "$f" .yaml); bash tools/make_task.sh 34 "$n" 4 | tail -1; done
