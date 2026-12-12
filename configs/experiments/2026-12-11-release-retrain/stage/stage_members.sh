#!/bin/bash
# 12-11 retrain: COPY E3SM member run dirs from CFS e3smdata to scratch (copy only; never deletes on either side).
# usage: sbatch -J j<hex> stage_members.sh <member> [<member> ...]   (members processed in the order given)
# Source: /global/cfs/cdirs/e3smdata/simulations/v3.LR.historical_<m>.aigo{_cpl}/run/
#   NOTE 0301 here is the CFS run (to 2065), NOT the old scratch 0301 the release trained on (different run).
# Dest:   /pscratch/sd/m/mahf708/e3sm-members/<case>/run/
# Only the streams training reads (FILT): eam.h0, mpaso fmeDepthCoarsening5D + fmeDerivedFields5D, mpassi
#   fmeSeaiceDerivedFields5D (remapped). Other run/ files (restarts, logs, other streams) stay on CFS.
# Quota guard: waits until scratch has (member size + 5 TiB) free before copying a member.
# Verify: rsync dry-run itemize empty + file count/bytes equal -> VERIFY=PASS, written to <dest>/../STAGE-VERIFY.txt
#SBATCH -q xfer
#SBATCH -A e3sm
#SBATCH -t 48:00:00
#SBATCH -o /pscratch/sd/m/mahf708/ace/configs/experiments/2026-12-11-release-retrain/stage/logs/%x-%j.out
set -uo pipefail
C=/global/cfs/cdirs/e3smdata/simulations
DROOT=/pscratch/sd/m/mahf708/e3sm-members
QUOTA=$((120 * 2**40))
PAT=('*.eam.h0.*.nc' '*.mpaso.hist.am.fmeDepthCoarsening5D.*.remapped.nc' '*.mpaso.hist.am.fmeDerivedFields5D.*.remapped.nc' '*.mpassi.hist.am.fmeSeaiceDerivedFields5D.*.remapped.nc')
FILT=(--include='*/'); for p in "${PAT[@]}"; do FILT+=(--include="$p"); done; FILT+=(--exclude='*')
FIND=(); for p in "${PAT[@]}"; do FIND+=(-o -name "$p"); done; FIND=( \( "${FIND[@]:1}" \) )
for m in "$@"; do
  case $m in 0101) case_=v3.LR.historical_0101.aigo ;; *) case_=v3.LR.historical_$m.aigo_cpl ;; esac
  S=$C/$case_/run/; D=$DROOT/$case_/run/
  [ -d "$S" ] || { echo "MISSING SOURCE $S"; continue; }
  read -r ns_n ns_b < <(cd "$S" && find . -type f "${FIND[@]}" -printf '%s\n' | awk '{n++; s+=$1} END{print n+0, s+0}')
  echo "== $m $case_: source $ns_n files, $(awk -v b=$ns_b 'BEGIN{printf "%.2f TiB", b/2^40}') $(date -Is)"
  while true; do
    used=$(lfs quota -u mahf708 /pscratch | awk 'NR==3{print $2*1024}')
    free=$((QUOTA - used))
    [ $free -gt $((ns_b + 5 * 2**40)) ] && break
    echo "  waiting for space: free $(awk -v b=$free 'BEGIN{printf "%.1f", b/2^40}') TiB $(date -Is)"; sleep 1800
  done
  mkdir -p "$D"
  rsync -a -m "${FILT[@]}" "$S" "$D"; echo "  rsync rc=$? $(date -Is)"
  left=$(rsync -a -m -n -i "${FILT[@]}" "$S" "$D" | grep -v '^\.d' | wc -l)
  nd=$(cd "$D" && find . -type f -printf '%s\n' | awk '{n++; s+=$1} END{print n+0, s+0}')
  r="dry-run differences: $left; source files/bytes: $ns_n $ns_b; scratch files/bytes: $nd"
  if [ "$left" = 0 ] && [ "$ns_n $ns_b" = "$nd" ]; then v="VERIFY=PASS"; else v="VERIFY=FAIL"; fi
  echo "  $r"; echo "  $v $(date -Is)"
  printf '%s\t%s\t%s\t%s\n' "$m" "$v" "$(date -Is)" "$r" >> "$DROOT/$case_/STAGE-VERIFY.txt"
done
echo "done $(date -Is)"
