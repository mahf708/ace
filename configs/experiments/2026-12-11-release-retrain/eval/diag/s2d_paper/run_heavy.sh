#!/bin/bash
# A6 grid-point bootstrap skill maps (eval/diag/s2d_paper/a6_maps.py, --nboot 1000) for the three retrain S2D sets and,
# as a known-answer check, the old A-B4e3-S set. CPU only, existing data; too heavy for a login node (~50 CPU-min and
# ~4.5 GB per set at nboot 1000; measured 2.5 min / 4.5 GB at nboot 50). Run on one CPU compute node, e.g.
#   salloc -q debug -C cpu -N 1 -t 00:30:00 -A <account>   then   bash run_heavy.sh
# or wrap in an sbatch script. The four sets run in parallel (one process each, 8 BLAS threads each).
# Outputs: eval/diag/out/s2d_paper/<set>/a6_{maps.nc,maps.json,indices.tsv,map_*.png}; logs next to them.
# Afterwards rerun summarize.py (login node) to fold A6 into the combined summary.
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
EVAL=$(cd "$HERE/../.." && pwd)
REPO=$(cd "$EVAL/../../../.." && pwd)
PY="$REPO/.venv/bin/python"
OUT="$EVAL/diag/out/s2d_paper"
export HDF5_USE_FILE_LOCKING=FALSE OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
cd "$HERE"
pids=()
for s in rc3 a3e6-orc3 a3e6-o1e50 old-A-B4e3-S; do
  mkdir -p "$OUT/$s"
  "$PY" -W ignore -I "$HERE/a6_maps.py" --set "$s" --nboot 1000 > "$OUT/$s/a6_maps.log" 2>&1 &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
"$PY" -W ignore -I "$HERE/summarize.py" || rc=1
echo "== done $(date) rc=$rc"
exit $rc
