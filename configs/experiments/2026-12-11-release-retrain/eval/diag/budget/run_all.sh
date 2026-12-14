#!/bin/bash
# Global energy-budget / ocean-heat diagnostics (DIAG-PORT-PLAN B2 global, B4, B8, C11, C13). CPU only, ~2 min on a
# login node (reads annual_diagnostics.nc, the 1990-95 monthly Tat2m/FSUTOA maps, the monthly TS maps of the 1950/2040
# starts and the LE glb series). Outputs in eval/diag/out/budget/; intermediate caches in out/budget/cache/.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
PY="$HERE/../../../../../../.venv/bin/python"
for s in ohc energy volcanic landocean summary; do "$PY" -I "$HERE/$s.py"; done
