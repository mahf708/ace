#!/bin/bash
# CPU work of the CO2 battery that reads CFS (eval/co2.py --make-ref --known-answer); run on a compute node:
#   sbatch -q debug -C gpu -A e3sm_g -N 1 -t 00:30:00 -J j<hex> -o <log> eval/smoketest/co2/known-answer.sbatch
set -u
E=$(cd "$(dirname "$0")/../.." && pwd)   # eval/ (sbatch copies the script: pass EVAL_DIR when submitting)
E=${EVAL_DIR:-$E}
REPO=$(cd "$E/../../../.." && pwd)
cd "$E/.."
echo "start $(date -Is) $(hostname)"
"$REPO/.venv/bin/python" -I "$E/co2.py" --make-ref --known-answer
echo "end rc=$? $(date -Is)"
