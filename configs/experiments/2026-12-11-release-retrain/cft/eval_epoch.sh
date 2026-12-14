#!/bin/bash
# Per-epoch evaluation of the CFT arm-B runs (hourly check-in): extract new EMA atmospheres, write + commit configs,
# queue pool tasks, then score whatever has finished and rewrite notes/review/2026-12-13-cft-plan/B-epochs.md.
#     bash cft/eval_epoch.sh [all|queue|score] [args]      (default all = queue then score). See cft/eval_epoch.py.
set -u
C=$(cd "$(dirname "$0")/.." && pwd -P)
PY="/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/.venv/bin/python -I"
mkdir -p "$C/logs/cft-eval"
case "${1:-all}" in
  queue|score) exec $PY "$C/cft/eval_epoch.py" "$@" ;;
  all) $PY "$C/cft/eval_epoch.py" queue && $PY "$C/cft/eval_epoch.py" score ;;
  *) echo "usage: $0 [all|queue|score]"; exit 2 ;;
esac
