#!/bin/bash
# usage: bash submit.sh <nodes> [extra sbatch args...]   -> submits one pool with a neutral random job name, records it in jobs.tsv
POOL=/pscratch/sd/m/mahf708/ace/configs/experiments/2026-12-11-release-retrain/pool
n=$1; shift
j=$(sbatch --parsable -N "$n" -J "j$(openssl rand -hex 3)" "$@" "$POOL/pool.sbatch") || exit 1
printf '%s\t%s\t%s\t%s\n' "$j" "$n" "$(date -Is)" "$*" >> "$POOL/jobs.tsv"; echo "submitted pool $j ($n nodes)"
