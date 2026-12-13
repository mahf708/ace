#!/bin/bash
# Runs the E3SM truth scans on a login node: two streams of 10 processes. Usage: bash run_scans.sh <audit_dir>
A=$1; P=/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/.venv/bin/python
stream() {
  for spec in "$@"; do
    set -- $spec
    /usr/bin/time -f "$1 $2 %e s" $P -I $A/scan_budget.py $A/out $A/out/ckpt_geometry.npz $1 $2 $3 10
  done
}
stream "0101 1990 20" "0101 2040 20" "0101 1950 20" "0101 2010 20" "0101 1970 20" &
stream "0201 1990 20" "0201 2040 17" "0201 1950 20" "0201 2010 20" "0101 2030 10" &
wait
