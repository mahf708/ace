#!/bin/bash
#SBATCH -A e3sm -q xfer -C cron -t 06:00:00 -J jxf -L scratch
#SBATCH -o /pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/ref/e3sm-co2/logs/%j.log
# E3SMv3 1pctCO2 and abrupt-4xCO2 monthly time series from HPSS (read-only there). One stream per tar, own outdir each.
O=/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/ref/e3sm-co2
X=/global/cfs/cdirs/m5451/mahf708/hist-v2026.10/scripts/deep_w6/stream_extract.py
PY=/global/common/software/nersc/pe/conda-envs/26.11.0/python-3.13/nersc-python/bin/python
B=/home/projects/e3sm/www/CoupledSystem/E3SMv3/LR
run() {  # label tar-dir tar index
    hsi -q "get - : $B/$2/$3" 2>$O/logs/hsi-$1.err | $PY -I $X $O/index/$1.want.tsv $3 $O/$1 $O/index/$4.db > $O/logs/stream-$1.log 2>&1
    local rc=${PIPESTATUS[1]}
    local want=$(wc -l < $O/index/$1.want.tsv) have=$(cut -f4 $O/index/$1.want.tsv | (cd $O/$1; while read -r f; do [ -s "$f" ] && echo x; done) | wc -l)
    echo "$(date -Is) $1 rc=$rc files $have/$want: $(tail -1 $O/logs/stream-$1.log)"
}
run 1pct-atm v3.LR.1pctCO2_0101_bcdt15m 000077.tar 1pct &
run 1pct-ocn v3.LR.1pctCO2_0101_bcdt15m 000078.tar 1pct &
run x4-atm v3.LR.abrupt-4xCO2_0101_bcdt15m 000077.tar x4 &
wait
