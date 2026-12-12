#!/bin/bash
#POOL nodes=6
#POOL backfill=yes
# GENERATED 2026-12-12T15:21:29 by eval/make_task.py: 192 eval config(s) on 6 node(s),
# one per GPU, code 8e3b651ff2d4397a210500bffbf627936a72c84f. Idempotent: configs whose run has DONE are skipped (eval/README.md).
set -u
E=/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval; REPO=/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo; COMMIT=8e3b651ff2d4397a210500bffbf627936a72c84f; NAME=59-co2-arc3-aE66S06e9-a5e3
CODE=$E/code/$COMMIT
mkdir -p "$E/code" "$E/logs/tasks"
(
  flock 9
  if [ ! -f "$CODE/COMMIT" ]; then
    rm -rf "$CODE"; mkdir -p "$CODE/src"
    git -C "$REPO" archive "$COMMIT" fme | tar -x -C "$CODE/src" && cp /pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/tools/env.sh "$CODE/env.sh" \
      && cp "$E/node-eval.sh" "$CODE/node-eval.sh" && echo "$COMMIT" > "$CODE/COMMIT"
  fi
) 9> "$E/code/.lock"
[ -f "$CODE/COMMIT" ] || { echo "code freeze failed"; exit 1; }
LIST=$E/logs/tasks/$NAME.list
cat > "$LIST" <<'LIST_EOF'
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-aimip-arc3-held-s101.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-aimip-arc3-held-s102.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-aimip-arc3-hist-s101.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-aimip-arc3-hist-s102.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-aimip-aE66S06e9-held-s101.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-aimip-aE66S06e9-held-s102.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-aimip-aE66S06e9-hist-s101.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-aimip-aE66S06e9-hist-s102.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-aimip-a5e3-held-s101.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-aimip-a5e3-held-s102.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-aimip-a5e3-hist-s101.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-aimip-a5e3-hist-s102.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-erf-arc3-x0p5-s1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-erf-arc3-x0p5-s2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-erf-arc3-x1p25-s1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-erf-arc3-x1p25-s2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-erf-arc3-x1p5-s1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-erf-arc3-x1p5-s2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-erf-arc3-x1-s1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-erf-arc3-x1-s2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-erf-arc3-x2-s1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-erf-arc3-x2-s2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-erf-arc3-x4-s1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-erf-arc3-x4-s2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-erf-aE66S06e9-x0p5-s1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-erf-aE66S06e9-x0p5-s2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-erf-aE66S06e9-x1p25-s1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-erf-aE66S06e9-x1p25-s2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-erf-aE66S06e9-x1p5-s1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-erf-aE66S06e9-x1p5-s2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-erf-aE66S06e9-x1-s1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-erf-aE66S06e9-x1-s2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-erf-aE66S06e9-x2-s1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-erf-aE66S06e9-x2-s2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-erf-aE66S06e9-x4-s1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-erf-aE66S06e9-x4-s2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-erf-a5e3-x0p5-s1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-erf-a5e3-x0p5-s2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-erf-a5e3-x1p25-s1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-erf-a5e3-x1p25-s2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-erf-a5e3-x1p5-s1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-erf-a5e3-x1p5-s2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-erf-a5e3-x1-s1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-erf-a5e3-x1-s2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-erf-a5e3-x2-s1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-erf-a5e3-x2-s2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-erf-a5e3-x4-s1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-erf-a5e3-x4-s2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4k-arc3-p0-s1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4k-arc3-p0-s2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4k-arc3-p0-s3.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4k-arc3-p0-s4.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4k-arc3-p4-s1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4k-arc3-p4-s2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4k-arc3-p4-s3.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4k-arc3-p4-s4.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4k-aE66S06e9-p0-s1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4k-aE66S06e9-p0-s2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4k-aE66S06e9-p0-s3.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4k-aE66S06e9-p0-s4.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4k-aE66S06e9-p4-s1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4k-aE66S06e9-p4-s2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4k-aE66S06e9-p4-s3.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4k-aE66S06e9-p4-s4.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4k-a5e3-p0-s1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4k-a5e3-p0-s2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4k-a5e3-p0-s3.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4k-a5e3-p0-s4.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4k-a5e3-p4-s1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4k-a5e3-p4-s2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4k-a5e3-p4-s3.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-p4k-a5e3-p4-s4.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-arc3-ic0-co2x1.2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-arc3-ic0-co2x2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-arc3-ic0-co2x4.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-arc3-ic0-ctl.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-arc3-ic0-sst1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-arc3-ic1-co2x1.2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-arc3-ic1-co2x2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-arc3-ic1-co2x4.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-arc3-ic1-ctl.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-arc3-ic1-sst1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-arc3-ic2-co2x1.2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-arc3-ic2-co2x2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-arc3-ic2-co2x4.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-arc3-ic2-ctl.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-arc3-ic2-sst1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-arc3-ic3-co2x1.2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-arc3-ic3-co2x2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-arc3-ic3-co2x4.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-arc3-ic3-ctl.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-arc3-ic3-sst1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-arc3-ic4-co2x1.2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-arc3-ic4-co2x2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-arc3-ic4-co2x4.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-arc3-ic4-ctl.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-arc3-ic4-sst1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-arc3-ic5-co2x1.2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-arc3-ic5-co2x2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-arc3-ic5-co2x4.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-arc3-ic5-ctl.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-arc3-ic5-sst1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-arc3-ic6-co2x1.2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-arc3-ic6-co2x2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-arc3-ic6-co2x4.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-arc3-ic6-ctl.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-arc3-ic6-sst1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-arc3-ic7-co2x1.2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-arc3-ic7-co2x2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-arc3-ic7-co2x4.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-arc3-ic7-ctl.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-arc3-ic7-sst1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-aE66S06e9-ic0-co2x1.2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-aE66S06e9-ic0-co2x2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-aE66S06e9-ic0-co2x4.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-aE66S06e9-ic0-ctl.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-aE66S06e9-ic0-sst1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-aE66S06e9-ic1-co2x1.2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-aE66S06e9-ic1-co2x2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-aE66S06e9-ic1-co2x4.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-aE66S06e9-ic1-ctl.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-aE66S06e9-ic1-sst1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-aE66S06e9-ic2-co2x1.2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-aE66S06e9-ic2-co2x2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-aE66S06e9-ic2-co2x4.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-aE66S06e9-ic2-ctl.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-aE66S06e9-ic2-sst1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-aE66S06e9-ic3-co2x1.2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-aE66S06e9-ic3-co2x2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-aE66S06e9-ic3-co2x4.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-aE66S06e9-ic3-ctl.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-aE66S06e9-ic3-sst1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-aE66S06e9-ic4-co2x1.2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-aE66S06e9-ic4-co2x2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-aE66S06e9-ic4-co2x4.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-aE66S06e9-ic4-ctl.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-aE66S06e9-ic4-sst1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-aE66S06e9-ic5-co2x1.2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-aE66S06e9-ic5-co2x2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-aE66S06e9-ic5-co2x4.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-aE66S06e9-ic5-ctl.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-aE66S06e9-ic5-sst1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-aE66S06e9-ic6-co2x1.2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-aE66S06e9-ic6-co2x2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-aE66S06e9-ic6-co2x4.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-aE66S06e9-ic6-ctl.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-aE66S06e9-ic6-sst1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-aE66S06e9-ic7-co2x1.2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-aE66S06e9-ic7-co2x2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-aE66S06e9-ic7-co2x4.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-aE66S06e9-ic7-ctl.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-aE66S06e9-ic7-sst1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-a5e3-ic0-co2x1.2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-a5e3-ic0-co2x2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-a5e3-ic0-co2x4.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-a5e3-ic0-ctl.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-a5e3-ic0-sst1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-a5e3-ic1-co2x1.2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-a5e3-ic1-co2x2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-a5e3-ic1-co2x4.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-a5e3-ic1-ctl.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-a5e3-ic1-sst1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-a5e3-ic2-co2x1.2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-a5e3-ic2-co2x2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-a5e3-ic2-co2x4.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-a5e3-ic2-ctl.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-a5e3-ic2-sst1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-a5e3-ic3-co2x1.2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-a5e3-ic3-co2x2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-a5e3-ic3-co2x4.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-a5e3-ic3-ctl.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-a5e3-ic3-sst1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-a5e3-ic4-co2x1.2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-a5e3-ic4-co2x2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-a5e3-ic4-co2x4.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-a5e3-ic4-ctl.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-a5e3-ic4-sst1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-a5e3-ic5-co2x1.2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-a5e3-ic5-co2x2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-a5e3-ic5-co2x4.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-a5e3-ic5-ctl.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-a5e3-ic5-sst1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-a5e3-ic6-co2x1.2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-a5e3-ic6-co2x2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-a5e3-ic6-co2x4.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-a5e3-ic6-ctl.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-a5e3-ic6-sst1.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-a5e3-ic7-co2x1.2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-a5e3-ic7-co2x2.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-a5e3-ic7-co2x4.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-a5e3-ic7-ctl.yaml
/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/configs/co2-step-a5e3-ic7-sst1.yaml
LIST_EOF
# claims left by a pool job that is gone (walltime, node failure) would block their configs forever
while read -r cfg; do
  run=$(awk -F': ' '/^experiment_dir:/ {print $2; exit}' "$cfg")
  [ -f "$run/.claim/owner" ] || continue
  owner=$(sed -n 's/^job=\([0-9]*\).*/\1/p' "$run/.claim/owner")
  if [ -z "$owner" ] || [ -z "$(squeue -h -j "$owner" 2>/dev/null)" ] || [ "$owner" = "${POOL_JOBID:-}" ]; then
    rm -rf "$run/.claim"
  fi
done < "$LIST"
echo "task $NAME $(date -Is) pool=${POOL_JOBID:-} nodes=${POOL_NODES:-} commit=$COMMIT" >> "$E/logs/tasks/$NAME.starts"
srun -J "$NAME" -N "$POOL_NNODES" -w "$POOL_NODES" --ntasks-per-node=1 --gpus-per-node=4 --cpus-per-task=128 \
     bash "$CODE/node-eval.sh" "$CODE" "$LIST" 4
rc=$?
left=0
while read -r cfg; do
  run=$(awk -F': ' '/^experiment_dir:/ {print $2; exit}' "$cfg"); [ -e "$run/DONE" ] || left=$((left + 1))
done < "$LIST"
echo "end rc=$rc unfinished=$left $(date -Is)" >> "$E/logs/tasks/$NAME.starts"
[ "$left" = 0 ] || exit 1
exit $rc
