# Review brief: why do our retrained Samudra oceans behave worse than the release ocean Se50? (2026-12-13)

You are a reviewer. Read-only. Write your answer as markdown to stdout (<= ~1500 words), with file:line (or git sha)
citations for every claim about code or results. Be concrete and skeptical; rank hypotheses and next steps by
expected payoff / cost / risk. Say clearly where you disagree with our reading.

## Context

- Campaign (N): /pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain
  (LOG.md — read the entries from 12-13 ~18:40 and ~19:00 at the end first; make_configs.py; configs/; eval/results/score.md
  and eval/results/*.json; notes/EVAL-PLAN.md). Code repo (git): /pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo.
- Old campaign (O): /pscratch/sd/m/mahf708/ace/configs/experiments/2026-10-30-e3sm-hist-v2026.10.0 (configs/ocn-prod-stoch-2m-s1.yaml
  is Se50's training config; LOG.md, CAMPAIGN-HISTORY.txt).
- Release rc3 = atm B4e3 + ocean Se50 (Samudra, stochastic, seed 1, epoch 50, 1 node = 4 GPUs, batch_size 8,
  sample_with_replacement 6570, AdamW lr 1e-4).
- Our ocean retrains: ocn-s1..3 (freezing ramp in training) and ocn-noramp-s1..3 (no ramp, like Se50), trained on the current code.

## What we found

1. The checkpoint stepper configs are identical (322 leaves, normalization included) for Se50 (torchcmp/rc3/checkpoints/ocean.tar) and
   runs/ocn-noramp-s1/training_checkpoints/ema_ckpt_0050.tar. training_history git_sha: Se50 02defb62b (11-01), ours 0e7c12fab.
2. 02defb62b predates e303746b3 (11-07, sampler fix: "All data-parallel ranks therefore drew the same samples"). So Se50 likely trained
   with an effective batch of 2 and about 1/4 the distinct samples per epoch. Our val loss is lower (0.1216 vs 0.1247 at e50), but our
   coupled runs are worse.
3. Se50's training data are 0101+0201 only. Ours add CFS member 0301c (two segments, see make_configs.py add_0301/split_0301).
4. Tier-2 coupled ensembles (rc3 atm, 28 members × 40 yr; eval/results/score.md). OHU ratio is target 1.0 (1990 start):
   rc3/Se50 1.21, ice 1/28, Nino3.4 SD 0.76 | o1e50 1.60, 12/28, 0.66 | onr1e50 1.66, 0/28, 0.71 | o2e50 1.21, 6/28, 0.75 |
   onr2e50 1.56, 5/28, 0.69 | o3e50 0.31 (ice runaway), 24/28, 0.79 | onr3e50 1.25, 16/28, 0.70.

## What is running (queued 12-13 18:57)

- ocn-oldsamp-s1..3: Se50's exact recipe (code pinned to 02defb62b, 0101+0201, no ramp, 50 epochs).
- ocn-2m-s1..3: same data, current (fixed-sampler) code.
- atm-2m-s3/s5: ACE atm on 0101+0201 only (the release atm used 0101+0201+an older scratch 0301, no longer staged), 10 epochs.
- With the noramp seeds this forms an ocean 2×2: sampler {bug, fixed} × members {2, 3}.

## Questions

1. Verify or refute the sampler-bug reading. Inspect the sampler in 02defb62b vs current (git show 02defb62b:fme/..., e303746b3,
   fme/core/generics/sampler.py). On 4 ranks with batch_size 8 and sample_with_replacement 6570, what exactly did each rank see per
   epoch: effective batch, distinct samples, steps per epoch, and the gradient-noise and LR-per-sample implications?
2. Audit `git diff 02defb62b 0e7c12fab -- fme` for ANY other change that could alter ocean training or coupled inference: loss,
   optimizer, EMA, stochastic noise, data loading, time buffering, normalization, correctors, inference-time stepper overrides.
   List each one with a severity.
3. Is the 2×2 design sufficient? What would you add or remove (e.g. a cheap "fixed sampler, batch 2, n_samples/4" arm; more seeds;
   an earlier-epoch evaluation)? With only 3 seeds per cell and the seed spread we see, what decision rule is defensible?
4. Can 0301c plausibly hurt the ocean (or atm)? Point to any evidence in LOG.md (e.g. the 12-12 note on 0301 global TS) or the data.
5. If the bug-era recipe turns out to be the active ingredient, what is the clean, principled replacement?
