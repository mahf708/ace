# Review request: two decisions on the E3SM coupled-emulator release retrain (12-13 22:40-23:00)

Campaign dir (read-only for you): /pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain
Read: LOG.md (last ~40 lines), notes/EXPERIMENTS.md, notes/review/2026-12-13-ohu/SYNTHESIS.md (step 3 rule),
eval/results/score-vfx.md and the per-system md files (a3e6-orc3*.md, rc3*.md, a3e6-o1e50*.md),
notes/review/2026-12-13-cft-plan/SYNTHESIS.md, configs/cpl-cft-C-a3e6-Se50-s100.yaml vs configs/cpl-cft-B-a3e6-Se50-s100.yaml,
fme commit 4cd918e6c (per-component lr_multiplier, decorrelate_n_steps_samplers) in /pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo.
User priorities: ENSO amplitude first, ocean heat uptake second.

Decision 1: X2 (constant hfds offset at inference, per-start values fx1950/fx1990/fx2040) REJECTED by the pre-registered
step-3 rule, because the 1990-2009 SST trend error worsened by >1 SE and the Nino3.4 SD ratio fell, even though OHU improved.
Check: is the rule applied correctly? Are the vfx runs paired (same seeds) with the base? Is any comparison invalid?
(The rc3-vfx1950 m5/m6 were cancelled; I judged them unnecessary.)

Decision 2: X8 queued = "C-light" on the Se50 ocean (joint fine-tune: ocean unfrozen, lr x0.2, sparse ocean steps
0:.8/1:.1/2:.1, decorrelated window samplers, 2 epochs), instead of waiting for ocn-2m e50 as pre-registered.
Check: is the config correct (lr_multiplier wiring, which params train, EMA, loss weights, sampler decorrelation)?
Is the code change correct (read the diff)? Is the deviation from the pre-registered plan justified? What kill/promotion
criteria should X8 use per epoch vs X4-s100 (B-epochs.md)? Anything that would make the comparison uninterpretable?

Be concrete, cite file:line, and keep it under 600 words. Say clearly AGREE / DISAGREE for each decision.
