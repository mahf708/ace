# Experiments on top of the clean retrain (one change each)

Baseline candidate (user, 12-13 22:30): **a3e6** (atm-s3 EMA epoch 6) **+ Se50** (release ocean), with rc3's inference settings
(eval/common.py). Reference: **rc3** (B4e3 + Se50). Priorities: **ENSO first, ocean heat uptake (OHU) second**.

Rules:
- One change per experiment, relative to a named parent.
- Every config comes from a committed generator (command below).
- The result is one line, with a pointer to the full numbers.
- Decide with the existing scorers: eval/gates.py, eval/co2.py, eval/score.py (tier 2), and notes/review/2026-12-13-enso/analyze.py for ENSO against the E3SM member spread.

## Release recipe (user, 12-14 05:45): the only admissible path

> The ocean trains on 2 or 3 members, stochastic all the way. The atmosphere trains on the SAME members, stochastic all the
> way. The optional fine-tune uses only those two: the atmosphere coupled to the frozen STOCHASTIC ocean that ships.

This replaces rc3's lineage, which mixed members (atm 0101/0201/scratch0301 vs ocn 0101/0201), used scratch0301 (different
ice dynamics; the retrain uses CFS 0301c throughout) and fine-tuned against the frozen DETERMINISTIC De50 with no documented
reason. CFT arms against De50 (X3, bD*) are kept as evidence only: they test the old choice, they are never the release.

| track | atmosphere | ocean | optional CFT | status 12-14 05:45 |
|---|---|---|---|---|
| 2 members (0101+0201) | atm-2m-s3/s5 (X6), e2 of 10 | ocn-2m-s1..3 (X5; Se50's own recipe on current code), e15 of 50; Se50 itself is the same recipe on older code | B vs frozen ocn-2m (or Se50) | both training; early ocn-2m coupled screens running |
| 3 members (0101+0201+0301c) | atm-s3 e6 (a3e6) | ocn-s1..3 (ramp) / ocn-noramp-s1..3 at e50-e100 | B vs frozen 3-member stochastic ocean | atm done; no 3-member ocean passes yet (spurious ice, deep OHU) |

Mixed pairs (a3e6 + Se50 = a3e6-orc3, and the bS*/X8 fine-tunes on Se50) are interim references: the members differ.

**Exceptions (user, 12-14):** a deviation from the recipe is allowed only if it can be explained clearly in the manuscript. That means a stated
reason and evidence from this campaign (paired 40-yr runs with several seeds, not a 10-yr screen), each logged here:

| exception | reason | evidence | status |
|---|---|---|---|
| (candidate) atm 3 members + ocean 2 members (a3e6 + Se50) | no 3-member ocean passes coupled; Se50 does | gates, tier 2 (MANUSCRIPT-REPRO.md) | allowed only if no same-member pair matches it |
| (candidate) CFT against a deterministic frozen ocean (bD*) | a noise-free partner makes the atm carry all the stochastic forcing, which raises ENSO amplitude | bD2e2 +0.185 (t 2.9) vs bS2e2 +0.077 (t 1.3), one CFT seed each | not admissible yet: needs 2+ CFT seeds per arm, and it fails the 1990-2009 trend |

| id | parent | the one change | generator / config | cost | status | result |
|---|---|---|---|---|---|---|
| X1 | rc3, a3e6-orc3 | atm noise_scale 1.2 / 1.4 at inference | `eval/make_gates.py cpl <sys>-van12/-van14 --cpl-seeds 101..106` (variants in eval/common.py) | 24 × 10 yr | **rejected** 12-13 | Niño SD does not rise (a3e6 0.70 → 0.55 → 0.38). The mean state warms (0–700 m OHU ×4–9) and collapses appear at 1.4. LOG 12-13 21:45 |
| X2 | rc3, a3e6-orc3, a3e6-o1e50 | constant hfds offset (flux-definition fix, fit on training years) | variants fx1950/fx1990/fx2040; tasks 55-ens-*-vfx-{a,b} | 48 × 40 yr | **rejected** (12-13 22:40) | SYNTHESIS step-3 rule fails for every parent: 1990-start OHU ratio a3e6-orc3 1.10→1.03, rc3 1.21→1.15, o1e50 1.52→1.51, paired 1990-2009 trend change (codex recompute, 8 paired members): a3e6-orc3 −0.039±0.009 (4.5 SE, fails), o1e50 −0.014±0.009 (1.5 SE, fails), rc3 −0.012±0.014 (0.8 SE, passes the trend guard but fails the ENSO guard: Niño SD ratio 0.76→0.72). Also a3e6-orc3 1950 OHU ratio 1.11→0.57 (overshoot). Review: notes/review/2026-12-13-x2x8/codex.md (AGREE). Same signature as O's offsets: the residual error is κ (step 4), not the flux definition. eval/results/score-vfx.md (rc3-vfx1950 m5/m6 not needed) |
| X3 | a3e6 | CFT arm B: atm trains 4 epochs vs frozen **De50** (B4's own ocean), seeds 100/200 | `cft/make_cft_configs.py train B-a3e6-De50-s<seed> --recipe B --atm runs/atm-s3/training_checkpoints/ema_ckpt_0006.tar --ocn De50 --seed <seed>` | 2 × 20 node-h | s100 paused at e1 (12-13 23:33: SD 1.00 < parent 1.06); rule amended 23:45 to need two consecutive epochs (per-seed SD spread ~0.2); its e2 ckpt is screened, re-arm from ckpt.tar if e2 passes; s200 e2 (bD2e2) promoted 12-14 03:50: 40-yr 1990 paired Niño SD +0.185±0.065 (t 2.9; +0.229 excluding the screened decade) but 1990-2009 trend error −0.116 vs −0.069 (regression) and the ratio 0.727 misses rc3−0.03; tier-2 + S2D running; controls bD2e4, bS2e2 40-yr running (codex: notes/review/2026-12-14-bD2e2) | per epoch: notes/review/2026-12-13-cft-plan/B-epochs.md |
| X4 | a3e6 | CFT arm B vs frozen **Se50**, seeds 100/200 | same, `--ocn torchcmp/rc3/checkpoints/ocean.tar` | 2 × 20 node-h | running (e1 done) | same file |
| X5 | Se50 recipe | ocean retrained on 0101+0201 only (Se50's data; current code) | `make_configs.py` → configs/ocn-2m-s{1,2,3}.yaml | 3 × 30 node-h | training (e5/50) | tier 2 with rc3 atm at e50 |
| X6 | a3 recipe | atm trained on 0101+0201 only | configs/atm-2m-s{3,5}.yaml | 2 × 190 node-h | training (e2/10) | e6 screens queued 12-14 (eval/pending-tasks/57-atm2m-e6.sh, 24 configs: atm gates + `make_gates.py cpl a2m{3,5}e6-orc3 --cpl-seeds 101..106`, paired with a3e6-orc3 seeds); released to the pool by a watcher when ema_ckpt_0006 lands |
| X7 | Se50 recipe | old (pre-fix) sampler | configs/ocn-oldsamp*-s*.yaml | — | **stopped** 12-13 | premise wrong (Se50 used the fixed sampler). LOG 12-13 19:35 |
| X8 | X4 seed 100 (a3e6 vs Se50) | **unfreeze the ocean** under the C-light guards (sparse ocean steps 0:.8/1:.1/2:.1, ocean lr ×0.2, decorrelated window samplers), 2 epochs | `cft/make_cft_configs.py train C-a3e6-Se50-s100 --recipe C --atm runs/atm-s3/training_checkpoints/ema_ckpt_0006.tar --ocn torchcmp/rc3/checkpoints/ocean.tar --seed 100 --max-epochs 2 --ocn-steps 0:.8,1:.1,2:.1 --ocn-lr-mult 0.2 --decorrelate-windows` | ~10 node-h | training (started 23:05) | evaluate the same-epoch EMA atm WITH its trained EMA ocean (plus orc3 control), ocean-alone gates. Kill: collapse/nonfinite, median 10-yr RMSE > 1.034 K, median Niño SD < 1.06 (parent), (iii) fails both epochs, ocean-alone SST bias outside rc3 ±0.05 K. Advance: ENSO better than same-epoch X4-s100 + CO2/mini-S2D gates, then tier-2 (Niño ≥ rc3−0.03 every start, OHU 0.75–1.25, >2000 m ≤ 0.06). One seed = screening only (codex review AGREE) |
| X8b | X4 seed 200 | replicate of X8 (same change, training seed 200) | same generator, `C-a3e6-Se50-s200 ... --seed 200` | ~10 node-h | queued 12-14 01:25 (idle nodes) | codex: one seed = screening only; compare with bS2 |
| X9 | X5 (ocn-2m) | widely spaced training seeds 101/201/301 (seeds 1/2/3 share 48-49 of 50 sampler epoch orders); same code path (fme changes since ce3ebad43 are opt-in coupled options) | `make_configs.py` OCN_2M_WIDE_SEEDS; tasks 47-ocn-2m-s{101,201,301} | 3 x ~30 node-h | queued 12-14 (codex+agy, user OK) | - |
| X10 | X4 B on the 2-member track | CFT B of atm-2m against the frozen stochastic 2-member ocean, full 1940-2040 span (`--full-span`), with vs without shared ocean noise across the CFT ensemble members (common random numbers), 2 seeds each | `cft/make_cft_configs.py train <arm> --recipe B --full-span [--share-ocean-noise]` (fme 47ca9e7e5: `share_ocean_noise_across_ensemble`; unit tests pass; GPU smoke 58-cft-smoke-Bsn on Samudra queued) | ~4 x 2 epochs | waits for the smoke and the atm-2m e6 screens | - |
| X10 (staged 12-14 19:50) | X10 + X14 on clean members | **staged, starts when the atm-2m e6 screens pick a seed**: `bash cft/stage_x10.sh <seed> 6` writes + queues 6 CFT B runs of atm-2m-s<seed> e6, all `--full-span --rank-noise`: Se50, Se50sn (shared ocean noise), De50 (exception arm) x training seeds 100/200 (task prio 34, 4 nodes each). Dry run with e4 passed (configs removed). Same fixed-epoch rule as X14 (e2 and e4) | cft/stage_x10.sh | 6 x ~20 node-h | staged | runs before maintenance 12-16 06:00 reach ~e2-e3 |
| X11 | X4 evidence | 40-yr 1990 paired controls bS1e4, bS2e4 (8 members, seeds as a3e6-orc3), matching bD2e4 (codex: bD2e4 keeps ENSO 1.18 and has no trend regression) | `make_ens.py abS{1,2}e4-orc3 --starts 1990 --members 8` | 16 x 40 yr | queued 12-14 | - |
| X12 | X9 (ocn-2m wide seed) | independent noise per data-parallel rank in base training (fme set_seed is rank-independent, so every stochastic training so far drew one noise field per step for all GPUs; unbiased objective, higher gradient variance on the noise path) | needs a base-training opt-in (CFT has `decorrelate_noise_across_data_parallel_ranks`) | ~30 node-h (ocean); atm (~190) only if the ocean differs | queued 12-14 19:40 (user OK, spare nodes): ocn-2m-rn-s1 = ocn-2m-s1 + `decorrelate_noise_across_data_parallel_ranks` (fme cddd61d16, ace train opt-in); compare with ocn-2m-s1 (same seed, init and sample order) at e10/e30/e50 gates and coupled screens | - |
| X13 | X4 bS2 (B a3e6 vs Se50, s200) | the same CFT with the frozen Se50's noise shared across the 2 CFT ensemble members (common random numbers; fme 47ca9e7e5/daba7ee76); everything else byte-identical to bS2 | `cft/make_cft_configs.py train B-a3e6-Se50sn-s200 --recipe B ... --seed 200 --share-ocean-noise`; task 36 | 4 nodes x ~4 epochs | queued 12-14 10:30 (smoke Bsn2 PASS) | mechanism test: does removing independent ocean noise recover bD2's ENSO gain (bD2e2-bS2e2 +0.108 +- 0.037 K)? Evidence for the manuscript; the release version is X10 |
| X14 | X3/X4 (a3e6, CFT B) | **is a deterministic CFT partner (De50) the only way to recover ENSO amplitude?** (user 12-14 13:30: open to the De50 exception if shown necessary). Seeds 300/400 for both arms (De50 and Se50), so 4 seeds per arm with s100/s200; plus full tier-2 of bD2e4 (the epoch codex flagged: ENSO kept, no trend regression; fails damping 2.22 by 0.02) | `cft/make_cft_configs.py train B-a3e6-{De50,Se50}-s{300,400} --recipe B ...`; tasks 35-cpl-cft-B-a3e6-*-s{300,400}; 55-ens-abD2e4-orc3-tier2 | 4 x ~20 node-h + 20 x 40 yr | queued 12-14 13:35 | pre-registered test: per-epoch 6-seed screens for every seed, then 40-yr 1990 paired (8 members) at each arm's e2 and e4 (fixed epochs, no picking, per codex optimism note). Claim "De50 is needed" only if the De50-minus-Se50 paired Niño SD is positive in at least 3 of 4 seeds (amended 12-14 19:40, before any s300+ result: seeds 500/600 added, rule becomes at least 4 of 6 seeds) and the pooled difference > 2 SE, with no trend regression beyond 1 SE. Also add a De50 arm to X10 (atm-2m), the clean-member version |

## Next candidates (not started; each needs a short reason in LOG before launch)
- **C-light** (joint fine-tune): a3e6 + ocn-2m e50; sparse ocean steps; separate ocean learning rate (2e-6 = 0.2 × 1e-5); independent window samplers. **Unblocked** by fme 4cd918e6c (LOG 12-13 22:42). It waits only for ocn-2m e50. Generator, for the X5 seed k:
  `cft/make_cft_configs.py train C-a3e6-o2m<k>e50-s100 --recipe C --atm runs/atm-s3/training_checkpoints/ema_ckpt_0006.tar --ocn runs/ocn-2m-s<k>/training_checkpoints/ema_ckpt_0050.tar --seed 100 --max-epochs 2 --ocn-steps 0:.8,1:.1,2:.1 --ocn-lr-mult 0.2 --decorrelate-windows`
- **B on the winner pair**: if X5 gives a clean ocean, repeat X3/X4 with that ocean frozen.
- ~~hfds fix inside CFT training~~: dropped (X2 rejected).
