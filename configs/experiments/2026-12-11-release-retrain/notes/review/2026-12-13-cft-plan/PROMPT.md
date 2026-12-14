# Review brief: coupled fine-tuning plan for ENSO (first) and ocean heat uptake (second), 2026-12-13

You are a reviewer. Read-only. Write your answer as markdown to stdout (<= ~1500 words), with file:line citations for
every claim about code or results. Be concrete and skeptical; rank options by expected payoff / cost / risk; say where you
disagree with our plan.

## Context
- New campaign (N): /pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain
  (LOG.md — read the 12-13 entries from ~18:40 on; notes/EVAL-PLAN.md; eval/results/score.md and eval/results/<system>.json;
  notes/review/2026-12-13-ohu/SYNTHESIS.md; notes/review/2026-12-13-ocean-diff/codex.md). Code: /pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/fme
  (fme/coupled/stepper.py ComponentTrainingConfig / CoupledTrainStepperConfig; fme/coupled/train/).
- Old campaign (O): /pscratch/sd/m/mahf708/ace/configs/experiments/2026-10-30-e3sm-hist-v2026.10.0 — scripts/cft/make_cft_configs.py
  (arms A1..B11, C1, C2 with comments), notes/FINETUNE-REPORT-20261127.md, notes/fixes-20261130/ (crps/spread fixes, PREREGs),
  LOG.md (huge; grep by name, e.g. 'C2', 'B4', 'Bjerknes', 'w3-mechanism'), runs/deep/ (ENSO mechanism W3 results).
- Release rc3 = atmosphere B4e3 (ACE fine-tuned 3 epochs in coupled mode against a FROZEN deterministic ocean D) + ocean Se50 (stochastic Samudra).

## User priorities (12-13): ENSO "much more importantly", then ocean heat uptake (OHU).
Tier-2 coupled ensembles (28 members x 40 yr; starts 0201/1950/1990/2040), Nino3.4 SD ratio vs E3SM:
rc3 0.97/0.98/0.76/0.93; new non-CFT atm a3e6 + Se50 0.78/0.84/0.61/0.81 (a3e8, a2e8 similar); rc3 atm + new oceans 0.66-0.79 at 1990, 0.88-1.03 elsewhere.
Spectral peak 2.4-3.1 yr in every system vs E3SM 3.5/2.4/5.6/3.3. Ocean forced by E3SM fluxes keeps E3SM's ENSO (O LOG:2738).
OHU ratio (1990): rc3 1.21; new oceans 1.21-1.66 (+ deep >2000 m excess in all), a3e6-orc3 1.10.
Old fine-tune history: C1/C2 joint (both train) raised OHU (1.16-1.96) and failed trends; ocean-only A1-A5 failed (cold runaway / OHU 0.6-1.5);
B4 (atm-only vs frozen ocean) won and carries rc3's ENSO amplitude; period stayed ~3 yr everywhere.

## Our plan (in progress)
1. Port O's CFT generator (agent working): arm B = B4 recipe (new atm a3 epoch 10, ~12-13 21:00, vs frozen ocean); arm C = C2 joint recipe
   + guards (optimize_single_component_per_batch, lower ocean loss_weight). User wants new atm and new ocean fine-tuned together soon.
   Ocean for C: ocn-2m-s1 e50 (clean Se50-recipe rerun, ~12-15 01:00) or onr1e50 now. Frozen ocean for B: Se50 (stochastic) vs a deterministic ocean like B4's D (we have none retrained).
2. ENSO feedback diagnosis agent (Bjerknes, SW/LH damping, recharge; rc3 vs a3e6 vs E3SM) -> notes/review/2026-12-13-enso/.
3. Port the old diagnostics (dashboard + manuscript) and run them on idle pool nodes (plan agent -> notes/DIAG-PORT-PLAN.md).

## Questions
1. Is a joint CFT (atm + ocean both train) the right next step for ENSO, given C1/C2? What specifically should differ from C2 so it doesn't repeat C2's OHU/trend failure?
2. ENSO period ~3 yr vs E3SM 3.3-5.6 is unchanged by every fine-tune. What mechanism best explains a too-short period in a coupled emulator whose ocean alone is right (e.g. Bjerknes/thermocline/WWV recharge timescales, atmospheric wind-stress response pattern, noise/damping, 4-step 20-day windows too short to see coupled feedbacks)? What training objective or window design could plausibly lengthen it (longer coupled rollouts, spectral/variance loss on Nino3.4, multi-month windows, curriculum)? Are such losses supported or easy to add in this code?
3. Which ocean to pair: Se50, ocn-2m-s1 e50, or onr1e50? Frozen stochastic vs deterministic ocean for arm B?
4. Guards and decision rules: what to monitor per CFT epoch (cheap) and what tier-2 criteria decide; how many seeds.
5. Which of the old campaign diagnostics are most decision-relevant now (to run first on idle nodes)?
