# Review request, 2026-12-13: how to improve on the current best retrained system

You are a reviewer. Read-only: do not edit files, submit jobs or run anything heavy. Reading files and small greps are fine.
Answer in under ~900 words, plain markdown, with concrete, ranked recommendations and the evidence (file:line) behind them.

## Context

We are reproducing an E3SM-emulator release ("rc3" = coupled ACE stochastic atmosphere + Samudra stochastic ocean) from
scratch, cleanly, and then trying to beat it. The user's goal for this phase: **improve on the current best retrained
system on the release metrics, by more pre-training (more epochs) and/or fine-tuning.** We want your opinion on what
to do next, in what order, and what not to do.

- New campaign (this retrain): `N=/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain`
  - `README.md` (run table), `notes/EVAL-PLAN.md` (signed-off funnel, success bar, amendments), `LOG.md` (dated log; the
    12-12 and 12-13 entries hold all results so far), `notes/CO2-BATTERY-E3.md`, `notes/review/2026-12-12-co2/SYNTHESIS.md`
    (previous review round), `eval/results/*.md|json` (gate, coupled-screen, CO2, S2D, mini-S2D results),
    `configs/*.yaml` (training configs), `make_configs.py`.
- Old campaign (produced rc3; read-only): `O=/pscratch/sd/m/mahf708/ace/configs/experiments/2026-10-30-e3sm-hist-v2026.10.0`
  - `HANDOFF.md`, `notes/FINETUNE-REPORT-20261127.md`, `notes/finetunes.yaml`, `notes/MODEL-STRENGTHS.md`,
    `notes/CAMPAIGN-HISTORY.txt`, `notes/FINETUNE-RL-POINTERS-20261128.md`, `notes/lit-1205/`, the PREREG-* files.
  - rc3 = atm E66S06 epoch 9 + a 3-epoch coupled fine-tune (CFT, "B4e3") + ocean Se50 (E72S01 epoch 50).

## Where we are (facts; details in N/LOG.md)

- Training: 5 stochastic ACE seeds (atm-s1..s5, 10 epochs, now at e7) and 3 stochastic Samudra seeds (ocn-s1..s3, extended
  50 -> 100 epochs at constant lr 1e-4, now ~e57) + 3 no-ramp ocean controls (~e40). Same recipe as the old E66/E72
  except that member 0301 is now the corrected "0301c" data.
- Current best: atmosphere **a3e6** (seed 3, epoch 6, no CFT) and ocean **o1e50**, each evaluated with the other half = rc3.
  - a3e6: the only seed passing criterion (iii) at e6 (damping 2.05, L6 day-1 0.060 K); coupled 10-yr screen with rc3 ocean
    PASS (SST RMSE 1.010 vs rc3 1.021; Nino3.4 SD ratio 0.80 vs rc3 0.79); full CO2 battery pathway-equivalent to the old
    parent E66S06e9 (fast CO2 land response 0.113 vs 0.085/0.110; sst1 land d8-14 0.292 vs 0.273/0.295; ERF x1.25 1.44
    vs 1.46/1.32, E3SM 1.84; +4K land 0.78 vs 0.88/0.87, E3SM 1.38). Mini-S2D May Nino3.4 L4-9 ACC paired diff vs rc3 -0.036
    (CI about +-0.1). Full S2D (78 starts x 10) and tier-2 forced-response ensemble on a3e6+rc3-ocean are running now.
  - o1e50 with rc3 atmosphere: coupled screen SST RMSE 1.020 (rc3 1.021), Nino SD ratio 0.79. o2e50/o3e50: 1.073/1.092.
- Seed spread is large: a4/a5 fail coupled (Southern Ocean spurious ice, cold drift), a1/a2 lean more on the CO2 input
  (fast response 0.2-0.3, weaker SST coupling); single 10-yr coupled screens vary by ~0.05-0.08 in SST RMSE between
  equivalent systems (the size of the pass margin).
- Known rc3 weaknesses (old campaign): forced-trend windows fail criterion (i) (e.g. 1990-2009 -0.090, 2040-59 -0.104
  K/dec vs E3SM); Nino3.4 SD ratio ~0.76-0.79 and ENSO period too short (2.7 vs 5.6 yr); +4K land response 0.87 vs 1.38;
  ERF too low; damping 1.56 vs E3SM 1.93; Pinatubo response weak. S2D May L4-9 ACC 0.729 (E3SM 0.820).

## Questions

1. **More pre-training.** Atm runs stop at 10 epochs (old E66 went to 30; rc3's parent was e9). Ocean goes to 100.
   Should we extend the atmosphere (to 15/20/30)? What does the old evidence say about late epochs (damping, L6, coupled
   stability, S2D)? Is there a better use of the same GPU-hours (more seeds, checkpoint averaging / SWA over epochs,
   longer multi-step training windows, lr decay at the end)?
2. **Fine-tuning.** What fine-tune(s) are most likely to beat a3e6+o1e50 on the release metrics (criteria i-iv, S2D
   Nino3.4 ACC, variability, CO2 pathway)? Consider: the old 3-epoch CFT recipe (B4) re-applied to a3e6 against o1e50
   (stochastic or noise 0), and alternatives from the old campaign (FINETUNE-REPORT, finetunes.yaml: piControl / volcanic /
   +4K / freeze-most / energy corrector, etc.) — which worked, which failed and why. Which knobs (lr, epochs, rollout
   length, which module trains, ocean frozen or not) matter?
3. **Selection and evaluation.** Given seed spread and screen noise, how should we choose what to fine-tune (one seed vs
   several, which epoch), and how many evaluation replicates do we need to tell an improvement from noise? Any cheap
   predictors of S2D / forced-trend skill we should track per epoch?
4. **What not to do.** Ideas that the old campaign showed to fail, or that risk overfitting the evaluation (e.g. tuning on
   S2D starts that are also scored, val year 2045 overlapping a trend window).
5. Anything important we are missing.

Give a ranked plan (top 3-5 actions with rough cost in GPU-hours and a pre-registered success test for each).
