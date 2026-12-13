# Opus review, 2026-12-13: next steps after a3e6 + o1e50

N = new campaign, O = old campaign. I wrote this without reading agy.md or codex.md.

## Claims in PROMPT.md that the evidence contradicts or leaves out

1. **"Re-apply B4 against o1e50" is not B4.** B4 trained E66S06e9 against the frozen *deterministic* ocean D (O/notes/finetunes.yaml:238; CAMPAIGN-HISTORY.txt:26). The stochastic-partner versions did worse:
   - B3 (against S) fails the trend windows when paired with S (MODEL-STRENGTHS.md:26).
   - B11 (against a stochastic ocean) hit its kill rule: 1990-2009 -0.094/-0.134 (finetunes.yaml:278).
   - B4e3+Se50 itself fails the fresh forced windows (finetunes.yaml:243).
   - A stochastic ocean run at noise 0 is not De50. Lowering S noise at inference cooled 1990-2009 by 0.06 K/dec (O/LOG.md:2789).
2. **The CFT did not buy S2D skill.** B4e3+Se50 against its own parent, E66s6e9+Se50: +0.009 [-0.026, +0.052] (CAMPAIGN-HISTORY.txt:3259; reference in PREREG-S2D-SHORTLIST:4). What it did buy:
   - S's heat uptake into band (MODEL-STRENGTHS.md:27,47);
   - ENSO amplitude (FINETUNE-RL-POINTERS:12);
   - a different slow CO2 response (d46-60 step 0.96 vs 0.39; N/notes/review/2026-12-12-co2/SYNTHESIS.md:17).
3. **The CFT is not robust.**
   - The same recipe with training seed 2 gave damping 1.73 (finetunes.yaml:266).
   - On other parents (B5/B6) it was weaker (CAMPAIGN-HISTORY.txt:2911).
   - Chaining a second CFT drifted warm (B10, RL-POINTERS:14).
4. **SWA and LR decay were already tried, and they failed.**
   - An EMA average of epochs 4-8 cooled the coupled run by 0.77 K in 10 yr (O/HANDOFF.md:193).
   - Cosine decay from e5 dropped damping 1.99 -> 1.56 (E69). The anneal from e30 failed too (E82; FINETUNE-REPORT:20).
   - Weight soups failed badly (HANDOFF.md:211).
5. **"ENSO period 2.7 vs 5.6 yr" is misleading.** 5.6 yr is the 0101 target's 40-yr peak; the LE mean is 3.0 (MODEL-STRENGTHS.md:68). The 10-yr screens quantise the period (2.25/3/4.5/9 in gates-cpl-*.json), so they cannot measure it.
6. **"Damping 1.56 vs 1.93" is the +4 K damping.** On that metric a3e6 is 2.05, already closer to E3SM than rc3 (N/LOG.md:354). PROMPT.md omits this.
7. **a3e6 vs rc3 is not an equal-exposure comparison.** a3e6 has 6 epochs and no CFT. rc3's parent had 9 epochs (73,953 batches; N/LOG.md:17).
   - a3e6 is also the best of about 30 seed-epoch screens, so expect regression to the mean.
   - Its L6 day-10 is 0.43, against rc3 0.17 and E66S06e9 0.20 (gates-a3e6/arc3/aE66S06e9.json). Only day 1 is reported.
8. **"a4/a5 fail coupled" holds only for a5.** a4 passes at e1 and e6 (gates-cpl-a4e6-orc3.json: 0.995).
9. **Neither lever is likely to fix criterion (i).** The old split test attributes 1990-2009 ~98% to the atmosphere and 2040-59 ~91% to the ocean (CAMPAIGN-HISTORY.txt:2828). The likely cause is structural: CO2 is the only forcing input (HANDOFF.md:180). More atmosphere epochs or a CFT can plausibly improve S2D, ENSO amplitude and the CO2 pathway, but probably not the 2040-59 window.

## What the per-epoch data say (eval/results)

- **Things improve with epoch in every stable seed:**
  - Coupled Niño3.4 SD ratio: a3 0.24/0.39/0.36/0.48/0.62/0.80 for e1-e6; a1 to 0.56 and a2 to 0.48, which plateau.
  - Probe T2m/K rises toward rc3's 0.82: a3 0.52 to 0.73.
  - Fast CO2 land response falls (N/LOG.md:338,341), and L6 day 1 falls.
  - The old campaign saw the same thing: variability went from 0.38 to 0.8 of the LE between e2 and e27 (MODEL-STRENGTHS.md:45).
- **Damping does not trend down yet.** a3 runs 1.94-2.39, a1 2.36 to 2.12. The e5 -> e6 jump (2.33 -> 2.05) is inside single-probe noise of 0.1-0.14 (FINETUNE-REPORT:58).
- **Old risks of late epochs:**
  - Damping fell from 2.2 at e5 to ~1.3 at e30 (E66S01).
  - An eddy-collapse state appeared at e24 (HANDOFF.md:200).
  - S2D was no better at e15/e24 (HANDOFF.md:207).
  - E66S06's neighbours e10/e11 were 0.01-0.03 K/dec colder in 1990-2009 (O/LOG.md:2790).
  - But s4, s6 and s7 still passed (iii) at e12-e15, e.g. s6 e15 1.82/+0.06 (CAMPAIGN-HISTORY.txt:2476).
- **Noise levels:**
  - Mini-S2D bootstrap SD is 0.047 (mini-s2d-a3e6-orc3.json). It cannot see a 0.02 effect; use it only as a gross-failure filter (as for a5).
  - The full S2D SD is ~0.023 (EVAL-PLAN:63).
  - The coupled 10-yr RMSE spread is 0.05-0.08 (N/LOG.md:353).

## Ranked plan

**1. Free first: finish e7-e10 for all seeds through the existing funnel, and compare at equal exposure.**
- Cost: about 30 GPU-h per epoch of tracking. Training is already paid for.
- Compare a3e9/e10 against E66S06e9 on CO2 and gates, and against rc3 on coupled metrics.
- Wait for the a3e6 full S2D and tier-2 results before starting any new training.
- Run the 3-noise-seed damping replicates (EVAL-PLAN §3.2) on a3 e5-e10 before treating e6 as special.
- *Test:* the stage-B pick is the latest epoch whose replicate median passes (iii) and whose coupled screen passes. If that is not e6, it replaces a3e6 in stage D.

**2. Extend a3, plus one other stable seed (a2 or a1), to e15 at the same constant lr. Not to 30.**
- Cost: 5 epochs × 72 GPU-h (4.5 h on 16 GPUs, N/LOG.md:40) = 360 GPU-h per seed, plus ~30 GPU-h per epoch of tracking. About 800 GPU-h in all.
- Pre-registered stop rule for a seed: 3-seed damping median below 1.8 for two consecutive epochs, or any coupled collapse or spurious ice, or Niño SD ratio below 0.6.
- *Test:* a checkpoint from e11-e15 beats the stage-B pick only if all of these hold:
  - full S2D May L4-9 ΔACC ≥ +0.02 with lower90 ≥ −0.01;
  - tier-2 largest |trend error| is not worse by more than 1 SE (~0.015);
  - the (iii) replicate median passes.

**3. CFT A/B on the chosen parent, done honestly.**
- Arms: the atmosphere trains against frozen o1e50 at noise 1.0 and at noise 0, each with **two training seeds**. Fixed CFT epoch 3, as in rc3; do not take the best of epochs.
- Cost: about 20 GPU-h per CFT epoch (RL-POINTERS:51), so ~250 GPU-h, plus S2D and tier-2 for the best arm (~300 GPU-h).
- Expected gain, going by the old campaign: OHU and ENSO amplitude, not S2D.
- *Test:* keep the CFT only if all of these hold:
  - paired full-S2D Δ ≥ 0 (point) and lower90 ≥ −0.03;
  - tier-2 OHU is closer to 1;
  - no trend window is worse by more than 1 SE;
  - the damping median is in band;
  - both training seeds agree in sign on S2D and OHU.

**4. Multi-seed atmosphere ensemble (no training).**
- Run full S2D for the best a1 and a2 epochs (~92 GPU-h each), then pool their members with a3's.
- This targets under-dispersion, which seeds can address and hand-tuned noise could not (RL-POINTERS:31; HANDOFF.md:238 proposed it, never tested).
- *Test:* pooled ACC ≥ best single − 0.01, and spread/skill closer to 1 by at least 0.05.
- Shipping it is a product decision: the release format would have to change.

**5. Ocean e75/e100 under the registered rule (EVAL-PLAN:65).** Training is running anyway. This is the only lever on 2040-59.
- Add a tier-2 2040 ensemble (8 members) for e50 vs the best later epoch. o2/o3 vs o1 shows that the ocean seed moves results as much as the atmosphere does (FINETUNE-REPORT:54).

## Selection and replicates

- **Rank on full S2D (paired, same starts and seeds) and tier-2 only.** To resolve a 0.03 K difference in 10-yr RMSE you would need about 10 screens per arm. Use single screens as pass/fail only.
- **Keep the 134 held-out starts unseen** until one finalist is left. Tuning the CFT epoch or the extension epoch on them voids stage F.
- **Cheap predictors of trend skill:** the atmosphere-alone AIMIP 1990-2029 land trend and hist-held land trend (the CO2 shortcut), T2m/K, and fast CO2 land.
- **Do not predict trend skill from** damping (r = +0.02 with the 1990-2009 error, CAMPAIGN-HISTORY.txt:2659) or validation loss (the val year 2045 overlaps a window).

## Do not do

- Epoch averaging or SWA, weight soups, or LR anneal (point 4 above).
- New-data fine-tunes (piControl, F2010: colder, damping falls; FINETUNE-REPORT:18-19).
- Ocean-only or joint CFT (A1-A3 collapse heat uptake; C2 fails; FINETUNE-REPORT:34-36).
- Chained CFTs (B10).
- Lowering ocean noise at inference.
- Running more than ~15 epochs.
- Selecting the CFT epoch or seed on the scored S2D starts.
