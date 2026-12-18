## Review of the rc3 suite and the manuscript (independent; read only, nothing changed)

**Bottom line.** Keep the suite, but make the in-range step (`suite-co2step473` minus `co2held1950`) the headline experiment and treat nominal 4xCO2 and 1 %/yr as stress tests. Numbers already on disk say why.

### 1. The emulator's CO2 forcing is linear in ppm, not logarithmic
From `eval/results/co2-arc3.md`, ERF per ppm above 284 ppm is 0.0177 (x0.5), 0.0186 (x1.25), 0.0193 (x1.5), 0.0190 (x2) and 0.0164 (x4) W m-2. Fast land T2m is 0.65-0.72 K per 100 ppm from x0.5 to x4, which is 6.2 K at x4 with SST fixed.

- **Decomposition of 14 vs 6.3.** The in-range slope matches E3SM's all-GHG forcing per ppm (355 to 426 ppm: 1.42 vs 1.31). CO2 standing in for all GHGs gives about 1.7x (5.3 W m-2 per doubling at 390 ppm vs F2x 3.15). Linear instead of log extrapolation gives about 1.3x.
- **A fix that needs no training.** POSTTRAIN-BASELINE §4.4 says one scale factor cannot fix both ends. A monotone remap of the input can: C_eff = 284 + ERF_target / 0.019.
- **Forcing-equivalent experiments.** E3SM 2xCO2 is about 450 ppm, so the 313 to 473 step (3.0-3.2 W m-2) is an E3SM-2xCO2-equivalent abrupt run wholly inside the training range. E3SM 4xCO2 is about 620-700 ppm (x2.2-2.5). E3SM 1 %/yr is a linear ramp of about +2.4 ppm/yr.

### 2. Changes to the runs
**Add**
- **step473:** extend from 50 to 114 yr to match `held`, and add a fixed-SST ERF pair (313 vs 473 ppm) on the same base, for an in-range Gregory fit.
- **Forcing-matched arms:** x2.3 at 70 and 140 yr, and a linear-ppm ramp. Cut nominal x4-140 and pct1-140 to 2 members.
- **Ocean alone, 1950-2014, forced by E3SM 0101 fluxes.** The loader exists (`C.ocn_alone_loader`), but only 10-yr gates use it. Add a twin with the 250 m heat-content correction off. This separates the ocean's own deep uptake from coupled flux errors and gives the open-loop wind-to-SSH response.
- **SST rungs at +0.5 and +1.5 K.** I estimate training SST spans only about -0.4 to +1.0 K around the 1990 base, so +2, +4 and +6 K are extrapolation, as x4 is for CO2. RC3-SUITE's range caveat covers CO2 only. Damping of 1.99 / 1.81 / 1.56 then reads as right in range and saturating outside it. rc4 stays flat, so the out-of-range part depends on the seed.
- **ENSO:** `co2held1950` with ocean `noise_scale` 0 and 0.5 (the knob is in the config). It tests whether the too-biennial ENSO is self-sustained or noise-driven, which cannot be done in E3SM.

**Fix**
- **Cold SST arms.** The offset is a uniform `add_scalar` (269.15 in `suite-amip-m4`), so the -4 and -2 K arms have open water below freezing. Floor at -1.8 °C or score 50S-50N.
- **Gregory scoring.** The old campaign's coupled 4x fit gave F4x 30.3 and λ -3.49 (ANALYSIS-CATALOG CS3, R10). Land T2m jumps with no SST change, so anchor on the fixed-SST ERF, regress on SST, and report the year each run leaves the training SST envelope.

**Low value:** coupled x0.5 (142 ppm, no E3SM counterpart).

**Fine as designed**
- `amiplong` saves TAUX and TAUY, so it answers the open wind-stress question.
- `held` and `step473` save 19 ocean levels, so heat uptake by depth is possible.

### 3. Manuscript
**Best story not yet told: faithful on the training path, wrong in predictable ways off it.**
- The total response along the historical path is right: AIMIP land trend 0.407 vs 0.412, ERF increment ratio 1.08.
- The split is wrong: land warms 0.87 vs 1.38 K per K of SST, and the fast CO2 land response is about 1.5x.
- Forcing is linear in ppm.

Two hypotheses follow, neither tested:
- **TCR agreement (2.34 vs 2.33) is compensation.** Forcing at 2x is 5.4 vs 3.15, so the response per W m-2 is about 0.6 of E3SM's.
- **The 2015-2063 reversal (C12) comes from ppm-linear forcing accelerating.** The Discussion says it "poses a challenge for attribution". Convolving the step473 response with 0.019·ΔCO2(t) should reproduce `le` minus `held`, and would close it.

**The run that would most change a reader's mind: the step473 minus held1950 Gregory fit.**
- If the in-range feedback is near E3SM's (about 0.8 W m-2 K-1), the warming deficit is a forcing-history problem, and "new scenarios" in tab:uses softens to "usable with ERF-mapped CO2 up to about 2x".
- If it is near 3, as the old 4x fit suggests, C11 becomes "the coupled system is too stable".

**Claims the new runs replace**
- C24: a functional form instead of one number. "Outside the ClimateBench interval" compares unlike things for a lumped GHG index.
- C19: 25 rc3 runs instead of 22 old-code runs.
- C13: `held1950` shows whether the excess below 2000 m is unforced drift rather than uptake.

**Strengthen**
- C16: 684 + 560 stationary years for the 2-3 yr share.
- C11 and C12.
- C20-C22: the ladder and `fx1pct`.

**Weaken**
- TCR as validation.
- The +4 K damping as an rc3 physics result: it is seed-specific, and E3SM's 1.93 comes from a v3b02 development run (R7).

**What a tough reviewer would ask that we cannot answer today**
1. E3SM's fixed-SST 2x and 4xCO2 ERF. No such run exists (R9); 6.3 is 2 x a Gregory F2x.
2. E3SM references for SST ±1, +2 and +6 K and the piSST arms. None exist.
3. E3SM abrupt-4xCO2 and 1pctCO2 comparisons. The runs sit in ~270 GB HPSS tars; extraction, not GPU time, is the binding constraint, so start it now.
4. How much of the heat-uptake depth structure is the 250 m corrector.
5. Another scenario (SSP3-7.0 or 5-8.5) where aerosols and CO2 decouple.
6. Whether errors are structural or come from one set of weights. Partly answerable now: across seeds in `posttrain-baseline`, ERF x4 is 14-19, land/ERF 0.34-0.73 and land 0.67-0.87 K/K, so those are structural; the +4 K damping is not.
7. Sub-seasonal skill. There are only 39 May and 39 Nov starts, and the states are ERA5-initialized on an E3SM-trained model (STW had to be swapped at +18 SD). That needs E3SM's S2S2D hindcasts at the same leads and wide intervals on MJO skill.

### What I verified
- 207 configs, counted by group.
- The paired design, by diff: x4-m5 vs pi-m5, x4140 and pct1140 vs ctl140 m11, held1950-m1 vs le-m1. Only CO2 differs.
- The ERF, fast-land and +4 K rows in `co2-arc3.md`, and the per-ppm arithmetic above.
- 1 %/yr doubling at 69.7 and quadrupling at 139.3 yr.
- The uniform SST offset and the output lists.
- The 480 GPU-h estimate is plausible: about 5,190 coupled and 830 atmosphere years at the manuscript's 7 GPU-h per century.
- Manuscript numbers quoted, against `sections/*.tex` and `claims.tsv`.

### What I did not verify
- Any suite output; none has run.
- E3SM reference values (6.3, 1.93, TCR 2.33).
- The held-out S2D deltas and the old Gregory numbers; read in notes only.
- HPSS contents; from the memory note only.
- The training SST span; estimated from manuscript trends.
- Whether fme accepts a long ocean-alone run with the correction off.
- The hypotheses in section 3.
