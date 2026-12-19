# Damping and CO2 response: baseline for post-training fixes

Why (user, 2026-12-18): a post-training method to fix the damping and the CO2 responses may follow, so these are documented carefully.
This file fixes the definitions, references, noise and starting values BEFORE any fix is tried. Nothing here tests a fix.
Regenerate the table: `python3 tools/posttrain_baseline.py` (reads result JSONs only). All atmospheres: notes/posttrain-baseline.tsv.

## 1. Starting values
<!-- GENERATED BEGIN -->
Written 2026-12-19 04:37 by tools/posttrain_baseline.py from 194 atmospheres. Blank = not run or not scored. Full precision: notes/posttrain-baseline.tsv.

| atmosphere | what | damp ±1K | damp +4K | net TOA +4K | land T2m +4K (K/K) | L6 day 1 (K) | ERF x1.25 | ERF x1.5 | ERF x4 | land/ERF x1.25 | x1.2 d1-3 | x1.2 d8-14 | x4 d1-3 | held share |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| arc3 | rc3 | 2.05 | 1.56 | 1.51 | 0.87 | 0.075 | 1.32 | 2.74 | 13.98 | 0.353 | 0.110 | 0.405 | 0.113 | 0.63 |
| axS1e4 | **rc4** | 2.11 | 1.95 | 1.90 | 0.84 | 0.099 | 1.28 | 2.60 | 17.11 | 0.406 | 0.161 | 0.560 | 0.365 | 0.63 |
| axS2e4 | rc4 recipe s200 | 2.13 | 1.95 | 1.90 | 0.84 | 0.097 | 1.38 | 2.74 | 17.19 | 0.389 | 0.158 | 0.584 | 0.365 | 0.63 |
| axS3e4 | rc4 recipe s300 | 2.10 | 1.91 | 1.86 | 0.82 | 0.096 | 1.30 |  |  | 0.404 | 0.156 | 0.525 | 0.362 |  |
| axS4e4 | rc4 recipe s400 | 1.95 | 1.91 | 1.86 | 0.83 | 0.098 | 1.35 |  |  | 0.366 | 0.160 | 0.522 | 0.364 |  |
| axS5e4 | rc4 recipe s500 | 2.19 | 1.92 | 1.87 | 0.84 | 0.095 | 1.24 | 2.60 | 16.87 | 0.428 | 0.156 | 0.507 | 0.361 | 0.61 |
| axN1e2 | shared ocean noise s100 e2 | 2.15 | 1.94 | 1.89 | 0.83 | 0.086 | 1.21 | 2.55 | 16.70 | 0.443 | 0.141 | 0.530 | 0.343 | 0.61 |
| abD2e4 | a3e6 CFT vs De50 s200 | 2.22 | 2.16 | 2.11 | 0.83 | 0.074 | 1.43 | 2.77 | 15.94 | 0.336 | 0.134 | 0.483 | 0.488 | 0.61 |
| abS4e2 | a3e6 CFT vs Se50 s400 e2 | 2.01 | 2.08 | 2.03 | 0.79 | 0.070 | 1.43 |  |  | 0.365 | 0.127 | 0.460 | 0.477 | 0.57 |
| a2m3e6 | rc4 parent, un-tuned | 2.20 | 1.95 | 1.90 | 0.79 | 0.072 | 1.44 | 2.81 | 18.06 | 0.355 | 0.120 | 0.423 | 0.320 |  |
| a2m5e6 | other 2-member seed, un-tuned | 1.09 | 0.94 | 0.91 | 0.30 | 0.067 | unstable | 1.84 | 10.90 | unstable | 0.084 | 0.351 | -0.123 |  |
| a3e6 | 3-member, un-tuned | 2.05 | 2.05 | 2.00 | 0.78 | 0.060 | 1.44 | 2.98 | 17.65 | 0.400 | 0.113 | 0.339 | 0.460 | 0.55 |
| a1e6 | 3-member, un-tuned | 2.12 | 1.91 | 1.86 | 0.73 | 0.115 | 1.44 | 2.83 | 19.34 | 0.433 | 0.219 | 0.535 | 0.227 | 0.49 |
| a2e6 | 3-member, un-tuned | 1.98 | 1.72 | 1.67 | 0.72 | 0.139 | 1.43 | 2.82 | 15.72 | 0.424 | 0.235 | 0.526 | -0.190 | 0.52 |
| a4e6 | 3-member, un-tuned | 1.95 | 2.05 | 2.00 | 0.67 | 0.100 | 1.59 | 3.11 | 14.43 | 0.367 | 0.162 | 0.462 | 0.044 | 0.50 |
| a5e6 | 3-member, un-tuned | 0.88 | 0.87 | 0.84 | 0.70 | 0.082 | 1.24 | 2.18 | 14.87 | 0.734 | 0.137 | 0.468 | -0.110 | 0.23 |
| E3SM v3 | reference (see section 3) | none | 1.93 | 1.85 | 1.38 | none | 1.84 | 3.15 | ~6.3 (estimate) | 0.144 | none | none | none | none |
| | **seed SD, rc4 recipe** (5 CFT seeds, one parent) | 0.087 (n=5) | 0.021 (n=5) | 0.022 (n=5) | 0.008 (n=5) | 0.0016 (n=5) | 0.059 (n=5) | 0.079 (n=3) | 0.169 (n=3) | 0.0229 (n=5) | 0.0024 (n=5) | 0.0314 (n=5) | 0.0019 (n=5) | 0.013 (n=3) |
<!-- GENERATED END -->

ERF in W m-2; land/ERF = fast land T2m change per unit ERF, K per W m-2; step columns (x1.2, x4) = land T2m change in K per 100 ppm;
held share = 1990-2029 land T2m trend kept when the CO2 input is held at 1990. The ±1K column is one seed; +4K is the mean of 4 seeds.

## 2. Definitions (code is the authority)

| quantity | how | code |
|---|---|---|
| damping | change of LHFLX + SHFLX + FLUS - FLDS - FSNS per K of SST, global mean, atmosphere alone, sea ice and CO2 unchanged | |
| - ±1K | (p1 - m1)/2, 2-yr runs from 1990-01-06, days 366-730, seed 950. Gate (iii) uses this one: 1.8-2.2 | eval/make_gates.py, eval/gates.py `sstprobe` |
| - +4K | (p4 - p0)/4, 5-yr runs from 1990-01-06, years 2-5, seeds 951-954 | eval/make_co2.py `p4k`, eval/co2.py `p4k` |
| L6 | land T2m difference, CO2 x1.2 minus x1.0, mean at the end of day 1 (step 4) and day 10, from 1985-07-01, seed 1, same noise in both arms. Gate: abs(day 1) <= 0.1 K | eval/gates.py `l6` |
| ERF | net TOA change vs the x1 arm (same seed), piControl SST/ice, 10-yr runs, years 2-10, seeds 1001/1002 | eval/co2.py `erf` |
| step | land T2m change vs control, 8 start dates, 60 days, per 100 ppm of added CO2; windows day 1, 1-3, 8-14, 46-60 | eval/co2.py `step` |
| held share | AIMIP runs 1990-2029, seeds 101/102, CO2 transient vs held at 1990 | eval/co2.py `aimip` |

Land masks differ between tests (LANDFRAC > 0.5, >= 0.5 north of 60S, or LANDFRAC-weighted): compare a test only with itself.

## 3. References, and where they mislead

| reference | value | what it is | caution |
|---|---|---|---|
| E3SM +4K damping | 1.93 | v3 F2010 amip+4K minus amip, years 2-11 (notes/EVAL-INVENTORY.md section 6); other E3SM pairs 1.89-2.07 | different base climate and years from our runs |
| gate band 1.8-2.2 | - | from a free-running E3SM regression, NOT from a ±1K or +4K run | the ±1K test usually reads higher than +4K (rc3 2.05 vs 1.56); passing the gate does not mean matching +4K |
| E3SM ERF x1.25 / x1.5 | 1.84 / 3.15 | piClim-histGHG: ALL greenhouse gases at the year CO2 was 355 / 426 ppm (fit 1975-2024, 1 member) | NOT CO2-only. Fair only because the emulator's CO2 input stands in for all greenhouse gases |
| E3SM 4xCO2 | ~6.3 | 2 x the Gregory F2x (3.15) of a coupled abrupt run; CO2-only | NOT a fixed-SST ERF: an approximate comparison. ClimateBench range 6.5-9.0 |
| fast land per ERF | 0.144 (x1.25), 0.138 (x1.5) | same piClim-histGHG run | all-GHG, as above |
| **ALL-FORCING fast land trend** 1990-2024 | +0.101 ± 0.015 K/dec | v3 piClim-histall minus control, 3 members (0.096/0.102/0.105) | PRIMARY target for the CO2-driven land trend (AIMIP hist - held, W35): CO2 is the emulator's only anthropogenic input. histGHG is +0.060 |
| ALL-FORCING net TOA trend 1990-2024 | +0.470 W m-2/dec | same runs | histGHG +0.354; rc3's atmosphere +0.41 to +0.44 (pichist runs) |
| ALL-FORCING land per TOA, trends 1990-2024 | 0.21 K per W m-2 | ratio of the two rows above | histGHG 0.17. Trend ratio: do not compare with the x1.25 ladder's land/ERF |
| +4K damping by part | net 1.85, OLR 2.46, SW -0.61 | net TOA per K of SST, same F2010 pair as the 1.93 | the net can match by cancellation (rc4 1.90 / 2.25 / -0.35) |
| L6 and the step tests, days 1-14 | none | design threshold only | no E3SM run exists for them: "smaller" is our expectation, not a measured target |

- Added 12-18 (user agreed): the ALL-FORCING rows. Source eval/diag/out/manuscript/fig05_fast_ts_v3.md and fig05_pichist.md. Windows shorter than ~30 yr are seed noise.
- Do not fit one ERF ladder through both x1.25/x1.5 and x4: the references are different quantities.
- Training CO2 range is 311-473 ppm. x1.25 (355) and x1.5 (426) are inside; x0.5 (142), x2 (569) and x4 (1137) are extrapolation.

## 4. What is known so far

1. **+4K damping: rc4 matches E3SM, rc3 does not.** 1.95 vs 1.93; rc3 1.56. All five rc4-recipe seeds are 1.91-1.95, so it is not seed luck of rc4.
   Whether the parent or the fine-tune gives it is open until a2m3e6 has its +4K runs (queued).
2. **The land response per K of warming is too weak everywhere**: 0.67-0.87 K/K vs E3SM 1.38. Matching the global damping does not fix this.
3. **The fast land response to CO2 is too strong everywhere**: land/ERF 0.34-0.73 vs 0.144. rc4 0.41, rc3 0.35.
4. **ERF at x1.25 is too low** in every system shown (1.21-1.59 vs 1.84) while x4 is far too high (14-19): the curve is too steep, so one scale factor on the CO2 effect
   cannot fix both ends.
5. The early response to 4xCO2 follows the atmosphere's training seed and not the fine-tune (notes/EXPLORE-SEEDS.md; parent test queued).
6. Two un-tuned atmospheres have a much lower damping (a5e6 0.88, a2m5e6 1.09 at ±1K): useful hard cases for a fix.
7. Earlier work on the same problem: the old campaign's CO2 rerouting runs (RR*, old LOG 12-06) met all the fixed-SST CO2 gates with one seed at
   epoch 1, then just missed at epoch 2. Read it before designing the fix: O/notes/co2-reroute, O/notes/PREREG-CO2-REROUTE-20261206.txt
   (O = /pscratch/sd/m/mahf708/ace/configs/experiments/2026-10-30-e3sm-hist-v2026.10.0).

## 5. Noise: how big a change must be

- The "seed SD" row is the spread over five fine-tune seeds of one parent. Use it to ask whether a fix beats retraining luck.
- A fix applied to a fixed checkpoint should be run with the same start dates and noise seeds as its baseline and compared in pairs.
- The ±1K damping is noisy (seed SD 0.09, one seed per checkpoint) and the +4K is not (0.02). A ±1K miss of 0.02, as for abD2e4 (2.22), is within noise; its +4K is
  2.16. Judge damping on +4K, and add ±1K seeds before using the gate as a verdict.

## 6. Protocol for a fix

**Current split: section 6a (12-19). It replaces the ±1K tuning and the CO2 proposal below.**

Status 12-18: the user agreed to (a) tune damping on ±1K and judge on +4K, (b) all-forcing CO2 targets, (c) a guard on the total land trend, (d) judging damping by part.
Still proposals: which CO2 tests to tune on, and the remaining items.

1. Record: parent checkpoint and sha256, method, what was changed, data and CO2 range used, the code commit, and which numbers below were used for tuning.
2. Tune on some tests and judge on others.
   - Damping (AGREED): tune on ±1K, judge on +4K. Use several ±1K seeds per checkpoint (950-954), not one.
   - Damping by part (AGREED): report +4K net, OLR and SW. A better net with a worse OLR or SW counts as cancellation, not as a fix.
   - CO2 targets (AGREED): the all-forcing rows of section 3, with the GHG-only rows kept for reference.
   - Total land trend (AGREED guard): AIMIP hist 1990-2029 land trend must not move further from E3SM's 0.412 K/dec than the parent's (rc4 0.384).
     Report its SST part (CO2 held) and CO2 part too: a fix should move warming from the CO2 part to the SST part, not delete it.
   - CO2 (proposal): tune on L6 and the x1.2 steps, judge on the ERF ladder and the AIMIP held share.
   - The judging tests' baseline values are already known, so the split is fair only if the fix is not adjusted after its judging results are seen.
     Log every look at them in section 7.
   - ±1K and +4K can disagree (rc3 2.05 vs 1.56), so moving ±1K to a target need not move +4K to E3SM's 1.93. There is no E3SM ±1K run to take a ±1K target from.
3. Add the checkpoint to eval/common.py (OLD_ATM or CFT_ATM token), then:
   `eval/make_gates.py atm <tok>`, `eval/gates.py atm <tok>`, `eval/make_co2.py <tok>`, `eval/co2.py <tok>`, `tools/posttrain_baseline.py`.
4. Check what a fix could break, on the same seeds as the parent: 1990-2029 land and global trend with transient CO2 (removing a too-strong
   CO2 response can weaken historical warming, which is already too weak), tier-2 score, Niño3.4 SD, OHU, in-sample S2D, spurious ice, energy and water budgets.
5. Try it on at least rc4, its control sibling axS2e4, and one low-damping atmosphere. One checkpoint cannot show that a method works.
6. Held-out S2D stays unread until a fixed system is the one being promoted.

## 6a. Tuning and judging, agreed 12-19 (written before any tuning run)

The user agreed to tune damping on separate +4 K runs and to split the CO2 cases. codex and agy reviewed the details twice. They rejected the first
CO2 proposal (x1.25 against 1.84 W m-2 and 0.144 K per W m-2): those references are greenhouse gases only, and the emulator's CO2 stands in for all forcing.

| | tune | judge (never used for tuning or for choosing between versions) |
|---|---|---|
| damping | `co2-p4kt`: +4 K minus +0 K, out-of-sample member 0051 from 2000-01-06, 5 yr (years 2-5), seeds 961-964 | `co2-p4k`: member 0101 from 1990-01-06, seeds 951-954; net TOA, OLR and SW separately (1.85 / 2.46 / -0.61), surface damping (1.93), land and marine T2m per K of SST (1.38 / 1.01) |
| CO2 | `co2-inrt`: fixed CO2 395.1 minus 315.2 ppm on piControl SST/ice, 10 yr from 0510-01-06 (years 2-10), seeds 1003-1006 | transient historical CO2 at piControl SST (`co2-pichist`) against piClim-histall, trends 1990-2024 without 1991-1994 |

- **CO2 target:** the same difference in E3SMv3 piClim-histall, 2005-2019 minus 1950-1962 (both without major eruptions and inside the training CO2 range):
  net TOA +1.47 ± 0.07 W m-2 and land T2m +0.274 ± 0.016 K (mean and standard error of 3 members; eval/results/posttrain-co2-reference.json). It calibrates the CO2 input as a
  proxy for the net historical forcing change; it does not identify the response to CO2 alone. Judge the parts too, as net downward changes: longwave +1.79 ± 0.06, shortwave -0.31 ± 0.02 W m-2. Scorer: eval/posttrain_tune.py.
- **The damping references are approximate:** one ten-year pair of a pre-release version under repeating present-day conditions. Allow for its sampling error.
- **Monitors, reported but not scored against a target** (no matching E3SMv3 run): L6, the step tests, ±1 K and +2 K damping (a fix tuned at +4 K must not distort small warming), x1.5 and x2, x4
  (its reference is an approximate, CO2-only estimate, so a proxy for all forcing need not meet it), the land trend with CO2 held, the in-range factorial runs, the SST patterns.
- **Guards, against the parent with the same seeds:** total land trend 1990-2029; coupled global warming 1979-2014 and 2015-2063 (eruptions steepen E3SMv3's 1979-2014 trend, so a full match is not the aim);
  mean climate and preindustrial drift; Niño3.4 amplitude and heat-flux damping; in-sample hindcasts; heat uptake; water and energy budgets. Held-out hindcasts stay sealed.
- **Known leaks:** tuning and judging share the E3SMv3 references. For damping both use a uniform +4 K, so the judge tests other weather, years and ocean state, not other warming patterns.
  For CO2 both use the same three piClim-histall members, and 2005-2019 lies inside 1990-2024. The judging baselines are already known. Log every look at a judging result in section 7.
- **Baselines now:** 64 runs (33-posttrain-tune-base) for rc3 (arc3), rc4 (axS1e4), its sibling seed (axS2e4) and a low-damping atmosphere (a5e6). Judging runs still missing for axS1e4 and axS2e4 are made once a
  parent is chosen; rc3 has them all.

## 7. Log
- 12-18 09:30 created from runs already done. Missing for the rc4 parent: +4K (80-x-p4k-parents), ERF and step (80-x-co2-parents); full ERF ladders for the other seeds in 80-x-erf. Rerun the table script when they are scored.
- 12-18 09:32 user agreed: tune damping on ±1K, judge on +4K. Queued 4 more ±1K seeds (951-954) for arc3, axS1e4, axS2e4, a2m3e6, a2m5e6 (80-x-probe-seeds, 60 runs of 2 yr; tags <atm>n<seed>).
- 12-18 09:48 codex review (notes/review/2026-12-18-rc4-posttrain), numbers checked: marine T2m per K of SST is also weak (rc4 0.73, rc3 0.77, E3SM 1.01), as is precipitation (2.54, 2.49, 3.69 %/K), so rc4's global damping match can hide compensating errors. From 355 to 426 ppm rc4's ERF increment matches (1.32 vs 1.31) while its land warming is 3x too large (0.51 vs 0.17 K).
- 12-18 10:00 agy and Fable reviews in, checked (notes/review/2026-12-18-rc4-posttrain/SYNTHESIS.md). ±1 K vs +4 K correlate at r 0.20 across viable atmospheres with one ±1 K seed each; the agreed split stands until seeds 951-954 are scored (moved up as 37-x-probe-seeds), then revisit with the user. rc4's +4 K net match combines too little OLR (2.25 vs 2.46) with too weak SW (-0.35 vs -0.61). The CO2 targets in section 3 are GHG-only; an all-forcing column is proposed, not adopted.
- 12-18 10:05 user agreed to the all-forcing targets, the total-land-trend guard and damping by part (sections 3, 6), and to the Niño3.4 heat-flux comparison (eval/nino_flux.py, pool task 33-nino-flux): emulator vs E3SM 0101 under the same SST in the existing AIMIP runs.
- 12-18 10:05 AIMIP hist - held land trend 1990-2024 over the all-forcing target (0.101): rc4 0.117 ± 0.018 (1.16x), rc3 0.159 ± 0.017 (1.57x), a3e6 1.65x, abD2e4 and abS2e4 1.49x. Total land trend 1990-2024: rc4 0.386, rc3 0.428, E3SM 0.440.
- 12-18 10:10 **Niño heat-flux damping under identical SST** (eval/nino_flux.py; eval/results/nino-flux.{md,json}; job 63434128; 21 atmospheres x 2 seeds, 1990-2029 monthly).
  Niño3.4 net heat loss, W m-2 per K: E3SM 7.22 (95% CI 5.30-8.66); rc3 7.91 (difference +0.69, paired 95% CI +0.02 to +1.35); rc4 8.10 (+0.88, +0.23 to +1.63); abD2e4 8.09; a3e6 8.22; abS4e2 8.20.
  So these five damp Niño3.4 SST about 10-14% too strongly. rc4's excess is mostly latent heat (+0.77); rc3's is mostly shortwave (+0.56).
  Above +0.5 K, E3SM's slope is 14.7 and rc3/rc4 12.4/12.0; below -0.5 K, 6.5 vs 9.9/8.4: the emulators show less warm/cold contrast (no CI computed for these).
  Global response 3 months later: no difference from E3SM for rc3 or rc4. Niño3 net: no difference. Niño4 net: rc4 +0.91 (CI excludes 0), rc3 +0.59 (does not).
  Limits: one E3SM member, so its own atmospheric noise is only covered by the bootstrap; many tests, no multiplicity correction; wind stress not saved in these runs; a stronger damping would
  weaken ENSO, but no coupled test of that was made. rc3 and rc4 do not differ much here, in line with their equal Niño3.4 amplitude.
  The El Niño-shaped SST probe is not needed to get this number; the next open question is the wind-stress response.
- 12-18 12:20 **±1 K damping with five noise seeds (950-954) vs +4 K** (tools/probe_seeds.py, eval/results/probe-seeds.json):

  | atmosphere | ±1 K mean | ±1 K seed SD | +4 K (4 seeds) |
  |---|---|---|---|
  | rc3 (arc3) | 1.99 | 0.16 | 1.56 |
  | rc4 (axS1e4) | 2.01 | 0.09 | 1.95 |
  | axS2e4 (same recipe, other seed) | 2.04 | 0.09 | 1.95 |
  | a2m3e6 (rc4's parent) | 2.09 | 0.13 | 1.95 |
  | a2m5e6 | 1.08 | 0.34 | 0.94 |

  1. The ±1 K test cannot see rc3's low damping: with noise averaged down (standard error 0.07 and 0.04) rc3 and rc4 agree, while +4 K differs by 0.39. It does catch a gross failure (a2m5e6).
     So tuning on ±1 K would leave an rc3-type error untouched. The agreed split needs to be revisited with the user; NOT changed here.
  2. rc4's +4 K damping comes from its parent (1.948 vs 1.949): the fine-tune did not change it. Answers the open question in section 4 item 1.
  3. One ±1 K seed is uncertain by about 0.1-0.16 (0.34 for a2m5e6), so a single-seed pass or fail of the 1.8-2.2 gate near its edges means little.
- 12-18 12:30 user approved a **+2 K check** as a possible replacement for ±1 K tuning: co2-p4k-{arc3,axS1e4}-p2-s1..4 (33-p2k-check, 8 runs of 5 yr; same start, seeds 951-954, years 2-5 and formula as +4 K, divided by 2;
  control = the existing p0 runs). Written before any result: +2 K is usable if rc4 minus rc3 is at least 0.20 (half of the 0.39 at +4 K) AND its 95% interval over seeds excludes 0.
  If not, it is as blind as ±1 K to an rc3-type error and another tuning test is needed. Passing on two atmospheres is necessary, not sufficient. There is no E3SM +2 K run, so +2 K would have no direct E3SM target.
- 12-18 13:22 **+2 K check: FAIL, narrowly** (tools/p2k_check.py, eval/results/p2k-check.json). rc4 minus rc3 +0.188 (95% CI +0.124 to +0.252): the CI excludes 0, but the gap is below the 0.20 set beforehand. The criterion is not changed after the fact.

  | damping per K | ±1 K (5 seeds) | +2 K (4 seeds) | +4 K (4 seeds) | between +2 and +4 K |
  |---|---|---|---|---|
  | rc3 | 1.99 | 1.81 | 1.56 | 1.32 |
  | rc4 | 2.01 | 2.00 | 1.95 | 1.90 |

  Last column = (4 x D4 - 2 x D2) / 2. rc3's damping falls as the warming grows; rc4's hardly does. So rc3's error appears mainly at large warming, and small-warming tests mostly miss it.
  +2 K is not blind like ±1 K, but it shows only half the gap and has no E3SM reference. The ±1 K runs use year 2 and the others years 2-5, so compare the first column loosely.
  Proposal (user to decide): tune at +4 K on other start years and seeds than the judging runs, and judge on the existing +4 K set plus the OLR/SW split and the present-day guards.
- 12-19 04:40 Table regenerated: rc4's parent (a2m3e6), a2m5e6 and the full CO2 ladders of axS2e4, axS5e4, axN1e2 and abD2e4 are now in. A CO2 step with a run that became unstable now shows "unstable"
  (one case: a2m5e6 at x1.25, seed 1 diverged in year 2; that atmosphere was already rejected).
  1. rc4's CO2 errors come mostly from its parent: 4xCO2 forcing 18.1 (rc4 17.1), x1.25 1.44, land/ERF 0.355 (rc4 0.41). With the +4 K damping (1.95 in both), neither property was changed much by the fine-tune.
  2. New since the first version, for the choice of targets (rc3 atmosphere, details in the notes named):
     - INRANGE.md: the CO2 and SST errors already exist inside the training range, where they offset: land total right (2.23 / 2.20 K), 43% of it from CO2 alone, 0.33 K per W m-2 against about 0.14 in E3SM.
       A fix of the CO2 part alone would therefore lower the historical land warming; the SST part has to be raised with it (guard in section 6).
     - INRANGE.md: the damping depends strongly on the SST pattern (+4 K over the tropics 2.61, outside 0.59, uniform 1.56 W m-2 K-1). Uniform steps leave this unconstrained, and there is no E3SM reference for the patterns.
     - VERTICAL.md: the CO2 response is complete within 3-6 days over the ocean, so short rollouts see it; the SST response needs more than 20 days, so it needs monthly means as targets.
     - CORRECTION.md: the depth of the ocean heat correction does not matter for the sensitivity (3.88 / 3.87 K), so it is not a tool for this.
- 12-19 09:40 user agreed to separate +4 K tuning runs and a CO2 split; section 6a written, 64 tuning baselines queued (33-posttrain-tune-base). No result seen yet.
- 12-19 10:47 **Tuning baselines scored** (64 of 64 runs; eval/results/posttrain-tune.md; four seeds each; no judging result read). E3SMv3 targets in brackets.
  - +4 K surface damping [1.93]: rc3 1.57, rc4 1.97, axS2e4 1.99, a5e6 0.90 (0.67-1.18). Close to the earlier +4 K runs for rc3 and rc4 (1.56, 1.95), so the new start year and member show the same error.
  - CO2 pair, net TOA [+1.47 ± 0.07]: rc3 +1.59, rc4 +1.55, axS2e4 +1.52, a5e6 +1.39. The net is near the target but its parts are not: longwave +1.24 [+1.79], shortwave +0.35 [-0.31] in rc3, nearly the same in rc4.
  - Land warming in the CO2 pair [+0.27 K]: rc3 +0.60, rc4 +0.59, about twice the target in all four atmospheres. Land T2m per K of SST [1.38]: 0.87 and 0.84; marine [1.01]: 0.77 and 0.73.
  - So rc4 only has the better damping; the CO2 part, the LW/SW split and the weak land response to SST are the same in both.
