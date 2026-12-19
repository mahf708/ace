# Exploratory manuscript tests on the better seeds (plan written 2026-12-18, before any of these runs)

User 12-18: run more tests on the better seeds to see whether they do really well in specific manuscript tests, as hints for future
strategies; log everything carefully.

**This is exploratory.** The systems were picked for good 1990-start scores, so those scores are optimistic. Nothing here promotes a
system; the promotion rule in notes/EXPERIMENTS.md is unchanged.

## Systems

| system | recipe | score | why |
|---|---|---|---|
| abD2e4-orc3 | a3e6, CFT B vs De50 (deterministic), seed 200, e4 | 0.87 | best score; damping 2.22 fails (iii) |
| abS4e2-orc3 | a3e6, CFT B vs Se50, seed 400, e2 | 0.94 | best OHU (0.99) |
| axS5e4-orc3 | a2m3e6, CFT B vs Se50, seed 500, e4 | 1.03 | best sibling of rc4 |
| axN1e2-orc3 | a2m3e6, CFT B vs Se50 with shared ocean noise, seed 100, e2 | 0.91 | smallest 1990-2009 trend error (-0.023); OHU 1.33 fails (ii) |
| axS2e4-orc3 | a2m3e6, CFT B vs Se50, seed 200, e4 | 1.71 | CONTROL: weakest sibling of rc4 |
| rc4 (axS1e4), rc3, a3e6-orc3 | | 1.05 / 1.60 / 1.11 | references (rc4 from its rule 6 runs; rc3 and a3e6 done) |

## Runs (same configs and seeds as rc3's)

| set | systems | manuscript use |
|---|---|---|
| po: 1950 + 1990 starts x 8, 40 yr, paper fields | all 5 | mean climate, budgets (C08-C10), ENSO statistics and mechanisms (C16, C17), PDO |
| roll: 1940-2064 x 4 (m1-m4; compare with rc3 m1-m4) | all 5 | 1950-2014 and later warming (C11, C12), deep heat uptake (C13), Sept ice (C14) |
| ERF ladder, missing rungs x0.5/1.5/2/4 | all 5 | CO2 forcing (C20, C24) |
| AIMIP hist/held | axS5e4, axN1e2, axS2e4 (others done) | land warming share (C21, C22) |
| S2D set A, in-sample, 78 starts | axS5e4, axN1e2, axS2e4 (others done) | ENSO forecast skill, year 2 (C26, C28) |

NOT run: held-out S2D on any of these (reserved for a promoted system). Reading it here would spend the test for a possible fallback.

## How to read the results (fixed now)

1. Report every metric for every system, including where a system is worse than rc3. Compare with rc3 and rc4 on the same members, with
   member spread or paired bootstrap intervals.
2. Many metrics x 5 systems: some will look good by chance. A single good number is an observation, not a finding.
3. Call something a **recipe hint** only if rc4, axS5e4 and the control axS2e4 share it and differ from rc3 the same way. If the control lacks it,
   call it **seed luck**. abD2e4, abS4e2 and axN1e2 have no control here, so check any result against the seeds already run (X14, abS*, axN*)
   or label it untested.
4. A hint becomes a strategy only after fresh seeds confirm it on a metric named in advance.

## Log
- 12-18 08:14 queued: 406 runs, commit d414a7ec7 (configs), all 36 coupled/CO2 configs per system checked equal to rc3's apart from the system. Task names `*-x-*`. Results and verdicts go here.
- 12-18 09:27 CO2 response by lineage, from runs already done (eval/results/co2-a*.md). Land T2m response to 4xCO2, days 1-3 (K per 100 ppm, 8 ICs):
  - rc3 atm 0.113. rc4 recipe at e4: s100 0.365, s200 (control) 0.365, s300 0.362, s400 0.364, s500 0.361. a3e6 CFTs: 0.477-0.493 (Se50 and De50), parent a3e6 0.460.
  - Un-tuned 3-member atmospheres at e6, by training seed: a1 0.227, a2 -0.190, a3 0.460, a4 0.044, a5 -0.110. CFT seed, partner ocean and epoch move it little (axS1 e1-e4 0.329-0.365).
  - Reading: this response is set by the atmosphere's training seed, not by the coupled fine-tune. It is large in every rc4 sibling including the control, so it is not seed luck of rc4's CFT.
  - x1.25 ERF, rc4 recipe s100-s500: 1.28/1.38/1.30/1.35/1.24 (mean 1.31; rc3 1.32, E3SM 1.84) -> no change. Fast land warming per unit ERF 0.406/0.389/0.404/0.366/0.428 (mean 0.40; rc3 0.353, E3SM 0.144): higher than rc3 in 5 of 5, control included.
  - 4xCO2 ERF (only where run): rc3 13.98, rc4 17.11, a3e6 17.65; un-tuned e6 a1 19.34, a2 15.72, a4 14.43, a5 14.87. The other CFT seeds' x4 runs are queued (80-x-erf).
  - Found after looking, so exploratory. TEST written before the run: rc4's parent a2m3e6 should give 0.30-0.40 at days 1-3 and a 4xCO2 ERF within ~1.5 of 17.1. If it does not, the CFT is the cause. a2m5e6 (other 2-member seed) shows the seed spread on clean members. Task 80-x-co2-parents (ERF ladder + step, 104 runs).
- 12-18 14:40 80-x-co2-parents scored (eval/results/co2-a2m3e6.md, co2-a2m5e6.md). TEST PASSED: rc4's parent a2m3e6 gives 0.320 +- 0.006 K per 100 ppm at days 1-3 (predicted 0.30-0.40; rc4 0.365) and a 4xCO2 ERF of 18.06 (predicted 17.1 +- 1.5; rc4 17.11). So rc4's strong CO2 response comes from its parent, not from the coupled fine-tune. x1.25 ERF 1.44, land/ERF 0.355, damping at +4 K 1.948.
  - a2m5e6 (the other 2-member seed) is very different: days 1-3 -0.123, 4xCO2 ERF 10.90, damping 0.943, and its x1.25 ERF is unusable (16.95 +- 14.56, land NaN: a run became unstable on piControl SST). Seed spread is large even with the same members.
- 12-18 14:55 80-x-erf scored for five candidates (eval/results/co2-{abD2e4,abS2e4,axS2e4,axS5e4,axN1e2}.md). Fixed-SST forcing at x1.25 / x4 (W m-2) and damping at +4 K:
  - children of a2m3e6 (like rc4: 17.11, 1.95): axS2e4 1.38 / 17.19, 1.950; axS5e4 1.24 / 16.87, 1.916; axN1e2 1.21 / 16.70, 1.944. Parent 1.44 / 18.06, 1.948.
  - children of a3e6: abD2e4 1.43 / 15.94, 2.155; abS2e4 1.28 / x4 not run, 2.140. E3SM: 1.84 / ~6.3, 1.934.
  - Reading: among a2m3e6's children the coupled fine-tune changes damping by at most 0.03 and lowers the 4x forcing by 0.9-1.4 W m-2. Every candidate stays far above E3SM at 4x and below it at x1.25, so no coupled fine-tune seed fixes the CO2 response; post-training has to. Siblings share one parent, so this is one atmosphere lineage, not three independent samples.
- 12-18 14:58 axN1e2 in-sample S2D scored (eval/results/s2d-axN1e2-orc3.md, 78 starts, vs rc3). Nino3.4 ACC leads 4-9: May 0.737 vs 0.729 (+0.008 [-0.019, +0.025]); Nov 0.730 vs 0.786 (-0.056 [-0.109, -0.030]). Year 2: May +0.079, Nov -0.108. PDO leads 4-9 higher in both (May 0.702 vs 0.614, Nov 0.682 vs 0.638). G1 passes on May only. No gain over rc3 on ENSO, with a clear November loss like rc4's.
- 12-19 00:20 axS2e4-orc3 (control seed), 78 in-sample hindcasts, Niño3.4 leads 4-9 against HadISST: May 0.745, Nov 0.775 (rc3 0.729, 0.786). Paired against rc3: May +0.016 [-0.015, +0.044], Nov -0.011 [-0.057, +0.009]; against E3SM: May -0.074 [-0.224, -0.011], Nov +0.054 [-0.007, +0.121]. Not distinguishable from rc3, as for the other seeds of this recipe. Southern Hemisphere sea-ice extent from May is better than rc3 (+0.176 [+0.037, +0.295], leads 4-9), one of many comparisons. Scores in eval/s2d/skill/axS2e4-orc3.

## 12-19 01:26: observed-SST runs with and without rising CO2 (80-x-aimip, 12 runs, 1990-2029)

| atmosphere | land T2m trend (K per decade) | global | share of the land trend kept with CO2 held | fast land response, ratio to E3SM (90%) |
|---|---|---|---|---|
| E3SM 0101 | 0.412 | 0.290 | | |
| rc3 (arc3) | 0.407 | 0.281 | 0.63 | 3.31 [2.00, 8.65] |
| axS1e4 (rc4) | 0.384 | 0.275 | 0.63 | 2.43 [1.45, 6.38] |
| axS2e4 | 0.396 | 0.278 | 0.63 | 2.70 [1.62, 7.08] |
| axN1e2 | 0.398 | 0.277 | 0.61 | 3.02 [1.80, 7.85] |
| axS5e4 | 0.408 | 0.281 | 0.61 | 3.03 [1.80, 7.87] |

Two seeds per arm. The split between CO2 and SST is the same in all five, and the ranges of the fast land response overlap, so these runs do not separate the candidates from rc3.
Scored with eval/co2.py into a scratch folder first: the step, forcing and +4 K parts came out identical to the stored files, then the files were replaced.
- 12-19 02:46 axS5e4-orc3, 78 in-sample hindcasts, Niño3.4 leads 4-9 against HadISST: May 0.750, Nov 0.764 (rc3 0.729, 0.786). Paired against rc3: May +0.021 [-0.003, +0.054], Nov -0.023 [-0.089, +0.015]; against E3SM: May -0.069 [-0.217, +0.001], Nov +0.043 [-0.043, +0.127]. Not distinguishable from rc3. All candidate hindcasts are now scored and none beats rc3 on ENSO in both seasons. Scores in eval/s2d/skill/axS5e4-orc3.
- 12-19 02:54 ENSO processes of abD2e4, abS4e2, axN1e2, axS2e4, axS5e4 against rc3 (eight 40-year runs from 1950 and from 1990 each; eval/results/enso-{feedback,ocean}-*.md; difference ± SE, 1950 | 1990):
  - Niño3.4 SD (rc3 1.27 | 1.31 K, E3SM 1.26 | 1.62): abD2e4 -0.08±0.06 | -0.03±0.06; abS4e2 -0.12±0.04 | -0.08±0.07; axN1e2 -0.12±0.06 | -0.12±0.06; axS2e4 -0.06±0.04 | -0.11±0.07; axS5e4 -0.03±0.04 | -0.02±0.06 (axS1e4 -0.03±0.04 | -0.06±0.06).
  - Noise forcing is lower than rc3's in all six and both starts (-0.04 to -0.34 K/yr; E3SM 3.94 | 4.12, rc3 3.41 | 3.41), recharge damping weaker in all (+0.02 to +0.09 /yr). The two offset, as for rc4.
  - Reading: none is closer to E3SM than rc3 in amplitude or noise. axN1e2 is significantly weaker in both starts. The common sign fits the shared 2-member parent a2m3e6, not single seeds. Many measures were compared, so single starred entries mean little. rc3 stays.
- 12-19 07:53 Long historical runs (1940-2064, 4 members each, rc4 8) scored against rc3 by the rule written beforehand (eval/results/roll-compare.md; a difference counts only if the paired 95% interval excludes zero with the same sign in 1979-2014 and 2015-2063):
  - Niño3.4 SD, share of 2-3-year power, T2m and SST trends: no candidate differs from rc3.
  - Heat: axN1e2 takes up less in both windows (-0.073 ± 0.067 and -0.098 ± 0.086 W m-2, 95%), so about 0.40 and 0.84 against 0.40 and 0.83 in E3SM 0101 (rc3 0.48 and 0.94). Its net TOA is also lower (-0.171 and -0.194), about 0.18 and 0.72 against 0.26 and 0.66. axS2e4 has lower net TOA in both windows (-0.120, -0.196) without a heat uptake difference that counts.
  - Reading: axN1e2 is the only candidate closer to E3SM in heat uptake, with four members and one E3SM run. It is not better overall: its ENSO is weaker in the 40-year runs (-0.12 ± 0.06 K from both starts, entry of 02:54) and its November hindcasts are worse. ENSO comes first, rc3 stays. A possible lead for post-training: what shared ocean noise in the fine-tune did to heat uptake.
