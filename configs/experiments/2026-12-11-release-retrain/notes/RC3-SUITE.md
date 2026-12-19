# rc3 run suite (12-18, user: "go all out for these rc3 runs ... produce as much as possible")

Generator: `eval/make_suite.py` (294 configs, `suite-*`). System: rc3 = B4e3 atmosphere + Se50 ocean, as shipped.

**Range caveat.** Training CO2 is 311-473 ppm. piControl (284 ppm) is slightly below it; x1.65 (469 ppm) is its top; x2 (569),
x3 and x4 (1137 ppm) and 1 %/yr after about year 51 are extrapolation. The amip-x4 arms reach about 1420 ppm. These runs show
what the emulator does there; they are not evidence that it is right there. CO2 is the only forcing agent the model sees
(no aerosol, ozone or land-use input), so "piClim-histall" here means historical CO2 only.

## Already done for rc3

| CMIP-like name | runs | members |
|---|---|---|
| historical + SSP2-4.5 | le-rc3 (1950-2063) | 25 |
| historical + SSP2-4.5, long | roll-rc3 (1940-2064) | 8 |
| piControl | pi-rc3 m1-4 (40 yr), m5-6 (70 yr) | 6 |
| piClim-{0.5,1,1.25,1.5,2,4}xCO2 | co2-erf-arc3 (10 yr) | 2 each |
| piClim-histall, CO2 only | co2-pichist1850f (1850-1978), 1940f, 1945f; hist and held | 2 each |
| amip, CO2 evolving / held | co2-aimip-arc3 (1990-2029) | 2 each |
| amip +0, +2, +4 K | co2-p4k-arc3 (5 yr) | 4 each |

## New

| group | CMIP-like name | runs | length | members | control |
|---|---|---|---|---|---|
| cpl70 | abrupt-0.5x, 1.65x, 2x, 4xCO2, 1pctCO2 | suite-{x0p5,x1p65,x2,x4,pct1}-rc3 m5-8 | 70 yr | 4 each | pi-rc3 m5,6 + suite-ctl m7,8 (same seed) |
| cpl140 | abrupt-4xCO2, 1pctCO2, piControl at CMIP length | suite-{x4,pct1,ctl}140-rc3 m11-14 | 140 yr | 4 each | ctl140 (same start and seed) |
| held | historical with CO2 held at 1950 | suite-co2held1950-rc3 | 114 yr | 6 | histctl (same seeds) |
| histctl | le-rc3 m1-6 again, same seeds (the le raw output was deleted) | suite-histctl-rc3 | 114 yr | 6 | - |
| onoise | CO2 held at 1950, ocean noise x0 and x0.5 | suite-co2held1950-{n0,n05}-rc3 | 114 yr | 3 each | co2held1950 |
| cpl140eq | CO2 giving rc3 about E3SM's 4xCO2 and 1 %/yr forcing (x2.2; +2.37 ppm/yr) | suite-{x2p2,lin}140-rc3 m11-14 | 140 yr | 4 each | ctl140 |
| fxstep | fixed-SST forcing of the 313 to 473 step | suite-amip-{c313,c473} | 5 yr | 4 each | each other |
| step473 | in-range abrupt step, 313 to 473 ppm | suite-co2step473-rc3 | 114 yr | 6 | co2held1950 |
| sst | amip -4, -2, -1, +0.5, +1, +1.5, +3, +6 K | suite-amip-* | 5 yr | 4 each | sst0 p0 |
| sst0 | amip +0, +2, +4 K again, now with monthly maps | suite-amip-{p0,p2,p4} | 5 yr | 4 each | - |
| amipco2 | amip-2xCO2, amip-4xCO2, +4 K with 4xCO2 | suite-amip-{x2,x4,p4x4} | 5 yr | 4 each | sst0 p0, p4 |
| pisst | piSST -4, +1, +2, +4 K; +4 K with 4xCO2 | suite-pisst-* | 10 yr | 2 each | co2-erf x1 |
| erfx | piClim-1.65x, 3xCO2 | suite-erf-* | 10 yr | 2 each | co2-erf x1 |
| fx1pct | 1pctCO2 at piControl SST | suite-fx1pct | 129 yr | 2 | pichist1850f held |
| amiplong | amip, 1940-2064 | suite-amiphist | 124 yr | 2 | E3SM 0101 |
| ocnalone | ocean alone on E3SM fluxes, heat correction as shipped / off / 1000 m | suite-ocn-{0101,0201,pi}-{on,off,e1000} | 65-70 yr | 2-3 each | E3SM; pi = drift |
| extremes | historical 1980-2010, 6-h T2m, daily rain and wind, TC block (first 16) | suite-ext1980 | 31 yr | 25 | E3SM members |
| s2s | sub-seasonal forecasts, 78 May/Nov starts x 10 members | suite-s2s | 60 d | 78 starts | observations / E3SM |
| mjofree | free run with daily fields for the MJO | suite-mjofree | 20 yr | 4 | E3SM 0101 |

Estimated total about 710 GPU-h (180 node-h).

## Notes on the design

- rc3's forcing is linear in ppm (0.019 W m-2 per ppm, x0.5 to x2), not logarithmic, so the same ppm gives rc3 and E3SM
  different forcing. The in-range step (3.0 W m-2, estimated) is close to E3SM's 2xCO2; x2.2 is close to E3SM's 4xCO2. The
  E3SM values are 3.15 (Gregory) and twice that, not fixed-SST runs. Review: notes/review/2026-12-18-rc3-suite/SYNTHESIS.md.
- SST range caveat: training SST covers roughly -0.4 to +1.0 K around the 1990 base (Fable's estimate, not checked), so +2 K and more
  is extrapolation too. The -2 and -4 K arms have open water below freezing: score 50S-50N.
- pisst, erfx and fx1pct read the CFS/mirror copy of piControl, the coupled runs the pm copy. Compare each only with its own control.

- Each coupled CO2 run is its control's config with only `global_mean_co2` changed (checked for m5), so differences are paired.
- cpl140 needs more forcing than the 71 yr on disk. The only forcings used after the start are constant or seasonal, so 70 whole
  noleap years are repeated. The `target` files written by those runs are E3SM's control repeated and must not be used as a reference.
- 1 %/yr is compounded continuously from the start: x2 at year 69.7, x4 at year 139.3.
- Changed sea surface temperature with sea ice held fixed is not a physical state near the ice edge; same convention as the +4 K probe.
- The old sub-seasonal runs saved a derived moisture transport that is not in this code version. The new ones save daily PS and
  U/V/STW at 8 levels; transport computed from daily means misses the sub-daily part.
- The extremes design follows the old 25 runs (16 with the TC block, 9 without), with the same start and seeds.
- `suite-co2held1950` and `step473` replace the C14 pairs in DIAG-PORT-PLAN (which had other seeds).

## Scoring (to do as runs finish)

1. Gregory fits (x2: 70 yr; x4: 70 and 140 yr) and TCR (years 60-80 in pct1140; 61-70 in the 70-yr runs) against E3SM and the old
   campaign (TCR 2.34 against E3SM 2.33).
2. Linearity of forcing with log CO2 and of damping with SST (-4 to +6 K), and whether +4 K and 4xCO2 add.
3. histctl minus co2held1950: the CO2-driven part of historical warming and ocean heat uptake.
4. ENSO amplitude and spectrum under each forcing.
5. Extremes and MJO with the ported old scripts.

## Results

- 12-18 15:00 Paper story decided (user): "Right along the training path, wrong in predictable ways off it".
- 12-18 14:57 SST steps, first 24 runs (eval/results/suite-sst.md, 4 seeds each). Surface damping per K, global: -4 K 1.96, -2 K 1.97,
  -1 K 1.91, +1 K 1.90 (+-0.08), +2 K 1.81. Between neighbouring steps it is 1.90-2.03 from -4 to +1 K and 1.71 +- 0.06 from +1 to +2 K.
  So the weak damping is on the warm side. E3SM has only +4 K (1.93), so there is no reference for the cold side or for +2 K.
- E3SM abrupt-4xCO2 and 1pctCO2 monthly series (15 variables, plus global atm for both and global ocean for 1pct) are in eval/ref/e3sm-co2
  (tools/fetch_e3sm_co2.sh, md5 checked). The published ECS, F2x, feedback and TCR are reproduced when the control is subtracted year by year;
  a linear fit of the control gives F2x 3.01 instead of 3.15. Compare emulator and E3SM with the same choice (eval/suite_cpl.py prints both).
- 12-18 16:15 SST steps now include +4 K (4 seeds; eval/results/suite-sst.md): damping per K 1.96 (-4), 1.97 (-2), 1.91 (-1), 1.90 +- 0.08 (+1),
  1.81 (+2), 1.56 +- 0.01 (+4); E3SM +4 K is 1.93. Between neighbouring steps: 1.91-2.03 from -4 to +1 K, 1.71 +- 0.06 from +1 to +2 K,
  1.32 +- 0.02 from +2 to +4 K. The damping weakens steadily as the ocean warms past the training range; it does not on the cold side.
- 12-18 16:35 El Nino/La Nina SST pattern (eval/results/suite-enso.md, 16 runs + p0). Prescribed Nino3.4 damping per K: 6.8 (-2 K), 9.3 (-1),
  17.8 (+1), 21.7 (+2); the asymmetry is mostly shortwave (1.4 at -2 K, 12.2 at +2 K). E3SM was never run with this SST, so there is no direct
  reference. In the coupled piControls E3SM has the same asymmetry: shortwave warm minus cold 11.0 +- 1.6 (E3SM), 13.4 +- 1.4 and 10.6 +- 1.7 (rc3 m5, m6);
  latent -4.1 +- 1.3 against -5.0 and -6.2; Nino3.4 rain 1.58 +- 0.18 against 2.21 and 1.85. Total Nino3.4 damping (one slope): 3.6 +- 0.4 against
  6.5 +- 1.1 and 5.3 +- 1.5, so rc3 may damp Nino3.4 a little too much (2.6 and 1.1 standard errors). Prescribed and coupled numbers are not the same quantity.
- 12-18 17:00 Sub-seasonal forecasts scored (78 starts; eval/results/suite-s2s.md, suite-s2s-ar.md). MJO (RMM) skill horizon 26 days [23, 30], E3SM S2D
  26 [24, 32]; day-15 correlation 0.79 [0.74, 0.83] against 0.76; May starts 24 days, Nov starts 30. Storm-track (BAM) horizon 7 days, as E3SM. Weekly
  atmospheric rivers at five coasts: skill in week 1 only (BSS +0.27 [0.22, 0.32]; E3SM 0.00), none from week 2.
  THIS IS NOT A NEW RESULT ABOUT rc3: the December W9 analysis ("hcA") used the same checkpoints, starts and seed. It is a reproduction on the new code:
  RMM correlations agree to 4e-5 at days 1-5 and within 0.043 at any lead. AR area is ~5% lower than in December (5.4/5.7% on day 1) because the transport is
  now built from daily means instead of 6-hourly fields; quote the December AR numbers. E3SM daily hindcasts are gone, so no paired interval against E3SM here;
  the December paired one (day-15 correlation, rc3 minus E3SM) is [-0.01, 0.08]. Raw daily output (~330 GB) kept for precipitation scoring.
  Checks: observed RMM rebuilt to 2e-8, ERA5 AR masks of 1990 re-detected identically, ERA5 landfall frequencies match.
- 12-18 17:15 CO2 up-and-down runs added (group rev, suite-co2rev-rc3-m1..6, 114 yr): 312.82 to 473 ppm in 57 yr and back in 57 yr, inside the training range;
  control = co2held1950 (same seeds), step473 is the other bound. Question, written before any run: at the same CO2, is global T2m, ocean heat content and land T2m
  on the way down the same as on the way up? E3SM has no such run, so this tests path dependence of rc3, not agreement with E3SM. Forcing file checked at six dates;
  smoke eval/smoke/suite5 (job 63459674) passed.
- 12-18 18:00 Swapped-ocean forecasts (eval/s2d/make_swap.py; 2 x 78 starts, 10 members, 12 months), written before any run. Tests the "climate memory"
  hypothesis. sub = temperature and salinity below 50 m from a start 19-20 years away (same month, trend removed); top = the same for 0-50 m and SST.
  Control = the existing rc3 forecasts. Readout: (1) Nino3.4 correlation with observations, leads 1-3 and 4-9, May and Nov apart; (2) regression of the swapped
  ensemble-mean Nino3.4 anomaly on the control forecast of its own start and of the partner start. If rc3 carries ENSO in the subsurface, the partner's weight in sub
  grows with lead and passes the own weight by leads 4-9, and skill drops there. If skill in sub stays within the bootstrap range of the control, rc3 does not use
  its subsurface memory at those leads. Limits: currents and sea surface height stay the start's own, so the swapped state is out of balance in both arms;
  E3SM has no such forecasts, so this describes rc3 only.
- 12-18 17:15 Swapped-ocean forecasts queued: 10 tasks 32-suite-swap{1..5}-{sub,top} (tools/swap_tasks.py, 2 nodes, ~1.2 h each). Starting states verified (job 63460085:
  only the named variables differ; >1 K temperature inversions at 50 m in 3.3% of cells against 0.97% unswapped). Smoke 63460086 passed. Scorer
  eval/s2d/score_swap.py reproduces the control's published leads 4-9 correlations to 4 digits (0.7291 May, 0.7857 Nov) and recovers the weights of two made-up sets.
- 12-18 17:30 Sub-seasonal precipitation scored (eval/results/suite-s2s-pr.md; weekly means on 5-degree boxes, correlation over starts, GPCP daily 3.3, 41 starts
  1998-2018). Tropics 0.69 / 0.41 / 0.26 / 0.21 in weeks 1 / 2 / 3 / 4, land 0.67 / 0.32 / 0.14 / 0.10, both above persistence (0.22 / 0.10 / 0.07 / 0.09 and
  0.16 / 0.05 / 0.04 / 0.01). Maritime Continent 0.45 [0.36, 0.53] in week 3, persistence -0.08. IMERG gives nearly the same numbers. This is new (December did not
  score it); there is no E3SM or other forecast system to set beside it, so it says rc3 beats persistence, not that it is good for its class.
  DATA FAULT FOUND: /global/cfs/cdirs/e3sm/diagnostics/observations/Atm/time-series/GPCPDAY_3.3/precip_199801_202312.nc stores its data north to south under a
  south-to-north latitude axis (daily correlation with IMERG 0.95 after a flip, 0.08 as labelled; three 40-day samples). Corrected in the scorer, which now refuses
  to run if IMERG and GPCP disagree. The 0.5-degree GPCPDAY file beside it was not checked.
  Raw daily output of suite-s2s-rc3-* deleted after this; kept: weekly member precipitation (eval/ref/s2s/rc3_pr_weekly.nc), RMM, BAM and AR indices.
- 12-18 18:25 SST steps and CO2 on the preindustrial SST (eval/suite_pi.py, eval/results/suite-pi.md; 2 seeds, ice held; the five stored forcing rungs are
  reproduced first). Damping per K (years 2-5): 2.05 (-4 K), 1.84 (+1), 1.87 (+2), 1.67 (+4). Between steps (years 2-10): 1.89 +- 0.02 (0 to +1), 1.93 +- 0.05
  (+1 to +2), 1.47 +- 0.01 (+2 to +4). On the 1990-94 SST the same slopes are 1.90 +- 0.08, 1.71 +- 0.06 and 1.32 +- 0.02 (years 2-5). So the weakening appears again
  from a colder start, and is smaller there for the same added warming: what one expects if it depends on how warm the ocean is in absolute terms. The base states
  also differ in pattern and ice, so this is support, not proof.
  Forcing at fixed SST: x1.65 (469 ppm) 3.58, x3 (853 ppm) 9.96 W m-2. Per 100 ppm it stays 1.64-1.94 from 142 to 1137 ppm; per doubling it rises from 2.5 to 7.0.
  E3SM is 3.15 per doubling. rc3 follows ppm, not the logarithm, over the whole range.
  4xCO2 on the +4 K sea: 13.19 against 13.98 W m-2; interaction -0.78 +- 0.01, 6% of the forcing, so warming and CO2 nearly add.
- 12-18 18:35 Correction: the SST steps start from member 0101's SST of 1990-94, not the 1980s as first written above.
- 12-18 18:47 Extremes, 24 runs from 1980 (eval/results/suite-ext.md; mostly December's seeds, so a reproduction and not new evidence).
  Against the 7 high-frequency E3SM members, 1981-2010: hottest day on land +0.04 K, wettest day -8.6% on land and -10% over the tropical ocean,
  heat-wave days -17%, year-to-year land temperature s.d. -18 to -19%. 20-yr return value minus mean annual extreme: 0.92 (hottest day), 0.87 (wettest day, land).
  Cyclones 28.4/yr (16 runs) against 22.7/yr. Mean land rain +0.2%, so too many wet days (+3%) and too little heavy rain.
  First scoring job 63463111 stopped before scoring: the task-list loop ended on a run without cyclone output and pipefail ended the job. No data affected; fixed.
- 12-18 19:05 Effective forcing against piClim-histall (eval/diag/manuscript/erf_histall.py, fig05_pichist.py; preindustrial SST; rc3 4 runs with CO2 as its
  only anthropogenic input, E3SM 3 members). Mean relative to preindustrial, 1979-2014: rc3 1.53, histall 1.33 (ratio 1.15), histGHG 2.01 W m-2 (0.76).
  Trend 1979-2014, paired runs: 0.35-0.36 against 0.37 W m-2 per decade (0.94-0.98). Fast land warming, mean 1979-2014: 0.63 against 0.31 K (2.0x);
  land trend 1979-2014 1.34-1.37x histall, 1950-2014 2.0x. So the total forcing is about right and the land warms too much for it.
  In erf_histall use the MEANS only: after 1978 its control is a climatology, so its trends are not paired by SST year; take trends from fig05_pichist.
  ECS, TCR and the feedback parameter exist only for the December no-ramp configuration; the rc3 coupled CO2 runs that give them are still queued.

### 12-18 evening: SST steps complete, Cess +4 K, ClimateBench v2, split coupled runs

**SST steps and CO2 at fixed SST** (eval/results/suite-sst.md): all 16 arms have 4 seeds. On 1990-94 SST, net TOA change is
-6.04 +/- 0.04 W m-2 for +4 K, +6.90 for 2xCO2 and +15.76 for 4xCO2; 4xCO2 on +4 K gives +14.48, an interaction of -1.29 +/- 0.03.

**Cess +4 K** (eval/cess.py, eval/results/cess.md). Feedback is -dN/dT2m(global air), not per K of SST. rc3 1.88 +/- 0.01 on 1990-94 SST,
2.01 +/- 0.02 on preindustrial SST, E3SMv3 1.65 (development version v3b02, present-day F2010, years 2-11; source in eval/ref/e3sm-cess/README.md).
rc3 warms land air by 3.50 K against 5.54 K in E3SM. 
12-18 22:45, headline: 36-year runs on 0101 SST 1979-2014 (4 seeds, years 2-36): feedback 1.92 +/- 0.00 W m-2 K-1 (net TOA -6.17 +/- 0.02, global air
+3.21 K). It weakens slowly, 1.98 in 1980-89, 1.93 in 1990-99, 1.88 in 2000-14. Land air warms 3.48 +/- 0.01 K (same method on 1990-94: 3.49).
So rc3 damps about 16% more per K of air warming than E3SMv3, but warms the air 29% less for the same SST change; per K of SST it damps less (1.54 / 1.85).
E3SMv3 is one 10-year run of a pre-release version with repeating present-day forcing, so the comparison is approximate.

**ClimateBench v2** (arXiv 2610.04558; eval/diag/cb2, outputs eval/diag/out/cb2, job 63464695). Order: tools/cb2_members.sbatch,
tools/cb2_prep.sbatch, tools/cb2_score.sbatch. Check: observed 1950-2024 trends 0.157-0.163 K per decade, as in the earlier evaluation.
- Entry tests: control energy drift, water and column energy closure, ENSO patterns and the rain-belt relation behave as in E3SM. Peak
  atmospheric heat transport (5.2 PW in both) is outside the benchmark's window for rc3 and for E3SM. Fixed-SST 4xCO2 forcing (13.98 W m-2
  on preindustrial SST; window 6.5-9.0) fails for rc3 only.
- Against observations after 2014, skill relative to the 25-member E3SMv3 ensemble [90% interval]: temperature +0.07 [-0.89, +0.47],
  precipitation +0.08 [-0.10, +0.26], net TOA +0.12 [-0.25, +0.40], absorbed sunlight -0.61 [-1.01, -0.28] (the only clear difference).
- 1979-2014 warming trend: rc3 0.169, E3SM ensemble 0.257, observations 0.156-0.169 K per decade. rc3 is nearer the observations because it
  warms less than the model it emulates; that is an emulation error, not skill.
- 1950-1985 north minus south trend: rc3 +0.044, E3SM +0.002, HadCRUT5 -0.092 K per decade. rc3 does not show the aerosol cooling.
- Against four E3SM members never used in training, skill relative to E3SM itself: global temperature -1.11 [-1.73, -0.56] for 2015-2039
  (0.16 K too cool) and -0.06 [-0.22, +0.07] for 2040-2063; temperature maps -1.77 and -1.95. Ensemble variance ratio 1979-2014: 0.71.
- The September Arctic ice score may mix two ice masks (see below) and should not be quoted yet.

**Split coupled runs** (tools/split_tasks.py, split_check.py, split_watch.sh; suite_cpl.load_split): the 70-year ECS/TCR runs are cut at
1 Jan 0535 and continued from restart files so that they fit short pools. They are released only after 30-splittest.sh passes.

**Open:** ice extent in eval/ref/diag/le_series.npz counts all sea cells, the rc3 caches only the ocean emulator's wet cells.

## Ocean alone with E3SM fluxes (scored 2026-12-18, eval/suite_ocn.py -> eval/results/suite-ocn.{json,md})

17 runs of the rc3 ocean: 0101 and 0201 fluxes 1950-2014, piControl fluxes 70 years; heat-content corrector on (250 m), on with 1000 m, off.
- Full-depth heat uptake with the corrector, against E3SM with the same fluxes (W m-2 of Earth): 0101 0.58 / 0.40, 0201 0.57 / 0.38 (1979-2014),
  piControl 0.17 / -0.02. The excess is 0.18-0.19 in all three. It matches the known gap in the E3SM flux (EB7 in ANALYSIS-CATALOG.md: hfds 0.578
  against dOHC/dt 0.395; heat carried by freshwater is missing from hfds). The corrector imposes the flux it is given.
- Without the corrector the ocean takes up almost no heat: -0.10 (0101), -0.05 (0201), 0.00 (piControl). The forced heat uptake of rc3 comes from
  the corrector, not from the network. SST trends fall to 0.105 and 0.048 K/decade, against 0.169 and 0.142 in E3SM.
- With the corrector, SST trends are 0.194 and 0.173 K/decade, above E3SM. The ocean given E3SM fluxes therefore does not warm too slowly; the weak
  coupled trend (0.103) needs the coupled fluxes.
- A 1000 m profile puts more heat at 700-2000 m (0.18 against 0.09 in E3SM) and brings the SST trend to 0.165. Total uptake does not change.
- Nino3.4 follows the fluxes in every arm (r 0.99, s.d. ratio 0.95-1.01).
- Caveat: one E3SM trajectory per forcing set, two or three seeds per arm.

### 12-18 22:50 Swapped-ocean forecasts scored (eval/results/suite-swap.md, 39 starts per season, 36 verified)
Rule written before the runs (18:00 entry): rc3 carries ENSO in the subsurface if the partner's weight in `sub` grows with lead and passes the own weight by
leads 4-9, and skill drops there. Result: the partner's weight grows in May (0.19, 0.24, 0.29) but stays far below the own weight (0.77 at leads 4-9); in
November it is 0.14, 0.29, 0.14 against 0.69 at leads 4-9. Skill at leads 4-9 falls in November (-0.19 [-0.29, -0.11]) but not detectably in May
(-0.07 [-0.17, +0.01]). So the strong form fails. The temperature and salinity below 50 m carry a part of the November skill. Swapping the top 50 m and
SST costs more (May -0.21 [-0.43, -0.03], November -0.26 [-0.43, -0.12]; partner weight 0.44 and 0.36).
Limit: sea surface height and currents stay the start's own in both arms, and sea surface height follows the subsurface heat, so `sub` does not remove all
subsurface information and its effect is a lower bound. "Climate memory" stays a hypothesis; not used in the manuscript's claims.

### 12-18 23:10 MJO in the 20-year daily runs (eval/suite_mjo.py, eval/results/suite-mjo.md; 4 runs, 1990-2009)
rc3's MJO moves and is shaped like E3SM's but is weaker. Nov-Apr RMM variance 0.72 [0.68, 0.75] against 1.03 [1.02, 1.04] in three E3SM runs (0.69) and 1.17 observed; December's
runs without the limiter gave 0.79 [0.73, 0.86] (0.77). That is just outside December's 30% tolerance, but the two sets of runs overlap and no test of the limiter's effect was made. East/west power ratios
0.98 (OLR) and 0.94 (U850) of E3SM's. Speed 8.1 [6.8, 10.7] m/s against 7.4 [6.9, 8.2]. Known answer: RMM variance of the seven stored December series reproduced; the full calculation
could not be repeated because December's daily files are gone. In SI Text S7.

### 12-19 02:09 Coupled CO2 runs over 70 years (eval/suite_cpl.py, eval/results/suite-cpl.md; per-region parts eval/results/x4-parts.json)
Fit of net TOA radiation to global T2m over years 1-70, control drift removed by a linear fit. Intercept and sensitivity per doubling.

| run | intercept (W m-2) | slope (W m-2 K-1) | effective sensitivity (K) | T2m, years 51-70 (K) | SW / LW, years 51-70 (W m-2) |
|---|---|---|---|---|---|
| rc3 1.65x (2 members) | 7.36 | -2.12 | 3.48 | 2.33 | |
| rc3 2x (4) | 8.03 | -2.03 | 3.95 (3.89-4.01) | 3.44 | +2.5 / -1.5 |
| rc3 4x (4) | 15.16 | -3.49 | 4.34 | 7.88 | -10.2 / +13.0 |
| E3SMv3 4x (1) | 3.24 | -0.87 | 3.73 | 5.87 | +5.1 / -3.6 |

1%/yr, years 51-70: rc3 2.34 K (2.30-2.43), E3SMv3 1.97 K. The sensitivity at 4x is 16% above E3SMv3's; an intercept 4.7 times and a slope 4.0 times too large compensate. The years 1-35 previews gave the same picture;
only the 2x longwave change moved enough to alter a sentence (0.0 to -1.5 W m-2). The intercept is not the forcing at fixed SST (5.40 and 13.98 W m-2).
E3SMv3 has no 1.65x or 2x run, so those rows have no matched reference. The 1.65x run ends inside the training range (469 ppm) but starts outside it (284 ppm): it does not measure the error under training conditions.
