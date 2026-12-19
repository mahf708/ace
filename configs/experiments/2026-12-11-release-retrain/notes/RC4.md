# rc4 (named by the user 2026-12-18)

rc4 = eval system `axS1e4-orc3`. Run and result files keep that token.

| part | file | sha256 |
|---|---|---|
| atmosphere | runs/cpl-cft-B-a2m3e6-Se50-s100/atm-ema4.tar | 9ace8908d09060b4657c64ccf3788a6412fe75060b4a4824f0b92e7fa0da4371 |
| ocean | torchcmp/rc3/checkpoints/ocean.tar (unchanged from rc3, Se50) | ccee00d1169fad13873755cd21e694f96ae44d3a61a4804ebcfbdeabbfdb1112 |

Lineage: atm-2m-s3 epoch 6 -> coupled fine-tune recipe B against the frozen stochastic Se50 ocean, seed 100, epoch 4
(configs/cpl-cft-B-a2m3e6-Se50-s100.yaml). Inference settings are rc3's (ramp [2, 8]).

Status: rules 1-4 of the promotion rule (notes/EXPERIMENTS.md) pass, rule 4 in-sample only. Rule 5 passes on the tropical T_0 ratio (1.00, = rc3) but not strictly on
the global one (1.037 vs 1.020). Open when it was named: held-out S2D
(0051/0151/0251 vs rc3) and rule 6 (manuscript numbers). If held-out Niño3.4 ACC L4-9 is significantly below rc3 for May or Nov,
rule 4 fails: report it to the user and reconsider the promotion. Report the held-out result whichever way it goes.

## Where rc4 is better than rc3
- 12-18 09:30: damping at +4K 1.95 vs 1.56 W m-2 K-1 (E3SM 1.93); all five seeds of the recipe are 1.91-1.95. Tier-2 score 1.05 vs 1.60.
- ERF increment 355 to 426 ppm 1.32 vs 1.42 W m-2 (E3SM all-GHG 1.31).

## Where rc4 is worse than rc3
- 12-18 09:21: 4xCO2 ERF 17.11 vs 13.98 W m-2 (E3SM 6.30); x1.25 ERF 1.28 vs 1.32 (1.84); fast land warming per unit ERF 0.406 vs 0.353 (0.144). Details: notes/MANUSCRIPT-REPRO.md.
- L6 day-1 land T2m 0.099 vs 0.075 K (limit 0.1); trend bias 1950-1969 +0.086 vs +0.060 and 2040-2059 -0.115 vs -0.104 K/dec (tier 2).
- 12-18 09:30 correction: the E3SM 4xCO2 value 6.30 is 2 x its Gregory F2x, not a fixed-SST run, and the x1.25/x1.5 references are all-GHG. rc4 vs rc3 is like-for-like; either vs E3SM at 4xCO2 is approximate (notes/POSTTRAIN-BASELINE.md section 3).
- 12-18 09:48: global T_0 (stratospheric cooling) ratio 1.037 vs 1.020; 1950-start OHU excess +0.106 vs +0.058 W m-2 (but 2040-start +0.098 vs +0.302, 1990-start +0.097 vs +0.104).
- 12-18 09:48: ENSO is not better than rc3: 1990-start amplitude ratio 0.76 both, median peak period 2.5 vs 2.7 yr (E3SM 5.6). The tier-2 score contains no ENSO term.

## Exceptions
- 12-18 09:50 user accepted the rule 5 gap on the global T_0 ratio, conditional on rc4 passing the held-out S2D test. rc4 stays provisional until then.

**12-18 13:30: FAILED the held-out S2D test against rc3** (May -0.021, Nov -0.062, both significant; notes/EXPERIMENTS.md). The conditional rule 5 exception does not apply. The rc4 name is provisional and the promotion is the user's decision.

**12-18 (user): DROPPED as a release candidate.** rc3 stays the release. The manuscript runs (34-diag-le, 34-diag-roll, 52-diag-po, 52-diag-pi, 52-co2-pichist) are still to be produced, as evidence and not as a promotion step. "rc4" remains only as a label for axS1e4-orc3.

**12-19 00:52: 40-year paper-output runs (52-diag-po-rc4, 16 runs) reduced.** Evidence only. ENSO feedbacks against rc3 (eval/results/enso-feedback-axS1e4-orc3.md, 8 members per start): Niño3.4 SD -0.03 ± 0.04 K (1950 start) and
-0.06 ± 0.06 K (1990 start); latent-heat and net-heat damping, wind-stress coupling and stress width do not differ. Three of 22 quantities differ by more than twice their standard error (spectral peak 1950, wind noise and 12-month
autocorrelation 1990); about one is expected by chance, and none holds for both starts. Climate: T2m trend +0.011 ± 0.005 (1950) and -0.020 ± 0.014 K per decade (1990), mean SST +0.055 ± 0.009 and +0.025 ± 0.014 K.
Nothing here speaks for rc4 over rc3. The subsurface measures follow below.

**12-19 00:56: thermocline and recharge measures of the same runs** (eval/results/enso-ocean-axS1e4-orc3.md). Nine of 36 differ by more than twice their standard error, and three do so in both starts: the recharge-oscillator damping is weaker
(growth rate +0.077 ± 0.027 and +0.090 ± 0.029 per year), the month-to-month noise is weaker (-0.20 ± 0.08 and -0.24 ± 0.07 K per year; E3SM 3.94 and 4.12, rc3 3.41, rc4 3.21 and 3.17), and the thermocline tilt responds more to the wind
(+0.40 ± 0.16 and +0.56 ± 0.23 m per 1e-2 N m-2). Weaker damping and weaker noise offset each other, so the Niño3.4 SD is the same. The noise of rc4 is further from E3SM than that of rc3. This does not change the choice of rc3.

## Preindustrial control (scored 12-19 04:36, `eval/diag/pi_steady.py axS1e4-orc3` -> `eval/results/pi-steady-axS1e4-orc3.json`)
Six runs (4 x 40 yr, 2 x 70 yr) with the same starts as rc3; the first two years dropped, 95% intervals adjusted for lag-1 autocorrelation.
- SST trend, 70-yr runs: +0.12 ± 0.08 and +0.08 ± 0.09 K/century (rc3 +0.03 ± 0.07 and +0.02 ± 0.06; E3SM over the same years -0.01). All six rc4 runs are positive (+0.06 to +0.30); rc3 has two negative.
- Global T2m, 70-yr runs: +0.07 ± 0.07 and +0.08 ± 0.07 K/century (rc3 +0.04 ± 0.09 and +0.03 ± 0.07).
- Mean state and sea-ice fraction trends are close to rc3. Year-to-year s.d. of SST about the trend 0.046 K (rc3 0.051, E3SM 0.080).
Reading: a small warming drift, somewhat larger than in rc3. The difference between rc3 and rc4 was not tested. It does not change the choice of rc3.

## CO2 history at preindustrial SST (scored 12-19 06:07, `pichist_series.py axS1e4 rc4`, `pichist_stats.py axS1e4`)
CO2 only, against E3SM piClim-histall (all forcings), 1979-2014, 95% intervals over runs and 5-year blocks. rc4 has two runs in this window (1945 start), rc3 four (1940 and 1945 starts).
- Mean land warming: rc4 0.46 [0.43, 0.49] K, rc3 0.49 [0.45, 0.52], E3SM 0.18 [0.16, 0.21]: 2.5 and 2.6 times E3SM.
- Mean forcing: rc4 1.56 [1.51, 1.59] W m-2, rc3 1.65 [1.61, 1.71], E3SM 1.22 [1.12, 1.28]. Forcing trend: rc4 0.28 [0.21, 0.36] per decade, rc3 0.36 [0.31, 0.40], E3SM 0.37 [0.29, 0.45].
- Land trend over E3SM's: rc4 1.47 [0.96, 2.22], rc3 1.36 [1.00, 1.91].
Reading: rc4 has the same too strong fast land warming as rc3. Nothing here speaks for rc4.
- 12-19 07:53 rc4, long historical runs against rc3 (eval/results/roll-compare.md, 8 pairs, rule written beforehand): no quantity differs in both windows. Only in 2015-2063: less heat uptake (-0.102 ± 0.084 W m-2), lower net TOA (-0.122 ± 0.093), larger share of 2-3-year ENSO power (+0.135 ± 0.107). rc3 stays.

## 25 runs from 1950 (34-diag-le-rc4, scored 12-19 12:12, eval/diag/out/manuscript/ens25/le-axS1e4-orc3/summary.txt)
rc4 minus rc3, difference of 25-run means with 95% intervals from the spread of the runs; not corrected for the number of quantities.
- 1979-2014: T2m trend -0.003 ± 0.015 and SST trend -0.003 ± 0.014 K per decade, September ice trend +0.045 ± 0.107 million km2 per decade: no difference. Both warm too slowly (0.165 and 0.169 against 0.257 in the E3SMv3 large ensemble).
- 2015-2063: T2m trend -0.031 ± 0.013, SST trend -0.029 ± 0.013 K per decade: rc4 warms less (0.349 and 0.249). rc3 is too fast there, so rc4 is closer to the E3SMv3 simulations on the emulator grid (T2m 0.335 in 0101, 0.328 mean of the four out-of-sample).
- Nino3.4 SD 1950-2014 +0.035 ± 0.066 K. Share of variance at 2-3 years 0.735 (rc3 0.663, E3SMv3 0.516): further from E3SMv3; not tested.
Reading: better future warming rate, same historical deficit, no better ENSO. ENSO comes first and rc4 failed the held-out hindcast test, so rc3 stays the release. Raw output of the 25 runs is kept for now.
