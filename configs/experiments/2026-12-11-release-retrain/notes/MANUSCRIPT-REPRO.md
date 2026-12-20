# Manuscript claims on the retrain systems

Started 2026-12-13 22:45 (autonomous block). Source: the Part 4 overview repo `/pscratch/sd/m/mahf708/e3sm-v3lr-emus`
(`manuscript/claims.tsv` C01-C36, evidence cutoff 12-08). Old values are the manuscript's (old scorer, old tiers,
pre-rc3 runs in places: see the claim's `configuration` column). New values come from this campaign's scorers and
are NOT on the same estimator unless the row says so. notes/DIAG-PORT-PLAN.md maps each figure to a port.

Systems: **rc3** = released B4e3+Se50 with ramp (re-measured here); **a3e6-orc3** = current atm candidate a3e6 with
the rc3 ocean (Se50). Candidate column is filled when a CFT/X-experiment winner exists (notes/EXPERIMENTS.md).

## Weaknesses the manuscript lists (08_discussion, tab:uses) and where the retrain stands

| claim | manuscript (old rc3 or release lineage) | N metric | rc3 (N) | a3e6-orc3 | better? |
|---|---|---|---|---|---|
| C11/C12 historical warming too weak | ENS25 T2m 1950-2014 0.122 vs 0.145-0.155 K/dec | tier-2 **SST** trend bias (eval/metrics.py `sst_p`; the manuscript claim is T2m), ens mean - own target (K/dec) by window. T2m 1990-2009, recomputed by codex 12-14: rc3 -0.141, a3e6 -0.123 | 1950-69 +0.060, 1970-89 -0.043, 1990-2009 -0.090 (1990 start) / -0.035 (0201), 2010-29 +0.069, 2040-59 -0.104 | +0.063, -0.034, -0.069 / -0.026, +0.042, -0.098 | yes, smaller bias in 6 of 7 windows (score 1.11 vs 1.60) |
| C13 excess deep heat uptake | 1970-2014 full 0.41-0.43 vs 0.36 W m-2; upper 2000 m matched | tier-2 OHU W m-2 by band, 1990 start (E3SM) | 0-700 0.44 (0.39); 700-2000 0.12 (0.10); >2000 0.04 (0.00); ratio 1.21 | 0.41; 0.11; 0.02; ratio 1.10 | yes (smaller); 1970-2014 full depth, 8 roll runs: rc3 0.427, a3e6 0.444 vs E3SM 0.360: the excess below 2000 m remains in both, see fig04 |
| C14 Sept ice loss delayed | 1979-2014 -0.24 vs -0.92..-0.96 Mkm2/dec | ENS25 `ice_Sep_trend_1979_2014` (25 members; E3SM T3 -0.960) | -0.321 (sd 0.197) | 8 roll runs only, see the ENS25 smoke table below | still far too weak (about a third of E3SM) |
| C03 spurious ice (ramp) | 7/8 -> 0/8 with ramp | tier-2 spurious-ice members > 0.1 Mkm2 (max) | 1/28 (0.129) | 0/28 (0.030) | yes |
| C16 ENSO amplitude OK, too biennial | amplitude within 6 %; 2-3 yr share 0.67 vs 0.52-0.55 | Niño3.4 SD ratio / spectral peak (E3SM) | 0.76 / 2.7 yr (5.6) | 0.61 / 2.9 yr (5.6) | **no: amplitude lower** (vs cross-member median: rc3 0.95, a3e6 0.77-0.81; notes/review/2026-12-13-enso) |
| C17 ENSO relationships | Bjerknes, thermocline, recharge within sampled range; wind-to-SSH +17 % | notes/review/2026-12-13-enso README "Thermocline, WWV, recharge" + tables/ocn_summary.md (32 -po runs, 40-yr; E3SM = 0101 target + 6 members x 2 windows + piCtl, n=16) | mu 7.20 (E3SM 6.93 [6.08, 7.82]); SST-on-SSH 20.0 (20.0 [18.8, 21.3]); wind-to-SSH 4.05 (3.60 [3.32, 4.01], +12 %); WWV lead r 0.58 at 6 mo (0.52 at 7); RO F1 0.503 (0.396 [0.36, 0.49], +27 %), F2 10.8 (13.0), period 2.69 (2.76) yr; a_net -9.6/-11.0 (0101 -9.3/-10.7) | mu 7.17; SST-on-SSH 20.1; wind-to-SSH 3.66 (+2 %); WWV r 0.51 at 6.5 mo; F1 0.434 (+10 %), F2 11.6, period 2.78; a_net -9.4/-9.6; RO noise xiT 0.87x E3SM (amplitude deficit) | a3e6 yes, all inside the E3SM range; rc3 F1 and wind-to-SSH at or above the E3SM edge |
| (fig:forcing c) Pinatubo / volcanic | (fig:forcing c) | tier-2 Pinatubo FSUTOA anomaly (E3SM) | +0.05 (+1.05) | +0.15 (+1.05) | both fail; no volcanic pathway in either |
| C24 4xCO2 forcing too large | 13.45 vs 6.5-9.0 W m-2 | co2.py ERF x4 (E3SM 6.30) | 13.98 | 17.65 | **no: worse** |
| C20 CO2 forcing ratio | 0.87 and 1.08 | co2.py ERF x1.25 (E3SM 1.84) | 1.32 | 1.44 | slightly closer |
| C26 S2D Niño3.4 skill May/Nov L4-9 | 0.749 / 0.774 (no-ramp B4e3+Se50) | score_s2d.py in-sample ACC vs HadISST | 0.729 / 0.786 | 0.748 / 0.773 | May +0.018 [-0.034, +0.069], Nov -0.013: tie |
| C28 year-2 skill | ~0.38/0.42 mean-monthly | L13-24 ACC | 0.285 / 0.414 | 0.311 / 0.374 | tie |
| C10 global budget 1985-2014 | ASR 239.47 vs 239.27; net TOA 0.43 vs 0.35; P 3.00 vs 2.99 | eval/diag/out/budget/summary.md (E3SM 0101; LE25 net TOA 0.323 [0.262, 0.392]) | net TOA 0.392; ASR 239.43 (239.23); P 2.996 | net TOA 0.255; ASR 239.82; P 2.998 | net TOA: a3e6 closer to 0101 (0.294) and inside LE; ASR +0.6 W m-2 high |
| C16 ENSO vs LE (40-yr chunks) | - | eval/diag/out/enso/e1.md, 1950/1990/0201 starts, member median SD (LE 1.20 [0.87, 1.52]; piControl 1.17) | 1.15 / 1.17 / 1.21 | 0.98 / 0.95 / 0.98 | rc3 at the LE median; a3e6 ~20 % low but inside the LE range |
| C15 annual variability deficit | GMST 0.78-0.85 of E3SM | ENS25 own-forced GMST s.d. 1970-2014, variability_le-rc3.md | 0.79 [0.75, 0.84] of T3 (old 0.78); 0.87 of T2 (old 0.85) | 1950-1989 smoke only: 0.61 of T3 | reproduces: same deficit |
| C18 trend spread too narrow | SD ratio 0.53-0.61 | ENS25 T2m trend 1950-2014, SD ratio to T3 (same estimator: old 0.554) | 0.481 (T1 0.35, T2 0.45); 1979-2014 0.87 | not run (25-member runs exist for rc3 and abD2e4 only) | no: still too narrow |

## Queue for the remaining claims
- 56-diag-po-{rc3,a3e6-orc3} (running): C1 bias maps, C7 PDO, C8 calibration, B4 budget table (C10 in claims.tsv),
  E1-E9 ENSO statistics, C17 thermocline/recharge.
- 57-diag-roll-{rc3,a3e6-orc3} (queued 22:40, 8 x 124 yr each): C13 1970-2014 OHU vs coarse 0101, C14 ice 1979-2014,
  C11/C12 1950-2014 and 2015-2063 trends from one 1940 state, AMOC (C9 in the port plan), ENSO 30-yr windows.
- 56-diag-pi-* (staged, after HPSS restore): piControl drift and ENSO spectra (E3, B7).
- R1 ENS25 (C18, C15 T2/T3 tiers): only for the final candidate (Phase 3, ~54 node-h per system).

## Manuscript figure port (12-14 23:00 onward; eval/diag/manuscript -> eval/diag/out/manuscript)

READMEs: `eval/diag/out/manuscript/README-figs-2-4-7.md` and `README-figs-3-5-6.md`. Status and numbers:

| fig | manuscript (old) | rc3 (N) | a3e6-orc3 (N) | candidates | status |
|---|---|---|---|---|---|
| fig07: Niño3.4 ACC, leads 4-9, May / Nov (n = 36) | 0.749 / 0.774 (no-ramp); E3SM 0.820 / 0.725; XRO-cv 0.759 / 0.750 | 0.729 / 0.786 | 0.748 / 0.773 (May minus E3SM -0.072 [-0.205, -0.012]) | abD2e2 0.748 / 0.760; abD2e4 0.761 / 0.770 (May d vs rc3 +0.030 [-0.013,+0.100], Nov -0.018 [-0.047,+0.009]); abS2e4 0.759 / 0.739 (May +0.028, Nov -0.047 [-0.095,-0.019]: significantly below rc3); abS4e2 0.755 / 0.755 (May +0.025 [-0.002,+0.078], Nov -0.033 [-0.119,+0.002]: n.s., borderline; PDO May +0.071 [+0.026,+0.115] better); axS1e4 0.745 / 0.764 (May +0.014 [-0.008,+0.049], Nov -0.025 [-0.092,+0.010]: n.s.) | final |
| fig07: year-2 (leads 13-24) May / Nov | 0.379 / 0.423 | 0.285 / 0.414 | 0.311 / 0.374 | abD2e2 0.307 / 0.234 (Nov ACC negative at leads 22-24); abD2e4 0.314 / 0.343; abS2e4 0.360 / 0.383; abS4e2 0.305 / 0.314; axS1e4 0.333 / 0.416 | final |
| fig04: 1970-2014 OHU, 0-700 / 0-2000 / full depth (W m-2) | no-ramp 25: 0.286 / 0.367 / 0.427; ramp 8: 0.293 / 0.373 / 0.411; 0101: 0.299 / 0.367 / 0.360 | 0.276 / 0.357 / 0.427 (full-depth ratio to 0101 1.19; member range 0.341-0.523) | 0.288 / 0.379 / 0.444 (ratio 1.23) | - | FINAL (cache path; 0101 recomputed = manuscript exactly: 0.299 / 0.367 / 0.360). The manuscript conclusion reproduces: upper 2000 m matched, excess below 2000 m |
| fig05: AIMIP land trend 1990-2029, transient / held (share kept) | B4e3 0.404 / 0.244 (0.60); E3SM 0.412 | arc3 0.407 / 0.256 (0.63) | 0.391 / 0.215 (0.55) | bD2e4 0.402 / 0.247 (0.61); bS2e4 0.411 / 0.251 (0.61) | done |
| fig05: fast-response ratio [90 %] | 3.11 [1.88, 8.06] | 3.31 [2.00, 8.65] | 3.48 [2.10, 9.04] | bD2e4 3.15 [1.91, 8.16]; bS2e4 3.14 [1.90, 8.16] | done (ratio is descriptive; see the manuscript review) |
| fig06a / fig03: variability, 25 members, 1970-2014 (EMU/T3 own-forced: GMST / ocean / land / Niño3.4) | 0.78 / 0.72 / 0.91 / 0.90 | 0.79 / 0.72 / 0.95 / 0.84 | smoke only (8 x 1950-1989, 1960-1989): 0.61 / 0.63 / 0.78 / 0.72 | abD2e4: variability_le-abD2e4-orc3.md | rc3 FINAL (12-16); Niño3.4 is lower than in the manuscript |
| fig02: RMSE ratio vs obs, 14 fields (SST, PRECT, TREFHT, PSL shown) | SST 1.021, PRECT 1.020, TREFHT 1.008, PSL 1.061 | 8 roll runs: 1.034, 1.034, 1.012, 1.077; 2 -po runs: 1.014, 1.022, 0.999, 1.099 | 8 roll runs: 1.054, 1.059, 1.027, 1.092 | - | done (12-14), fig02_mean_climate.tsv |

Port checks: T3 (le_series.npz) reproduces the snapshot score.json exactly. The old no-ramp caches m9-m25 reproduce the per-member values exactly. arc3 AIMIP reproduces B4e3 within seed noise.

### ENS25 metrics from the 8 uninterrupted 1940-2064 runs (SMOKE: 8 members from 1940, not the 25 x 1950 design; 12-15 00:40)

Scorer: eval/diag/manuscript/ens25.py, outputs in eval/diag/out/manuscript/ens25/SMOKE-roll-*/compare_old.md. T3 recomputed equals the snapshot.

| metric | manuscript rc3 ENS25 (25) | rc3 retrain roll (8) | a3e6-orc3 roll (8) | E3SM T1 / T2 / T3 |
|---|---|---|---|---|
| T2m trend 1950-2014 (K/dec) | 0.122 (sd 0.010) | 0.126 (0.011) | 0.125 (0.008) | 0.145 / 0.151 / 0.155 (0.018) |
| T2m trend 1979-2014 | 0.163 | 0.175 | 0.170 | 0.242 / 0.237 / 0.257 |
| T2m trend 2015-2063 | 0.369 | 0.342 | 0.355 | 0.335 (0101) / 0.328 |
| SST trend 1950-2014 | 0.067 | 0.072 | 0.069 | 0.099 / 0.089 / 0.094 |
| Sept NH ice area 1981-2010 (1e6 km2) | 4.31 | 4.21 | - | 3.42 / 3.57 / 3.65 |
| Sept ice trend 1979-2014 (1e6 km2/dec) | -0.24 | -0.33 | -0.27 | -0.94 / -0.92 / -0.96 |
| Sept ice trend 2015-2063 | -0.73 | -0.52 | -0.58 | -0.37 / -0.39 |
| Niño3.4 SD 1950-2014 (K) | 1.30 | 1.30 | see md | 1.33 / 1.23 / 1.29 |
| 2-3 yr share of Niño3.4 2-7 yr power | 0.67 | 0.64 | see md | 0.55 / 0.52 / 0.52 |

Reading: the retrain rc3 run reproduces every manuscript ENS25 headline within member noise, so the deficits are properties of the
weights, not of the old code or scorer. a3e6-orc3 does NOT fix the 1950-2014 warming deficit (0.125 vs 0.155) or the September
ice-loss deficit. Its smaller tier-2 trend bias (score 1.11 vs 1.60) is window-specific, not a fix for the multidecadal trend.

## fig05 R_fast check (12-15 06:00; eval/diag/manuscript/fig05_fast_ts.py -> eval/diag/out/manuscript/fig05_fast_ts.*)
- ACE's only anthropogenic input is global_mean_co2, so AIMIP [hist - held] is the response to a proxy of ALL anthropogenic forcing; the published denominator is E3SM v3 piClim-histGHG (GHG only, 1 member).
- v3 histGHG fast land trend is robust to the window (1960-2024 +0.049 +- 0.008; 1990-2024 +0.048 +- 0.021) -> more histGHG members would mainly shrink the CI.
- E3SM-2-0 RFMIP (NERSC CMIP6 mirror, 3 members, to 2014): piClim-histall fast land trend +0.066-0.068 K/dec (1960/1970-2014, volcanic years dropped); 1990-2014 +0.112 is inflated by Pinatubo. histall - histaer +0.051-0.052 (consistent with v3 GHG +0.04-0.05).
- R_fast vs all-forcing (~0.067): arc3 ~2.4, a3e6 ~2.5, abD2e4/abS2e4 ~2.3 (W35 numerators 0.159/0.167/0.151/0.151) instead of 3.1-3.5 vs GHG-only. Excess fast response stays (>2) but is ~1/3 smaller. Caveats: E3SM-2-0 != v3; numerator window 1990-2024 vs denominator 1960/1970-2014; 2 ACE seeds.

### fig05 R_fast with E3SM v3's own fixed-SST runs (12-15 07:30; eval/diag/manuscript/fig05_fast_ts_v3.py -> fig05_fast_ts_v3.*)
- Source: v3.LR.piClim-histall/histGHG x3 (0101/0151/0201) + histaer_0201 (Wuyin Lin, HPSS /home/projects/e3sm/www/CoupledSystem/E3SMv3/LR; TREFHT streamed 12-15, xfer 63247804). histaer 0101/0151 have no post files.
- Land fast trend 1990-2024 (K/dec, 3-mem mean): histGHG +0.060 (members 0.048/0.079/0.054; the published single member 0101 is the lowest), histall +0.101 (0.096/0.102/0.105), histaer +0.000. Volcanic years dropped: GHG +0.062, ALL +0.090. Over 1960/1970-2024 (volcanic dropped) ALL +0.057 ~ GHG +0.049-0.051: the extra all-forcing warming is a post-1990 feature (Pinatubo recovery + O3/LU/solar residual +0.02-0.04).
- R_fast (ACE W35 numerator arc3 0.159, a3e6 0.167, abD2e4/abS2e4 0.151): vs GHG 3-mem 2.5-2.8 (published, 1 member: 3.1-3.5); vs ALL 1990-2024 1.5-1.65; vs ALL volcanic-dropped 1.7-1.9. Matching window and forcing set -> the emulator's fast land response is ~1.5-1.9x E3SM, not ~3x. Manuscript SI R_fast text needs the comparator stated (GHG-only) or switching to all-forcing.

- 12-16 01:30: candidate abS4e2-orc3 (Se50 CFT, on recipe apart from the a3e6 member exception) tier-2 score 0.94, Nino3.4 std 0.75, damping 2.01, OHU ratio 0.99 (eval/results/score-tier2-abS4e2-abS1e2.md); S2D/AIMIP pending.
- 12-16 02:30 ENS25 (fig03 / fig06b / SI le_nino34) REPRODUCED with real 25 x 1950-2063 runs (eval/diag/out/manuscript/ens25/le-*/summary.txt). rc3 new vs old snapshot: Nino3.4 SD 1950-2014 1.28 vs 1.30 (E3SM 1.29); spectral peak 2.6 vs 2.8 yr; T2m trend 1950-2014 0.125 vs 0.122 K/dec (E3SM 0.155), 1979-2014 0.169 vs 0.163 (0.257); SST 1979-2014 0.103 vs 0.098 (0.160); Sep ice trend 1979-2014 -0.32 vs -0.24 (-0.96); resid SD T2m 1950-1989 0.074 vs 0.071 (0.116). abD2e4: Nino3.4 SD 1.20, peak 2.4 yr, T2m trend 1950-2014 0.124, 1979-2014 0.169, Sep ice -0.28. Raw le outputs deleted after collect (caches eval/diag/cache/le-*.npz kept).
- 12-16 05:05 AIMIP held share (fig05 physics): abS4e2 0.57 (arc3 0.63, a3e6 0.55, bD2e4/bS2e4 0.61); fig05_physics redrawn with abS4e2.
- 12-17 13:15 Fig 5c (piClim-style hist - held, arc3, 2 seeds) start-year check: 1940f start (fill_nans, mirror inputs) vs 1945f. Land trend 1990-2024 +0.151 vs +0.149 K/dec (ratio vs E3SM histall 1.50 vs 1.48; vs histGHG 2.50 vs 2.47); 1960-2024 +0.125 vs +0.115 (2.05 vs 1.88); N trend 1990-2024 +0.439 vs +0.413 W/m2/dec. The 1990-2024 and 1960-2024 numbers are robust to the start year. The 10-yr windows are seed noise (2005-2014 land trend +0.272 vs +0.073; 1950-1978 +0.040 vs +0.057), so the manuscript should not quote them. 1850f pending (~16:15). eval/diag/out/manuscript/fig05_pichist.{md,png,json}.
- 12-17 17:16 Fig 5c 1850f start (held = piControl CO2, so it is the like-for-like baseline for E3SM piClim minus control; runs end 1978, so only the 1950-1978 window): land trend +0.075 K/dec (1945f +0.057, 1940f +0.040; E3SM histall +0.038, histGHG +0.056); land mean +0.248 K (1945f/1940f +0.07 because their baseline is held at 1940s CO2; E3SM histall +0.185 -> ratio 1.34); N mean +0.715 W/m2 (E3SM histall +0.442, histGHG +0.932); N trend +0.104 (histall +0.098). The 1990-2024 / 1960-2024 numbers come from the 1945f/1940f starts only (robust, above).

- 12-17 23:25 fig05 AIMIP for axS1e4 (zero-exception candidate): transient/held 0.384/0.241 (share kept 0.63; arc3 0.63), T_0 ratio 1.00, R_fast 2.43 [1.45, 6.38] (arc3 3.31), A2 ratio 1.02. fig05_physics redrawn with arc3/a3e6/abD2e4/abS4e2/axS1e4.

- 12-18 09:21 rc4 (axS1e4) CO2 battery complete (eval/results/co2-axS1e4.md), rc4 vs rc3 (E3SM), W m-2, 2 seeds:
  - C24 4xCO2 ERF **17.11 +- 0.03 vs 13.98 (6.30): WORSE than rc3**, claim direction unchanged (far outside 6.5-9.0). a3e6 17.65.
  - C20 x1.25 ERF 1.28 vs 1.32 (1.84); x1.5 2.60 vs 2.74 (3.15); x2 5.45 vs 5.40; x0.5 -2.56 vs -2.52. Slightly further from E3SM at x1.25 and x1.5.
  - Fast land warming per unit ERF at x1.25 0.406 vs 0.353 K per W m-2 (0.144): larger shortcut than rc3. Day 1-3 land response to 4xCO2 0.365 vs 0.113 K per 100 ppm.
  - Not part of the promotion rule, and x4 is far outside the training CO2 range, but it must be stated with rc4.
- 12-18 09:30 C20 in the manuscript's own terms (ratio to E3SM piClim-histGHG, all GHG): ERF at 426 ppm 0.83 rc4 vs 0.87 rc3; 355-to-426 increment 1.01 vs 1.09; fast land response at 426 ppm 2.35x vs 2.24x. C24: the E3SM 6.30 is an estimate (2 x Gregory F2x), not a fixed-SST ERF.
- 12-18 09:30 +4K damping (not a numbered claim): rc4 1.95 [1.92, 1.97], rc3 1.56 [1.53, 1.58], E3SM 1.93. Any text that calls the +4K damping too weak does not hold for rc4.

## Comparison periods for the manuscript (user decision, 12-18 evening; fixed BEFORE recomputing)
- Historical: 1979-2014 for every result where possible, with or without observations. Future: 2015-2063.
- Exceptions and caveats (or parentheticals) only where something needs stressing, always stated: hindcast start years, extremes (runs cover
  1980-2010), observational records shorter than the window (models cut to the same years), the training cutoff 2039.
- SI table: main metrics repeated over 1950-2014. Main text keeps one sentence on trend spread (0.55 of T3 over 1950-2014, 0.92 over 1979-2014).
- Known effects stated in advance: warming deficit looks larger (0.63 of T3 against 0.79), trend spread looks better; El Chichon and Pinatubo
  fall inside the window and rc3 has no volcanic input. Land fast-response ratio was 1.5 over 1990-2024 and 1.9-2.1 over 1960-2024.
- All numbers switch to rc3 (ramp on). Windows are not to be changed after seeing results.

## Manuscript switched to rc3 and the common periods (12-18, 19:15-19:30)
- rc3 here is byte-identical to the released bundle (md5 of atmosphere.tar and ocean.tar equal notes/provenance/B4e3+Se50.yaml of the first
  campaign). le-rc3 (25) is therefore a second independent sample of the same weights, not a retrained model: T2m trend 1979-2014 0.169 vs 0.163.
- Figure 2, 1979-2014 (tools/fig02_period.sbatch, MS_WIN in fig02_mean_climate.py; 8 rc3 members): RMSE ratios 0.990-1.079; SST 1.024,
  PRECT 1.030, TREFHT 1.020, PSL 1.079. Map difference rc3 (25) minus 0101 (map_rmse.py): SST 0.219 K, precipitation 0.205 mm/d, T2m 0.237 K.
- Figure 3 series (fig03_series.py). Sea ice: the LE archive counts all sea cells, rc3 only the ocean emulator's cells. Measured in five E3SM
  members: +0.06 (Sep) and +0.55 (Mar) million km2 in area. So ice is now compared with T2 and 0101 on the common cells, not with the LE:
  1979-2014 mean Sep 4.15 vs T2 3.53, Mar 15.22 vs 14.96; Sep trend -0.32 vs -0.93; 2015-2063 -0.73 vs -0.40. On the common cells March ice in
  rc3 is slightly high; against the LE it had looked slightly low.
- T2 trends (t2_periods.py) reproduce the published 0.237 / 0.151 / 0.328.
- rc3 hindcasts (leads 4-9, rc3 minus E3SM): May -0.089 [-0.247, -0.010], Nov +0.065 [+0.010, +0.150]: both intervals exclude zero.
- Still no-ramp in the text, labelled so: Nino3.4 RMSE, 12-month-mean second-year skill, subpolar Atlantic, direct drift comparison, ENSO
  process diagnostics. Still to do: ECS/TCR/Cess section, Figure 5 on 1979-2014.
- 19:40: the remaining Nino3.4 hindcast numbers now exist for rc3 (eval/diag/manuscript/s2d_extra_scores.py; the no-ramp set and E3SM
  reproduce all six published values). RMSE leads 4-9, cross-validated, May 0.937 K (no-ramp 0.909, E3SM 0.789, XRO 0.689), Nov 0.496 (0.500,
  0.635). Second-year ACC of 12-month means, May / Nov: rc3 0.24 / 0.59, no-ramp 0.36 / 0.64, E3SM 0.49 / 0.61. Drift May lead 6: rc3 +1.10,
  E3SM -2.45 K (scorecard_shock.tsv, 38 starts). Still no-ramp: subpolar Atlantic, rank histograms, ENSO process diagnostics.
- Restart test PASS (tools/split_check.py): segments a and b of splittest-ctl equal the unsplit pi-rc3-m5 exactly in five fields, so the ECS/TCR
  runs may be split. First halves released to suite-hold 19:28.
- Context for ECS: CMIP6 mean (s.d.) ECS 3.78 (1.06) K, 2xCO2 ERF 3.52 (0.39) W m-2, net feedback -1.02 (0.35) W m-2 K-1
  (github.com/mzelinka/cmip56_forcing_feedback_ecs v2.2, CMIP6_ECS_ERF_fbks.txt; updates Zelinka et al. 2020).

## piClim-histall annual series and a sea-ice mismatch (2026-12-18)
- `eval/diag/manuscript/pichist_series.py` (+ `pichist_series_plot.py`) -> `eval/diag/out/manuscript/pichist_series.{csv,json,png}`: annual ERF, land T2m and global T2m for E3SM v3 histall/histGHG (3 runs each, 1850-2024) and rc3's atmosphere with CO2 only, on one preindustrial baseline.
- The E3SM piClim-histall runs do not share piClim-control's polar surface. In 1850-54 the ocean T2m anomaly is 0.00 K in the tropics but about +5.0 K north of 60N and +1.5 K south of 60S in all three runs; histGHG (3 runs) and histaer_0201 show no such offset. The pattern points to different prescribed sea ice (inferred from T2m, ice fields not checked).
- Effect: 1850-79 histall minus control is already +0.25 K global, +0.14 K land, +0.14 W m-2. LEVELS (mean ERF, mean land warming) against histall are therefore biased. Trends are much less exposed, since the offset is nearly constant. Land 60S-60N is almost clean (+0.02 K, histall_0101, 1850-54).

## rc3 preindustrial steadiness (2026-12-18)
- `eval/diag/pi_steady.py` -> `eval/results/pi-steady-rc3.json`; `eval/diag/pi_vs_wu.py` (RMS bias). Six runs (4 x 40 yr, 2 x 70 yr), 1850 forcing, E3SM piControl 0500-0570 as the reference.
- Public Wu et al. 2026 preindustrial package (allenai/SamudrACE-E3SMv3) downloaded to /pscratch/sd/m/mahf708/wu2026-samudrace-pi/pkg. Loading it needs unrestricted unpickling, approved by the user 12-18; see the last section for the runs.

## 12-18 evening: Figure 5 control, hindcast ranks, Wu et al. preindustrial runs

**Figure 5 control (supersedes the "probably" above).** piClim-histall and the older piClim control start sea ice from the model default
(`config_initial_condition_type = cice_default`); piClim-control-iceini and histGHG start it from a piControl restart. Checked in the HPSS copies of
`mpassi_in` and `streams.seaice`. Prescribed ice area is identical. Old minus current control: +0.11 W/m2, +0.13 K land, +0.24 K global, +5.0 K Arctic
Ocean. Against the old control histall starts at 0.03 W/m2, 0.01 K land, 0.00 K global (1850-79). histall ERF 1995-2014 is then 1.55 W/m2, not 1.66.
Control copy: `eval/ref/piclim-control-default-ice` (untracked). Series, intervals: `eval/diag/manuscript/pichist_series.py`, then `pichist_stats.py`.
1979-2014, rc3 CO2-only / histall: ERF trend ratio 0.96 [0.76, 1.24] (1.23 [0.99, 1.57] without 1982-84 and 1991-94), mean ERF 1.65 / 1.22 W/m2,
mean land warming 0.49 / 0.18 K, land trend ratio 1.35 [1.00, 1.91] (1950-2014: 2.0 [1.6, 2.7]).

**Hindcasts were not rerun.** The rc3 monthly output, with all ocean temperature levels, is still in `eval/s2d/runs/rc3`. Subpolar 300-m skill was already
in the rc3 scorecard (raw, leads 13-24, 39 starts: May 0.10, Nov 0.12; E3SM 0.75, 0.68; persistence 0.74, 0.75). `eval/s2d/ranks_persistence.py`:
E3SMv3 members in the two outer ranks of the rc3 ensemble, leads 3-12: May 0.34 [0.31, 0.39], Nov 0.40 [0.36, 0.42]; 0.18 if interchangeable.

**Wu et al. preindustrial runs (approved 12-18).** `eval/make_wu_pi.py` writes `eval/configs/wu-pi/pi-wu-m{1..6}.yaml`: their coupled checkpoint, forcing and
correctors as shipped, our start years, lengths and seeds. Their grid masks equal the CFS piControl copy, not the pm-trintbilin copy used for rc3, so
starting states come from CFS. The builder first reproduces their published 0425 state (ocean exact, atmosphere to rounding, TS to 0.13 K at worst). Runs carry
label year 0425 onwards; true year = label + start - 425. They have no target data, so compare with E3SM on each model's own regridding.

## 12-18 late evening: ENSO process relationships, teleconnections, Figure S1 (section 4.2, Text S6)

Scripts (all read-only on the runs; reductions cached in eval/diag/cache/{pi-enso,hist-enso}; about 5 min on one CPU node):
- eval/diag/manuscript/w3_common.py: unchanged copy of the 11-30 W3 module (box and Z20 definitions).
- eval/diag/manuscript/pi_enso_process.py [--reduce] -> eval/results/pi-enso-process-rc3.json. Six pi-rc3 runs against
  E3SM piControl 0500-0569 in independent 35-year windows.
- eval/diag/manuscript/hist_enso_process.py [--reduce] -> eval/results/hist-enso-process-rc3.json. roll-rc3-m1..m8 against
  five E3SM members with ocean output to 2014 (process slopes) and the 25-member LE (teleconnections).
- eval/s2d/nino34_windows.py -> eval/results/s2d-rc3-nino34-windows.json (Figure S1; reproduces the archived E3SM row exactly).

Results that change earlier statements:
- Wind to sea-surface height: rc3/E3SM 1.14 [1.08, 1.19] over 1979-2014 (was +17%); 1.09 after removing the regridding
  effect measured on 0101 (native against emulator grid, 5%); piControl on one grid 1.03 [0.94, 1.15].
- "Weaker recharge-oscillator damping of SST" (December, no-ramp, different fit) is NOT reproduced: 1.20 [1.00, 1.44].
- The old precipitation teleconnection error of "1.8 times sampling" used overlapping E3SM 40-year blocks as the sampling
  error, which is too small. With independent 35-year windows it is 1.57.
- Land temperature teleconnection is too weak: amplitude 0.90 [0.78, 1.01] DJF, 0.83 [0.66, 0.90] JJA (1979-2014);
  piControl 0.67 (all months, one 70-year reference). Tropical precipitation is right: 1.02 [0.99, 1.04] DJF, r 0.98.
- LE member 0201 has no precipitation before 1996 in the W3 cache and is left out for precipitation.
- `eval/diag/manuscript/enso_band_share.py` -> `eval/results/enso-band-share-rc3.json`: share of 2-7-year power at 2-3 years, reproducing the
  published LE values (0.38, 0.52). piControl: rc3 0.675 [0.57, 0.78], E3SM 0.655 (two windows only). The excess is seen in the historical runs.
- `eval/diag/pi_compare.py [--reduce]`: drift, means and variability for pi-rc3, pi-wu and E3SM with one code; tested on rc3 and E3SM, the pi-wu
  runs are picked up once they carry DONE.
- `eval/s2d/emulation_skill.py` -> `eval/results/s2d-rc3-emulation-skill.json`: rc3 hindcasts verified against single E3SM hindcast members, with the
  other E3SM members as the upper limit. Nino3.4 leads 4-9: May 0.73 / 0.84, Nov 0.59 / 0.72; leads 13-24: May 0.19 / 0.65, Nov 0.35 / 0.57.
- `eval/results/pi-compare.json`: rc3 and E3SM preindustrial drift now quoted in section 4.4 (the no-ramp drift sentence is gone).

## 12-18 night: all E3SM runs instead of 0101 alone
Six E3SM runs have the emulator's grid and ocean layers: training 0101, 0201 (to 2055) and held-out 0051c, 0151c, 0251c, 0301c. Scripts in `eval/diag/manuscript/`,
output in `eval/diag/out/manuscript/`. Every script first reproduces the earlier 0101 numbers.
- `ohc_members.py` -> `ohu_members.json` (Figure 4). 1979-2014, rc3 / six runs: 0-2000 m 0.400 / 0.380 (0.31-0.41), full depth 0.472 / 0.370 (0.31-0.40) W/m2,
  ratio 1.28 [1.19, 1.39]; held-out only 1.31; 1950-2014 1.36 [1.20, 1.61]; 2015-2063 (five runs) 1.15 [1.10, 1.20], and 1.08 [1.04, 1.13] for 0-2000 m.
- `e3sm_monthly.py` (6 nodes, 4 min) writes monthly means like fme's target files; then `e3sm_members.py` -> `e3sm_members_1979-2014.json` (maps, budget) and
  `tools/fig02_members.sbatch` -> `fig02_members_1979-2014.json` (Figure 2). RMSE ratios to the six-run mean climatology 1.01-1.06 (were 0.99-1.08 to 0101);
  the rc3 mean is above every single E3SM run in 11 of 14 fields. Map RMS difference SST 0.21 K (one E3SM run against the other five: 0.12), precipitation 0.20 (0.10) mm/day.
- `sst_members.py` -> `five_runs.json`: the four held-out runs and 0101. 2015-2063 T2m trend 0.329 (0.299-0.354), SST 0.233 (0.213-0.247) K/decade.
  January 1950 is left out of the 0101 check, because the cached run starts on 6 January.

## 12-18 late: all six E3SM runs, labelled in-sample and out-of-sample
In-sample = used to train both components (0101, 0201); out-of-sample = withheld (0051c, 0151c, 0251c, 0301c). The manuscript no longer uses T1/T2/T3.
- `six_runs.py` -> `six_runs.json` replaces `five_runs.json` in the manuscript (Figures 3 and 6, Table S3): T2m, SST, sea ice and heat uptake for each run and by group.
  It reproduces the heat uptake of `ohu_members.json`. Ice area agrees with the ocean-component ice to 0.08 million km2 (0101 exactly).
- 0201 ends in March 2056, so 2015-2063 has five runs. Over 2015-2055 all six count: T2m trend rc3 0.386, six runs 0.352 (0201 alone 0.413), ratio 1.10 [1.01, 1.19].
  The "too fast after 2014" result is therefore weaker than with five runs (1.15 [1.09, 1.22]).
- 1979-2014, rc3 / in-sample / out-of-sample: T2m trend 0.169 / 0.251 / 0.237 K/decade; full-depth heat uptake 0.472 / 0.389 / 0.360 W/m2; September ice trend -0.32 / -0.94 / -0.93.
- `e3sm_members.py` also gives the map difference to the in-sample mean (SST 0.20 K, out-of-sample 0.22 K).

## 12-18 23:05: performance section, stratospheric-water test, Figure 1
- "Computational Performance" is now built around inference within E3SM. codex and agy were asked separately and read the author's note the same way. The standalone rates
  (336 simulated years per day, 0.70 s per simulated day) are given as the baseline and upper limit. The released model has not been timed inside E3SM, and the text says so and
  keeps a TODO: simulated years per day, node-hours, split among networks, land, coupler and output. Timings of other weights in the emulator-coupling work are not quoted.
- The sentence on varying CO2 and stratospheric water separately now has its design in SI Text S8 (evidence/runs/deep/w6-co2/REPORT.txt, same atmosphere weights as rc3):
  CO2 alone gives 91% of the combined land warming and 97% of the global warming. New audit check.
- Figure 1: one five-day coupling cycle. Audit 610/610.
- `sensitivity()` in make_overview_figures.py draws the four-panel figure that will replace Figure 8. It reads `suite-cpl.json` (series written by eval/suite_cpl.py) and is not called
  until the coupled CO2 runs are scored. Its layout was checked with made-up numbers in scratch only.

## 12-19 02:09: new Section 5.4 and Figure 8 (climate sensitivity, 1%/yr, +4 K, forcing)
- In the manuscript (uncommitted there): section, Figure 8 (fig08_sensitivity), Table S5, Text S10, Table 1 row, abstract, key point 2, plain language summary, Discussion.
- Sources: suite-cpl.json, x4-parts.json, cess.json, suite-pi.json, piClim runs. The old Figure 8 files (fig08_offpath) are no longer used by the text but still in the repository.
- codex and agy reviewed the draft and then the final text. After the second review: no claim about errors inside the training range, "16% higher" instead of "broadly similar", the shortwave/longwave
  cancellation no longer given as a reason for the sensitivity, the missing E3SMv3 2x reference stated, the base years of the +4 K pair stated.

## 12-19: preindustrial runs of the Wu et al. emulator, results and a check

`eval/results/pi-compare.json` (six runs each, same years and lengths). Global SST: 70-year trends -0.02±0.05 and +0.07±0.07 K per century (rc3 0.02±0.07, 0.03±0.06; E3SM -0.03±0.15).
Ocean heat +0.006 to +0.059 W m-2 (rc3 0.031 to 0.067, E3SM -0.019±0.037). Niño3.4 SD 0.99 K (0.79-1.16), rc3 1.27 (1.12-1.47), E3SM 1.20.
Sea ice: in m1, m4, m6 September Arctic ice grows by 4.2, 5.0, 3.9 million km2 per century while March Antarctic ice shrinks; m2, m3, m5 stay steady. m5 and m6 share a starting state and differ
only in the seed. Their paper reports no sea-ice time series. The drifting runs also have the lower Niño3.4 SD (0.79-1.00 against 1.07-1.16). Nothing goes into the manuscript before this is checked.
Check (written before the runs): pi-wupub-m1..4, 40 years from the three published starting states (the first one twice, seeds 611-614), everything else as shipped. If at least one shows the same change
(September Arctic trend above +3 million km2 per century, interval excluding zero), our starting states are not needed for it. If none does (chance 1 in 16 at a rate of one half), they are suspect.

**Result (12-19 06:08): none of the four.** September Arctic trends from the published starting states: -2.4±5.3, -2.9±3.2, -2.0±5.1, -1.0±3.8 million km2 per century. By the rule our starting states are suspect, and the
comparison stays out of the manuscript. Entries `wupub-m1..4` in `eval/results/pi-compare.json`.
- The wide intervals come from an excursion, not from a steady trend: in all four the 5-year mean area rises from 5.4-5.9 to 6.8-7.2 within 10-20 years and is back at 5.5-6.0 in the last 5 years. The drifting runs from
  our states (m1, m4, m6) rise in the same way and do not come back (7.5-8.0 in the last 5 years). rc3 (m1, m5, m6) stays within 4.9-5.7 and E3SM within 5.0-5.7 (looked at after the result, so exploratory).
- Our states alone do not explain it: m5 and m6 share one and only m6 drifts. And 3 of 6 against 0 of 4 is weak evidence (Fisher exact p = 0.2). Nothing is claimed about the cause.
- From the published states global SST trends are -0.20 to -0.03 K per century over 40 years (all but one interval include zero) and Nino3.4 SD is 0.88-1.16 K, mean 1.0, so the lower amplitude than in rc3 does not need our states.
- If the comparison is wanted after all, the fair basis is the four runs from the published states, not ours. That is a new choice made after seeing the data and is left to the user.
- **12-19 09:30: the user decided to leave the comparison out.** Closed.

## Rule for the transient climate response, written 12-19 06:19 before any output after year 70 was scored

Runs: four 1%-per-year runs and their four controls, 140 years in 35-year pieces (31-suite-long4-*), pieces a-c give years 1-105. Reviewed by codex and agy.

1. The paper replaces the years 51-70 sentence with the mean over years 61-80 (the standard definition), whatever the value. The years 51-70 comparison (2.34 against 1.97 K) moves to the supporting information.
2. Restart check at years 70/71 (eval/diag/cutcheck.py, T2m): mean z over the runs within 2/sqrt(n), and no run beyond |z| = 3.5. If it fails, the old sentence stays.
3. All four members are used. A member may be missing only for a compute reason, with at least three left; an unstable run is reported, not dropped.
4. Same treatment for both models: linear fit to the control subtracted. E3SMv3 from our data is 2.37 K (one run); the published 2.33 K is explained in the supporting information.
5. Mean, member range and number of runs are given for both models. Windows are stated, since the abrupt runs keep years 51-70.
6. Years after 80 go to the supporting information, unless they show a breakdown, which the main text must then say.
7. Abstract and key points stay unless the value contradicts them. Close agreement would not be presented as evidence for the right mechanism (the intercept and damping errors compensate).

### Result, 12-19 07:36 (eval/results/suite-cpl-105yr.md, eval/results/cutcheck-cpl-abc.txt)

- Restart check at years 70/71, T2m: all 20 runs mean z -0.34 (limit 0.45), largest 2.2; the 1%-per-year runs and controls mean -0.57 (limit 0.71), largest 2.2. Passed.
- Transient climate response, years 61-80: rc3 2.93 K (2.86-2.99, four members), E3SMv3 2.37 K (one run; published 2.33).
- Years 51-70: second set 2.34 K, first set 2.34 K, E3SMv3 1.97 K.
- Noticed after seeing the data: decade means agree through year 50 (41-50: 1.44 and 1.38 K; CO2 about 467 ppm, training maximum 473) and separate afterwards (86-105: 4.46 and 3.38 K). One E3SMv3 run, no test of a threshold; agreement can come from compensating errors, as in the runs inside the training range.
- Longer fits do not change the sensitivity: 4 x CO2 4.35 K over 105 years (4.34 over 70), 2.2 x CO2 4.13 K.
- No breakdown after year 80. Manuscript updated (Section 5.4, Table 1, caption of Figure 8, Text S10), uncommitted.

## Coupled runs from 1950 inside the training CO2 range, scored 12-19 08:03 (eval/results/suite-hist.md, suite-hist-abs.json, cutcheck-hist-abc.txt)

Six members per set, 1950-2063, paired seeds; ± = standard error. No jump at either restart (30 runs, T2m mean z 0.15 and -0.38, largest 2.7).

- CO2 held at 313 ppm: global T2m changes by -0.03 ± 0.01 K from 1951-1970 to 2044-2063; with historical + SSP2-4.5 CO2 by 2.21 ± 0.02 K. All warming of rc3 comes from its CO2 input, which stands in for all anthropogenic forcing. This says nothing about the CO2 share in E3SMv3.
- Step 313 to 473 ppm, both inside the training range: 7.7 W m-2 per doubling, slope -2.04 W m-2 K-1, 3.77 K per doubling (3.68-3.85). The large intercept and damping appear inside the training range too.
- CO2 up and down: 0.75 ± 0.04 K warmer on the way down at 393 ppm, warmest 11-year mean 4.5 years after the peak. No E3SMv3 counterpart; falling CO2 is never seen in training.
- Ocean noise off / half, three members: Niño3.4 SD +0.07 ± 0.05 and +0.11 ± 0.06 K against full noise. ENSO persists without ocean noise (atmospheric noise stays on); the difference is not significant. Not used in the paper.

## 12-19 morning: Figure 2 with six runs of each model; climate sensitivity moved to the SI
- User request. Figure 2 now averages rc3 runs 1-6 of the eight started in 1940 (first six by number, not chosen by score), to match the six E3SMv3 runs; 1979-2014 for both.
  `fig02_members.py mean6`, then `one rc3-mean6 CFG 20`, then `table`. Ratios 1.006-1.057 (eight runs: 1.008-1.058; largest change under 0.004); SST 1.035, precipitation 1.037, T2m 1.026;
  above every E3SMv3 run in 11 of 14 fields, as before. No number quoted in the text changed.
- A 25-run version would need a rerun: the raw monthly files of le-rc3-m1..25 were deleted and the collected files keep annual maps of only SST, T2m, precipitation, evaporation and ice.
- The former Section 5.4 and its figure are now in Text S10 and Figure S4; the rivers figure is Figure 8. Section 5.3 keeps the main points in three paragraphs.
- Reviewed by codex and agy. Fixed from their reviews: the intercept is per doubling (the first short version left that out), Table 1 still said eight runs, two stale references
  (rivers maps in the SI, the 4 x CO2 forcing in the ClimateBench paragraph), repeated results in Text S10. Audit 734 of 734, latexdiff rebuilt, changed pages checked by eye. Uncommitted.

## 12-19 midday: citations, and claims checked against the papers (user request)
- References 19 -> 168, every key cited and present; each entry checked against a bibliographic index. Not every cited paper was read in full: the ones we could not open
  are listed in /pscratch/sd/m/mahf708/tmp-six-runs/citations/PAPERS-TO-FETCH.md (reading notes are in notes/ next to it).
- Corrected: which earlier emulator introduced what (sea ice, noise conditioning, random rollout length); 15 CMIP5 models, not 11 (Andrews et al. 2012, Table 1); "upper limit" of skill is now
  "score expected of a perfect emulator"; ClimateBench targets are necessary, not sufficient.
- New checks: (1) resampling members as well as start years, the Nino3.4 differences from E3SMv3 at leads 4-9 (HadISST) are -0.089 [-0.241, +0.002] in May and +0.065 [-0.007, +0.173] in November:
  both intervals now just include zero (years only: they did not) (eval/s2d/member_boot.py, eval/results/s2d-member-bootstrap-rc3.md). (2) 0.05 W m-2 of deep-ocean drift in the controls, blended
  air/sea temperature trends, coastal cells of the flux remapping, the IEFLX term (eval/diag/physcheck/). (3) The heat uptake excess of the ocean-only runs is the heat carried by fresh water.
- Observed MJO ratios (2.58, 2.71) are NOAA interpolated OLR (Liebmann and Smith 1996) and ERA5; now cited.
- Reviewed by codex and agy; audit 754 of 754, latexdiff rebuilt, all pages scanned for unresolved references. Uncommitted.
- For the authors to confirm: JRA55-do as the source of the ocean forcing, a source for exact restarts of E3SM, the E3SM Diagnostics version.

## 12-19 16:36: rainfall trend in the coupled and the atmosphere-only runs (user approved the sentence)
- Global precipitation trend 2015-2063: rc3 0.0163 (25 runs), E3SMv3 0.0204 mm/day per decade (0101 and the four out-of-sample runs): ratio 0.80 [0.75, 0.86], 95% bootstrap over runs
  (eval/diag/pr_trend.py, eval/results/pr-trend.json). With 0101 SST, ice and CO2 the atmosphere alone gives 0.63 (suite-fxlong).
- Wording after review by codex and agy: the atmosphere can fall short without any ocean error; missing forcings (aerosols) are named as a possible cause besides the response to CO2 and SST.
  The run does not separate the two. Main text Section 4.3, Text S10 (last paragraph), Table 1, claim C37. Audit 763 of 763, latexdiff rebuilt. Uncommitted.

## 12-19: E3SMv3 overview papers read in full (PDFs supplied by the user)
- Xie et al. 2025 and Golaz et al. 2026; reading notes in /pscratch/sd/m/mahf708/tmp-six-runs/citations/notes/xie_golaz.md.
- Error corrected: we wrote that E3SMv3 does not have a weak MJO. Xie et al. list a weak MJO among the remaining biases, though it is much better than in version 2.
  The deficit relative to E3SMv3 still belongs to the emulator (RMM variance ratio 0.69).
- Uncited claim on exact restarts of E3SM replaced by the maintenance branch that keeps the simulations bit for bit (Golaz et al., Availability Statement).
- Confirmed against the paper: ECS 3.90 K, TCR 2.33 K, all-forcing ERF 1.66 W m-2, 28 simulated years per day on 105 nodes.
- Added with citations: volcanic SO2 emissions, QBO amplitude, aerosol ERF of about -0.8 W m-2, upper-ocean warming, Arctic minimum extent trend, the available single-forcing ensembles.
- Hurrell et al. 2008 is not needed: the SST climatology of Figure 2 (HadISST_CL) is HadISST 1.1 according to its metadata, already cited as Rayner et al. 2003.
- Reviewed by codex and agy, wording narrowed in five places; audit 763 of 763, latexdiff rebuilt. Uncommitted.
- Control years 500-569: the published control ends in year 500. Ours is the rerun v3.LR.piControl.aigo.pm-trintbilin, started from year 401 and run to 571; now stated in Text S6.
- Hindcast ocean states: forcing is JRA55-do v1.5, 1958-2023 repeated (case 20251024_s2d_spinup, CaseDocs/datm_in, streams from inputdata ocn/jra55/v1.5_noleap;
  model year 353 = 1980). Now stated in Section 3.3 with Tsujino et al. 2018.
- Still open for the authors: the E3SM Diagnostics version, marked as a TODO in the main text.

## Data archive for the paper (12-19, prepared, not published)

- Manuscript committed on its local main as a048537 (user request), not pushed.
- Package: /pscratch/sd/m/mahf708/samudrace-archive/package (264 files, 514 MB); files ready to upload in .../upload (10 NetCDF, one zip, README, MANIFEST).
- Built by tools/make_archive.py, README and metadata draft in tools/archive/; run on a CPU node.
- tools/check_archive.py recomputes 11 published numbers from the NetCDF files: all match. The 11 scripted figures redraw pixel for pixel from the package.
- The extremes figure (SI) is an image only: its corrected scores were not found on scratch or CFS.
- Fixed while packing: skill scores carried the units of the first index (correlations in K or km2); the empty hindcast psl_em is left out.
- Open for the authors: host, license, creators, then the DOI for the Open Research section.
