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
| C13 excess deep heat uptake | 1970-2014 full 0.41-0.43 vs 0.36 W m-2; upper 2000 m matched | tier-2 OHU W m-2 by band, 1990 start (E3SM) | 0-700 0.44 (0.39); 700-2000 0.12 (0.10); >2000 0.04 (0.00); ratio 1.21 | 0.41; 0.11; 0.02; ratio 1.10 | yes (smaller); R2 1970-2014 pending (57-diag-roll) |
| C14 Sept ice loss delayed | 1979-2014 -0.24 vs -0.92..-0.96 Mkm2/dec | R2 runs (pending) | pending | pending | - |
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
| C15 annual variability deficit | GMST 0.78-0.85 of E3SM | ENS-based (pending -po runs, C8 port) | pending | pending | - |
| C18 trend spread too narrow | SD ratio 0.53-0.61 | needs R1 ENS25 (Phase 3) | not run | not run | - |

## Queue for the remaining claims
- 56-diag-po-{rc3,a3e6-orc3} (running): C1 bias maps, C7 PDO, C8 calibration, B4 budget table (C10 in claims.tsv),
  E1-E9 ENSO statistics, C17 thermocline/recharge.
- 57-diag-roll-{rc3,a3e6-orc3} (queued 22:40, 8 x 124 yr each): C13 1970-2014 OHU vs coarse 0101, C14 ice 1979-2014,
  C11/C12 1950-2014 and 2015-2063 trends from one 1940 state, AMOC (C9 in the port plan), ENSO 30-yr windows.
- 56-diag-pi-* (staged, after HPSS restore): piControl drift and ENSO spectra (E3, B7).
- R1 ENS25 (C18, C15 T2/T3 tiers): only for the final candidate (Phase 3, ~54 node-h per system).
