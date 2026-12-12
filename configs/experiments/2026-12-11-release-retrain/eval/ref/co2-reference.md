# CO2-response battery: reference values

Used by `eval/co2.py` (dicts `OLD`, `E3SM`). O = `/pscratch/sd/m/mahf708/ace/configs/experiments/2026-10-30-e3sm-hist-v2026.10.0`
(old campaign, read-only); CFS = `/global/cfs/cdirs/m5451/mahf708/hist-v2026.10/runs`. Old ACE B4e3 = the release
atmosphere (rc3's atmosphere: L6 gate 0.0751/0.166 here vs 0.075/0.164 old); E66S06e9 = the old S-prod-p2-3m-resA-s6 e9.

## 1. AIMIP-style transient run, CO2 input held at 1990 (0101 SST/ice, 1990-01-06 on; land T2m K/dec)

| quantity | E3SM | old B4e3 | source |
|---|---|---|---|
| W40 (1990-2029) land trend, AIMIP mask | 0.412 | hist 0.404 | O/notes/aimip-consistency, LOG 12-08 (A1) |
| held arm keeps (held/hist, W40 land) | - | 0.60 | same |
| CO2-input share (hist-held)/hist | - | 0.40 = 0.21 radiative + 0.19 shortcut | analyze.py M1, S_X 0.075 +- 0.023 |
| RR1e2 W40 land [hist-held] (radiative-only) | - | 0.087 (0.162 - 0.075) | LOG 12-08 07:14/07:30; constant `R_RAD_RR1` |
| R_fast (W35 land [hist-held] / piClim-histGHG fast) | 1 | 3.1 [1.9, 8.1] | WR iii; E3SM piClim from CFS deep/w6-co2/e3sm |
| A2 tropical UT amplification ratio to E3SM (W40) | 1 | 1.02 [0.99, 1.06] | A2, MBB 4-yr blocks |
| K2 T_0 cooling, hist / E3SM; held | 1 | 1.02; -0.06 -> RIGHT PATHWAY | M5 |
| QBO U_0 10S-10N SD (m/s) | 4.43 | 1.10 | K3 |
| DJF jet, (hist-held)/hist: latitude J, gradient G | - | 0.88, 0.12 | M4 |
| W20 1990-2009 global T2m (co2-clock 1a) | 0.340 | hist 0.281, held 0.212 | O/runs/co2-clock/REPORT.txt |
| W20 land (LANDFRAC weights) | 0.452 | 0.365, 0.262 | same |
| W20 T_0 global | -0.474 | -0.276, +0.049 | same |

## 2. CO2 step at fixed SST (8 ICs, 1991/96/2001/06 Jan 16 + Jul 15; land T2m K per +100 ppm unless stated)

| quantity | E3SM | old B4e3 | source |
|---|---|---|---|
| x1.2 land days 1-3 | - | +0.110 +- 0.005 | O/scripts/lit1206/grad_co2_sst.py |
| x1.2 land days 8-14 / ocean days 8-14 | - | +0.405 +- 0.044 / 0.199 | same |
| SST +1 K: land / ocean, days 8-14 (K/K) | - | 0.295 +- 0.031 / 0.627 | same |
| fast land per 100 ppm (piClim x1.25, x1.5) | 0.373, 0.306 | - | e3sm_piclim.txt (w6-co2) |
| L6 gate day 1 / day 10 (x1.2, 1985-07-01) | - | 0.075 / 0.164 (E66S06e9 0.062 / 0.199) | gates |

Days 46-60 and the x2 / x4 arms are new (no old value).

## 3. ERF at fixed piControl SST/ice (10 yr, years 2-10, W m-2; land T2m K)

| arm | E3SM | old B4e3 | old E66S06e9 |
|---|---|---|---|
| x0.5 | - | -2.63 (land -0.956) | -2.73 (-0.960) |
| x1.25 (ERF355) | 1.843 (land 0.265); gate F1 1.46-2.18 | +1.33 (0.496) | +1.41 (0.496) |
| x1.5 (ERF426) | 3.149 (land 0.435, marine 0.053, LW share 0.90); gate 2.47-3.70 | +2.74 (0.978, marine 0.350) | +2.84 (0.982, 0.338) |
| x2 | Gregory F2x 3.15 | +5.35 (1.919) | +5.82 (1.830) |
| x4 | ~6.3 (2 x F2x); ClimateBench 6.5-9.0 | +13.87 (6.210); 20 yr 13.45 | +16.83 (6.503) |

Sources: CFS co2fix/probes.json, O/scripts/co2fix/retrain_score.py GATES, CFS deep/w6-co2 e3sm_piclim.txt,
O/notes evalguide. Land/ERF gate 0.124-0.190 K/(W m-2), LW share gate 0.64-1.00.

## 4. +4 K uniform SST at fixed CO2 (4 seeds, 0101 1990, 2 yr; per K of SST)

| quantity | E3SM v3 +4K | old B4e3 |
|---|---|---|
| land T2m K/K | 1.38 | 0.87 [0.86, 0.88] |
| ocean / global T2m K/K | ~1.02 / 1.12 | 0.77 / 0.80 (L/O 1.13) |
| UT amplification global / tropics | 1.24 / - | 1.41 / 1.91 |
| T_0 change (K, per K) | +0.55 | +0.29 (tropics +0.20, extratropics +0.34) |
| precip %/K | 3.69 | 2.46 [2.44, 2.49] |
| FLUT / net TOA W m-2 K-1 | 2.46 / 1.85 | 2.16 / 1.51 |
| damping W m-2 K-1 | 1.93 | 1.56 |

Sources: O/scripts/lit1206/plus4k_score.py, O/notes/lit-1206/sec-plus4k.md (E3SM v3b02 amip/amip+4K).
