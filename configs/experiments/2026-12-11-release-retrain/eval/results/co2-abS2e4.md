# CO2-response battery: abS2e4

checkpoint `/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/runs/cpl-cft-B-a3e6-Se50-s200/atm-ema4.tar`; scorer eval/co2.py; references eval/ref/co2-reference.md

| test | quantity | this | old ACE (same ckpt) | E3SM |
|---|---|---|---|---|
| aimip | W40 land T2m trend hist (K/dec) | +0.411 |  | +0.412 |
| aimip | W40 global T2m trend hist | +0.281 |  | +0.290 |
| aimip | W40 land trend kept with CO2 held (held/hist) | +0.611 |  |  |
| aimip | W40 CO2-input share of land trend | +0.389 |  |  |
| aimip | W40 land T2m [hist-held] (K/dec, +- SE) | +0.160 +- 0.012 |  |  |
| aimip | W40 glob T2m [hist-held] (K/dec, +- SE) | +0.097 +- 0.004 |  |  |
| aimip | radiative share (RR1 const / hist) [uses old RR1 radiative constant; not measured for this checkpoint] | +0.212 |  |  |
| aimip | shortcut S_X (K/dec), share [WR(ii) >= 0.20: False] [uses old RR1 radiative constant; not measured for this checkpoint] | +0.073 (0.18) |  |  |
| aimip | shortcut S_X' = [hist-held] - 0.087 x ERF355/1.33 (K/dec), share [RR1 scaled by this ckpt's ERF355; not measured] | +0.076 (0.18) |  |  |
| aimip | strat marker T_0: hist cooling / E3SM; held cooling (RIGHT PATHWAY) | 1.02; -0.045 |  | +0.351 |
| aimip | R_fast W35 land (90% CI) | 3.14 [1.90, 8.16] |  | den +0.048 K/dec |
| aimip | tropical A2 = tr(T_2)/tr(T_6), ratio to E3SM | 1.79 (ratio 1.02 [0.96, 1.04]) |  | +1.760 |
| aimip | QBO: U_0 10S-10N monthly SD (m/s) | +1.043 |  | +4.439 |
| aimip | W20 (co2-clock) glob trend hist / held | +0.272 / +0.201 |  | +0.340 |
| aimip | W20 (co2-clock) landfrac trend hist / held | +0.364 / +0.247 |  | +0.452 |
| step | co2x1.2 land day1 (K/100 ppm, n=8) | +0.055 +- 0.006 |  |  |
| step | co2x1.2 land d1_3 (K/100 ppm, n=8) | +0.131 +- 0.011 |  |  |
| step | co2x1.2 land d8_14 (K/100 ppm, n=8) | +0.513 +- 0.056 |  |  |
| step | co2x1.2 land d46_60 (K/100 ppm, n=8) | +0.819 +- 0.167 |  | +0.373 |
| step | co2x2 land day1 (K/100 ppm, n=8) | +0.130 +- 0.004 |  |  |
| step | co2x2 land d1_3 (K/100 ppm, n=8) | +0.239 +- 0.007 |  |  |
| step | co2x2 land d8_14 (K/100 ppm, n=8) | +0.661 +- 0.036 |  |  |
| step | co2x2 land d46_60 (K/100 ppm, n=8) | +0.962 +- 0.041 |  |  |
| step | co2x4 land day1 (K/100 ppm, n=8) | +0.289 +- 0.004 |  |  |
| step | co2x4 land d1_3 (K/100 ppm, n=8) | +0.483 +- 0.003 |  |  |
| step | co2x4 land d8_14 (K/100 ppm, n=8) | +1.056 +- 0.029 |  |  |
| step | co2x4 land d46_60 (K/100 ppm, n=8) | +1.374 +- 0.021 |  |  |
| step | sst1 land day1 (K/K SST, n=8) | +0.024 +- 0.003 |  |  |
| step | sst1 land d1_3 (K/K SST, n=8) | +0.059 +- 0.005 |  |  |
| step | sst1 land d8_14 (K/K SST, n=8) | +0.333 +- 0.022 |  |  |
| step | sst1 land d46_60 (K/K SST, n=8) | +0.753 +- 0.163 |  |  |
| step | co2x1.2 ocean T2m d1_3 (K/100 ppm, n=8) | +0.175 +- 0.003 |  |  |
| step | co2x1.2 ocean T2m d8_14 (K/100 ppm, n=8) | +0.307 +- 0.006 |  |  |
| step | co2x1.2 ocean T2m d46_60 (K/100 ppm, n=8) | +0.376 +- 0.025 |  |  |
| step | sst1 ocean T2m d1_3 (K/K SST, n=8) | +0.324 +- 0.002 |  |  |
| step | sst1 ocean T2m d8_14 (K/K SST, n=8) | +0.592 +- 0.004 |  |  |
| step | sst1 ocean T2m d46_60 (K/K SST, n=8) | +0.703 +- 0.031 |  |  |
| step | sst1 land adjustment fraction d8-14 / d46-60 | +0.442 |  |  |
| step | co2x1.2 growth d8-14 / d1-3 | +3.914 |  |  |
| step | linearity co2x2 / x1.2 per 100 ppm (d8-14; d46-60) | 1.29; 1.17 |  |  |
| step | linearity co2x4 / x1.2 per 100 ppm (d8-14; d46-60) | 2.06; 1.68 |  |  |
| erf | x1p25 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +1.28 +- 0.07; +0.525 +- 0.027 |  | +1.84; +0.265 |
| erf | F1 (ERF355 1.46-2.18, ERF426 2.47-3.70): n/a | +1.28 |  | +1.84 |
| erf | x1.25: LW share; land/ERF (K per W m-2); marine air | 0.84; 0.409; +0.199 |  | -; 0.144; - |
| p4k | t2m_land per K (n=4) [min, max] | +0.802 [+0.786, +0.824] |  | +1.384 |
| p4k | t2m_ocn per K (n=4) [min, max] | +0.726 [+0.724, +0.726] |  | +1.014 |
| p4k | land_ocean_ratio per K (n=4) [min, max] | +1.105 [+1.082, +1.138] |  |  |
| p4k | t2m_glob per K (n=4) [min, max] | +0.752 [+0.748, +0.757] |  | +1.121 |
| p4k | UT_amp_glob per K (n=4) [min, max] | +1.437 [+1.423, +1.457] |  | +1.237 |
| p4k | UT_amp_trop per K (n=4) [min, max] | +1.877 [+1.871, +1.882] |  |  |
| p4k | dT_0 per K (n=4) [min, max] | +0.261 [+0.258, +0.262] |  | +0.550 |
| p4k | dT0_trop per K (n=4) [min, max] | +0.063 [+0.056, +0.072] |  |  |
| p4k | dT0_ext per K (n=4) [min, max] | +0.352 [+0.348, +0.357] |  |  |
| p4k | pr_pct_per_K per K (n=4) [min, max] | +2.773 [+2.754, +2.790] |  | +3.685 |
| p4k | FLUT per K (n=4) [min, max] | +2.231 [+2.225, +2.243] |  | +2.460 |
| p4k | toa per K (n=4) [min, max] | +2.094 [+2.085, +2.108] |  | +1.853 |
| p4k | damping per K (n=4) [min, max] | +2.140 [+2.125, +2.153] |  | +1.934 |
