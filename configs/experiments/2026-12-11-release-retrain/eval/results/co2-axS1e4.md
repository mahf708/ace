# CO2-response battery: axS1e4

checkpoint `/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/runs/cpl-cft-B-a2m3e6-Se50-s100/atm-ema4.tar`; scorer eval/co2.py; references eval/ref/co2-reference.md

| test | quantity | this | old ACE (same ckpt) | E3SM |
|---|---|---|---|---|
| aimip | W40 land T2m trend hist (K/dec) | +0.384 |  | +0.412 |
| aimip | W40 global T2m trend hist | +0.275 |  | +0.290 |
| aimip | W40 land trend kept with CO2 held (held/hist) | +0.628 |  |  |
| aimip | W40 CO2-input share of land trend | +0.372 |  |  |
| aimip | W40 land T2m [hist-held] (K/dec, +- SE) | +0.143 +- 0.019 |  |  |
| aimip | W40 glob T2m [hist-held] (K/dec, +- SE) | +0.093 +- 0.007 |  |  |
| aimip | radiative share (RR1 const / hist) [uses old RR1 radiative constant; not measured for this checkpoint] | +0.227 |  |  |
| aimip | shortcut S_X (K/dec), share [WR(ii) >= 0.20: False] [uses old RR1 radiative constant; not measured for this checkpoint] | +0.056 (0.15) |  |  |
| aimip | shortcut S_X' = [hist-held] - 0.087 x ERF355/1.33 (K/dec), share [RR1 scaled by this ckpt's ERF355; not measured] | +0.059 (0.15) |  |  |
| aimip | strat marker T_0: hist cooling / E3SM; held cooling (RIGHT PATHWAY) | 1.04; -0.046 |  | +0.351 |
| aimip | R_fast W35 land (90% CI) | 2.43 [1.45, 6.38] |  | den +0.048 K/dec |
| aimip | tropical A2 = tr(T_2)/tr(T_6), ratio to E3SM | 1.79 (ratio 1.02 [0.98, 1.04]) |  | +1.760 |
| aimip | QBO: U_0 10S-10N monthly SD (m/s) | +1.257 |  | +4.439 |
| aimip | W20 (co2-clock) glob trend hist / held | +0.264 / +0.201 |  | +0.340 |
| aimip | W20 (co2-clock) landfrac trend hist / held | +0.347 / +0.249 |  | +0.452 |
| step | co2x1.2 land day1 (K/100 ppm, n=8) | +0.074 +- 0.003 |  |  |
| step | co2x1.2 land d1_3 (K/100 ppm, n=8) | +0.161 +- 0.006 |  |  |
| step | co2x1.2 land d8_14 (K/100 ppm, n=8) | +0.560 +- 0.070 |  |  |
| step | co2x1.2 land d46_60 (K/100 ppm, n=8) | +1.063 +- 0.191 |  | +0.373 |
| step | co2x2 land day1 (K/100 ppm, n=8) | +0.114 +- 0.006 |  |  |
| step | co2x2 land d1_3 (K/100 ppm, n=8) | +0.215 +- 0.007 |  |  |
| step | co2x2 land d8_14 (K/100 ppm, n=8) | +0.695 +- 0.059 |  |  |
| step | co2x2 land d46_60 (K/100 ppm, n=8) | +0.853 +- 0.052 |  |  |
| step | co2x4 land day1 (K/100 ppm, n=8) | +0.214 +- 0.008 |  |  |
| step | co2x4 land d1_3 (K/100 ppm, n=8) | +0.365 +- 0.009 |  |  |
| step | co2x4 land d8_14 (K/100 ppm, n=8) | +0.889 +- 0.030 |  |  |
| step | co2x4 land d46_60 (K/100 ppm, n=8) | +0.857 +- 0.034 |  |  |
| step | sst1 land day1 (K/K SST, n=8) | +0.024 +- 0.004 |  |  |
| step | sst1 land d1_3 (K/K SST, n=8) | +0.054 +- 0.006 |  |  |
| step | sst1 land d8_14 (K/K SST, n=8) | +0.371 +- 0.018 |  |  |
| step | sst1 land d46_60 (K/K SST, n=8) | +0.971 +- 0.104 |  |  |
| step | co2x1.2 ocean T2m d1_3 (K/100 ppm, n=8) | +0.179 +- 0.005 |  |  |
| step | co2x1.2 ocean T2m d8_14 (K/100 ppm, n=8) | +0.307 +- 0.012 |  |  |
| step | co2x1.2 ocean T2m d46_60 (K/100 ppm, n=8) | +0.288 +- 0.024 |  |  |
| step | sst1 ocean T2m d1_3 (K/K SST, n=8) | +0.328 +- 0.002 |  |  |
| step | sst1 ocean T2m d8_14 (K/K SST, n=8) | +0.597 +- 0.004 |  |  |
| step | sst1 ocean T2m d46_60 (K/K SST, n=8) | +0.674 +- 0.019 |  |  |
| step | sst1 land adjustment fraction d8-14 / d46-60 | +0.382 |  |  |
| step | co2x1.2 growth d8-14 / d1-3 | +3.473 |  |  |
| step | linearity co2x2 / x1.2 per 100 ppm (d8-14; d46-60) | 1.24; 0.80 |  |  |
| step | linearity co2x4 / x1.2 per 100 ppm (d8-14; d46-60) | 1.59; 0.81 |  |  |
| erf | x0p5 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | -2.56 +- 0.07; -1.052 +- 0.022 |  |  |
| erf | x1p25 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +1.28 +- 0.00; +0.519 +- 0.005 |  | +1.84; +0.265 |
| erf | x1p5 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +2.60 +- 0.04; +1.024 +- 0.005 |  | +3.15; +0.435 |
| erf | x2 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +5.45 +- 0.02; +2.004 +- 0.004 |  |  |
| erf | x4 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +17.11 +- 0.03; +6.002 +- 0.032 |  |  |
| erf | F1 (ERF355 1.46-2.18, ERF426 2.47-3.70): FAIL | +1.28 |  | +1.84 |
| erf | 4xCO2 ERF (ClimateBench 6.5-9.0) | +17.11 |  | +6.30 |
| erf | x1.25: LW share; land/ERF (K per W m-2); marine air | 0.82; 0.406; +0.197 |  | -; 0.144; - |
| erf | x1.5: LW share; land/ERF (K per W m-2); marine air | 0.82; 0.394; +0.386 |  | 0.90; 0.138; +0.053 |
| p4k | t2m_land per K (n=4) [min, max] | +0.843 [+0.830, +0.854] |  | +1.384 |
| p4k | t2m_ocn per K (n=4) [min, max] | +0.731 [+0.728, +0.733] |  | +1.014 |
| p4k | land_ocean_ratio per K (n=4) [min, max] | +1.153 [+1.133, +1.173] |  |  |
| p4k | t2m_glob per K (n=4) [min, max] | +0.769 [+0.763, +0.776] |  | +1.121 |
| p4k | UT_amp_glob per K (n=4) [min, max] | +1.425 [+1.417, +1.435] |  | +1.237 |
| p4k | UT_amp_trop per K (n=4) [min, max] | +1.829 [+1.819, +1.838] |  |  |
| p4k | dT_0 per K (n=4) [min, max] | +0.274 [+0.272, +0.276] |  | +0.550 |
| p4k | dT0_trop per K (n=4) [min, max] | +0.187 [+0.181, +0.203] |  |  |
| p4k | dT0_ext per K (n=4) [min, max] | +0.310 [+0.300, +0.317] |  |  |
| p4k | pr_pct_per_K per K (n=4) [min, max] | +2.543 [+2.509, +2.579] |  | +3.685 |
| p4k | FLUT per K (n=4) [min, max] | +2.249 [+2.228, +2.261] |  | +2.460 |
| p4k | toa per K (n=4) [min, max] | +1.903 [+1.881, +1.931] |  | +1.853 |
| p4k | damping per K (n=4) [min, max] | +1.949 [+1.923, +1.973] |  | +1.934 |
