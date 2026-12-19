# CO2-response battery: axS5e4

checkpoint `/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/runs/cpl-cft-B-a2m3e6-Se50-s500/atm-ema4.tar`; scorer eval/co2.py; references eval/ref/co2-reference.md

| test | quantity | this | old ACE (same ckpt) | E3SM |
|---|---|---|---|---|
| aimip | W40 land T2m trend hist (K/dec) | +0.408 |  | +0.412 |
| aimip | W40 global T2m trend hist | +0.281 |  | +0.290 |
| aimip | W40 land trend kept with CO2 held (held/hist) | +0.608 |  |  |
| aimip | W40 CO2-input share of land trend | +0.392 |  |  |
| aimip | W40 land T2m [hist-held] (K/dec, +- SE) | +0.160 +- 0.020 |  |  |
| aimip | W40 glob T2m [hist-held] (K/dec, +- SE) | +0.097 +- 0.007 |  |  |
| aimip | radiative share (RR1 const / hist) [uses old RR1 radiative constant; not measured for this checkpoint] | +0.213 |  |  |
| aimip | shortcut S_X (K/dec), share [WR(ii) >= 0.20: False] [uses old RR1 radiative constant; not measured for this checkpoint] | +0.073 (0.18) |  |  |
| aimip | shortcut S_X' = [hist-held] - 0.087 x ERF355/1.33 (K/dec), share [RR1 scaled by this ckpt's ERF355; not measured] | +0.079 (0.19) |  |  |
| aimip | strat marker T_0: hist cooling / E3SM; held cooling (RIGHT PATHWAY) | 1.03; -0.047 |  | +0.351 |
| aimip | R_fast W35 land (90% CI) | 3.03 [1.80, 7.87] |  | den +0.048 K/dec |
| aimip | tropical A2 = tr(T_2)/tr(T_6), ratio to E3SM | 1.80 (ratio 1.02 [0.98, 1.06]) |  | +1.760 |
| aimip | QBO: U_0 10S-10N monthly SD (m/s) | +1.212 |  | +4.439 |
| aimip | W20 (co2-clock) glob trend hist / held | +0.279 / +0.187 |  | +0.340 |
| aimip | W20 (co2-clock) landfrac trend hist / held | +0.385 / +0.213 |  | +0.452 |
| step | co2x1.2 land day1 (K/100 ppm, n=8) | +0.071 +- 0.003 |  |  |
| step | co2x1.2 land d1_3 (K/100 ppm, n=8) | +0.156 +- 0.006 |  |  |
| step | co2x1.2 land d8_14 (K/100 ppm, n=8) | +0.507 +- 0.047 |  |  |
| step | co2x1.2 land d46_60 (K/100 ppm, n=8) | +0.898 +- 0.303 |  | +0.373 |
| step | co2x2 land day1 (K/100 ppm, n=8) | +0.111 +- 0.006 |  |  |
| step | co2x2 land d1_3 (K/100 ppm, n=8) | +0.211 +- 0.007 |  |  |
| step | co2x2 land d8_14 (K/100 ppm, n=8) | +0.686 +- 0.064 |  |  |
| step | co2x2 land d46_60 (K/100 ppm, n=8) | +0.827 +- 0.081 |  |  |
| step | co2x4 land day1 (K/100 ppm, n=8) | +0.210 +- 0.008 |  |  |
| step | co2x4 land d1_3 (K/100 ppm, n=8) | +0.361 +- 0.010 |  |  |
| step | co2x4 land d8_14 (K/100 ppm, n=8) | +0.891 +- 0.030 |  |  |
| step | co2x4 land d46_60 (K/100 ppm, n=8) | +0.858 +- 0.041 |  |  |
| step | sst1 land day1 (K/K SST, n=8) | +0.024 +- 0.004 |  |  |
| step | sst1 land d1_3 (K/K SST, n=8) | +0.055 +- 0.006 |  |  |
| step | sst1 land d8_14 (K/K SST, n=8) | +0.313 +- 0.030 |  |  |
| step | sst1 land d46_60 (K/K SST, n=8) | +0.555 +- 0.172 |  |  |
| step | co2x1.2 ocean T2m d1_3 (K/100 ppm, n=8) | +0.177 +- 0.005 |  |  |
| step | co2x1.2 ocean T2m d8_14 (K/100 ppm, n=8) | +0.309 +- 0.013 |  |  |
| step | co2x1.2 ocean T2m d46_60 (K/100 ppm, n=8) | +0.299 +- 0.018 |  |  |
| step | sst1 ocean T2m d1_3 (K/K SST, n=8) | +0.329 +- 0.002 |  |  |
| step | sst1 ocean T2m d8_14 (K/K SST, n=8) | +0.604 +- 0.005 |  |  |
| step | sst1 ocean T2m d46_60 (K/K SST, n=8) | +0.718 +- 0.013 |  |  |
| step | sst1 land adjustment fraction d8-14 / d46-60 | +0.564 |  |  |
| step | co2x1.2 growth d8-14 / d1-3 | +3.243 |  |  |
| step | linearity co2x2 / x1.2 per 100 ppm (d8-14; d46-60) | 1.35; 0.92 |  |  |
| step | linearity co2x4 / x1.2 per 100 ppm (d8-14; d46-60) | 1.76; 0.95 |  |  |
| erf | x0p5 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | -2.55 +- 0.09; -1.047 +- 0.059 |  |  |
| erf | x1p25 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +1.24 +- 0.04; +0.529 +- 0.032 |  | +1.84; +0.265 |
| erf | x1p5 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +2.60 +- 0.05; +1.065 +- 0.033 |  | +3.15; +0.435 |
| erf | x2 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +5.30 +- 0.02; +2.112 +- 0.003 |  |  |
| erf | x4 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +16.87 +- 0.01; +6.108 +- 0.034 |  |  |
| erf | F1 (ERF355 1.46-2.18, ERF426 2.47-3.70): FAIL | +1.24 |  | +1.84 |
| erf | 4xCO2 ERF (ClimateBench 6.5-9.0) | +16.87 |  | +6.30 |
| erf | x1.25: LW share; land/ERF (K per W m-2); marine air | 0.81; 0.428; +0.196 |  | -; 0.144; - |
| erf | x1.5: LW share; land/ERF (K per W m-2); marine air | 0.81; 0.410; +0.379 |  | 0.90; 0.138; +0.053 |
| p4k | t2m_land per K (n=4) [min, max] | +0.840 [+0.834, +0.849] |  | +1.384 |
| p4k | t2m_ocn per K (n=4) [min, max] | +0.733 [+0.731, +0.735] |  | +1.014 |
| p4k | land_ocean_ratio per K (n=4) [min, max] | +1.146 [+1.139, +1.155] |  |  |
| p4k | t2m_glob per K (n=4) [min, max] | +0.770 [+0.767, +0.773] |  | +1.121 |
| p4k | UT_amp_glob per K (n=4) [min, max] | +1.403 [+1.392, +1.410] |  | +1.237 |
| p4k | UT_amp_trop per K (n=4) [min, max] | +1.809 [+1.801, +1.816] |  |  |
| p4k | dT_0 per K (n=4) [min, max] | +0.268 [+0.268, +0.269] |  | +0.550 |
| p4k | dT0_trop per K (n=4) [min, max] | +0.182 [+0.167, +0.205] |  |  |
| p4k | dT0_ext per K (n=4) [min, max] | +0.306 [+0.295, +0.314] |  |  |
| p4k | pr_pct_per_K per K (n=4) [min, max] | +2.538 [+2.510, +2.572] |  | +3.685 |
| p4k | FLUT per K (n=4) [min, max] | +2.232 [+2.222, +2.250] |  | +2.460 |
| p4k | toa per K (n=4) [min, max] | +1.865 [+1.832, +1.900] |  | +1.853 |
| p4k | damping per K (n=4) [min, max] | +1.916 [+1.879, +1.948] |  | +1.934 |
