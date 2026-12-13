# CO2-response battery: a3e6

checkpoint `/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/runs/atm-s3/training_checkpoints/ema_ckpt_0006.tar`; scorer eval/co2.py; references eval/ref/co2-reference.md

| test | quantity | this | old ACE (same ckpt) | E3SM |
|---|---|---|---|---|
| aimip | W40 land T2m trend hist (K/dec) | +0.391 |  | +0.412 |
| aimip | W40 global T2m trend hist | +0.277 |  | +0.290 |
| aimip | W40 land trend kept with CO2 held (held/hist) | +0.549 |  |  |
| aimip | W40 CO2-input share of land trend | +0.451 |  |  |
| aimip | W40 land T2m [hist-held] (K/dec, +- SE) | +0.176 +- 0.015 |  |  |
| aimip | W40 glob T2m [hist-held] (K/dec, +- SE) | +0.106 +- 0.005 |  |  |
| aimip | radiative share (RR1 const / hist) [uses old RR1 radiative constant; not measured for this checkpoint] | +0.223 |  |  |
| aimip | shortcut S_X (K/dec), share [WR(ii) >= 0.20: True] [uses old RR1 radiative constant; not measured for this checkpoint] | +0.089 (0.23) |  |  |
| aimip | shortcut S_X' = [hist-held] - 0.087 x ERF355/1.33 (K/dec), share [RR1 scaled by this ckpt's ERF355; not measured] | +0.082 (0.21) |  |  |
| aimip | strat marker T_0: hist cooling / E3SM; held cooling (RIGHT PATHWAY) | 1.02; -0.043 |  | +0.351 |
| aimip | R_fast W35 land (90% CI) | 3.48 [2.10, 9.04] |  | den +0.048 K/dec |
| aimip | tropical A2 = tr(T_2)/tr(T_6), ratio to E3SM | 1.76 (ratio 1.00 [0.95, 1.01]) |  | +1.760 |
| aimip | QBO: U_0 10S-10N monthly SD (m/s) | +0.695 |  | +4.439 |
| aimip | W20 (co2-clock) glob trend hist / held | +0.268 / +0.179 |  | +0.340 |
| aimip | W20 (co2-clock) landfrac trend hist / held | +0.347 / +0.210 |  | +0.452 |
| step | co2x1.2 land day1 (K/100 ppm, n=8) | +0.044 +- 0.006 |  |  |
| step | co2x1.2 land d1_3 (K/100 ppm, n=8) | +0.113 +- 0.012 |  |  |
| step | co2x1.2 land d8_14 (K/100 ppm, n=8) | +0.339 +- 0.045 |  |  |
| step | co2x1.2 land d46_60 (K/100 ppm, n=8) | +0.285 +- 0.265 |  | +0.373 |
| step | co2x2 land day1 (K/100 ppm, n=8) | +0.119 +- 0.004 |  |  |
| step | co2x2 land d1_3 (K/100 ppm, n=8) | +0.222 +- 0.008 |  |  |
| step | co2x2 land d8_14 (K/100 ppm, n=8) | +0.598 +- 0.025 |  |  |
| step | co2x2 land d46_60 (K/100 ppm, n=8) | +0.829 +- 0.024 |  |  |
| step | co2x4 land day1 (K/100 ppm, n=8) | +0.276 +- 0.003 |  |  |
| step | co2x4 land d1_3 (K/100 ppm, n=8) | +0.460 +- 0.004 |  |  |
| step | co2x4 land d8_14 (K/100 ppm, n=8) | +0.998 +- 0.026 |  |  |
| step | co2x4 land d46_60 (K/100 ppm, n=8) | +1.283 +- 0.016 |  |  |
| step | sst1 land day1 (K/K SST, n=8) | +0.016 +- 0.003 |  |  |
| step | sst1 land d1_3 (K/K SST, n=8) | +0.043 +- 0.006 |  |  |
| step | sst1 land d8_14 (K/K SST, n=8) | +0.292 +- 0.034 |  |  |
| step | sst1 land d46_60 (K/K SST, n=8) | +0.489 +- 0.164 |  |  |
| step | co2x1.2 ocean T2m d1_3 (K/100 ppm, n=8) | +0.167 +- 0.003 |  |  |
| step | co2x1.2 ocean T2m d8_14 (K/100 ppm, n=8) | +0.312 +- 0.007 |  |  |
| step | co2x1.2 ocean T2m d46_60 (K/100 ppm, n=8) | +0.329 +- 0.042 |  |  |
| step | sst1 ocean T2m d1_3 (K/K SST, n=8) | +0.305 +- 0.002 |  |  |
| step | sst1 ocean T2m d8_14 (K/K SST, n=8) | +0.575 +- 0.005 |  |  |
| step | sst1 ocean T2m d46_60 (K/K SST, n=8) | +0.696 +- 0.029 |  |  |
| step | sst1 land adjustment fraction d8-14 / d46-60 | +0.599 |  |  |
| step | co2x1.2 growth d8-14 / d1-3 | +2.990 |  |  |
| step | linearity co2x2 / x1.2 per 100 ppm (d8-14; d46-60) | 1.76; 2.91 |  |  |
| step | linearity co2x4 / x1.2 per 100 ppm (d8-14; d46-60) | 2.95; 4.51 |  |  |
| erf | x0p5 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | -2.79 +- 0.01; -1.081 +- 0.040 |  |  |
| erf | x1p25 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +1.44 +- 0.03; +0.575 +- 0.003 |  | +1.84; +0.265 |
| erf | x1p5 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +2.98 +- 0.01; +1.079 +- 0.021 |  | +3.15; +0.435 |
| erf | x2 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +5.97 +- 0.02; +2.167 +- 0.011 |  |  |
| erf | x4 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +17.65 +- 0.03; +6.614 +- 0.010 |  |  |
| erf | F1 (ERF355 1.46-2.18, ERF426 2.47-3.70): FAIL | +1.44 |  | +1.84 |
| erf | 4xCO2 ERF (ClimateBench 6.5-9.0) | +17.65 |  | +6.30 |
| erf | x1.25: LW share; land/ERF (K per W m-2); marine air | 0.69; 0.400; +0.207 |  | -; 0.144; - |
| erf | x1.5: LW share; land/ERF (K per W m-2); marine air | 0.70; 0.362; +0.414 |  | 0.90; 0.138; +0.053 |
| p4k | t2m_land per K (n=4) [min, max] | +0.781 [+0.761, +0.792] |  | +1.384 |
| p4k | t2m_ocn per K (n=4) [min, max] | +0.705 [+0.703, +0.708] |  | +1.014 |
| p4k | land_ocean_ratio per K (n=4) [min, max] | +1.108 [+1.082, +1.125] |  |  |
| p4k | t2m_glob per K (n=4) [min, max] | +0.732 [+0.725, +0.736] |  | +1.121 |
| p4k | UT_amp_glob per K (n=4) [min, max] | +1.348 [+1.335, +1.356] |  | +1.237 |
| p4k | UT_amp_trop per K (n=4) [min, max] | +1.777 [+1.771, +1.785] |  |  |
| p4k | dT_0 per K (n=4) [min, max] | +0.237 [+0.232, +0.242] |  | +0.550 |
| p4k | dT0_trop per K (n=4) [min, max] | +0.028 [+0.012, +0.042] |  |  |
| p4k | dT0_ext per K (n=4) [min, max] | +0.336 [+0.320, +0.344] |  |  |
| p4k | pr_pct_per_K per K (n=4) [min, max] | +2.747 [+2.725, +2.791] |  | +3.685 |
| p4k | FLUT per K (n=4) [min, max] | +2.184 [+2.165, +2.202] |  | +2.460 |
| p4k | toa per K (n=4) [min, max] | +2.003 [+1.978, +2.058] |  | +1.853 |
| p4k | damping per K (n=4) [min, max] | +2.054 [+2.028, +2.112] |  | +1.934 |
