# CO2-response battery: a1e3

checkpoint `/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/runs/atm-s1/training_checkpoints/ema_ckpt_0003.tar`; scorer eval/co2.py; references eval/ref/co2-reference.md

| test | quantity | this | old ACE (same ckpt) | E3SM |
|---|---|---|---|---|
| aimip | W40 land T2m trend hist (K/dec) | +0.391 |  | +0.412 |
| aimip | W40 global T2m trend hist | +0.273 |  | +0.290 |
| aimip | W40 land trend kept with CO2 held (held/hist) | +0.502 |  |  |
| aimip | W40 CO2-input share of land trend | +0.498 |  |  |
| aimip | W40 land T2m [hist-held] (K/dec, +- SE) | +0.195 +- 0.014 |  |  |
| aimip | W40 glob T2m [hist-held] (K/dec, +- SE) | +0.124 +- 0.006 |  |  |
| aimip | radiative share (RR1 const / hist) [uses old RR1 radiative constant; not measured for this checkpoint] | +0.222 |  |  |
| aimip | shortcut S_X (K/dec), share [WR(ii) >= 0.20: True] [uses old RR1 radiative constant; not measured for this checkpoint] | +0.108 (0.28) |  |  |
| aimip | shortcut S_X' = [hist-held] - 0.087 x ERF355/1.33 (K/dec), share [RR1 scaled by this ckpt's ERF355; not measured] | +0.092 (0.24) |  |  |
| aimip | strat marker T_0: hist cooling / E3SM; held cooling (RIGHT PATHWAY) | 1.02; -0.027 |  | +0.351 |
| aimip | R_fast W35 land (90% CI) | 3.87 [2.35, 10.04] |  | den +0.048 K/dec |
| aimip | tropical A2 = tr(T_2)/tr(T_6), ratio to E3SM | 1.75 (ratio 0.99 [0.95, 1.01]) |  | +1.760 |
| aimip | QBO: U_0 10S-10N monthly SD (m/s) | +0.580 |  | +4.439 |
| aimip | W20 (co2-clock) glob trend hist / held | +0.265 / +0.159 |  | +0.340 |
| aimip | W20 (co2-clock) landfrac trend hist / held | +0.348 / +0.177 |  | +0.452 |
| step | co2x1.2 land day1 (K/100 ppm, n=8) | +0.131 +- 0.007 |  |  |
| step | co2x1.2 land d1_3 (K/100 ppm, n=8) | +0.271 +- 0.017 |  |  |
| step | co2x1.2 land d8_14 (K/100 ppm, n=8) | +0.675 +- 0.099 |  |  |
| step | co2x1.2 land d46_60 (K/100 ppm, n=8) | +0.888 +- 0.141 |  | +0.373 |
| step | co2x2 land day1 (K/100 ppm, n=8) | +0.153 +- 0.012 |  |  |
| step | co2x2 land d1_3 (K/100 ppm, n=8) | +0.313 +- 0.030 |  |  |
| step | co2x2 land d8_14 (K/100 ppm, n=8) | +0.719 +- 0.083 |  |  |
| step | co2x2 land d46_60 (K/100 ppm, n=8) | +0.821 +- 0.069 |  |  |
| step | co2x4 land day1 (K/100 ppm, n=8) | +0.117 +- 0.012 |  |  |
| step | co2x4 land d1_3 (K/100 ppm, n=8) | +0.271 +- 0.029 |  |  |
| step | co2x4 land d8_14 (K/100 ppm, n=8) | +0.499 +- 0.095 |  |  |
| step | co2x4 land d46_60 (K/100 ppm, n=8) | +0.722 +- 0.103 |  |  |
| step | sst1 land day1 (K/K SST, n=8) | -0.021 +- 0.002 |  |  |
| step | sst1 land d1_3 (K/K SST, n=8) | -0.020 +- 0.004 |  |  |
| step | sst1 land d8_14 (K/K SST, n=8) | +0.175 +- 0.021 |  |  |
| step | sst1 land d46_60 (K/K SST, n=8) | +0.817 +- 0.148 |  |  |
| step | co2x1.2 ocean T2m d1_3 (K/100 ppm, n=8) | +0.173 +- 0.005 |  |  |
| step | co2x1.2 ocean T2m d8_14 (K/100 ppm, n=8) | +0.355 +- 0.007 |  |  |
| step | co2x1.2 ocean T2m d46_60 (K/100 ppm, n=8) | +0.366 +- 0.025 |  |  |
| step | sst1 ocean T2m d1_3 (K/K SST, n=8) | +0.265 +- 0.001 |  |  |
| step | sst1 ocean T2m d8_14 (K/K SST, n=8) | +0.495 +- 0.004 |  |  |
| step | sst1 ocean T2m d46_60 (K/K SST, n=8) | +0.610 +- 0.012 |  |  |
| step | sst1 land adjustment fraction d8-14 / d46-60 | +0.214 |  |  |
| step | co2x1.2 growth d8-14 / d1-3 | +2.487 |  |  |
| step | linearity co2x2 / x1.2 per 100 ppm (d8-14; d46-60) | 1.07; 0.93 |  |  |
| step | linearity co2x4 / x1.2 per 100 ppm (d8-14; d46-60) | 0.74; 0.81 |  |  |
| erf | x0p5 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | -3.14 +- 0.03; -1.350 +- 0.007 |  |  |
| erf | x1p25 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +1.57 +- 0.01; +0.705 +- 0.006 |  | +1.84; +0.265 |
| erf | x1p5 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +3.20 +- 0.01; +1.358 +- 0.005 |  | +3.15; +0.435 |
| erf | x2 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +6.46 +- 0.00; +2.665 +- 0.016 |  |  |
| erf | x4 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +19.73 +- 0.03; +7.545 +- 0.006 |  |  |
| erf | F1 (ERF355 1.46-2.18, ERF426 2.47-3.70): PASS | +1.57 |  | +1.84 |
| erf | 4xCO2 ERF (ClimateBench 6.5-9.0) | +19.73 |  | +6.30 |
| erf | x1.25: LW share; land/ERF (K per W m-2); marine air | 0.62; 0.449; +0.248 |  | -; 0.144; - |
| erf | x1.5: LW share; land/ERF (K per W m-2); marine air | 0.63; 0.425; +0.496 |  | 0.90; 0.138; +0.053 |
| p4k | t2m_land per K (n=4) [min, max] | +0.614 [+0.601, +0.621] |  | +1.384 |
| p4k | t2m_ocn per K (n=4) [min, max] | +0.602 [+0.598, +0.604] |  | +1.014 |
| p4k | land_ocean_ratio per K (n=4) [min, max] | +1.019 [+0.994, +1.028] |  |  |
| p4k | t2m_glob per K (n=4) [min, max] | +0.610 [+0.605, +0.613] |  | +1.121 |
| p4k | UT_amp_glob per K (n=4) [min, max] | +1.408 [+1.403, +1.412] |  | +1.237 |
| p4k | UT_amp_trop per K (n=4) [min, max] | +1.953 [+1.948, +1.956] |  |  |
| p4k | dT_0 per K (n=4) [min, max] | +0.146 [+0.143, +0.149] |  | +0.550 |
| p4k | dT0_trop per K (n=4) [min, max] | +0.022 [+0.015, +0.031] |  |  |
| p4k | dT0_ext per K (n=4) [min, max] | +0.206 [+0.199, +0.210] |  |  |
| p4k | pr_pct_per_K per K (n=4) [min, max] | +2.673 [+2.654, +2.700] |  | +3.685 |
| p4k | FLUT per K (n=4) [min, max] | +1.995 [+1.986, +2.008] |  | +2.460 |
| p4k | toa per K (n=4) [min, max] | +1.971 [+1.948, +2.002] |  | +1.853 |
| p4k | damping per K (n=4) [min, max] | +2.009 [+1.987, +2.041] |  | +1.934 |
