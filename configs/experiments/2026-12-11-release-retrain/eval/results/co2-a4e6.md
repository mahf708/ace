# CO2-response battery: a4e6

checkpoint `/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/runs/atm-s4/training_checkpoints/ema_ckpt_0006.tar`; scorer eval/co2.py; references eval/ref/co2-reference.md

| test | quantity | this | old ACE (same ckpt) | E3SM |
|---|---|---|---|---|
| aimip | W40 land T2m trend hist (K/dec) | +0.395 |  | +0.412 |
| aimip | W40 global T2m trend hist | +0.278 |  | +0.290 |
| aimip | W40 land trend kept with CO2 held (held/hist) | +0.501 |  |  |
| aimip | W40 CO2-input share of land trend | +0.499 |  |  |
| aimip | W40 land T2m [hist-held] (K/dec, +- SE) | +0.197 +- 0.015 |  |  |
| aimip | W40 glob T2m [hist-held] (K/dec, +- SE) | +0.114 +- 0.005 |  |  |
| aimip | radiative share (RR1 const / hist) [uses old RR1 radiative constant; not measured for this checkpoint] | +0.220 |  |  |
| aimip | shortcut S_X (K/dec), share [WR(ii) >= 0.20: True] [uses old RR1 radiative constant; not measured for this checkpoint] | +0.110 (0.28) |  |  |
| aimip | shortcut S_X' = [hist-held] - 0.087 x ERF355/1.33 (K/dec), share [RR1 scaled by this ckpt's ERF355; not measured] | +0.093 (0.24) |  |  |
| aimip | strat marker T_0: hist cooling / E3SM; held cooling (RIGHT PATHWAY) | 1.05; -0.043 |  | +0.351 |
| aimip | R_fast W35 land (90% CI) | 3.81 [2.31, 9.91] |  | den +0.048 K/dec |
| aimip | tropical A2 = tr(T_2)/tr(T_6), ratio to E3SM | 1.83 (ratio 1.04 [1.00, 1.05]) |  | +1.760 |
| aimip | QBO: U_0 10S-10N monthly SD (m/s) | +1.006 |  | +4.439 |
| aimip | W20 (co2-clock) glob trend hist / held | +0.257 / +0.160 |  | +0.340 |
| aimip | W20 (co2-clock) landfrac trend hist / held | +0.318 / +0.162 |  | +0.452 |
| step | co2x1.2 land day1 (K/100 ppm, n=8) | +0.076 +- 0.006 |  |  |
| step | co2x1.2 land d1_3 (K/100 ppm, n=8) | +0.162 +- 0.014 |  |  |
| step | co2x1.2 land d8_14 (K/100 ppm, n=8) | +0.462 +- 0.041 |  |  |
| step | co2x1.2 land d46_60 (K/100 ppm, n=8) | +0.829 +- 0.132 |  | +0.373 |
| step | co2x2 land day1 (K/100 ppm, n=8) | +0.051 +- 0.008 |  |  |
| step | co2x2 land d1_3 (K/100 ppm, n=8) | +0.132 +- 0.020 |  |  |
| step | co2x2 land d8_14 (K/100 ppm, n=8) | +0.533 +- 0.069 |  |  |
| step | co2x2 land d46_60 (K/100 ppm, n=8) | +0.774 +- 0.061 |  |  |
| step | co2x4 land day1 (K/100 ppm, n=8) | -0.015 +- 0.013 |  |  |
| step | co2x4 land d1_3 (K/100 ppm, n=8) | +0.044 +- 0.028 |  |  |
| step | co2x4 land d8_14 (K/100 ppm, n=8) | +0.351 +- 0.071 |  |  |
| step | co2x4 land d46_60 (K/100 ppm, n=8) | +0.597 +- 0.051 |  |  |
| step | sst1 land day1 (K/K SST, n=8) | -0.038 +- 0.004 |  |  |
| step | sst1 land d1_3 (K/K SST, n=8) | -0.042 +- 0.008 |  |  |
| step | sst1 land d8_14 (K/K SST, n=8) | +0.168 +- 0.045 |  |  |
| step | sst1 land d46_60 (K/K SST, n=8) | +0.661 +- 0.168 |  |  |
| step | co2x1.2 ocean T2m d1_3 (K/100 ppm, n=8) | +0.123 +- 0.002 |  |  |
| step | co2x1.2 ocean T2m d8_14 (K/100 ppm, n=8) | +0.280 +- 0.009 |  |  |
| step | co2x1.2 ocean T2m d46_60 (K/100 ppm, n=8) | +0.329 +- 0.027 |  |  |
| step | sst1 ocean T2m d1_3 (K/K SST, n=8) | +0.300 +- 0.001 |  |  |
| step | sst1 ocean T2m d8_14 (K/K SST, n=8) | +0.573 +- 0.005 |  |  |
| step | sst1 ocean T2m d46_60 (K/K SST, n=8) | +0.700 +- 0.029 |  |  |
| step | sst1 land adjustment fraction d8-14 / d46-60 | +0.254 |  |  |
| step | co2x1.2 growth d8-14 / d1-3 | +2.844 |  |  |
| step | linearity co2x2 / x1.2 per 100 ppm (d8-14; d46-60) | 1.15; 0.93 |  |  |
| step | linearity co2x4 / x1.2 per 100 ppm (d8-14; d46-60) | 0.76; 0.72 |  |  |
| erf | x0p5 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | -3.08 +- 0.01; -1.240 +- 0.035 |  |  |
| erf | x1p25 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +1.59 +- 0.01; +0.583 +- 0.007 |  | +1.84; +0.265 |
| erf | x1p5 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +3.11 +- 0.02; +1.230 +- 0.031 |  | +3.15; +0.435 |
| erf | x2 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +5.54 +- 0.03; +2.559 +- 0.010 |  |  |
| erf | x4 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +14.43 +- 0.01; +6.743 +- 0.023 |  |  |
| erf | F1 (ERF355 1.46-2.18, ERF426 2.47-3.70): PASS | +1.59 |  | +1.84 |
| erf | 4xCO2 ERF (ClimateBench 6.5-9.0) | +14.43 |  | +6.30 |
| erf | x1.25: LW share; land/ERF (K per W m-2); marine air | 0.69; 0.367; +0.214 |  | -; 0.144; - |
| erf | x1.5: LW share; land/ERF (K per W m-2); marine air | 0.70; 0.396; +0.417 |  | 0.90; 0.138; +0.053 |
| p4k | t2m_land per K (n=4) [min, max] | +0.675 [+0.667, +0.691] |  | +1.384 |
| p4k | t2m_ocn per K (n=4) [min, max] | +0.699 [+0.697, +0.701] |  | +1.014 |
| p4k | land_ocean_ratio per K (n=4) [min, max] | +0.965 [+0.953, +0.991] |  |  |
| p4k | t2m_glob per K (n=4) [min, max] | +0.699 [+0.694, +0.702] |  | +1.121 |
| p4k | UT_amp_glob per K (n=4) [min, max] | +1.438 [+1.420, +1.449] |  | +1.237 |
| p4k | UT_amp_trop per K (n=4) [min, max] | +1.807 [+1.799, +1.813] |  |  |
| p4k | dT_0 per K (n=4) [min, max] | +0.213 [+0.209, +0.216] |  | +0.550 |
| p4k | dT0_trop per K (n=4) [min, max] | -0.134 [-0.165, -0.104] |  |  |
| p4k | dT0_ext per K (n=4) [min, max] | +0.385 [+0.371, +0.404] |  |  |
| p4k | pr_pct_per_K per K (n=4) [min, max] | +2.700 [+2.681, +2.722] |  | +3.685 |
| p4k | FLUT per K (n=4) [min, max] | +2.015 [+2.009, +2.026] |  | +2.460 |
| p4k | toa per K (n=4) [min, max] | +1.998 [+1.964, +2.043] |  | +1.853 |
| p4k | damping per K (n=4) [min, max] | +2.046 [+2.006, +2.095] |  | +1.934 |
