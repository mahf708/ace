# CO2-response battery: a3e3

checkpoint `/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/runs/atm-s3/training_checkpoints/ema_ckpt_0003.tar`; scorer eval/co2.py; references eval/ref/co2-reference.md

| test | quantity | this | old ACE (same ckpt) | E3SM |
|---|---|---|---|---|
| aimip | W40 land T2m trend hist (K/dec) | +0.407 |  | +0.412 |
| aimip | W40 global T2m trend hist | +0.279 |  | +0.290 |
| aimip | W40 land trend kept with CO2 held (held/hist) | +0.489 |  |  |
| aimip | W40 CO2-input share of land trend | +0.511 |  |  |
| aimip | W40 land T2m [hist-held] (K/dec, +- SE) | +0.208 +- 0.012 |  |  |
| aimip | W40 glob T2m [hist-held] (K/dec, +- SE) | +0.119 +- 0.005 |  |  |
| aimip | radiative share (RR1 const / hist) [uses old RR1 radiative constant; not measured for this checkpoint] | +0.214 |  |  |
| aimip | shortcut S_X (K/dec), share [WR(ii) >= 0.20: True] [uses old RR1 radiative constant; not measured for this checkpoint] | +0.121 (0.30) |  |  |
| aimip | shortcut S_X' = [hist-held] - 0.087 x ERF355/1.33 (K/dec), share [RR1 scaled by this ckpt's ERF355; not measured] | +0.104 (0.26) |  |  |
| aimip | strat marker T_0: hist cooling / E3SM; held cooling (RIGHT PATHWAY) | 1.06; -0.035 |  | +0.351 |
| aimip | R_fast W35 land (90% CI) | 4.29 [2.60, 11.13] |  | den +0.048 K/dec |
| aimip | tropical A2 = tr(T_2)/tr(T_6), ratio to E3SM | 1.76 (ratio 1.00 [0.96, 1.02]) |  | +1.760 |
| aimip | QBO: U_0 10S-10N monthly SD (m/s) | +0.666 |  | +4.439 |
| aimip | W20 (co2-clock) glob trend hist / held | +0.271 / +0.169 |  | +0.340 |
| aimip | W20 (co2-clock) landfrac trend hist / held | +0.362 / +0.194 |  | +0.452 |
| step | co2x1.2 land day1 (K/100 ppm, n=8) | +0.063 +- 0.004 |  |  |
| step | co2x1.2 land d1_3 (K/100 ppm, n=8) | +0.153 +- 0.009 |  |  |
| step | co2x1.2 land d8_14 (K/100 ppm, n=8) | +0.558 +- 0.082 |  |  |
| step | co2x1.2 land d46_60 (K/100 ppm, n=8) | +0.914 +- 0.156 |  | +0.373 |
| step | co2x2 land day1 (K/100 ppm, n=8) | +0.142 +- 0.004 |  |  |
| step | co2x2 land d1_3 (K/100 ppm, n=8) | +0.289 +- 0.009 |  |  |
| step | co2x2 land d8_14 (K/100 ppm, n=8) | +0.831 +- 0.055 |  |  |
| step | co2x2 land d46_60 (K/100 ppm, n=8) | +0.859 +- 0.037 |  |  |
| step | co2x4 land day1 (K/100 ppm, n=8) | +0.241 +- 0.011 |  |  |
| step | co2x4 land d1_3 (K/100 ppm, n=8) | +0.422 +- 0.030 |  |  |
| step | co2x4 land d8_14 (K/100 ppm, n=8) | +0.732 +- 0.083 |  |  |
| step | co2x4 land d46_60 (K/100 ppm, n=8) | +1.067 +- 0.030 |  |  |
| step | sst1 land day1 (K/K SST, n=8) | +0.007 +- 0.004 |  |  |
| step | sst1 land d1_3 (K/K SST, n=8) | +0.019 +- 0.008 |  |  |
| step | sst1 land d8_14 (K/K SST, n=8) | +0.211 +- 0.041 |  |  |
| step | sst1 land d46_60 (K/K SST, n=8) | +1.025 +- 0.112 |  |  |
| step | co2x1.2 ocean T2m d1_3 (K/100 ppm, n=8) | +0.174 +- 0.004 |  |  |
| step | co2x1.2 ocean T2m d8_14 (K/100 ppm, n=8) | +0.330 +- 0.010 |  |  |
| step | co2x1.2 ocean T2m d46_60 (K/100 ppm, n=8) | +0.395 +- 0.022 |  |  |
| step | sst1 ocean T2m d1_3 (K/K SST, n=8) | +0.261 +- 0.001 |  |  |
| step | sst1 ocean T2m d8_14 (K/K SST, n=8) | +0.518 +- 0.003 |  |  |
| step | sst1 ocean T2m d46_60 (K/K SST, n=8) | +0.647 +- 0.019 |  |  |
| step | sst1 land adjustment fraction d8-14 / d46-60 | +0.206 |  |  |
| step | co2x1.2 growth d8-14 / d1-3 | +3.646 |  |  |
| step | linearity co2x2 / x1.2 per 100 ppm (d8-14; d46-60) | 1.49; 0.94 |  |  |
| step | linearity co2x4 / x1.2 per 100 ppm (d8-14; d46-60) | 1.31; 1.17 |  |  |
| erf | x0p5 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | -3.27 +- 0.00; -1.137 +- 0.016 |  |  |
| erf | x1p25 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +1.58 +- 0.03; +0.555 +- 0.008 |  | +1.84; +0.265 |
| erf | x1p5 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +3.28 +- 0.02; +1.101 +- 0.035 |  | +3.15; +0.435 |
| erf | x2 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +6.47 +- 0.02; +2.213 +- 0.004 |  |  |
| erf | x4 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +18.14 +- 0.04; +6.366 +- 0.028 |  |  |
| erf | F1 (ERF355 1.46-2.18, ERF426 2.47-3.70): PASS | +1.58 |  | +1.84 |
| erf | 4xCO2 ERF (ClimateBench 6.5-9.0) | +18.14 |  | +6.30 |
| erf | x1.25: LW share; land/ERF (K per W m-2); marine air | 0.68; 0.350; +0.233 |  | -; 0.144; - |
| erf | x1.5: LW share; land/ERF (K per W m-2); marine air | 0.69; 0.336; +0.461 |  | 0.90; 0.138; +0.053 |
| p4k | t2m_land per K (n=4) [min, max] | +0.735 [+0.723, +0.757] |  | +1.384 |
| p4k | t2m_ocn per K (n=4) [min, max] | +0.638 [+0.637, +0.639] |  | +1.014 |
| p4k | land_ocean_ratio per K (n=4) [min, max] | +1.151 [+1.134, +1.184] |  |  |
| p4k | t2m_glob per K (n=4) [min, max] | +0.671 [+0.668, +0.680] |  | +1.121 |
| p4k | UT_amp_glob per K (n=4) [min, max] | +1.347 [+1.340, +1.351] |  | +1.237 |
| p4k | UT_amp_trop per K (n=4) [min, max] | +1.780 [+1.777, +1.783] |  |  |
| p4k | dT_0 per K (n=4) [min, max] | +0.173 [+0.170, +0.177] |  | +0.550 |
| p4k | dT0_trop per K (n=4) [min, max] | -0.071 [-0.083, -0.064] |  |  |
| p4k | dT0_ext per K (n=4) [min, max] | +0.296 [+0.289, +0.308] |  |  |
| p4k | pr_pct_per_K per K (n=4) [min, max] | +2.962 [+2.945, +2.976] |  | +3.685 |
| p4k | FLUT per K (n=4) [min, max] | +2.208 [+2.198, +2.223] |  | +2.460 |
| p4k | toa per K (n=4) [min, max] | +2.140 [+2.118, +2.151] |  | +1.853 |
| p4k | damping per K (n=4) [min, max] | +2.187 [+2.164, +2.198] |  | +1.934 |
