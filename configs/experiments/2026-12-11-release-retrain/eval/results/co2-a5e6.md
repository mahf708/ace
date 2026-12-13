# CO2-response battery: a5e6

checkpoint `/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/runs/atm-s5/training_checkpoints/ema_ckpt_0006.tar`; scorer eval/co2.py; references eval/ref/co2-reference.md

| test | quantity | this | old ACE (same ckpt) | E3SM |
|---|---|---|---|---|
| aimip | W40 land T2m trend hist (K/dec) | +0.272 |  | +0.412 |
| aimip | W40 global T2m trend hist | +0.227 |  | +0.290 |
| aimip | W40 land trend kept with CO2 held (held/hist) | +0.227 |  |  |
| aimip | W40 CO2-input share of land trend | +0.773 |  |  |
| aimip | W40 land T2m [hist-held] (K/dec, +- SE) | +0.210 +- 0.013 |  |  |
| aimip | W40 glob T2m [hist-held] (K/dec, +- SE) | +0.136 +- 0.007 |  |  |
| aimip | radiative share (RR1 const / hist) [uses old RR1 radiative constant; not measured for this checkpoint] | +0.320 |  |  |
| aimip | shortcut S_X (K/dec), share [WR(ii) >= 0.20: True] [uses old RR1 radiative constant; not measured for this checkpoint] | +0.123 (0.45) |  |  |
| aimip | shortcut S_X' = [hist-held] - 0.087 x ERF355/1.33 (K/dec), share [RR1 scaled by this ckpt's ERF355; not measured] | +0.129 (0.47) |  |  |
| aimip | strat marker T_0: hist cooling / E3SM; held cooling (RIGHT PATHWAY) | 0.94; -0.034 |  | +0.351 |
| aimip | R_fast W35 land (90% CI) | 4.02 [2.44, 10.41] |  | den +0.048 K/dec |
| aimip | tropical A2 = tr(T_2)/tr(T_6), ratio to E3SM | 1.76 (ratio 1.00 [0.53, 1.17]) |  | +1.760 |
| aimip | QBO: U_0 10S-10N monthly SD (m/s) | +1.000 |  | +4.439 |
| aimip | W20 (co2-clock) glob trend hist / held | +0.048 / -0.057 |  | +0.340 |
| aimip | W20 (co2-clock) landfrac trend hist / held | +0.068 / -0.096 |  | +0.452 |
| step | co2x1.2 land day1 (K/100 ppm, n=8) | +0.054 +- 0.003 |  |  |
| step | co2x1.2 land d1_3 (K/100 ppm, n=8) | +0.137 +- 0.004 |  |  |
| step | co2x1.2 land d8_14 (K/100 ppm, n=8) | +0.468 +- 0.082 |  |  |
| step | co2x1.2 land d46_60 (K/100 ppm, n=8) | +0.721 +- 0.026 |  | +0.373 |
| step | co2x2 land day1 (K/100 ppm, n=8) | -0.010 +- 0.003 |  |  |
| step | co2x2 land d1_3 (K/100 ppm, n=8) | +0.036 +- 0.007 |  |  |
| step | co2x2 land d8_14 (K/100 ppm, n=8) | +0.361 +- 0.066 |  |  |
| step | co2x2 land d46_60 (K/100 ppm, n=8) | +0.636 +- 0.025 |  |  |
| step | co2x4 land day1 (K/100 ppm, n=8) | -0.090 +- 0.008 |  |  |
| step | co2x4 land d1_3 (K/100 ppm, n=8) | -0.110 +- 0.019 |  |  |
| step | co2x4 land d8_14 (K/100 ppm, n=8) | -0.004 +- 0.050 |  |  |
| step | co2x4 land d46_60 (K/100 ppm, n=8) | +0.453 +- 0.027 |  |  |
| step | sst1 land day1 (K/K SST, n=8) | -0.001 +- 0.003 |  |  |
| step | sst1 land d1_3 (K/K SST, n=8) | +0.013 +- 0.005 |  |  |
| step | sst1 land d8_14 (K/K SST, n=8) | +0.277 +- 0.034 |  |  |
| step | sst1 land d46_60 (K/K SST, n=8) | +0.707 +- 0.016 |  |  |
| step | co2x1.2 ocean T2m d1_3 (K/100 ppm, n=8) | +0.080 +- 0.004 |  |  |
| step | co2x1.2 ocean T2m d8_14 (K/100 ppm, n=8) | +0.234 +- 0.015 |  |  |
| step | co2x1.2 ocean T2m d46_60 (K/100 ppm, n=8) | +0.299 +- 0.020 |  |  |
| step | sst1 ocean T2m d1_3 (K/K SST, n=8) | +0.303 +- 0.001 |  |  |
| step | sst1 ocean T2m d8_14 (K/K SST, n=8) | +0.577 +- 0.005 |  |  |
| step | sst1 ocean T2m d46_60 (K/K SST, n=8) | +0.747 +- 0.013 |  |  |
| step | sst1 land adjustment fraction d8-14 / d46-60 | +0.392 |  |  |
| step | co2x1.2 growth d8-14 / d1-3 | +3.422 |  |  |
| step | linearity co2x2 / x1.2 per 100 ppm (d8-14; d46-60) | 0.77; 0.88 |  |  |
| step | linearity co2x4 / x1.2 per 100 ppm (d8-14; d46-60) | -0.01; 0.63 |  |  |
| erf | x0p5 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | -2.39 +- 0.04; -1.406 +- 0.023 |  |  |
| erf | x1p25 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +1.24 +- 0.19; +0.908 +- 0.011 |  | +1.84; +0.265 |
| erf | x1p5 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +2.18 +- 0.34; +1.326 +- 0.159 |  | +3.15; +0.435 |
| erf | x2 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +4.71 +- 0.43; +2.671 +- 0.220 |  |  |
| erf | x4 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +14.87 +- 0.44; +8.129 +- 0.290 |  |  |
| erf | F1 (ERF355 1.46-2.18, ERF426 2.47-3.70): FAIL | +1.24 |  | +1.84 |
| erf | 4xCO2 ERF (ClimateBench 6.5-9.0) | +14.87 |  | +6.30 |
| erf | x1.25: LW share; land/ERF (K per W m-2); marine air | 0.42; 0.734; +0.150 |  | -; 0.144; - |
| erf | x1.5: LW share; land/ERF (K per W m-2); marine air | 0.55; 0.610; +0.500 |  | 0.90; 0.138; +0.053 |
| p4k | t2m_land per K (n=4) [min, max] | +0.704 [+0.594, +0.862] |  | +1.384 |
| p4k | t2m_ocn per K (n=4) [min, max] | +0.773 [+0.729, +0.832] |  | +1.014 |
| p4k | land_ocean_ratio per K (n=4) [min, max] | +0.915 [+0.785, +1.183] |  |  |
| p4k | t2m_glob per K (n=4) [min, max] | +0.762 [+0.713, +0.828] |  | +1.121 |
| p4k | UT_amp_glob per K (n=4) [min, max] | +0.935 [+0.834, +0.981] |  | +1.237 |
| p4k | UT_amp_trop per K (n=4) [min, max] | +0.975 [+0.866, +1.075] |  |  |
| p4k | dT_0 per K (n=4) [min, max] | +0.174 [+0.157, +0.190] |  | +0.550 |
| p4k | dT0_trop per K (n=4) [min, max] | +0.146 [+0.140, +0.153] |  |  |
| p4k | dT0_ext per K (n=4) [min, max] | +0.192 [+0.169, +0.214] |  |  |
| p4k | pr_pct_per_K per K (n=4) [min, max] | +2.322 [+2.117, +2.799] |  | +3.685 |
| p4k | FLUT per K (n=4) [min, max] | +1.549 [+1.447, +1.671] |  | +2.460 |
| p4k | toa per K (n=4) [min, max] | +0.843 [+0.597, +0.998] |  | +1.853 |
| p4k | damping per K (n=4) [min, max] | +0.872 [+0.614, +1.022] |  | +1.934 |
