# CO2-response battery: a4e3

checkpoint `/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/runs/atm-s4/training_checkpoints/ema_ckpt_0003.tar`; scorer eval/co2.py; references eval/ref/co2-reference.md

| test | quantity | this | old ACE (same ckpt) | E3SM |
|---|---|---|---|---|
| aimip | W40 land T2m trend hist (K/dec) | +0.294 |  | +0.412 |
| aimip | W40 global T2m trend hist | +0.263 |  | +0.290 |
| aimip | W40 land trend kept with CO2 held (held/hist) | +0.359 |  |  |
| aimip | W40 CO2-input share of land trend | +0.641 |  |  |
| aimip | W40 land T2m [hist-held] (K/dec, +- SE) | +0.188 +- 0.127 |  |  |
| aimip | W40 glob T2m [hist-held] (K/dec, +- SE) | +0.122 +- 0.029 |  |  |
| aimip | radiative share (RR1 const / hist) [uses old RR1 radiative constant; not measured for this checkpoint] | +0.296 |  |  |
| aimip | shortcut S_X (K/dec), share [WR(ii) >= 0.20: True] [uses old RR1 radiative constant; not measured for this checkpoint] | +0.101 (0.34) |  |  |
| aimip | shortcut S_X' = [hist-held] - 0.087 x ERF355/1.33 (K/dec), share [RR1 scaled by this ckpt's ERF355; not measured] | +0.070 (0.24) |  |  |
| aimip | strat marker T_0: hist cooling / E3SM; held cooling (RIGHT PATHWAY) | 1.10; -0.028 |  | +0.351 |
| aimip | R_fast W35 land (90% CI) | 3.31 [-0.27, 10.61] |  | den +0.048 K/dec |
| aimip | tropical A2 = tr(T_2)/tr(T_6), ratio to E3SM | 2.44 (ratio 1.39 [0.98, 1.68]) |  | +1.760 |
| aimip | QBO: U_0 10S-10N monthly SD (m/s) | +2.818 |  | +4.439 |
| aimip | W20 (co2-clock) glob trend hist / held | +0.281 / +0.228 |  | +0.340 |
| aimip | W20 (co2-clock) landfrac trend hist / held | +0.130 / +0.153 |  | +0.452 |
| step | co2x1.2 land day1 (K/100 ppm, n=8) | +0.091 +- 0.005 |  |  |
| step | co2x1.2 land d1_3 (K/100 ppm, n=8) | +0.181 +- 0.006 |  |  |
| step | co2x1.2 land d8_14 (K/100 ppm, n=8) | +0.478 +- 0.065 |  |  |
| step | co2x1.2 land d46_60 (K/100 ppm, n=8) | +1.203 +- 0.126 |  | +0.373 |
| step | co2x2 land day1 (K/100 ppm, n=8) | +0.052 +- 0.004 |  |  |
| step | co2x2 land d1_3 (K/100 ppm, n=8) | +0.131 +- 0.012 |  |  |
| step | co2x2 land d8_14 (K/100 ppm, n=8) | +0.481 +- 0.052 |  |  |
| step | co2x2 land d46_60 (K/100 ppm, n=8) | +0.872 +- 0.046 |  |  |
| step | co2x4 land day1 (K/100 ppm, n=8) | -0.051 +- 0.009 |  |  |
| step | co2x4 land d1_3 (K/100 ppm, n=8) | -0.015 +- 0.020 |  |  |
| step | co2x4 land d8_14 (K/100 ppm, n=8) | +0.241 +- 0.048 |  |  |
| step | co2x4 land d46_60 (K/100 ppm, n=8) | +0.560 +- 0.035 |  |  |
| step | sst1 land day1 (K/K SST, n=8) | -0.059 +- 0.003 |  |  |
| step | sst1 land d1_3 (K/K SST, n=8) | -0.085 +- 0.007 |  |  |
| step | sst1 land d8_14 (K/K SST, n=8) | +0.041 +- 0.026 |  |  |
| step | sst1 land d46_60 (K/K SST, n=8) | +0.583 +- 0.091 |  |  |
| step | co2x1.2 ocean T2m d1_3 (K/100 ppm, n=8) | +0.116 +- 0.003 |  |  |
| step | co2x1.2 ocean T2m d8_14 (K/100 ppm, n=8) | +0.324 +- 0.019 |  |  |
| step | co2x1.2 ocean T2m d46_60 (K/100 ppm, n=8) | +0.345 +- 0.029 |  |  |
| step | sst1 ocean T2m d1_3 (K/K SST, n=8) | +0.253 +- 0.001 |  |  |
| step | sst1 ocean T2m d8_14 (K/K SST, n=8) | +0.483 +- 0.004 |  |  |
| step | sst1 ocean T2m d46_60 (K/K SST, n=8) | +0.572 +- 0.016 |  |  |
| step | sst1 land adjustment fraction d8-14 / d46-60 | +0.070 |  |  |
| step | co2x1.2 growth d8-14 / d1-3 | +2.635 |  |  |
| step | linearity co2x2 / x1.2 per 100 ppm (d8-14; d46-60) | 1.01; 0.72 |  |  |
| step | linearity co2x4 / x1.2 per 100 ppm (d8-14; d46-60) | 0.50; 0.47 |  |  |
| erf | x0p5 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | -2.48 +- 0.05; -1.100 +- 0.235 |  |  |
| erf | x1p25 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +1.80 +- 0.02; +0.809 +- 0.302 |  | +1.84; +0.265 |
| erf | x1p5 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +3.02 +- 0.83; +1.068 +- 0.182 |  | +3.15; +0.435 |
| erf | x2 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +5.77 +- 0.70; +2.320 +- 0.210 |  |  |
| erf | x4 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +13.45 +- 0.97; +7.117 +- 0.248 |  |  |
| erf | F1 (ERF355 1.46-2.18, ERF426 2.47-3.70): PASS | +1.80 |  | +1.84 |
| erf | 4xCO2 ERF (ClimateBench 6.5-9.0) | +13.45 |  | +6.30 |
| erf | x1.25: LW share; land/ERF (K per W m-2); marine air | 0.22; 0.448; +0.209 |  | -; 0.144; - |
| erf | x1.5: LW share; land/ERF (K per W m-2); marine air | 0.45; 0.353; +0.510 |  | 0.90; 0.138; +0.053 |
| p4k | t2m_land per K (n=4) [min, max] | +0.321 [+0.241, +0.381] |  | +1.384 |
| p4k | t2m_ocn per K (n=4) [min, max] | +0.538 [+0.524, +0.555] |  | +1.014 |
| p4k | land_ocean_ratio per K (n=4) [min, max] | +0.598 [+0.435, +0.696] |  |  |
| p4k | t2m_glob per K (n=4) [min, max] | +0.464 [+0.450, +0.489] |  | +1.121 |
| p4k | UT_amp_glob per K (n=4) [min, max] | +1.448 [+1.368, +1.556] |  | +1.237 |
| p4k | UT_amp_trop per K (n=4) [min, max] | +1.754 [+1.719, +1.798] |  |  |
| p4k | dT_0 per K (n=4) [min, max] | +0.329 [+0.315, +0.346] |  | +0.550 |
| p4k | dT0_trop per K (n=4) [min, max] | +0.068 [+0.056, +0.077] |  |  |
| p4k | dT0_ext per K (n=4) [min, max] | +0.441 [+0.427, +0.458] |  |  |
| p4k | pr_pct_per_K per K (n=4) [min, max] | +2.732 [+2.710, +2.762] |  | +3.685 |
| p4k | FLUT per K (n=4) [min, max] | +1.631 [+1.428, +1.769] |  | +2.460 |
| p4k | toa per K (n=4) [min, max] | +2.079 [+2.029, +2.134] |  | +1.853 |
| p4k | damping per K (n=4) [min, max] | +2.124 [+2.081, +2.163] |  | +1.934 |
