# CO2-response battery: a5e3

checkpoint `/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/runs/atm-s5/training_checkpoints/ema_ckpt_0003.tar`; scorer eval/co2.py; references eval/ref/co2-reference.md

| test | quantity | this | old ACE (same ckpt) | E3SM |
|---|---|---|---|---|
| aimip | W40 land T2m trend hist (K/dec) | +0.405 |  | +0.412 |
| aimip | W40 global T2m trend hist | +0.323 |  | +0.290 |
| aimip | W40 land trend kept with CO2 held (held/hist) | +0.596 |  |  |
| aimip | W40 CO2-input share of land trend | +0.404 |  |  |
| aimip | W40 land T2m [hist-held] (K/dec, +- SE) | +0.164 +- 0.252 |  |  |
| aimip | W40 glob T2m [hist-held] (K/dec, +- SE) | +0.098 +- 0.054 |  |  |
| aimip | radiative share (RR1 const / hist) [uses old RR1 radiative constant; not measured for this checkpoint] | +0.215 |  |  |
| aimip | shortcut S_X (K/dec), share [WR(ii) >= 0.20: False] [uses old RR1 radiative constant; not measured for this checkpoint] | +0.077 (0.19) |  |  |
| aimip | shortcut S_X' = [hist-held] - 0.087 x ERF355/1.33 (K/dec), share [RR1 scaled by this ckpt's ERF355; not measured] | +0.268 (0.66) |  |  |
| aimip | strat marker T_0: hist cooling / E3SM; held cooling (UNCLASSIFIED + UNEXPLAINED RESIDUAL COOLING) | 0.73; -0.162 |  | +0.351 |
| aimip | R_fast W35 land (90% CI) | 2.96 [-1.93, 11.40] |  | den +0.048 K/dec |
| aimip | tropical A2 = tr(T_2)/tr(T_6), ratio to E3SM | 2.51 (ratio 1.42 [0.57, 1.65]) |  | +1.760 |
| aimip | QBO: U_0 10S-10N monthly SD (m/s) | +0.682 |  | +4.439 |
| aimip | W20 (co2-clock) glob trend hist / held | +0.214 / +0.197 |  | +0.340 |
| aimip | W20 (co2-clock) landfrac trend hist / held | -0.167 / -0.364 |  | +0.452 |
| step | co2x1.2 land day1 (K/100 ppm, n=8) | +0.065 +- 0.006 |  |  |
| step | co2x1.2 land d1_3 (K/100 ppm, n=8) | +0.146 +- 0.015 |  |  |
| step | co2x1.2 land d8_14 (K/100 ppm, n=8) | +0.412 +- 0.056 |  |  |
| step | co2x1.2 land d46_60 (K/100 ppm, n=8) | +0.317 +- 0.145 |  | +0.373 |
| step | co2x2 land day1 (K/100 ppm, n=8) | -0.013 +- 0.008 |  |  |
| step | co2x2 land d1_3 (K/100 ppm, n=8) | +0.015 +- 0.019 |  |  |
| step | co2x2 land d8_14 (K/100 ppm, n=8) | +0.190 +- 0.077 |  |  |
| step | co2x2 land d46_60 (K/100 ppm, n=8) | +0.283 +- 0.014 |  |  |
| step | co2x4 land day1 (K/100 ppm, n=8) | -0.106 +- 0.015 |  |  |
| step | co2x4 land d1_3 (K/100 ppm, n=8) | -0.161 +- 0.034 |  |  |
| step | co2x4 land d8_14 (K/100 ppm, n=8) | -0.299 +- 0.090 |  |  |
| step | co2x4 land d46_60 (K/100 ppm, n=8) | -0.125 +- 0.017 |  |  |
| step | sst1 land day1 (K/K SST, n=8) | -0.006 +- 0.004 |  |  |
| step | sst1 land d1_3 (K/K SST, n=8) | -0.004 +- 0.006 |  |  |
| step | sst1 land d8_14 (K/K SST, n=8) | +0.184 +- 0.027 |  |  |
| step | sst1 land d46_60 (K/K SST, n=8) | +0.604 +- 0.081 |  |  |
| step | co2x1.2 ocean T2m d1_3 (K/100 ppm, n=8) | +0.124 +- 0.005 |  |  |
| step | co2x1.2 ocean T2m d8_14 (K/100 ppm, n=8) | +0.297 +- 0.015 |  |  |
| step | co2x1.2 ocean T2m d46_60 (K/100 ppm, n=8) | +0.326 +- 0.028 |  |  |
| step | sst1 ocean T2m d1_3 (K/K SST, n=8) | +0.253 +- 0.001 |  |  |
| step | sst1 ocean T2m d8_14 (K/K SST, n=8) | +0.463 +- 0.005 |  |  |
| step | sst1 ocean T2m d46_60 (K/K SST, n=8) | +0.625 +- 0.010 |  |  |
| step | sst1 land adjustment fraction d8-14 / d46-60 | +0.305 |  |  |
| step | co2x1.2 growth d8-14 / d1-3 | +2.822 |  |  |
| step | linearity co2x2 / x1.2 per 100 ppm (d8-14; d46-60) | 0.46; 0.89 |  |  |
| step | linearity co2x4 / x1.2 per 100 ppm (d8-14; d46-60) | -0.72; -0.39 |  |  |
| erf | x0p5 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | -3.29 +- 0.01; -1.145 +- 0.089 |  |  |
| erf | x1p25 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | -1.60 +- 3.31; +0.436 +- 0.230 |  | +1.84; +0.265 |
| erf | x1p5 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | -0.01 +- 3.50; +0.937 +- 0.179 |  | +3.15; +0.435 |
| erf | x2 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +5.18 +- 1.81; +2.276 +- 0.096 |  |  |
| erf | x4 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +21.72 +- 0.04; +7.077 +- 0.446 |  |  |
| erf | F1 (ERF355 1.46-2.18, ERF426 2.47-3.70): FAIL | -1.60 |  | +1.84 |
| erf | 4xCO2 ERF (ClimateBench 6.5-9.0) | +21.72 |  | +6.30 |
| erf | x1.25: LW share; land/ERF (K per W m-2); marine air | 0.21; -0.273; +0.003 |  | -; 0.144; - |
| erf | x1.5: LW share; land/ERF (K per W m-2); marine air | -41.39; -98.974; +0.293 |  | 0.90; 0.138; +0.053 |
| p4k | t2m_land per K (n=4) [min, max] | +0.486 [+0.342, +0.563] |  | +1.384 |
| p4k | t2m_ocn per K (n=4) [min, max] | +0.646 [+0.623, +0.686] |  | +1.014 |
| p4k | land_ocean_ratio per K (n=4) [min, max] | +0.759 [+0.498, +0.905] |  |  |
| p4k | t2m_glob per K (n=4) [min, max] | +0.598 [+0.580, +0.607] |  | +1.121 |
| p4k | UT_amp_glob per K (n=4) [min, max] | +1.354 [+1.244, +1.443] |  | +1.237 |
| p4k | UT_amp_trop per K (n=4) [min, max] | +1.589 [+1.488, +1.757] |  |  |
| p4k | dT_0 per K (n=4) [min, max] | +0.307 [+0.297, +0.330] |  | +0.550 |
| p4k | dT0_trop per K (n=4) [min, max] | +0.300 [+0.293, +0.305] |  |  |
| p4k | dT0_ext per K (n=4) [min, max] | +0.304 [+0.291, +0.337] |  |  |
| p4k | pr_pct_per_K per K (n=4) [min, max] | +2.718 [+2.631, +2.938] |  | +3.685 |
| p4k | FLUT per K (n=4) [min, max] | +1.862 [+1.754, +1.926] |  | +2.460 |
| p4k | toa per K (n=4) [min, max] | +1.369 [+1.307, +1.421] |  | +1.853 |
| p4k | damping per K (n=4) [min, max] | +1.366 [+1.297, +1.417] |  | +1.934 |
