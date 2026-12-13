# CO2-response battery: arc3

checkpoint `/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/torchcmp/rc3/checkpoints/atmosphere.tar`; scorer eval/co2.py; references eval/ref/co2-reference.md

| test | quantity | this | old ACE (same ckpt) | E3SM |
|---|---|---|---|---|
| aimip | W40 land T2m trend hist (K/dec) | +0.407 | +0.404 | +0.412 |
| aimip | W40 global T2m trend hist | +0.281 |  | +0.290 |
| aimip | W40 land trend kept with CO2 held (held/hist) | +0.630 | +0.600 |  |
| aimip | W40 CO2-input share of land trend | +0.370 | +0.400 |  |
| aimip | W40 land T2m [hist-held] (K/dec, +- SE) | +0.150 +- 0.015 |  |  |
| aimip | W40 glob T2m [hist-held] (K/dec, +- SE) | +0.086 +- 0.006 |  |  |
| aimip | radiative share (RR1 const / hist) [uses old RR1 radiative constant; not measured for this checkpoint] | +0.214 | +0.210 |  |
| aimip | shortcut S_X (K/dec), share [WR(ii) >= 0.20: False] [uses old RR1 radiative constant; not measured for this checkpoint] | +0.063 (0.16) | +0.075 (0.19) |  |
| aimip | shortcut S_X' = [hist-held] - 0.087 x ERF355/1.33 (K/dec), share [RR1 scaled by this ckpt's ERF355; not measured] | +0.064 (0.16) |  |  |
| aimip | strat marker T_0: hist cooling / E3SM; held cooling (RIGHT PATHWAY) | 1.02; -0.056 | +1.020 | +0.351 |
| aimip | R_fast W35 land (90% CI) | 3.31 [2.00, 8.65] | 3.1 [1.9, 8.1] | den +0.048 K/dec |
| aimip | tropical A2 = tr(T_2)/tr(T_6), ratio to E3SM | 1.79 (ratio 1.02 [0.97, 1.04]) | +1.020 | +1.760 |
| aimip | QBO: U_0 10S-10N monthly SD (m/s) | +1.097 | +1.100 | +4.439 |
| aimip | W20 (co2-clock) glob trend hist / held | +0.283 / +0.205 | +0.281 / +0.212 | +0.340 |
| aimip | W20 (co2-clock) landfrac trend hist / held | +0.389 / +0.251 | +0.365 / +0.262 | +0.452 |
| step | co2x1.2 land day1 (K/100 ppm, n=8) | +0.055 +- 0.003 |  |  |
| step | co2x1.2 land d1_3 (K/100 ppm, n=8) | +0.110 +- 0.005 | +0.110 |  |
| step | co2x1.2 land d8_14 (K/100 ppm, n=8) | +0.405 +- 0.044 | +0.405 |  |
| step | co2x1.2 land d46_60 (K/100 ppm, n=8) | +0.964 +- 0.221 |  | +0.373 |
| step | co2x2 land day1 (K/100 ppm, n=8) | +0.060 +- 0.002 |  |  |
| step | co2x2 land d1_3 (K/100 ppm, n=8) | +0.120 +- 0.007 |  |  |
| step | co2x2 land d8_14 (K/100 ppm, n=8) | +0.457 +- 0.045 |  |  |
| step | co2x2 land d46_60 (K/100 ppm, n=8) | +0.627 +- 0.048 |  |  |
| step | co2x4 land day1 (K/100 ppm, n=8) | +0.047 +- 0.004 |  |  |
| step | co2x4 land d1_3 (K/100 ppm, n=8) | +0.113 +- 0.013 |  |  |
| step | co2x4 land d8_14 (K/100 ppm, n=8) | +0.415 +- 0.048 |  |  |
| step | co2x4 land d46_60 (K/100 ppm, n=8) | +0.546 +- 0.043 |  |  |
| step | sst1 land day1 (K/K SST, n=8) | -0.019 +- 0.005 |  |  |
| step | sst1 land d1_3 (K/K SST, n=8) | +0.003 +- 0.009 |  |  |
| step | sst1 land d8_14 (K/K SST, n=8) | +0.295 +- 0.031 | +0.295 |  |
| step | sst1 land d46_60 (K/K SST, n=8) | +0.994 +- 0.131 |  |  |
| step | co2x1.2 ocean T2m d1_3 (K/100 ppm, n=8) | +0.106 +- 0.002 |  |  |
| step | co2x1.2 ocean T2m d8_14 (K/100 ppm, n=8) | +0.199 +- 0.008 | +0.199 |  |
| step | co2x1.2 ocean T2m d46_60 (K/100 ppm, n=8) | +0.226 +- 0.027 |  |  |
| step | sst1 ocean T2m d1_3 (K/K SST, n=8) | +0.342 +- 0.001 |  |  |
| step | sst1 ocean T2m d8_14 (K/K SST, n=8) | +0.627 +- 0.003 | +0.627 |  |
| step | sst1 ocean T2m d46_60 (K/K SST, n=8) | +0.738 +- 0.018 |  |  |
| step | sst1 land adjustment fraction d8-14 / d46-60 | +0.297 |  |  |
| step | co2x1.2 growth d8-14 / d1-3 | +3.694 | +3.700 |  |
| step | linearity co2x2 / x1.2 per 100 ppm (d8-14; d46-60) | 1.13; 0.65 |  |  |
| step | linearity co2x4 / x1.2 per 100 ppm (d8-14; d46-60) | 1.02; 0.57 |  |  |
| erf | x0p5 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | -2.52 +- 0.03; -0.935 +- 0.001 | -2.63; -0.956 |  |
| erf | x1p25 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +1.32 +- 0.00; +0.464 +- 0.007 | +1.33; +0.496 | +1.84; +0.265 |
| erf | x1p5 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +2.74 +- 0.00; +0.976 +- 0.013 | +2.74; +0.978 | +3.15; +0.435 |
| erf | x2 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +5.40 +- 0.08; +1.914 +- 0.039 | +5.35; +1.919 |  |
| erf | x4 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +13.98 +- 0.00; +6.167 +- 0.000 | +13.87; +6.210 |  |
| erf | F1 (ERF355 1.46-2.18, ERF426 2.47-3.70): FAIL | +1.32 | +1.33 | +1.84 |
| erf | 4xCO2 ERF (ClimateBench 6.5-9.0) | +13.98 | +13.87 | +6.30 |
| erf | x1.25: LW share; land/ERF (K per W m-2); marine air | 0.82; 0.353; +0.176 |  | -; 0.144; - |
| erf | x1.5: LW share; land/ERF (K per W m-2); marine air | 0.79; 0.356; +0.347 |  | 0.90; 0.138; +0.053 |
| p4k | t2m_land per K (n=4) [min, max] | +0.874 [+0.867, +0.881] | +0.870 | +1.384 |
| p4k | t2m_ocn per K (n=4) [min, max] | +0.769 [+0.764, +0.771] | +0.770 | +1.014 |
| p4k | land_ocean_ratio per K (n=4) [min, max] | +1.137 [+1.125, +1.146] | +1.130 |  |
| p4k | t2m_glob per K (n=4) [min, max] | +0.805 [+0.800, +0.809] | +0.800 | +1.121 |
| p4k | UT_amp_glob per K (n=4) [min, max] | +1.409 [+1.398, +1.413] | +1.410 | +1.237 |
| p4k | UT_amp_trop per K (n=4) [min, max] | +1.904 [+1.897, +1.908] | +1.910 |  |
| p4k | dT_0 per K (n=4) [min, max] | +0.295 [+0.293, +0.300] | +0.290 | +0.550 |
| p4k | dT0_trop per K (n=4) [min, max] | +0.203 [+0.184, +0.221] | +0.200 |  |
| p4k | dT0_ext per K (n=4) [min, max] | +0.337 [+0.330, +0.346] | +0.340 |  |
| p4k | pr_pct_per_K per K (n=4) [min, max] | +2.486 [+2.453, +2.515] | +2.460 | +3.685 |
| p4k | FLUT per K (n=4) [min, max] | +2.164 [+2.146, +2.186] | +2.160 | +2.460 |
| p4k | toa per K (n=4) [min, max] | +1.510 [+1.484, +1.526] | +1.510 | +1.853 |
| p4k | damping per K (n=4) [min, max] | +1.562 [+1.531, +1.580] | +1.560 | +1.934 |
