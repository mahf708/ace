# CO2-response battery: axN1e2

checkpoint `/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/runs/cpl-cft-B-a2m3e6-Se50sn-s100/atm-ema2.tar`; scorer eval/co2.py; references eval/ref/co2-reference.md

| test | quantity | this | old ACE (same ckpt) | E3SM |
|---|---|---|---|---|
| aimip | W40 land T2m trend hist (K/dec) | +0.398 |  | +0.412 |
| aimip | W40 global T2m trend hist | +0.277 |  | +0.290 |
| aimip | W40 land trend kept with CO2 held (held/hist) | +0.612 |  |  |
| aimip | W40 CO2-input share of land trend | +0.388 |  |  |
| aimip | W40 land T2m [hist-held] (K/dec, +- SE) | +0.154 +- 0.012 |  |  |
| aimip | W40 glob T2m [hist-held] (K/dec, +- SE) | +0.097 +- 0.006 |  |  |
| aimip | radiative share (RR1 const / hist) [uses old RR1 radiative constant; not measured for this checkpoint] | +0.219 |  |  |
| aimip | shortcut S_X (K/dec), share [WR(ii) >= 0.20: False] [uses old RR1 radiative constant; not measured for this checkpoint] | +0.067 (0.17) |  |  |
| aimip | shortcut S_X' = [hist-held] - 0.087 x ERF355/1.33 (K/dec), share [RR1 scaled by this ckpt's ERF355; not measured] | +0.075 (0.19) |  |  |
| aimip | strat marker T_0: hist cooling / E3SM; held cooling (RIGHT PATHWAY) | 1.04; -0.044 |  | +0.351 |
| aimip | R_fast W35 land (90% CI) | 3.02 [1.80, 7.85] |  | den +0.048 K/dec |
| aimip | tropical A2 = tr(T_2)/tr(T_6), ratio to E3SM | 1.78 (ratio 1.01 [0.97, 1.03]) |  | +1.760 |
| aimip | QBO: U_0 10S-10N monthly SD (m/s) | +0.913 |  | +4.439 |
| aimip | W20 (co2-clock) glob trend hist / held | +0.280 / +0.201 |  | +0.340 |
| aimip | W20 (co2-clock) landfrac trend hist / held | +0.381 / +0.244 |  | +0.452 |
| step | co2x1.2 land day1 (K/100 ppm, n=8) | +0.061 +- 0.003 |  |  |
| step | co2x1.2 land d1_3 (K/100 ppm, n=8) | +0.141 +- 0.006 |  |  |
| step | co2x1.2 land d8_14 (K/100 ppm, n=8) | +0.530 +- 0.082 |  |  |
| step | co2x1.2 land d46_60 (K/100 ppm, n=8) | +0.478 +- 0.174 |  | +0.373 |
| step | co2x2 land day1 (K/100 ppm, n=8) | +0.100 +- 0.005 |  |  |
| step | co2x2 land d1_3 (K/100 ppm, n=8) | +0.194 +- 0.007 |  |  |
| step | co2x2 land d8_14 (K/100 ppm, n=8) | +0.660 +- 0.052 |  |  |
| step | co2x2 land d46_60 (K/100 ppm, n=8) | +0.770 +- 0.053 |  |  |
| step | co2x4 land day1 (K/100 ppm, n=8) | +0.199 +- 0.007 |  |  |
| step | co2x4 land d1_3 (K/100 ppm, n=8) | +0.343 +- 0.008 |  |  |
| step | co2x4 land d8_14 (K/100 ppm, n=8) | +0.853 +- 0.032 |  |  |
| step | co2x4 land d46_60 (K/100 ppm, n=8) | +0.823 +- 0.033 |  |  |
| step | sst1 land day1 (K/K SST, n=8) | +0.024 +- 0.004 |  |  |
| step | sst1 land d1_3 (K/K SST, n=8) | +0.054 +- 0.006 |  |  |
| step | sst1 land d8_14 (K/K SST, n=8) | +0.324 +- 0.018 |  |  |
| step | sst1 land d46_60 (K/K SST, n=8) | +0.582 +- 0.116 |  |  |
| step | co2x1.2 ocean T2m d1_3 (K/100 ppm, n=8) | +0.167 +- 0.005 |  |  |
| step | co2x1.2 ocean T2m d8_14 (K/100 ppm, n=8) | +0.292 +- 0.009 |  |  |
| step | co2x1.2 ocean T2m d46_60 (K/100 ppm, n=8) | +0.302 +- 0.025 |  |  |
| step | sst1 ocean T2m d1_3 (K/K SST, n=8) | +0.318 +- 0.002 |  |  |
| step | sst1 ocean T2m d8_14 (K/K SST, n=8) | +0.585 +- 0.003 |  |  |
| step | sst1 ocean T2m d46_60 (K/K SST, n=8) | +0.699 +- 0.015 |  |  |
| step | sst1 land adjustment fraction d8-14 / d46-60 | +0.557 |  |  |
| step | co2x1.2 growth d8-14 / d1-3 | +3.759 |  |  |
| step | linearity co2x2 / x1.2 per 100 ppm (d8-14; d46-60) | 1.25; 1.61 |  |  |
| step | linearity co2x4 / x1.2 per 100 ppm (d8-14; d46-60) | 1.61; 1.72 |  |  |
| erf | x0p5 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | -2.60 +- 0.04; -1.066 +- 0.009 |  |  |
| erf | x1p25 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +1.21 +- 0.12; +0.537 +- 0.023 |  | +1.84; +0.265 |
| erf | x1p5 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +2.55 +- 0.08; +1.054 +- 0.000 |  | +3.15; +0.435 |
| erf | x2 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +5.33 +- 0.09; +2.093 +- 0.009 |  |  |
| erf | x4 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +16.70 +- 0.01; +6.263 +- 0.012 |  |  |
| erf | F1 (ERF355 1.46-2.18, ERF426 2.47-3.70): FAIL | +1.21 |  | +1.84 |
| erf | 4xCO2 ERF (ClimateBench 6.5-9.0) | +16.70 |  | +6.30 |
| erf | x1.25: LW share; land/ERF (K per W m-2); marine air | 0.81; 0.443; +0.202 |  | -; 0.144; - |
| erf | x1.5: LW share; land/ERF (K per W m-2); marine air | 0.80; 0.413; +0.396 |  | 0.90; 0.138; +0.053 |
| p4k | t2m_land per K (n=4) [min, max] | +0.827 [+0.817, +0.838] |  | +1.384 |
| p4k | t2m_ocn per K (n=4) [min, max] | +0.721 [+0.720, +0.723] |  | +1.014 |
| p4k | land_ocean_ratio per K (n=4) [min, max] | +1.146 [+1.132, +1.163] |  |  |
| p4k | t2m_glob per K (n=4) [min, max] | +0.759 [+0.757, +0.760] |  | +1.121 |
| p4k | UT_amp_glob per K (n=4) [min, max] | +1.424 [+1.411, +1.437] |  | +1.237 |
| p4k | UT_amp_trop per K (n=4) [min, max] | +1.831 [+1.820, +1.843] |  |  |
| p4k | dT_0 per K (n=4) [min, max] | +0.252 [+0.250, +0.254] |  | +0.550 |
| p4k | dT0_trop per K (n=4) [min, max] | +0.151 [+0.139, +0.169] |  |  |
| p4k | dT0_ext per K (n=4) [min, max] | +0.296 [+0.291, +0.301] |  |  |
| p4k | pr_pct_per_K per K (n=4) [min, max] | +2.614 [+2.587, +2.647] |  | +3.685 |
| p4k | FLUT per K (n=4) [min, max] | +2.238 [+2.232, +2.243] |  | +2.460 |
| p4k | toa per K (n=4) [min, max] | +1.892 [+1.878, +1.910] |  | +1.853 |
| p4k | damping per K (n=4) [min, max] | +1.944 [+1.937, +1.955] |  | +1.934 |
