# CO2-response battery: axS2e4

checkpoint `/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/runs/cpl-cft-B-a2m3e6-Se50-s200/atm-ema4.tar`; scorer eval/co2.py; references eval/ref/co2-reference.md

| test | quantity | this | old ACE (same ckpt) | E3SM |
|---|---|---|---|---|
| aimip | W40 land T2m trend hist (K/dec) | +0.396 |  | +0.412 |
| aimip | W40 global T2m trend hist | +0.278 |  | +0.290 |
| aimip | W40 land trend kept with CO2 held (held/hist) | +0.634 |  |  |
| aimip | W40 CO2-input share of land trend | +0.366 |  |  |
| aimip | W40 land T2m [hist-held] (K/dec, +- SE) | +0.145 +- 0.015 |  |  |
| aimip | W40 glob T2m [hist-held] (K/dec, +- SE) | +0.094 +- 0.005 |  |  |
| aimip | radiative share (RR1 const / hist) [uses old RR1 radiative constant; not measured for this checkpoint] | +0.220 |  |  |
| aimip | shortcut S_X (K/dec), share [WR(ii) >= 0.20: False] [uses old RR1 radiative constant; not measured for this checkpoint] | +0.058 (0.15) |  |  |
| aimip | shortcut S_X' = [hist-held] - 0.087 x ERF355/1.33 (K/dec), share [RR1 scaled by this ckpt's ERF355; not measured] | +0.055 (0.14) |  |  |
| aimip | strat marker T_0: hist cooling / E3SM; held cooling (RIGHT PATHWAY) | 1.04; -0.047 |  | +0.351 |
| aimip | R_fast W35 land (90% CI) | 2.70 [1.62, 7.08] |  | den +0.048 K/dec |
| aimip | tropical A2 = tr(T_2)/tr(T_6), ratio to E3SM | 1.81 (ratio 1.03 [0.99, 1.05]) |  | +1.760 |
| aimip | QBO: U_0 10S-10N monthly SD (m/s) | +1.237 |  | +4.439 |
| aimip | W20 (co2-clock) glob trend hist / held | +0.277 / +0.194 |  | +0.340 |
| aimip | W20 (co2-clock) landfrac trend hist / held | +0.371 / +0.230 |  | +0.452 |
| step | co2x1.2 land day1 (K/100 ppm, n=8) | +0.072 +- 0.003 |  |  |
| step | co2x1.2 land d1_3 (K/100 ppm, n=8) | +0.158 +- 0.006 |  |  |
| step | co2x1.2 land d8_14 (K/100 ppm, n=8) | +0.584 +- 0.070 |  |  |
| step | co2x1.2 land d46_60 (K/100 ppm, n=8) | +1.026 +- 0.100 |  | +0.373 |
| step | co2x2 land day1 (K/100 ppm, n=8) | +0.113 +- 0.006 |  |  |
| step | co2x2 land d1_3 (K/100 ppm, n=8) | +0.213 +- 0.007 |  |  |
| step | co2x2 land d8_14 (K/100 ppm, n=8) | +0.685 +- 0.059 |  |  |
| step | co2x2 land d46_60 (K/100 ppm, n=8) | +0.789 +- 0.042 |  |  |
| step | co2x4 land day1 (K/100 ppm, n=8) | +0.214 +- 0.008 |  |  |
| step | co2x4 land d1_3 (K/100 ppm, n=8) | +0.365 +- 0.009 |  |  |
| step | co2x4 land d8_14 (K/100 ppm, n=8) | +0.888 +- 0.032 |  |  |
| step | co2x4 land d46_60 (K/100 ppm, n=8) | +0.852 +- 0.030 |  |  |
| step | sst1 land day1 (K/K SST, n=8) | +0.024 +- 0.004 |  |  |
| step | sst1 land d1_3 (K/K SST, n=8) | +0.054 +- 0.006 |  |  |
| step | sst1 land d8_14 (K/K SST, n=8) | +0.346 +- 0.016 |  |  |
| step | sst1 land d46_60 (K/K SST, n=8) | +0.927 +- 0.128 |  |  |
| step | co2x1.2 ocean T2m d1_3 (K/100 ppm, n=8) | +0.176 +- 0.005 |  |  |
| step | co2x1.2 ocean T2m d8_14 (K/100 ppm, n=8) | +0.312 +- 0.012 |  |  |
| step | co2x1.2 ocean T2m d46_60 (K/100 ppm, n=8) | +0.337 +- 0.023 |  |  |
| step | sst1 ocean T2m d1_3 (K/K SST, n=8) | +0.328 +- 0.002 |  |  |
| step | sst1 ocean T2m d8_14 (K/K SST, n=8) | +0.602 +- 0.004 |  |  |
| step | sst1 ocean T2m d46_60 (K/K SST, n=8) | +0.723 +- 0.023 |  |  |
| step | sst1 land adjustment fraction d8-14 / d46-60 | +0.374 |  |  |
| step | co2x1.2 growth d8-14 / d1-3 | +3.699 |  |  |
| step | linearity co2x2 / x1.2 per 100 ppm (d8-14; d46-60) | 1.17; 0.77 |  |  |
| step | linearity co2x4 / x1.2 per 100 ppm (d8-14; d46-60) | 1.52; 0.83 |  |  |
| erf | x0p5 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | -2.44 +- 0.05; -1.037 +- 0.015 |  |  |
| erf | x1p25 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +1.38 +- 0.06; +0.537 +- 0.001 |  | +1.84; +0.265 |
| erf | x1p5 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +2.74 +- 0.07; +1.044 +- 0.030 |  | +3.15; +0.435 |
| erf | x2 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +5.56 +- 0.06; +2.049 +- 0.008 |  |  |
| erf | x4 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +17.19 +- 0.03; +6.057 +- 0.014 |  |  |
| erf | F1 (ERF355 1.46-2.18, ERF426 2.47-3.70): FAIL | +1.38 |  | +1.84 |
| erf | 4xCO2 ERF (ClimateBench 6.5-9.0) | +17.19 |  | +6.30 |
| erf | x1.25: LW share; land/ERF (K per W m-2); marine air | 0.80; 0.389; +0.190 |  | -; 0.144; - |
| erf | x1.5: LW share; land/ERF (K per W m-2); marine air | 0.80; 0.382; +0.371 |  | 0.90; 0.138; +0.053 |
| p4k | t2m_land per K (n=4) [min, max] | +0.842 [+0.823, +0.855] |  | +1.384 |
| p4k | t2m_ocn per K (n=4) [min, max] | +0.734 [+0.732, +0.737] |  | +1.014 |
| p4k | land_ocean_ratio per K (n=4) [min, max] | +1.146 [+1.116, +1.168] |  |  |
| p4k | t2m_glob per K (n=4) [min, max] | +0.772 [+0.768, +0.775] |  | +1.121 |
| p4k | UT_amp_glob per K (n=4) [min, max] | +1.413 [+1.406, +1.428] |  | +1.237 |
| p4k | UT_amp_trop per K (n=4) [min, max] | +1.831 [+1.827, +1.835] |  |  |
| p4k | dT_0 per K (n=4) [min, max] | +0.272 [+0.270, +0.273] |  | +0.550 |
| p4k | dT0_trop per K (n=4) [min, max] | +0.237 [+0.217, +0.252] |  |  |
| p4k | dT0_ext per K (n=4) [min, max] | +0.281 [+0.275, +0.292] |  |  |
| p4k | pr_pct_per_K per K (n=4) [min, max] | +2.558 [+2.528, +2.575] |  | +3.685 |
| p4k | FLUT per K (n=4) [min, max] | +2.250 [+2.239, +2.258] |  | +2.460 |
| p4k | toa per K (n=4) [min, max] | +1.898 [+1.875, +1.913] |  | +1.853 |
| p4k | damping per K (n=4) [min, max] | +1.950 [+1.931, +1.965] |  | +1.934 |
