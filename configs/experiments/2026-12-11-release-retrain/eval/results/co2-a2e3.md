# CO2-response battery: a2e3

checkpoint `/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/runs/atm-s2/training_checkpoints/ema_ckpt_0003.tar`; scorer eval/co2.py; references eval/ref/co2-reference.md

| test | quantity | this | old ACE (same ckpt) | E3SM |
|---|---|---|---|---|
| aimip | W40 land T2m trend hist (K/dec) | +0.372 |  | +0.412 |
| aimip | W40 global T2m trend hist | +0.268 |  | +0.290 |
| aimip | W40 land trend kept with CO2 held (held/hist) | +0.560 |  |  |
| aimip | W40 CO2-input share of land trend | +0.440 |  |  |
| aimip | W40 land T2m [hist-held] (K/dec, +- SE) | +0.164 +- 0.085 |  |  |
| aimip | W40 glob T2m [hist-held] (K/dec, +- SE) | +0.118 +- 0.018 |  |  |
| aimip | radiative share (RR1 const / hist) [uses old RR1 radiative constant; not measured for this checkpoint] | +0.234 |  |  |
| aimip | shortcut S_X (K/dec), share [WR(ii) >= 0.20: True] [uses old RR1 radiative constant; not measured for this checkpoint] | +0.077 (0.21) |  |  |
| aimip | shortcut S_X' = [hist-held] - 0.087 x ERF355/1.33 (K/dec), share [RR1 scaled by this ckpt's ERF355; not measured] | +0.068 (0.18) |  |  |
| aimip | strat marker T_0: hist cooling / E3SM; held cooling (RIGHT PATHWAY) | 1.04; -0.030 |  | +0.351 |
| aimip | R_fast W35 land (90% CI) | 4.69 [1.99, 12.87] |  | den +0.048 K/dec |
| aimip | tropical A2 = tr(T_2)/tr(T_6), ratio to E3SM | 1.75 (ratio 0.99 [0.93, 1.01]) |  | +1.760 |
| aimip | QBO: U_0 10S-10N monthly SD (m/s) | +0.553 |  | +4.439 |
| aimip | W20 (co2-clock) glob trend hist / held | +0.256 / +0.155 |  | +0.340 |
| aimip | W20 (co2-clock) landfrac trend hist / held | +0.321 / +0.166 |  | +0.452 |
| step | co2x1.2 land day1 (K/100 ppm, n=8) | +0.189 +- 0.006 |  |  |
| step | co2x1.2 land d1_3 (K/100 ppm, n=8) | +0.336 +- 0.011 |  |  |
| step | co2x1.2 land d8_14 (K/100 ppm, n=8) | +0.727 +- 0.045 |  |  |
| step | co2x1.2 land d46_60 (K/100 ppm, n=8) | +0.712 +- 0.156 |  | +0.373 |
| step | co2x2 land day1 (K/100 ppm, n=8) | +0.044 +- 0.004 |  |  |
| step | co2x2 land d1_3 (K/100 ppm, n=8) | +0.112 +- 0.007 |  |  |
| step | co2x2 land d8_14 (K/100 ppm, n=8) | +0.450 +- 0.047 |  |  |
| step | co2x2 land d46_60 (K/100 ppm, n=8) | +0.586 +- 0.042 |  |  |
| step | co2x4 land day1 (K/100 ppm, n=8) | -0.217 +- 0.006 |  |  |
| step | co2x4 land d1_3 (K/100 ppm, n=8) | -0.316 +- 0.018 |  |  |
| step | co2x4 land d8_14 (K/100 ppm, n=8) | -0.320 +- 0.094 |  |  |
| step | co2x4 land d46_60 (K/100 ppm, n=8) | -0.066 +- 0.088 |  |  |
| step | sst1 land day1 (K/K SST, n=8) | -0.051 +- 0.005 |  |  |
| step | sst1 land d1_3 (K/K SST, n=8) | -0.068 +- 0.009 |  |  |
| step | sst1 land d8_14 (K/K SST, n=8) | +0.044 +- 0.035 |  |  |
| step | sst1 land d46_60 (K/K SST, n=8) | +0.598 +- 0.157 |  |  |
| step | co2x1.2 ocean T2m d1_3 (K/100 ppm, n=8) | +0.116 +- 0.010 |  |  |
| step | co2x1.2 ocean T2m d8_14 (K/100 ppm, n=8) | +0.293 +- 0.028 |  |  |
| step | co2x1.2 ocean T2m d46_60 (K/100 ppm, n=8) | +0.385 +- 0.020 |  |  |
| step | sst1 ocean T2m d1_3 (K/K SST, n=8) | +0.257 +- 0.002 |  |  |
| step | sst1 ocean T2m d8_14 (K/K SST, n=8) | +0.512 +- 0.007 |  |  |
| step | sst1 ocean T2m d46_60 (K/K SST, n=8) | +0.597 +- 0.014 |  |  |
| step | sst1 land adjustment fraction d8-14 / d46-60 | +0.074 |  |  |
| step | co2x1.2 growth d8-14 / d1-3 | +2.166 |  |  |
| step | linearity co2x2 / x1.2 per 100 ppm (d8-14; d46-60) | 0.62; 0.82 |  |  |
| step | linearity co2x4 / x1.2 per 100 ppm (d8-14; d46-60) | -0.44; -0.09 |  |  |
| erf | x0p5 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | -3.02 +- 0.04; -1.406 +- 0.019 |  |  |
| erf | x1p25 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +1.46 +- 0.01; +0.682 +- 0.019 |  | +1.84; +0.265 |
| erf | x1p5 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +2.93 +- 0.04; +1.378 +- 0.044 |  | +3.15; +0.435 |
| erf | x2 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +6.00 +- 0.02; +2.574 +- 0.055 |  |  |
| erf | x4 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +18.60 +- 0.01; +7.227 +- 0.004 |  |  |
| erf | F1 (ERF355 1.46-2.18, ERF426 2.47-3.70): PASS | +1.46 |  | +1.84 |
| erf | 4xCO2 ERF (ClimateBench 6.5-9.0) | +18.60 |  | +6.30 |
| erf | x1.25: LW share; land/ERF (K per W m-2); marine air | 0.63; 0.466; +0.268 |  | -; 0.144; - |
| erf | x1.5: LW share; land/ERF (K per W m-2); marine air | 0.61; 0.471; +0.516 |  | 0.90; 0.138; +0.053 |
| p4k | t2m_land per K (n=4) [min, max] | +0.581 [+0.548, +0.614] |  | +1.384 |
| p4k | t2m_ocn per K (n=4) [min, max] | +0.632 [+0.623, +0.641] |  | +1.014 |
| p4k | land_ocean_ratio per K (n=4) [min, max] | +0.919 [+0.866, +0.984] |  |  |
| p4k | t2m_glob per K (n=4) [min, max] | +0.623 [+0.610, +0.628] |  | +1.121 |
| p4k | UT_amp_glob per K (n=4) [min, max] | +1.351 [+1.332, +1.364] |  | +1.237 |
| p4k | UT_amp_trop per K (n=4) [min, max] | +1.649 [+1.629, +1.671] |  |  |
| p4k | dT_0 per K (n=4) [min, max] | +0.171 [+0.169, +0.174] |  | +0.550 |
| p4k | dT0_trop per K (n=4) [min, max] | -0.013 [-0.024, -0.005] |  |  |
| p4k | dT0_ext per K (n=4) [min, max] | +0.267 [+0.264, +0.270] |  |  |
| p4k | pr_pct_per_K per K (n=4) [min, max] | +2.732 [+2.653, +2.795] |  | +3.685 |
| p4k | FLUT per K (n=4) [min, max] | +1.910 [+1.867, +1.934] |  | +2.460 |
| p4k | toa per K (n=4) [min, max] | +1.848 [+1.781, +1.896] |  | +1.853 |
| p4k | damping per K (n=4) [min, max] | +1.878 [+1.810, +1.926] |  | +1.934 |
