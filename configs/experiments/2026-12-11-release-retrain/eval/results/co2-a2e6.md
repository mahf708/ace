# CO2-response battery: a2e6

checkpoint `/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/runs/atm-s2/training_checkpoints/ema_ckpt_0006.tar`; scorer eval/co2.py; references eval/ref/co2-reference.md

| test | quantity | this | old ACE (same ckpt) | E3SM |
|---|---|---|---|---|
| aimip | W40 land T2m trend hist (K/dec) | +0.402 |  | +0.412 |
| aimip | W40 global T2m trend hist | +0.282 |  | +0.290 |
| aimip | W40 land trend kept with CO2 held (held/hist) | +0.519 |  |  |
| aimip | W40 CO2-input share of land trend | +0.481 |  |  |
| aimip | W40 land T2m [hist-held] (K/dec, +- SE) | +0.193 +- 0.023 |  |  |
| aimip | W40 glob T2m [hist-held] (K/dec, +- SE) | +0.113 +- 0.007 |  |  |
| aimip | radiative share (RR1 const / hist) [uses old RR1 radiative constant; not measured for this checkpoint] | +0.217 |  |  |
| aimip | shortcut S_X (K/dec), share [WR(ii) >= 0.20: True] [uses old RR1 radiative constant; not measured for this checkpoint] | +0.106 (0.26) |  |  |
| aimip | shortcut S_X' = [hist-held] - 0.087 x ERF355/1.33 (K/dec), share [RR1 scaled by this ckpt's ERF355; not measured] | +0.100 (0.25) |  |  |
| aimip | strat marker T_0: hist cooling / E3SM; held cooling (RIGHT PATHWAY) | 1.03; -0.029 |  | +0.351 |
| aimip | R_fast W35 land (90% CI) | 3.54 [2.09, 9.30] |  | den +0.048 K/dec |
| aimip | tropical A2 = tr(T_2)/tr(T_6), ratio to E3SM | 1.78 (ratio 1.01 [0.95, 1.04]) |  | +1.760 |
| aimip | QBO: U_0 10S-10N monthly SD (m/s) | +0.826 |  | +4.439 |
| aimip | W20 (co2-clock) glob trend hist / held | +0.264 / +0.171 |  | +0.340 |
| aimip | W20 (co2-clock) landfrac trend hist / held | +0.334 / +0.161 |  | +0.452 |
| step | co2x1.2 land day1 (K/100 ppm, n=8) | +0.133 +- 0.003 |  |  |
| step | co2x1.2 land d1_3 (K/100 ppm, n=8) | +0.235 +- 0.007 |  |  |
| step | co2x1.2 land d8_14 (K/100 ppm, n=8) | +0.526 +- 0.032 |  |  |
| step | co2x1.2 land d46_60 (K/100 ppm, n=8) | +0.860 +- 0.129 |  | +0.373 |
| step | co2x2 land day1 (K/100 ppm, n=8) | +0.033 +- 0.002 |  |  |
| step | co2x2 land d1_3 (K/100 ppm, n=8) | +0.101 +- 0.006 |  |  |
| step | co2x2 land d8_14 (K/100 ppm, n=8) | +0.398 +- 0.041 |  |  |
| step | co2x2 land d46_60 (K/100 ppm, n=8) | +0.601 +- 0.039 |  |  |
| step | co2x4 land day1 (K/100 ppm, n=8) | -0.156 +- 0.005 |  |  |
| step | co2x4 land d1_3 (K/100 ppm, n=8) | -0.190 +- 0.012 |  |  |
| step | co2x4 land d8_14 (K/100 ppm, n=8) | -0.003 +- 0.052 |  |  |
| step | co2x4 land d46_60 (K/100 ppm, n=8) | +0.272 +- 0.042 |  |  |
| step | sst1 land day1 (K/K SST, n=8) | -0.034 +- 0.005 |  |  |
| step | sst1 land d1_3 (K/K SST, n=8) | -0.020 +- 0.008 |  |  |
| step | sst1 land d8_14 (K/K SST, n=8) | +0.199 +- 0.021 |  |  |
| step | sst1 land d46_60 (K/K SST, n=8) | +0.623 +- 0.205 |  |  |
| step | co2x1.2 ocean T2m d1_3 (K/100 ppm, n=8) | +0.109 +- 0.009 |  |  |
| step | co2x1.2 ocean T2m d8_14 (K/100 ppm, n=8) | +0.249 +- 0.018 |  |  |
| step | co2x1.2 ocean T2m d46_60 (K/100 ppm, n=8) | +0.278 +- 0.031 |  |  |
| step | sst1 ocean T2m d1_3 (K/K SST, n=8) | +0.313 +- 0.001 |  |  |
| step | sst1 ocean T2m d8_14 (K/K SST, n=8) | +0.595 +- 0.005 |  |  |
| step | sst1 ocean T2m d46_60 (K/K SST, n=8) | +0.677 +- 0.018 |  |  |
| step | sst1 land adjustment fraction d8-14 / d46-60 | +0.319 |  |  |
| step | co2x1.2 growth d8-14 / d1-3 | +2.241 |  |  |
| step | linearity co2x2 / x1.2 per 100 ppm (d8-14; d46-60) | 0.76; 0.70 |  |  |
| step | linearity co2x4 / x1.2 per 100 ppm (d8-14; d46-60) | -0.01; 0.32 |  |  |
| erf | x0p5 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | -2.84 +- 0.02; -1.180 +- 0.008 |  |  |
| erf | x1p25 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +1.43 +- 0.00; +0.606 +- 0.003 |  | +1.84; +0.265 |
| erf | x1p5 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +2.82 +- 0.02; +1.211 +- 0.035 |  | +3.15; +0.435 |
| erf | x2 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +5.59 +- 0.04; +2.420 +- 0.008 |  |  |
| erf | x4 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +15.72 +- 0.00; +6.837 +- 0.007 |  |  |
| erf | F1 (ERF355 1.46-2.18, ERF426 2.47-3.70): FAIL | +1.43 |  | +1.84 |
| erf | 4xCO2 ERF (ClimateBench 6.5-9.0) | +15.72 |  | +6.30 |
| erf | x1.25: LW share; land/ERF (K per W m-2); marine air | 0.72; 0.424; +0.208 |  | -; 0.144; - |
| erf | x1.5: LW share; land/ERF (K per W m-2); marine air | 0.71; 0.430; +0.415 |  | 0.90; 0.138; +0.053 |
| p4k | t2m_land per K (n=4) [min, max] | +0.725 [+0.700, +0.748] |  | +1.384 |
| p4k | t2m_ocn per K (n=4) [min, max] | +0.713 [+0.712, +0.715] |  | +1.014 |
| p4k | land_ocean_ratio per K (n=4) [min, max] | +1.016 [+0.979, +1.049] |  |  |
| p4k | t2m_glob per K (n=4) [min, max] | +0.723 [+0.715, +0.730] |  | +1.121 |
| p4k | UT_amp_glob per K (n=4) [min, max] | +1.336 [+1.321, +1.347] |  | +1.237 |
| p4k | UT_amp_trop per K (n=4) [min, max] | +1.796 [+1.785, +1.806] |  |  |
| p4k | dT_0 per K (n=4) [min, max] | +0.134 [+0.132, +0.136] |  | +0.550 |
| p4k | dT0_trop per K (n=4) [min, max] | -0.071 [-0.085, -0.047] |  |  |
| p4k | dT0_ext per K (n=4) [min, max] | +0.240 [+0.223, +0.249] |  |  |
| p4k | pr_pct_per_K per K (n=4) [min, max] | +2.579 [+2.543, +2.608] |  | +3.685 |
| p4k | FLUT per K (n=4) [min, max] | +1.987 [+1.973, +2.008] |  | +2.460 |
| p4k | toa per K (n=4) [min, max] | +1.673 [+1.650, +1.700] |  | +1.853 |
| p4k | damping per K (n=4) [min, max] | +1.716 [+1.696, +1.747] |  | +1.934 |
