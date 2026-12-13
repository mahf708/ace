# CO2-response battery: a1e6

checkpoint `/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/runs/atm-s1/training_checkpoints/ema_ckpt_0006.tar`; scorer eval/co2.py; references eval/ref/co2-reference.md

| test | quantity | this | old ACE (same ckpt) | E3SM |
|---|---|---|---|---|
| aimip | W40 land T2m trend hist (K/dec) | +0.417 |  | +0.412 |
| aimip | W40 global T2m trend hist | +0.285 |  | +0.290 |
| aimip | W40 land trend kept with CO2 held (held/hist) | +0.494 |  |  |
| aimip | W40 CO2-input share of land trend | +0.506 |  |  |
| aimip | W40 land T2m [hist-held] (K/dec, +- SE) | +0.211 +- 0.017 |  |  |
| aimip | W40 glob T2m [hist-held] (K/dec, +- SE) | +0.116 +- 0.007 |  |  |
| aimip | radiative share (RR1 const / hist) [uses old RR1 radiative constant; not measured for this checkpoint] | +0.209 |  |  |
| aimip | shortcut S_X (K/dec), share [WR(ii) >= 0.20: True] [uses old RR1 radiative constant; not measured for this checkpoint] | +0.124 (0.30) |  |  |
| aimip | shortcut S_X' = [hist-held] - 0.087 x ERF355/1.33 (K/dec), share [RR1 scaled by this ckpt's ERF355; not measured] | +0.117 (0.28) |  |  |
| aimip | strat marker T_0: hist cooling / E3SM; held cooling (RIGHT PATHWAY) | 1.02; -0.026 |  | +0.351 |
| aimip | R_fast W35 land (90% CI) | 3.94 [2.39, 10.22] |  | den +0.048 K/dec |
| aimip | tropical A2 = tr(T_2)/tr(T_6), ratio to E3SM | 1.81 (ratio 1.03 [0.99, 1.05]) |  | +1.760 |
| aimip | QBO: U_0 10S-10N monthly SD (m/s) | +0.597 |  | +4.439 |
| aimip | W20 (co2-clock) glob trend hist / held | +0.262 / +0.181 |  | +0.340 |
| aimip | W20 (co2-clock) landfrac trend hist / held | +0.324 / +0.188 |  | +0.452 |
| step | co2x1.2 land day1 (K/100 ppm, n=8) | +0.110 +- 0.005 |  |  |
| step | co2x1.2 land d1_3 (K/100 ppm, n=8) | +0.219 +- 0.012 |  |  |
| step | co2x1.2 land d8_14 (K/100 ppm, n=8) | +0.535 +- 0.055 |  |  |
| step | co2x1.2 land d46_60 (K/100 ppm, n=8) | +0.573 +- 0.168 |  | +0.373 |
| step | co2x2 land day1 (K/100 ppm, n=8) | +0.108 +- 0.007 |  |  |
| step | co2x2 land d1_3 (K/100 ppm, n=8) | +0.220 +- 0.018 |  |  |
| step | co2x2 land d8_14 (K/100 ppm, n=8) | +0.563 +- 0.037 |  |  |
| step | co2x2 land d46_60 (K/100 ppm, n=8) | +0.734 +- 0.029 |  |  |
| step | co2x4 land day1 (K/100 ppm, n=8) | +0.103 +- 0.011 |  |  |
| step | co2x4 land d1_3 (K/100 ppm, n=8) | +0.227 +- 0.025 |  |  |
| step | co2x4 land d8_14 (K/100 ppm, n=8) | +0.461 +- 0.036 |  |  |
| step | co2x4 land d46_60 (K/100 ppm, n=8) | +0.668 +- 0.006 |  |  |
| step | sst1 land day1 (K/K SST, n=8) | -0.016 +- 0.004 |  |  |
| step | sst1 land d1_3 (K/K SST, n=8) | -0.001 +- 0.007 |  |  |
| step | sst1 land d8_14 (K/K SST, n=8) | +0.201 +- 0.059 |  |  |
| step | sst1 land d46_60 (K/K SST, n=8) | +0.898 +- 0.075 |  |  |
| step | co2x1.2 ocean T2m d1_3 (K/100 ppm, n=8) | +0.100 +- 0.002 |  |  |
| step | co2x1.2 ocean T2m d8_14 (K/100 ppm, n=8) | +0.199 +- 0.008 |  |  |
| step | co2x1.2 ocean T2m d46_60 (K/100 ppm, n=8) | +0.199 +- 0.020 |  |  |
| step | sst1 ocean T2m d1_3 (K/K SST, n=8) | +0.319 +- 0.001 |  |  |
| step | sst1 ocean T2m d8_14 (K/K SST, n=8) | +0.591 +- 0.006 |  |  |
| step | sst1 ocean T2m d46_60 (K/K SST, n=8) | +0.714 +- 0.015 |  |  |
| step | sst1 land adjustment fraction d8-14 / d46-60 | +0.223 |  |  |
| step | co2x1.2 growth d8-14 / d1-3 | +2.437 |  |  |
| step | linearity co2x2 / x1.2 per 100 ppm (d8-14; d46-60) | 1.05; 1.28 |  |  |
| step | linearity co2x4 / x1.2 per 100 ppm (d8-14; d46-60) | 0.86; 1.16 |  |  |
| erf | x0p5 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | -2.70 +- 0.00; -1.277 +- 0.002 |  |  |
| erf | x1p25 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +1.44 +- 0.02; +0.624 +- 0.012 |  | +1.84; +0.265 |
| erf | x1p5 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +2.83 +- 0.01; +1.245 +- 0.011 |  | +3.15; +0.435 |
| erf | x2 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +5.91 +- 0.04; +2.415 +- 0.004 |  |  |
| erf | x4 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +19.34 +- 0.02; +6.759 +- 0.006 |  |  |
| erf | F1 (ERF355 1.46-2.18, ERF426 2.47-3.70): FAIL | +1.44 |  | +1.84 |
| erf | 4xCO2 ERF (ClimateBench 6.5-9.0) | +19.34 |  | +6.30 |
| erf | x1.25: LW share; land/ERF (K per W m-2); marine air | 0.65; 0.433; +0.205 |  | -; 0.144; - |
| erf | x1.5: LW share; land/ERF (K per W m-2); marine air | 0.67; 0.439; +0.404 |  | 0.90; 0.138; +0.053 |
| p4k | t2m_land per K (n=4) [min, max] | +0.727 [+0.719, +0.733] |  | +1.384 |
| p4k | t2m_ocn per K (n=4) [min, max] | +0.707 [+0.705, +0.709] |  | +1.014 |
| p4k | land_ocean_ratio per K (n=4) [min, max] | +1.029 [+1.015, +1.039] |  |  |
| p4k | t2m_glob per K (n=4) [min, max] | +0.718 [+0.716, +0.720] |  | +1.121 |
| p4k | UT_amp_glob per K (n=4) [min, max] | +1.338 [+1.326, +1.357] |  | +1.237 |
| p4k | UT_amp_trop per K (n=4) [min, max] | +1.925 [+1.915, +1.937] |  |  |
| p4k | dT_0 per K (n=4) [min, max] | +0.144 [+0.143, +0.146] |  | +0.550 |
| p4k | dT0_trop per K (n=4) [min, max] | -0.004 [-0.011, +0.004] |  |  |
| p4k | dT0_ext per K (n=4) [min, max] | +0.214 [+0.209, +0.217] |  |  |
| p4k | pr_pct_per_K per K (n=4) [min, max] | +2.633 [+2.616, +2.663] |  | +3.685 |
| p4k | FLUT per K (n=4) [min, max] | +2.130 [+2.116, +2.147] |  | +2.460 |
| p4k | toa per K (n=4) [min, max] | +1.865 [+1.847, +1.876] |  | +1.853 |
| p4k | damping per K (n=4) [min, max] | +1.905 [+1.883, +1.920] |  | +1.934 |
