# CO2-response battery: a4e5

checkpoint `/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/runs/atm-s4/training_checkpoints/ema_ckpt_0005.tar`; scorer eval/co2.py; references eval/ref/co2-reference.md

| test | quantity | this | old ACE (same ckpt) | E3SM |
|---|---|---|---|---|
| step | co2x1.2 land day1 (K/100 ppm, n=8) | +0.078 +- 0.004 |  |  |
| step | co2x1.2 land d1_3 (K/100 ppm, n=8) | +0.158 +- 0.009 |  |  |
| step | co2x1.2 land d8_14 (K/100 ppm, n=8) | +0.489 +- 0.060 |  |  |
| step | co2x1.2 land d46_60 (K/100 ppm, n=8) | +0.874 +- 0.106 |  | +0.373 |
| step | co2x2 land day1 (K/100 ppm, n=8) | +0.044 +- 0.005 |  |  |
| step | co2x2 land d1_3 (K/100 ppm, n=8) | +0.116 +- 0.014 |  |  |
| step | co2x2 land d8_14 (K/100 ppm, n=8) | +0.506 +- 0.074 |  |  |
| step | co2x2 land d46_60 (K/100 ppm, n=8) | +0.697 +- 0.048 |  |  |
| step | co2x4 land day1 (K/100 ppm, n=8) | -0.037 +- 0.011 |  |  |
| step | co2x4 land d1_3 (K/100 ppm, n=8) | +0.006 +- 0.024 |  |  |
| step | co2x4 land d8_14 (K/100 ppm, n=8) | +0.285 +- 0.059 |  |  |
| step | co2x4 land d46_60 (K/100 ppm, n=8) | +0.515 +- 0.024 |  |  |
| step | sst1 land day1 (K/K SST, n=8) | -0.035 +- 0.003 |  |  |
| step | sst1 land d1_3 (K/K SST, n=8) | -0.036 +- 0.007 |  |  |
| step | sst1 land d8_14 (K/K SST, n=8) | +0.143 +- 0.033 |  |  |
| step | sst1 land d46_60 (K/K SST, n=8) | +0.628 +- 0.134 |  |  |
| step | co2x1.2 ocean T2m d1_3 (K/100 ppm, n=8) | +0.120 +- 0.003 |  |  |
| step | co2x1.2 ocean T2m d8_14 (K/100 ppm, n=8) | +0.261 +- 0.008 |  |  |
| step | co2x1.2 ocean T2m d46_60 (K/100 ppm, n=8) | +0.294 +- 0.038 |  |  |
| step | sst1 ocean T2m d1_3 (K/K SST, n=8) | +0.292 +- 0.001 |  |  |
| step | sst1 ocean T2m d8_14 (K/K SST, n=8) | +0.552 +- 0.004 |  |  |
| step | sst1 ocean T2m d46_60 (K/K SST, n=8) | +0.670 +- 0.020 |  |  |
| step | sst1 land adjustment fraction d8-14 / d46-60 | +0.228 |  |  |
| step | co2x1.2 growth d8-14 / d1-3 | +3.095 |  |  |
| step | linearity co2x2 / x1.2 per 100 ppm (d8-14; d46-60) | 1.03; 0.80 |  |  |
| step | linearity co2x4 / x1.2 per 100 ppm (d8-14; d46-60) | 0.58; 0.59 |  |  |
| erf | x1p25 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +1.13 +- 2.01; +1.016 +- 0.438 |  | +1.84; +0.265 |
| erf | F1 (ERF355 1.46-2.18, ERF426 2.47-3.70): n/a | +1.13 |  | +1.84 |
| erf | x1.25: LW share; land/ERF (K per W m-2); marine air | 0.50; 0.900; +0.262 |  | -; 0.144; - |
| p4k | t2m_land per K (n=4) [min, max] | +0.589 [+0.517, +0.660] |  | +1.384 |
| p4k | t2m_ocn per K (n=4) [min, max] | +0.670 [+0.648, +0.694] |  | +1.014 |
| p4k | land_ocean_ratio per K (n=4) [min, max] | +0.881 [+0.755, +1.018] |  |  |
| p4k | t2m_glob per K (n=4) [min, max] | +0.644 [+0.626, +0.671] |  | +1.121 |
| p4k | UT_amp_glob per K (n=4) [min, max] | +1.554 [+1.459, +1.656] |  | +1.237 |
| p4k | UT_amp_trop per K (n=4) [min, max] | +1.800 [+1.747, +1.859] |  |  |
| p4k | dT_0 per K (n=4) [min, max] | +0.196 [+0.124, +0.243] |  | +0.550 |
| p4k | dT0_trop per K (n=4) [min, max] | -0.117 [-0.193, -0.067] |  |  |
| p4k | dT0_ext per K (n=4) [min, max] | +0.356 [+0.306, +0.386] |  |  |
| p4k | pr_pct_per_K per K (n=4) [min, max] | +2.864 [+2.807, +2.978] |  | +3.685 |
| p4k | FLUT per K (n=4) [min, max] | +2.166 [+2.090, +2.263] |  | +2.460 |
| p4k | toa per K (n=4) [min, max] | +2.478 [+2.171, +2.797] |  | +1.853 |
| p4k | damping per K (n=4) [min, max] | +2.494 [+2.196, +2.804] |  | +1.934 |
