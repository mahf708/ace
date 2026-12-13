# CO2-response battery: a5e8

checkpoint `/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/runs/atm-s5/training_checkpoints/ema_ckpt_0008.tar`; scorer eval/co2.py; references eval/ref/co2-reference.md

| test | quantity | this | old ACE (same ckpt) | E3SM |
|---|---|---|---|---|
| step | co2x1.2 land day1 (K/100 ppm, n=8) | +0.060 +- 0.003 |  |  |
| step | co2x1.2 land d1_3 (K/100 ppm, n=8) | +0.143 +- 0.003 |  |  |
| step | co2x1.2 land d8_14 (K/100 ppm, n=8) | +0.519 +- 0.061 |  |  |
| step | co2x1.2 land d46_60 (K/100 ppm, n=8) | +0.294 +- 0.272 |  | +0.373 |
| step | co2x2 land day1 (K/100 ppm, n=8) | -0.000 +- 0.003 |  |  |
| step | co2x2 land d1_3 (K/100 ppm, n=8) | +0.054 +- 0.007 |  |  |
| step | co2x2 land d8_14 (K/100 ppm, n=8) | +0.416 +- 0.040 |  |  |
| step | co2x2 land d46_60 (K/100 ppm, n=8) | +0.624 +- 0.031 |  |  |
| step | co2x4 land day1 (K/100 ppm, n=8) | -0.089 +- 0.006 |  |  |
| step | co2x4 land d1_3 (K/100 ppm, n=8) | -0.094 +- 0.015 |  |  |
| step | co2x4 land d8_14 (K/100 ppm, n=8) | +0.125 +- 0.034 |  |  |
| step | co2x4 land d46_60 (K/100 ppm, n=8) | +0.520 +- 0.010 |  |  |
| step | sst1 land day1 (K/K SST, n=8) | -0.013 +- 0.004 |  |  |
| step | sst1 land d1_3 (K/K SST, n=8) | +0.001 +- 0.008 |  |  |
| step | sst1 land d8_14 (K/K SST, n=8) | +0.282 +- 0.029 |  |  |
| step | sst1 land d46_60 (K/K SST, n=8) | +0.603 +- 0.114 |  |  |
| step | co2x1.2 ocean T2m d1_3 (K/100 ppm, n=8) | +0.074 +- 0.003 |  |  |
| step | co2x1.2 ocean T2m d8_14 (K/100 ppm, n=8) | +0.173 +- 0.010 |  |  |
| step | co2x1.2 ocean T2m d46_60 (K/100 ppm, n=8) | +0.254 +- 0.024 |  |  |
| step | sst1 ocean T2m d1_3 (K/K SST, n=8) | +0.321 +- 0.001 |  |  |
| step | sst1 ocean T2m d8_14 (K/K SST, n=8) | +0.588 +- 0.005 |  |  |
| step | sst1 ocean T2m d46_60 (K/K SST, n=8) | +0.704 +- 0.023 |  |  |
| step | sst1 land adjustment fraction d8-14 / d46-60 | +0.468 |  |  |
| step | co2x1.2 growth d8-14 / d1-3 | +3.624 |  |  |
| step | linearity co2x2 / x1.2 per 100 ppm (d8-14; d46-60) | 0.80; 2.12 |  |  |
| step | linearity co2x4 / x1.2 per 100 ppm (d8-14; d46-60) | 0.24; 1.77 |  |  |
| erf | x1p25 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +1.36 +- 0.00; +0.525 +- 0.038 |  | +1.84; +0.265 |
| erf | F1 (ERF355 1.46-2.18, ERF426 2.47-3.70): n/a | +1.36 |  | +1.84 |
| erf | x1.25: LW share; land/ERF (K per W m-2); marine air | 0.69; 0.386; +0.204 |  | -; 0.144; - |
| p4k | t2m_land per K (n=4) [min, max] | +0.748 [+0.733, +0.767] |  | +1.384 |
| p4k | t2m_ocn per K (n=4) [min, max] | +0.720 [+0.719, +0.722] |  | +1.014 |
| p4k | land_ocean_ratio per K (n=4) [min, max] | +1.039 [+1.017, +1.062] |  |  |
| p4k | t2m_glob per K (n=4) [min, max] | +0.737 [+0.732, +0.746] |  | +1.121 |
| p4k | UT_amp_glob per K (n=4) [min, max] | +1.241 [+1.220, +1.266] |  | +1.237 |
| p4k | UT_amp_trop per K (n=4) [min, max] | +1.812 [+1.798, +1.830] |  |  |
| p4k | dT_0 per K (n=4) [min, max] | +0.190 [+0.188, +0.193] |  | +0.550 |
| p4k | dT0_trop per K (n=4) [min, max] | -0.091 [-0.094, -0.086] |  |  |
| p4k | dT0_ext per K (n=4) [min, max] | +0.327 [+0.323, +0.331] |  |  |
| p4k | pr_pct_per_K per K (n=4) [min, max] | +2.762 [+2.747, +2.787] |  | +3.685 |
| p4k | FLUT per K (n=4) [min, max] | +1.932 [+1.918, +1.944] |  | +2.460 |
| p4k | toa per K (n=4) [min, max] | +1.721 [+1.687, +1.739] |  | +1.853 |
| p4k | damping per K (n=4) [min, max] | +1.759 [+1.733, +1.774] |  | +1.934 |
