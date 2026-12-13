# CO2-response battery: a3e5

checkpoint `/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/runs/atm-s3/training_checkpoints/ema_ckpt_0005.tar`; scorer eval/co2.py; references eval/ref/co2-reference.md

| test | quantity | this | old ACE (same ckpt) | E3SM |
|---|---|---|---|---|
| step | co2x1.2 land day1 (K/100 ppm, n=8) | +0.038 +- 0.005 |  |  |
| step | co2x1.2 land d1_3 (K/100 ppm, n=8) | +0.106 +- 0.010 |  |  |
| step | co2x1.2 land d8_14 (K/100 ppm, n=8) | +0.403 +- 0.058 |  |  |
| step | co2x1.2 land d46_60 (K/100 ppm, n=8) | +0.767 +- 0.211 |  | +0.373 |
| step | co2x2 land day1 (K/100 ppm, n=8) | +0.110 +- 0.004 |  |  |
| step | co2x2 land d1_3 (K/100 ppm, n=8) | +0.216 +- 0.006 |  |  |
| step | co2x2 land d8_14 (K/100 ppm, n=8) | +0.648 +- 0.032 |  |  |
| step | co2x2 land d46_60 (K/100 ppm, n=8) | +0.895 +- 0.022 |  |  |
| step | co2x4 land day1 (K/100 ppm, n=8) | +0.252 +- 0.003 |  |  |
| step | co2x4 land d1_3 (K/100 ppm, n=8) | +0.433 +- 0.006 |  |  |
| step | co2x4 land d8_14 (K/100 ppm, n=8) | +0.973 +- 0.028 |  |  |
| step | co2x4 land d46_60 (K/100 ppm, n=8) | +1.262 +- 0.016 |  |  |
| step | sst1 land day1 (K/K SST, n=8) | +0.010 +- 0.004 |  |  |
| step | sst1 land d1_3 (K/K SST, n=8) | +0.032 +- 0.007 |  |  |
| step | sst1 land d8_14 (K/K SST, n=8) | +0.193 +- 0.039 |  |  |
| step | sst1 land d46_60 (K/K SST, n=8) | +0.732 +- 0.199 |  |  |
| step | co2x1.2 ocean T2m d1_3 (K/100 ppm, n=8) | +0.166 +- 0.003 |  |  |
| step | co2x1.2 ocean T2m d8_14 (K/100 ppm, n=8) | +0.305 +- 0.009 |  |  |
| step | co2x1.2 ocean T2m d46_60 (K/100 ppm, n=8) | +0.313 +- 0.035 |  |  |
| step | sst1 ocean T2m d1_3 (K/K SST, n=8) | +0.296 +- 0.001 |  |  |
| step | sst1 ocean T2m d8_14 (K/K SST, n=8) | +0.580 +- 0.005 |  |  |
| step | sst1 ocean T2m d46_60 (K/K SST, n=8) | +0.688 +- 0.014 |  |  |
| step | sst1 land adjustment fraction d8-14 / d46-60 | +0.264 |  |  |
| step | co2x1.2 growth d8-14 / d1-3 | +3.815 |  |  |
| step | linearity co2x2 / x1.2 per 100 ppm (d8-14; d46-60) | 1.61; 1.17 |  |  |
| step | linearity co2x4 / x1.2 per 100 ppm (d8-14; d46-60) | 2.41; 1.65 |  |  |
| erf | x1p25 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +1.50 +- 0.05; +0.549 +- 0.012 |  | +1.84; +0.265 |
| erf | F1 (ERF355 1.46-2.18, ERF426 2.47-3.70): n/a | +1.50 |  | +1.84 |
| erf | x1.25: LW share; land/ERF (K per W m-2); marine air | 0.71; 0.365; +0.214 |  | -; 0.144; - |
| p4k | t2m_land per K (n=4) [min, max] | +0.788 [+0.776, +0.801] |  | +1.384 |
| p4k | t2m_ocn per K (n=4) [min, max] | +0.692 [+0.690, +0.695] |  | +1.014 |
| p4k | land_ocean_ratio per K (n=4) [min, max] | +1.137 [+1.125, +1.152] |  |  |
| p4k | t2m_glob per K (n=4) [min, max] | +0.726 [+0.720, +0.732] |  | +1.121 |
| p4k | UT_amp_glob per K (n=4) [min, max] | +1.357 [+1.351, +1.361] |  | +1.237 |
| p4k | UT_amp_trop per K (n=4) [min, max] | +1.801 [+1.791, +1.816] |  |  |
| p4k | dT_0 per K (n=4) [min, max] | +0.171 [+0.167, +0.174] |  | +0.550 |
| p4k | dT0_trop per K (n=4) [min, max] | -0.080 [-0.097, -0.060] |  |  |
| p4k | dT0_ext per K (n=4) [min, max] | +0.293 [+0.283, +0.301] |  |  |
| p4k | pr_pct_per_K per K (n=4) [min, max] | +2.876 [+2.840, +2.925] |  | +3.685 |
| p4k | FLUT per K (n=4) [min, max] | +2.223 [+2.208, +2.234] |  | +2.460 |
| p4k | toa per K (n=4) [min, max] | +2.116 [+2.087, +2.156] |  | +1.853 |
| p4k | damping per K (n=4) [min, max] | +2.161 [+2.136, +2.203] |  | +1.934 |
