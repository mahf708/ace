# CO2-response battery: a3e8

checkpoint `/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/runs/atm-s3/training_checkpoints/ema_ckpt_0008.tar`; scorer eval/co2.py; references eval/ref/co2-reference.md

| test | quantity | this | old ACE (same ckpt) | E3SM |
|---|---|---|---|---|
| step | co2x1.2 land day1 (K/100 ppm, n=8) | +0.052 +- 0.004 |  |  |
| step | co2x1.2 land d1_3 (K/100 ppm, n=8) | +0.128 +- 0.010 |  |  |
| step | co2x1.2 land d8_14 (K/100 ppm, n=8) | +0.381 +- 0.089 |  |  |
| step | co2x1.2 land d46_60 (K/100 ppm, n=8) | +0.928 +- 0.240 |  | +0.373 |
| step | co2x2 land day1 (K/100 ppm, n=8) | +0.125 +- 0.003 |  |  |
| step | co2x2 land d1_3 (K/100 ppm, n=8) | +0.229 +- 0.008 |  |  |
| step | co2x2 land d8_14 (K/100 ppm, n=8) | +0.676 +- 0.060 |  |  |
| step | co2x2 land d46_60 (K/100 ppm, n=8) | +0.906 +- 0.035 |  |  |
| step | co2x4 land day1 (K/100 ppm, n=8) | +0.280 +- 0.004 |  |  |
| step | co2x4 land d1_3 (K/100 ppm, n=8) | +0.448 +- 0.004 |  |  |
| step | co2x4 land d8_14 (K/100 ppm, n=8) | +0.993 +- 0.031 |  |  |
| step | co2x4 land d46_60 (K/100 ppm, n=8) | +1.307 +- 0.035 |  |  |
| step | sst1 land day1 (K/K SST, n=8) | -0.008 +- 0.003 |  |  |
| step | sst1 land d1_3 (K/K SST, n=8) | +0.012 +- 0.007 |  |  |
| step | sst1 land d8_14 (K/K SST, n=8) | +0.277 +- 0.024 |  |  |
| step | sst1 land d46_60 (K/K SST, n=8) | +0.734 +- 0.133 |  |  |
| step | co2x1.2 ocean T2m d1_3 (K/100 ppm, n=8) | +0.164 +- 0.003 |  |  |
| step | co2x1.2 ocean T2m d8_14 (K/100 ppm, n=8) | +0.290 +- 0.014 |  |  |
| step | co2x1.2 ocean T2m d46_60 (K/100 ppm, n=8) | +0.339 +- 0.027 |  |  |
| step | sst1 ocean T2m d1_3 (K/K SST, n=8) | +0.314 +- 0.002 |  |  |
| step | sst1 ocean T2m d8_14 (K/K SST, n=8) | +0.588 +- 0.009 |  |  |
| step | sst1 ocean T2m d46_60 (K/K SST, n=8) | +0.707 +- 0.022 |  |  |
| step | sst1 land adjustment fraction d8-14 / d46-60 | +0.377 |  |  |
| step | co2x1.2 growth d8-14 / d1-3 | +2.973 |  |  |
| step | linearity co2x2 / x1.2 per 100 ppm (d8-14; d46-60) | 1.77; 0.98 |  |  |
| step | linearity co2x4 / x1.2 per 100 ppm (d8-14; d46-60) | 2.61; 1.41 |  |  |
| erf | x1p25 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +1.42 +- 0.07; +0.517 +- 0.004 |  | +1.84; +0.265 |
| erf | F1 (ERF355 1.46-2.18, ERF426 2.47-3.70): n/a | +1.42 |  | +1.84 |
| erf | x1.25: LW share; land/ERF (K per W m-2); marine air | 0.71; 0.365; +0.209 |  | -; 0.144; - |
| p4k | t2m_land per K (n=4) [min, max] | +0.754 [+0.739, +0.768] |  | +1.384 |
| p4k | t2m_ocn per K (n=4) [min, max] | +0.707 [+0.704, +0.709] |  | +1.014 |
| p4k | land_ocean_ratio per K (n=4) [min, max] | +1.066 [+1.050, +1.085] |  |  |
| p4k | t2m_glob per K (n=4) [min, max] | +0.726 [+0.718, +0.731] |  | +1.121 |
| p4k | UT_amp_glob per K (n=4) [min, max] | +1.348 [+1.338, +1.357] |  | +1.237 |
| p4k | UT_amp_trop per K (n=4) [min, max] | +1.798 [+1.793, +1.804] |  |  |
| p4k | dT_0 per K (n=4) [min, max] | +0.226 [+0.222, +0.229] |  | +0.550 |
| p4k | dT0_trop per K (n=4) [min, max] | +0.037 [+0.032, +0.044] |  |  |
| p4k | dT0_ext per K (n=4) [min, max] | +0.311 [+0.309, +0.313] |  |  |
| p4k | pr_pct_per_K per K (n=4) [min, max] | +2.663 [+2.618, +2.703] |  | +3.685 |
| p4k | FLUT per K (n=4) [min, max] | +2.148 [+2.123, +2.166] |  | +2.460 |
| p4k | toa per K (n=4) [min, max] | +1.867 [+1.837, +1.900] |  | +1.853 |
| p4k | damping per K (n=4) [min, max] | +1.914 [+1.883, +1.948] |  | +1.934 |
