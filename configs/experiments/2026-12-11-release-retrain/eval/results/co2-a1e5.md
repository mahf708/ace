# CO2-response battery: a1e5

checkpoint `/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/runs/atm-s1/training_checkpoints/ema_ckpt_0005.tar`; scorer eval/co2.py; references eval/ref/co2-reference.md

| test | quantity | this | old ACE (same ckpt) | E3SM |
|---|---|---|---|---|
| step | co2x1.2 land day1 (K/100 ppm, n=8) | +0.106 +- 0.005 |  |  |
| step | co2x1.2 land d1_3 (K/100 ppm, n=8) | +0.219 +- 0.012 |  |  |
| step | co2x1.2 land d8_14 (K/100 ppm, n=8) | +0.406 +- 0.050 |  |  |
| step | co2x1.2 land d46_60 (K/100 ppm, n=8) | +0.677 +- 0.144 |  | +0.373 |
| step | co2x2 land day1 (K/100 ppm, n=8) | +0.106 +- 0.007 |  |  |
| step | co2x2 land d1_3 (K/100 ppm, n=8) | +0.227 +- 0.018 |  |  |
| step | co2x2 land d8_14 (K/100 ppm, n=8) | +0.594 +- 0.060 |  |  |
| step | co2x2 land d46_60 (K/100 ppm, n=8) | +0.774 +- 0.041 |  |  |
| step | co2x4 land day1 (K/100 ppm, n=8) | +0.104 +- 0.010 |  |  |
| step | co2x4 land d1_3 (K/100 ppm, n=8) | +0.228 +- 0.024 |  |  |
| step | co2x4 land d8_14 (K/100 ppm, n=8) | +0.440 +- 0.044 |  |  |
| step | co2x4 land d46_60 (K/100 ppm, n=8) | +0.610 +- 0.019 |  |  |
| step | sst1 land day1 (K/K SST, n=8) | -0.016 +- 0.003 |  |  |
| step | sst1 land d1_3 (K/K SST, n=8) | -0.006 +- 0.005 |  |  |
| step | sst1 land d8_14 (K/K SST, n=8) | +0.263 +- 0.046 |  |  |
| step | sst1 land d46_60 (K/K SST, n=8) | +0.722 +- 0.062 |  |  |
| step | co2x1.2 ocean T2m d1_3 (K/100 ppm, n=8) | +0.110 +- 0.003 |  |  |
| step | co2x1.2 ocean T2m d8_14 (K/100 ppm, n=8) | +0.213 +- 0.010 |  |  |
| step | co2x1.2 ocean T2m d46_60 (K/100 ppm, n=8) | +0.277 +- 0.031 |  |  |
| step | sst1 ocean T2m d1_3 (K/K SST, n=8) | +0.302 +- 0.001 |  |  |
| step | sst1 ocean T2m d8_14 (K/K SST, n=8) | +0.560 +- 0.004 |  |  |
| step | sst1 ocean T2m d46_60 (K/K SST, n=8) | +0.696 +- 0.015 |  |  |
| step | sst1 land adjustment fraction d8-14 / d46-60 | +0.364 |  |  |
| step | co2x1.2 growth d8-14 / d1-3 | +1.854 |  |  |
| step | linearity co2x2 / x1.2 per 100 ppm (d8-14; d46-60) | 1.46; 1.14 |  |  |
| step | linearity co2x4 / x1.2 per 100 ppm (d8-14; d46-60) | 1.08; 0.90 |  |  |
| erf | x1p25 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +1.62 +- 0.00; +0.576 +- 0.020 |  | +1.84; +0.265 |
| erf | F1 (ERF355 1.46-2.18, ERF426 2.47-3.70): n/a | +1.62 |  | +1.84 |
| erf | x1.25: LW share; land/ERF (K per W m-2); marine air | 0.65; 0.355; +0.200 |  | -; 0.144; - |
| p4k | t2m_land per K (n=4) [min, max] | +0.730 [+0.716, +0.737] |  | +1.384 |
| p4k | t2m_ocn per K (n=4) [min, max] | +0.691 [+0.689, +0.693] |  | +1.014 |
| p4k | land_ocean_ratio per K (n=4) [min, max] | +1.056 [+1.034, +1.069] |  |  |
| p4k | t2m_glob per K (n=4) [min, max] | +0.708 [+0.705, +0.711] |  | +1.121 |
| p4k | UT_amp_glob per K (n=4) [min, max] | +1.319 [+1.308, +1.328] |  | +1.237 |
| p4k | UT_amp_trop per K (n=4) [min, max] | +1.917 [+1.910, +1.924] |  |  |
| p4k | dT_0 per K (n=4) [min, max] | +0.174 [+0.173, +0.177] |  | +0.550 |
| p4k | dT0_trop per K (n=4) [min, max] | +0.070 [+0.063, +0.078] |  |  |
| p4k | dT0_ext per K (n=4) [min, max] | +0.221 [+0.217, +0.226] |  |  |
| p4k | pr_pct_per_K per K (n=4) [min, max] | +2.663 [+2.638, +2.677] |  | +3.685 |
| p4k | FLUT per K (n=4) [min, max] | +2.155 [+2.146, +2.171] |  | +2.460 |
| p4k | toa per K (n=4) [min, max] | +1.983 [+1.954, +2.004] |  | +1.853 |
| p4k | damping per K (n=4) [min, max] | +2.027 [+2.003, +2.046] |  | +1.934 |
