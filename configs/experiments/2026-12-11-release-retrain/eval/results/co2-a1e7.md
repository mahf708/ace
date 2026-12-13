# CO2-response battery: a1e7

checkpoint `/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/runs/atm-s1/training_checkpoints/ema_ckpt_0007.tar`; scorer eval/co2.py; references eval/ref/co2-reference.md

| test | quantity | this | old ACE (same ckpt) | E3SM |
|---|---|---|---|---|
| step | co2x1.2 land day1 (K/100 ppm, n=8) | +0.081 +- 0.005 |  |  |
| step | co2x1.2 land d1_3 (K/100 ppm, n=8) | +0.172 +- 0.011 |  |  |
| step | co2x1.2 land d8_14 (K/100 ppm, n=8) | +0.408 +- 0.064 |  |  |
| step | co2x1.2 land d46_60 (K/100 ppm, n=8) | +0.696 +- 0.159 |  | +0.373 |
| step | co2x2 land day1 (K/100 ppm, n=8) | +0.080 +- 0.006 |  |  |
| step | co2x2 land d1_3 (K/100 ppm, n=8) | +0.170 +- 0.014 |  |  |
| step | co2x2 land d8_14 (K/100 ppm, n=8) | +0.442 +- 0.046 |  |  |
| step | co2x2 land d46_60 (K/100 ppm, n=8) | +0.712 +- 0.038 |  |  |
| step | co2x4 land day1 (K/100 ppm, n=8) | +0.055 +- 0.009 |  |  |
| step | co2x4 land d1_3 (K/100 ppm, n=8) | +0.148 +- 0.021 |  |  |
| step | co2x4 land d8_14 (K/100 ppm, n=8) | +0.405 +- 0.038 |  |  |
| step | co2x4 land d46_60 (K/100 ppm, n=8) | +0.663 +- 0.017 |  |  |
| step | sst1 land day1 (K/K SST, n=8) | -0.019 +- 0.004 |  |  |
| step | sst1 land d1_3 (K/K SST, n=8) | -0.005 +- 0.008 |  |  |
| step | sst1 land d8_14 (K/K SST, n=8) | +0.263 +- 0.027 |  |  |
| step | sst1 land d46_60 (K/K SST, n=8) | +0.758 +- 0.092 |  |  |
| step | co2x1.2 ocean T2m d1_3 (K/100 ppm, n=8) | +0.073 +- 0.002 |  |  |
| step | co2x1.2 ocean T2m d8_14 (K/100 ppm, n=8) | +0.149 +- 0.011 |  |  |
| step | co2x1.2 ocean T2m d46_60 (K/100 ppm, n=8) | +0.229 +- 0.036 |  |  |
| step | sst1 ocean T2m d1_3 (K/K SST, n=8) | +0.323 +- 0.001 |  |  |
| step | sst1 ocean T2m d8_14 (K/K SST, n=8) | +0.604 +- 0.003 |  |  |
| step | sst1 ocean T2m d46_60 (K/K SST, n=8) | +0.715 +- 0.014 |  |  |
| step | sst1 land adjustment fraction d8-14 / d46-60 | +0.347 |  |  |
| step | co2x1.2 growth d8-14 / d1-3 | +2.379 |  |  |
| step | linearity co2x2 / x1.2 per 100 ppm (d8-14; d46-60) | 1.08; 1.02 |  |  |
| step | linearity co2x4 / x1.2 per 100 ppm (d8-14; d46-60) | 0.99; 0.95 |  |  |
| erf | x1p25 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +1.50 +- 0.05; +0.601 +- 0.014 |  | +1.84; +0.265 |
| erf | F1 (ERF355 1.46-2.18, ERF426 2.47-3.70): n/a | +1.50 |  | +1.84 |
| erf | x1.25: LW share; land/ERF (K per W m-2); marine air | 0.68; 0.401; +0.188 |  | -; 0.144; - |
| p4k | t2m_land per K (n=4) [min, max] | +0.727 [+0.722, +0.732] |  | +1.384 |
| p4k | t2m_ocn per K (n=4) [min, max] | +0.714 [+0.711, +0.716] |  | +1.014 |
| p4k | land_ocean_ratio per K (n=4) [min, max] | +1.018 [+1.010, +1.024] |  |  |
| p4k | t2m_glob per K (n=4) [min, max] | +0.722 [+0.718, +0.724] |  | +1.121 |
| p4k | UT_amp_glob per K (n=4) [min, max] | +1.327 [+1.316, +1.345] |  | +1.237 |
| p4k | UT_amp_trop per K (n=4) [min, max] | +1.923 [+1.919, +1.927] |  |  |
| p4k | dT_0 per K (n=4) [min, max] | +0.193 [+0.190, +0.196] |  | +0.550 |
| p4k | dT0_trop per K (n=4) [min, max] | +0.061 [+0.047, +0.077] |  |  |
| p4k | dT0_ext per K (n=4) [min, max] | +0.252 [+0.240, +0.262] |  |  |
| p4k | pr_pct_per_K per K (n=4) [min, max] | +2.545 [+2.520, +2.586] |  | +3.685 |
| p4k | FLUT per K (n=4) [min, max] | +2.026 [+2.019, +2.039] |  | +2.460 |
| p4k | toa per K (n=4) [min, max] | +1.856 [+1.840, +1.865] |  | +1.853 |
| p4k | damping per K (n=4) [min, max] | +1.905 [+1.887, +1.917] |  | +1.934 |
