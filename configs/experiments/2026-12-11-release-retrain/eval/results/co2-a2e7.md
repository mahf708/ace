# CO2-response battery: a2e7

checkpoint `/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/runs/atm-s2/training_checkpoints/ema_ckpt_0007.tar`; scorer eval/co2.py; references eval/ref/co2-reference.md

| test | quantity | this | old ACE (same ckpt) | E3SM |
|---|---|---|---|---|
| step | co2x1.2 land day1 (K/100 ppm, n=8) | +0.121 +- 0.003 |  |  |
| step | co2x1.2 land d1_3 (K/100 ppm, n=8) | +0.219 +- 0.008 |  |  |
| step | co2x1.2 land d8_14 (K/100 ppm, n=8) | +0.538 +- 0.043 |  |  |
| step | co2x1.2 land d46_60 (K/100 ppm, n=8) | +0.769 +- 0.131 |  | +0.373 |
| step | co2x2 land day1 (K/100 ppm, n=8) | +0.039 +- 0.002 |  |  |
| step | co2x2 land d1_3 (K/100 ppm, n=8) | +0.115 +- 0.007 |  |  |
| step | co2x2 land d8_14 (K/100 ppm, n=8) | +0.480 +- 0.037 |  |  |
| step | co2x2 land d46_60 (K/100 ppm, n=8) | +0.661 +- 0.074 |  |  |
| step | co2x4 land day1 (K/100 ppm, n=8) | -0.132 +- 0.004 |  |  |
| step | co2x4 land d1_3 (K/100 ppm, n=8) | -0.140 +- 0.010 |  |  |
| step | co2x4 land d8_14 (K/100 ppm, n=8) | +0.117 +- 0.044 |  |  |
| step | co2x4 land d46_60 (K/100 ppm, n=8) | +0.364 +- 0.041 |  |  |
| step | sst1 land day1 (K/K SST, n=8) | -0.053 +- 0.006 |  |  |
| step | sst1 land d1_3 (K/K SST, n=8) | -0.046 +- 0.010 |  |  |
| step | sst1 land d8_14 (K/K SST, n=8) | +0.181 +- 0.032 |  |  |
| step | sst1 land d46_60 (K/K SST, n=8) | +0.795 +- 0.141 |  |  |
| step | co2x1.2 ocean T2m d1_3 (K/100 ppm, n=8) | +0.118 +- 0.009 |  |  |
| step | co2x1.2 ocean T2m d8_14 (K/100 ppm, n=8) | +0.231 +- 0.021 |  |  |
| step | co2x1.2 ocean T2m d46_60 (K/100 ppm, n=8) | +0.269 +- 0.017 |  |  |
| step | sst1 ocean T2m d1_3 (K/K SST, n=8) | +0.310 +- 0.001 |  |  |
| step | sst1 ocean T2m d8_14 (K/K SST, n=8) | +0.583 +- 0.007 |  |  |
| step | sst1 ocean T2m d46_60 (K/K SST, n=8) | +0.700 +- 0.023 |  |  |
| step | sst1 land adjustment fraction d8-14 / d46-60 | +0.228 |  |  |
| step | co2x1.2 growth d8-14 / d1-3 | +2.455 |  |  |
| step | linearity co2x2 / x1.2 per 100 ppm (d8-14; d46-60) | 0.89; 0.86 |  |  |
| step | linearity co2x4 / x1.2 per 100 ppm (d8-14; d46-60) | 0.22; 0.47 |  |  |
| erf | x1p25 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +1.39 +- 0.07; +0.601 +- 0.059 |  | +1.84; +0.265 |
| erf | F1 (ERF355 1.46-2.18, ERF426 2.47-3.70): n/a | +1.39 |  | +1.84 |
| erf | x1.25: LW share; land/ERF (K per W m-2); marine air | 0.75; 0.432; +0.209 |  | -; 0.144; - |
| p4k | t2m_land per K (n=4) [min, max] | +0.742 [+0.734, +0.749] |  | +1.384 |
| p4k | t2m_ocn per K (n=4) [min, max] | +0.710 [+0.705, +0.713] |  | +1.014 |
| p4k | land_ocean_ratio per K (n=4) [min, max] | +1.046 [+1.030, +1.057] |  |  |
| p4k | t2m_glob per K (n=4) [min, max] | +0.724 [+0.722, +0.726] |  | +1.121 |
| p4k | UT_amp_glob per K (n=4) [min, max] | +1.363 [+1.352, +1.376] |  | +1.237 |
| p4k | UT_amp_trop per K (n=4) [min, max] | +1.838 [+1.827, +1.847] |  |  |
| p4k | dT_0 per K (n=4) [min, max] | +0.149 [+0.148, +0.152] |  | +0.550 |
| p4k | dT0_trop per K (n=4) [min, max] | -0.098 [-0.123, -0.067] |  |  |
| p4k | dT0_ext per K (n=4) [min, max] | +0.276 [+0.257, +0.291] |  |  |
| p4k | pr_pct_per_K per K (n=4) [min, max] | +2.593 [+2.564, +2.613] |  | +3.685 |
| p4k | FLUT per K (n=4) [min, max] | +2.006 [+1.996, +2.016] |  | +2.460 |
| p4k | toa per K (n=4) [min, max] | +1.771 [+1.745, +1.801] |  | +1.853 |
| p4k | damping per K (n=4) [min, max] | +1.822 [+1.796, +1.842] |  | +1.934 |
