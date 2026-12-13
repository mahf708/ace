# CO2-response battery: a1e8

checkpoint `/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/runs/atm-s1/training_checkpoints/ema_ckpt_0008.tar`; scorer eval/co2.py; references eval/ref/co2-reference.md

| test | quantity | this | old ACE (same ckpt) | E3SM |
|---|---|---|---|---|
| step | co2x1.2 land day1 (K/100 ppm, n=8) | +0.106 +- 0.004 |  |  |
| step | co2x1.2 land d1_3 (K/100 ppm, n=8) | +0.204 +- 0.009 |  |  |
| step | co2x1.2 land d8_14 (K/100 ppm, n=8) | +0.324 +- 0.046 |  |  |
| step | co2x1.2 land d46_60 (K/100 ppm, n=8) | +1.130 +- 0.268 |  | +0.373 |
| step | co2x2 land day1 (K/100 ppm, n=8) | +0.109 +- 0.006 |  |  |
| step | co2x2 land d1_3 (K/100 ppm, n=8) | +0.212 +- 0.012 |  |  |
| step | co2x2 land d8_14 (K/100 ppm, n=8) | +0.479 +- 0.027 |  |  |
| step | co2x2 land d46_60 (K/100 ppm, n=8) | +0.780 +- 0.030 |  |  |
| step | co2x4 land day1 (K/100 ppm, n=8) | +0.093 +- 0.008 |  |  |
| step | co2x4 land d1_3 (K/100 ppm, n=8) | +0.203 +- 0.019 |  |  |
| step | co2x4 land d8_14 (K/100 ppm, n=8) | +0.512 +- 0.038 |  |  |
| step | co2x4 land d46_60 (K/100 ppm, n=8) | +0.771 +- 0.022 |  |  |
| step | sst1 land day1 (K/K SST, n=8) | -0.014 +- 0.005 |  |  |
| step | sst1 land d1_3 (K/K SST, n=8) | +0.000 +- 0.008 |  |  |
| step | sst1 land d8_14 (K/K SST, n=8) | +0.220 +- 0.038 |  |  |
| step | sst1 land d46_60 (K/K SST, n=8) | +0.658 +- 0.148 |  |  |
| step | co2x1.2 ocean T2m d1_3 (K/100 ppm, n=8) | +0.088 +- 0.002 |  |  |
| step | co2x1.2 ocean T2m d8_14 (K/100 ppm, n=8) | +0.187 +- 0.010 |  |  |
| step | co2x1.2 ocean T2m d46_60 (K/100 ppm, n=8) | +0.220 +- 0.021 |  |  |
| step | sst1 ocean T2m d1_3 (K/K SST, n=8) | +0.325 +- 0.001 |  |  |
| step | sst1 ocean T2m d8_14 (K/K SST, n=8) | +0.597 +- 0.005 |  |  |
| step | sst1 ocean T2m d46_60 (K/K SST, n=8) | +0.720 +- 0.018 |  |  |
| step | sst1 land adjustment fraction d8-14 / d46-60 | +0.335 |  |  |
| step | co2x1.2 growth d8-14 / d1-3 | +1.594 |  |  |
| step | linearity co2x2 / x1.2 per 100 ppm (d8-14; d46-60) | 1.48; 0.69 |  |  |
| step | linearity co2x4 / x1.2 per 100 ppm (d8-14; d46-60) | 1.58; 0.68 |  |  |
| erf | x1p25 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +1.51 +- 0.01; +0.581 +- 0.006 |  | +1.84; +0.265 |
| erf | F1 (ERF355 1.46-2.18, ERF426 2.47-3.70): n/a | +1.51 |  | +1.84 |
| erf | x1.25: LW share; land/ERF (K per W m-2); marine air | 0.68; 0.385; +0.188 |  | -; 0.144; - |
| p4k | t2m_land per K (n=4) [min, max] | +0.710 [+0.701, +0.733] |  | +1.384 |
| p4k | t2m_ocn per K (n=4) [min, max] | +0.716 [+0.714, +0.718] |  | +1.014 |
| p4k | land_ocean_ratio per K (n=4) [min, max] | +0.992 [+0.977, +1.026] |  |  |
| p4k | t2m_glob per K (n=4) [min, max] | +0.720 [+0.716, +0.725] |  | +1.121 |
| p4k | UT_amp_glob per K (n=4) [min, max] | +1.431 [+1.411, +1.444] |  | +1.237 |
| p4k | UT_amp_trop per K (n=4) [min, max] | +1.977 [+1.970, +1.984] |  |  |
| p4k | dT_0 per K (n=4) [min, max] | +0.187 [+0.186, +0.189] |  | +0.550 |
| p4k | dT0_trop per K (n=4) [min, max] | +0.030 [+0.006, +0.052] |  |  |
| p4k | dT0_ext per K (n=4) [min, max] | +0.258 [+0.247, +0.269] |  |  |
| p4k | pr_pct_per_K per K (n=4) [min, max] | +2.507 [+2.478, +2.524] |  | +3.685 |
| p4k | FLUT per K (n=4) [min, max] | +1.990 [+1.974, +2.004] |  | +2.460 |
| p4k | toa per K (n=4) [min, max] | +1.922 [+1.900, +1.950] |  | +1.853 |
| p4k | damping per K (n=4) [min, max] | +1.975 [+1.946, +2.003] |  | +1.934 |
