# CO2-response battery: a5e5

checkpoint `/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/runs/atm-s5/training_checkpoints/ema_ckpt_0005.tar`; scorer eval/co2.py; references eval/ref/co2-reference.md

| test | quantity | this | old ACE (same ckpt) | E3SM |
|---|---|---|---|---|
| step | co2x1.2 land day1 (K/100 ppm, n=8) | +0.053 +- 0.003 |  |  |
| step | co2x1.2 land d1_3 (K/100 ppm, n=8) | +0.136 +- 0.009 |  |  |
| step | co2x1.2 land d8_14 (K/100 ppm, n=8) | +0.419 +- 0.075 |  |  |
| step | co2x1.2 land d46_60 (K/100 ppm, n=8) | +0.699 +- 0.072 |  | +0.373 |
| step | co2x2 land day1 (K/100 ppm, n=8) | -0.012 +- 0.005 |  |  |
| step | co2x2 land d1_3 (K/100 ppm, n=8) | +0.031 +- 0.013 |  |  |
| step | co2x2 land d8_14 (K/100 ppm, n=8) | +0.288 +- 0.057 |  |  |
| step | co2x2 land d46_60 (K/100 ppm, n=8) | +0.416 +- 0.038 |  |  |
| step | co2x4 land day1 (K/100 ppm, n=8) | -0.084 +- 0.011 |  |  |
| step | co2x4 land d1_3 (K/100 ppm, n=8) | -0.107 +- 0.025 |  |  |
| step | co2x4 land d8_14 (K/100 ppm, n=8) | -0.070 +- 0.058 |  |  |
| step | co2x4 land d46_60 (K/100 ppm, n=8) | +0.144 +- 0.031 |  |  |
| step | sst1 land day1 (K/K SST, n=8) | -0.006 +- 0.003 |  |  |
| step | sst1 land d1_3 (K/K SST, n=8) | +0.004 +- 0.005 |  |  |
| step | sst1 land d8_14 (K/K SST, n=8) | +0.253 +- 0.033 |  |  |
| step | sst1 land d46_60 (K/K SST, n=8) | +0.668 +- 0.030 |  |  |
| step | co2x1.2 ocean T2m d1_3 (K/100 ppm, n=8) | +0.096 +- 0.004 |  |  |
| step | co2x1.2 ocean T2m d8_14 (K/100 ppm, n=8) | +0.248 +- 0.011 |  |  |
| step | co2x1.2 ocean T2m d46_60 (K/100 ppm, n=8) | +0.378 +- 0.046 |  |  |
| step | sst1 ocean T2m d1_3 (K/K SST, n=8) | +0.295 +- 0.001 |  |  |
| step | sst1 ocean T2m d8_14 (K/K SST, n=8) | +0.560 +- 0.004 |  |  |
| step | sst1 ocean T2m d46_60 (K/K SST, n=8) | +0.796 +- 0.019 |  |  |
| step | sst1 land adjustment fraction d8-14 / d46-60 | +0.379 |  |  |
| step | co2x1.2 growth d8-14 / d1-3 | +3.078 |  |  |
| step | linearity co2x2 / x1.2 per 100 ppm (d8-14; d46-60) | 0.69; 0.60 |  |  |
| step | linearity co2x4 / x1.2 per 100 ppm (d8-14; d46-60) | -0.17; 0.21 |  |  |
| erf | x1p25 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +1.31 +- 0.02; +0.690 +- 0.013 |  | +1.84; +0.265 |
| erf | F1 (ERF355 1.46-2.18, ERF426 2.47-3.70): n/a | +1.31 |  | +1.84 |
| erf | x1.25: LW share; land/ERF (K per W m-2); marine air | 0.43; 0.528; +0.351 |  | -; 0.144; - |
| p4k | t2m_land per K (n=4) [min, max] | +0.577 [+0.469, +0.665] |  | +1.384 |
| p4k | t2m_ocn per K (n=4) [min, max] | +0.740 [+0.717, +0.772] |  | +1.014 |
| p4k | land_ocean_ratio per K (n=4) [min, max] | +0.778 [+0.653, +0.861] |  |  |
| p4k | t2m_glob per K (n=4) [min, max] | +0.695 [+0.629, +0.755] |  | +1.121 |
| p4k | UT_amp_glob per K (n=4) [min, max] | +0.951 [+0.898, +0.992] |  | +1.237 |
| p4k | UT_amp_trop per K (n=4) [min, max] | +0.908 [+0.863, +0.934] |  |  |
| p4k | dT_0 per K (n=4) [min, max] | +0.176 [+0.163, +0.187] |  | +0.550 |
| p4k | dT0_trop per K (n=4) [min, max] | +0.125 [+0.057, +0.171] |  |  |
| p4k | dT0_ext per K (n=4) [min, max] | +0.203 [+0.190, +0.222] |  |  |
| p4k | pr_pct_per_K per K (n=4) [min, max] | +2.248 [+2.000, +2.477] |  | +3.685 |
| p4k | FLUT per K (n=4) [min, max] | +1.487 [+1.427, +1.535] |  | +2.460 |
| p4k | toa per K (n=4) [min, max] | +0.894 [+0.774, +0.994] |  | +1.853 |
| p4k | damping per K (n=4) [min, max] | +0.919 [+0.798, +1.015] |  | +1.934 |
