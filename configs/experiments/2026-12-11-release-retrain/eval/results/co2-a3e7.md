# CO2-response battery: a3e7

checkpoint `/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/runs/atm-s3/training_checkpoints/ema_ckpt_0007.tar`; scorer eval/co2.py; references eval/ref/co2-reference.md

| test | quantity | this | old ACE (same ckpt) | E3SM |
|---|---|---|---|---|
| step | co2x1.2 land day1 (K/100 ppm, n=8) | +0.050 +- 0.004 |  |  |
| step | co2x1.2 land d1_3 (K/100 ppm, n=8) | +0.124 +- 0.010 |  |  |
| step | co2x1.2 land d8_14 (K/100 ppm, n=8) | +0.419 +- 0.065 |  |  |
| step | co2x1.2 land d46_60 (K/100 ppm, n=8) | +0.669 +- 0.225 |  | +0.373 |
| step | co2x2 land day1 (K/100 ppm, n=8) | +0.120 +- 0.003 |  |  |
| step | co2x2 land d1_3 (K/100 ppm, n=8) | +0.226 +- 0.007 |  |  |
| step | co2x2 land d8_14 (K/100 ppm, n=8) | +0.602 +- 0.039 |  |  |
| step | co2x2 land d46_60 (K/100 ppm, n=8) | +0.837 +- 0.052 |  |  |
| step | co2x4 land day1 (K/100 ppm, n=8) | +0.272 +- 0.004 |  |  |
| step | co2x4 land d1_3 (K/100 ppm, n=8) | +0.452 +- 0.004 |  |  |
| step | co2x4 land d8_14 (K/100 ppm, n=8) | +0.988 +- 0.030 |  |  |
| step | co2x4 land d46_60 (K/100 ppm, n=8) | +1.251 +- 0.023 |  |  |
| step | sst1 land day1 (K/K SST, n=8) | +0.002 +- 0.004 |  |  |
| step | sst1 land d1_3 (K/K SST, n=8) | +0.025 +- 0.007 |  |  |
| step | sst1 land d8_14 (K/K SST, n=8) | +0.312 +- 0.018 |  |  |
| step | sst1 land d46_60 (K/K SST, n=8) | +0.935 +- 0.172 |  |  |
| step | co2x1.2 ocean T2m d1_3 (K/100 ppm, n=8) | +0.175 +- 0.003 |  |  |
| step | co2x1.2 ocean T2m d8_14 (K/100 ppm, n=8) | +0.294 +- 0.009 |  |  |
| step | co2x1.2 ocean T2m d46_60 (K/100 ppm, n=8) | +0.369 +- 0.024 |  |  |
| step | sst1 ocean T2m d1_3 (K/K SST, n=8) | +0.306 +- 0.002 |  |  |
| step | sst1 ocean T2m d8_14 (K/K SST, n=8) | +0.567 +- 0.006 |  |  |
| step | sst1 ocean T2m d46_60 (K/K SST, n=8) | +0.648 +- 0.014 |  |  |
| step | sst1 land adjustment fraction d8-14 / d46-60 | +0.334 |  |  |
| step | co2x1.2 growth d8-14 / d1-3 | +3.375 |  |  |
| step | linearity co2x2 / x1.2 per 100 ppm (d8-14; d46-60) | 1.44; 1.25 |  |  |
| step | linearity co2x4 / x1.2 per 100 ppm (d8-14; d46-60) | 2.36; 1.87 |  |  |
| erf | x1p25 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +1.53 +- 0.03; +0.518 +- 0.049 |  | +1.84; +0.265 |
| erf | F1 (ERF355 1.46-2.18, ERF426 2.47-3.70): n/a | +1.53 |  | +1.84 |
| erf | x1.25: LW share; land/ERF (K per W m-2); marine air | 0.69; 0.339; +0.211 |  | -; 0.144; - |
| p4k | t2m_land per K (n=4) [min, max] | +0.802 [+0.793, +0.816] |  | +1.384 |
| p4k | t2m_ocn per K (n=4) [min, max] | +0.712 [+0.710, +0.713] |  | +1.014 |
| p4k | land_ocean_ratio per K (n=4) [min, max] | +1.126 [+1.111, +1.146] |  |  |
| p4k | t2m_glob per K (n=4) [min, max] | +0.745 [+0.743, +0.749] |  | +1.121 |
| p4k | UT_amp_glob per K (n=4) [min, max] | +1.300 [+1.293, +1.308] |  | +1.237 |
| p4k | UT_amp_trop per K (n=4) [min, max] | +1.775 [+1.771, +1.781] |  |  |
| p4k | dT_0 per K (n=4) [min, max] | +0.182 [+0.181, +0.184] |  | +0.550 |
| p4k | dT0_trop per K (n=4) [min, max] | -0.005 [-0.021, +0.004] |  |  |
| p4k | dT0_ext per K (n=4) [min, max] | +0.270 [+0.265, +0.277] |  |  |
| p4k | pr_pct_per_K per K (n=4) [min, max] | +2.812 [+2.750, +2.848] |  | +3.685 |
| p4k | FLUT per K (n=4) [min, max] | +2.231 [+2.212, +2.246] |  | +2.460 |
| p4k | toa per K (n=4) [min, max] | +1.943 [+1.886, +1.981] |  | +1.853 |
| p4k | damping per K (n=4) [min, max] | +1.995 [+1.933, +2.031] |  | +1.934 |
