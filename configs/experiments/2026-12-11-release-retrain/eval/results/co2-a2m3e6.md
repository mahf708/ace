# CO2-response battery: a2m3e6

checkpoint `/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/runs/atm-2m-s3/training_checkpoints/ema_ckpt_0006.tar`; scorer eval/co2.py; references eval/ref/co2-reference.md

| test | quantity | this | old ACE (same ckpt) | E3SM |
|---|---|---|---|---|
| step | co2x1.2 land day1 (K/100 ppm, n=8) | +0.049 +- 0.002 |  |  |
| step | co2x1.2 land d1_3 (K/100 ppm, n=8) | +0.120 +- 0.006 |  |  |
| step | co2x1.2 land d8_14 (K/100 ppm, n=8) | +0.423 +- 0.041 |  |  |
| step | co2x1.2 land d46_60 (K/100 ppm, n=8) | +0.731 +- 0.148 |  | +0.373 |
| step | co2x2 land day1 (K/100 ppm, n=8) | +0.088 +- 0.004 |  |  |
| step | co2x2 land d1_3 (K/100 ppm, n=8) | +0.174 +- 0.005 |  |  |
| step | co2x2 land d8_14 (K/100 ppm, n=8) | +0.586 +- 0.042 |  |  |
| step | co2x2 land d46_60 (K/100 ppm, n=8) | +0.777 +- 0.041 |  |  |
| step | co2x4 land day1 (K/100 ppm, n=8) | +0.186 +- 0.006 |  |  |
| step | co2x4 land d1_3 (K/100 ppm, n=8) | +0.320 +- 0.006 |  |  |
| step | co2x4 land d8_14 (K/100 ppm, n=8) | +0.811 +- 0.033 |  |  |
| step | co2x4 land d46_60 (K/100 ppm, n=8) | +0.833 +- 0.038 |  |  |
| step | sst1 land day1 (K/K SST, n=8) | +0.017 +- 0.004 |  |  |
| step | sst1 land d1_3 (K/K SST, n=8) | +0.040 +- 0.007 |  |  |
| step | sst1 land d8_14 (K/K SST, n=8) | +0.258 +- 0.037 |  |  |
| step | sst1 land d46_60 (K/K SST, n=8) | +0.863 +- 0.075 |  |  |
| step | co2x1.2 ocean T2m d1_3 (K/100 ppm, n=8) | +0.146 +- 0.004 |  |  |
| step | co2x1.2 ocean T2m d8_14 (K/100 ppm, n=8) | +0.264 +- 0.006 |  |  |
| step | co2x1.2 ocean T2m d46_60 (K/100 ppm, n=8) | +0.296 +- 0.028 |  |  |
| step | sst1 ocean T2m d1_3 (K/K SST, n=8) | +0.298 +- 0.002 |  |  |
| step | sst1 ocean T2m d8_14 (K/K SST, n=8) | +0.572 +- 0.003 |  |  |
| step | sst1 ocean T2m d46_60 (K/K SST, n=8) | +0.693 +- 0.017 |  |  |
| step | sst1 land adjustment fraction d8-14 / d46-60 | +0.299 |  |  |
| step | co2x1.2 growth d8-14 / d1-3 | +3.511 |  |  |
| step | linearity co2x2 / x1.2 per 100 ppm (d8-14; d46-60) | 1.39; 1.06 |  |  |
| step | linearity co2x4 / x1.2 per 100 ppm (d8-14; d46-60) | 1.92; 1.14 |  |  |
| erf | x0p5 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | -2.74 +- 0.01; -1.079 +- 0.000 |  |  |
| erf | x1p25 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +1.44 +- 0.03; +0.512 +- 0.006 |  | +1.84; +0.265 |
| erf | x1p5 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +2.81 +- 0.02; +1.081 +- 0.016 |  | +3.15; +0.435 |
| erf | x2 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +5.77 +- 0.05; +2.097 +- 0.001 |  |  |
| erf | x4 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +18.06 +- 0.04; +6.234 +- 0.002 |  |  |
| erf | F1 (ERF355 1.46-2.18, ERF426 2.47-3.70): FAIL | +1.44 |  | +1.84 |
| erf | 4xCO2 ERF (ClimateBench 6.5-9.0) | +18.06 |  | +6.30 |
| erf | x1.25: LW share; land/ERF (K per W m-2); marine air | 0.72; 0.355; +0.204 |  | -; 0.144; - |
| erf | x1.5: LW share; land/ERF (K per W m-2); marine air | 0.73; 0.384; +0.403 |  | 0.90; 0.138; +0.053 |
| p4k | t2m_land per K (n=4) [min, max] | +0.791 [+0.779, +0.796] |  | +1.384 |
| p4k | t2m_ocn per K (n=4) [min, max] | +0.708 [+0.705, +0.711] |  | +1.014 |
| p4k | land_ocean_ratio per K (n=4) [min, max] | +1.117 [+1.096, +1.130] |  |  |
| p4k | t2m_glob per K (n=4) [min, max] | +0.736 [+0.734, +0.738] |  | +1.121 |
| p4k | UT_amp_glob per K (n=4) [min, max] | +1.340 [+1.333, +1.349] |  | +1.237 |
| p4k | UT_amp_trop per K (n=4) [min, max] | +1.757 [+1.753, +1.761] |  |  |
| p4k | dT_0 per K (n=4) [min, max] | +0.209 [+0.208, +0.210] |  | +0.550 |
| p4k | dT0_trop per K (n=4) [min, max] | +0.060 [+0.049, +0.070] |  |  |
| p4k | dT0_ext per K (n=4) [min, max] | +0.281 [+0.277, +0.287] |  |  |
| p4k | pr_pct_per_K per K (n=4) [min, max] | +2.689 [+2.669, +2.710] |  | +3.685 |
| p4k | FLUT per K (n=4) [min, max] | +2.232 [+2.216, +2.247] |  | +2.460 |
| p4k | toa per K (n=4) [min, max] | +1.905 [+1.888, +1.938] |  | +1.853 |
| p4k | damping per K (n=4) [min, max] | +1.948 [+1.928, +1.973] |  | +1.934 |
