# CO2-response battery: a2e9

checkpoint `/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/runs/atm-s2/training_checkpoints/ema_ckpt_0009.tar`; scorer eval/co2.py; references eval/ref/co2-reference.md

| test | quantity | this | old ACE (same ckpt) | E3SM |
|---|---|---|---|---|
| step | co2x1.2 land day1 (K/100 ppm, n=8) | +0.112 +- 0.004 |  |  |
| step | co2x1.2 land d1_3 (K/100 ppm, n=8) | +0.206 +- 0.007 |  |  |
| step | co2x1.2 land d8_14 (K/100 ppm, n=8) | +0.514 +- 0.073 |  |  |
| step | co2x1.2 land d46_60 (K/100 ppm, n=8) | +0.615 +- 0.219 |  | +0.373 |
| step | co2x2 land day1 (K/100 ppm, n=8) | +0.048 +- 0.003 |  |  |
| step | co2x2 land d1_3 (K/100 ppm, n=8) | +0.126 +- 0.007 |  |  |
| step | co2x2 land d8_14 (K/100 ppm, n=8) | +0.476 +- 0.035 |  |  |
| step | co2x2 land d46_60 (K/100 ppm, n=8) | +0.567 +- 0.058 |  |  |
| step | co2x4 land day1 (K/100 ppm, n=8) | -0.104 +- 0.002 |  |  |
| step | co2x4 land d1_3 (K/100 ppm, n=8) | -0.089 +- 0.006 |  |  |
| step | co2x4 land d8_14 (K/100 ppm, n=8) | +0.181 +- 0.034 |  |  |
| step | co2x4 land d46_60 (K/100 ppm, n=8) | +0.386 +- 0.034 |  |  |
| step | sst1 land day1 (K/K SST, n=8) | -0.053 +- 0.006 |  |  |
| step | sst1 land d1_3 (K/K SST, n=8) | -0.038 +- 0.012 |  |  |
| step | sst1 land d8_14 (K/K SST, n=8) | +0.251 +- 0.029 |  |  |
| step | sst1 land d46_60 (K/K SST, n=8) | +0.542 +- 0.225 |  |  |
| step | co2x1.2 ocean T2m d1_3 (K/100 ppm, n=8) | +0.112 +- 0.009 |  |  |
| step | co2x1.2 ocean T2m d8_14 (K/100 ppm, n=8) | +0.224 +- 0.021 |  |  |
| step | co2x1.2 ocean T2m d46_60 (K/100 ppm, n=8) | +0.304 +- 0.025 |  |  |
| step | sst1 ocean T2m d1_3 (K/K SST, n=8) | +0.324 +- 0.001 |  |  |
| step | sst1 ocean T2m d8_14 (K/K SST, n=8) | +0.607 +- 0.008 |  |  |
| step | sst1 ocean T2m d46_60 (K/K SST, n=8) | +0.714 +- 0.013 |  |  |
| step | sst1 land adjustment fraction d8-14 / d46-60 | +0.464 |  |  |
| step | co2x1.2 growth d8-14 / d1-3 | +2.498 |  |  |
| step | linearity co2x2 / x1.2 per 100 ppm (d8-14; d46-60) | 0.93; 0.92 |  |  |
| step | linearity co2x4 / x1.2 per 100 ppm (d8-14; d46-60) | 0.35; 0.63 |  |  |
| erf | x1p25 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +1.40 +- 0.06; +0.624 +- 0.028 |  | +1.84; +0.265 |
| erf | F1 (ERF355 1.46-2.18, ERF426 2.47-3.70): n/a | +1.40 |  | +1.84 |
| erf | x1.25: LW share; land/ERF (K per W m-2); marine air | 0.69; 0.447; +0.191 |  | -; 0.144; - |
| p4k | t2m_land per K (n=4) [min, max] | +0.754 [+0.746, +0.757] |  | +1.384 |
| p4k | t2m_ocn per K (n=4) [min, max] | +0.731 [+0.728, +0.735] |  | +1.014 |
| p4k | land_ocean_ratio per K (n=4) [min, max] | +1.032 [+1.023, +1.040] |  |  |
| p4k | t2m_glob per K (n=4) [min, max] | +0.741 [+0.739, +0.744] |  | +1.121 |
| p4k | UT_amp_glob per K (n=4) [min, max] | +1.259 [+1.253, +1.267] |  | +1.237 |
| p4k | UT_amp_trop per K (n=4) [min, max] | +1.759 [+1.753, +1.762] |  |  |
| p4k | dT_0 per K (n=4) [min, max] | +0.175 [+0.173, +0.176] |  | +0.550 |
| p4k | dT0_trop per K (n=4) [min, max] | -0.056 [-0.077, -0.043] |  |  |
| p4k | dT0_ext per K (n=4) [min, max] | +0.290 [+0.282, +0.302] |  |  |
| p4k | pr_pct_per_K per K (n=4) [min, max] | +2.412 [+2.399, +2.436] |  | +3.685 |
| p4k | FLUT per K (n=4) [min, max] | +1.990 [+1.986, +1.995] |  | +2.460 |
| p4k | toa per K (n=4) [min, max] | +1.625 [+1.595, +1.661] |  | +1.853 |
| p4k | damping per K (n=4) [min, max] | +1.669 [+1.643, +1.701] |  | +1.934 |
