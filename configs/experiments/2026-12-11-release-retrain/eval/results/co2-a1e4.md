# CO2-response battery: a1e4

checkpoint `/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/runs/atm-s1/training_checkpoints/ema_ckpt_0004.tar`; scorer eval/co2.py; references eval/ref/co2-reference.md

| test | quantity | this | old ACE (same ckpt) | E3SM |
|---|---|---|---|---|
| step | co2x1.2 land day1 (K/100 ppm, n=8) | +0.118 +- 0.007 |  |  |
| step | co2x1.2 land d1_3 (K/100 ppm, n=8) | +0.248 +- 0.018 |  |  |
| step | co2x1.2 land d8_14 (K/100 ppm, n=8) | +0.495 +- 0.055 |  |  |
| step | co2x1.2 land d46_60 (K/100 ppm, n=8) | +0.711 +- 0.109 |  | +0.373 |
| step | co2x2 land day1 (K/100 ppm, n=8) | +0.114 +- 0.010 |  |  |
| step | co2x2 land d1_3 (K/100 ppm, n=8) | +0.242 +- 0.025 |  |  |
| step | co2x2 land d8_14 (K/100 ppm, n=8) | +0.628 +- 0.072 |  |  |
| step | co2x2 land d46_60 (K/100 ppm, n=8) | +0.743 +- 0.045 |  |  |
| step | co2x4 land day1 (K/100 ppm, n=8) | +0.106 +- 0.011 |  |  |
| step | co2x4 land d1_3 (K/100 ppm, n=8) | +0.231 +- 0.026 |  |  |
| step | co2x4 land d8_14 (K/100 ppm, n=8) | +0.431 +- 0.058 |  |  |
| step | co2x4 land d46_60 (K/100 ppm, n=8) | +0.628 +- 0.044 |  |  |
| step | sst1 land day1 (K/K SST, n=8) | -0.024 +- 0.003 |  |  |
| step | sst1 land d1_3 (K/K SST, n=8) | -0.021 +- 0.005 |  |  |
| step | sst1 land d8_14 (K/K SST, n=8) | +0.165 +- 0.017 |  |  |
| step | sst1 land d46_60 (K/K SST, n=8) | +0.770 +- 0.065 |  |  |
| step | co2x1.2 ocean T2m d1_3 (K/100 ppm, n=8) | +0.142 +- 0.003 |  |  |
| step | co2x1.2 ocean T2m d8_14 (K/100 ppm, n=8) | +0.274 +- 0.011 |  |  |
| step | co2x1.2 ocean T2m d46_60 (K/100 ppm, n=8) | +0.316 +- 0.016 |  |  |
| step | sst1 ocean T2m d1_3 (K/K SST, n=8) | +0.285 +- 0.001 |  |  |
| step | sst1 ocean T2m d8_14 (K/K SST, n=8) | +0.534 +- 0.004 |  |  |
| step | sst1 ocean T2m d46_60 (K/K SST, n=8) | +0.643 +- 0.015 |  |  |
| step | sst1 land adjustment fraction d8-14 / d46-60 | +0.214 |  |  |
| step | co2x1.2 growth d8-14 / d1-3 | +1.996 |  |  |
| step | linearity co2x2 / x1.2 per 100 ppm (d8-14; d46-60) | 1.27; 1.05 |  |  |
| step | linearity co2x4 / x1.2 per 100 ppm (d8-14; d46-60) | 0.87; 0.88 |  |  |
| erf | x1p25 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +1.55 +- 0.04; +0.676 +- 0.037 |  | +1.84; +0.265 |
| erf | F1 (ERF355 1.46-2.18, ERF426 2.47-3.70): n/a | +1.55 |  | +1.84 |
| erf | x1.25: LW share; land/ERF (K per W m-2); marine air | 0.65; 0.435; +0.233 |  | -; 0.144; - |
| p4k | t2m_land per K (n=4) [min, max] | +0.609 [+0.602, +0.616] |  | +1.384 |
| p4k | t2m_ocn per K (n=4) [min, max] | +0.628 [+0.627, +0.630] |  | +1.014 |
| p4k | land_ocean_ratio per K (n=4) [min, max] | +0.970 [+0.960, +0.980] |  |  |
| p4k | t2m_glob per K (n=4) [min, max] | +0.626 [+0.622, +0.630] |  | +1.121 |
| p4k | UT_amp_glob per K (n=4) [min, max] | +1.405 [+1.399, +1.418] |  | +1.237 |
| p4k | UT_amp_trop per K (n=4) [min, max] | +1.925 [+1.919, +1.931] |  |  |
| p4k | dT_0 per K (n=4) [min, max] | +0.180 [+0.179, +0.181] |  | +0.550 |
| p4k | dT0_trop per K (n=4) [min, max] | +0.053 [+0.051, +0.056] |  |  |
| p4k | dT0_ext per K (n=4) [min, max] | +0.240 [+0.237, +0.242] |  |  |
| p4k | pr_pct_per_K per K (n=4) [min, max] | +2.705 [+2.693, +2.717] |  | +3.685 |
| p4k | FLUT per K (n=4) [min, max] | +2.063 [+2.045, +2.079] |  | +2.460 |
| p4k | toa per K (n=4) [min, max] | +1.988 [+1.967, +2.003] |  | +1.853 |
| p4k | damping per K (n=4) [min, max] | +2.031 [+2.017, +2.046] |  | +1.934 |
