# CO2-response battery: a3e4

checkpoint `/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/runs/atm-s3/training_checkpoints/ema_ckpt_0004.tar`; scorer eval/co2.py; references eval/ref/co2-reference.md

| test | quantity | this | old ACE (same ckpt) | E3SM |
|---|---|---|---|---|
| step | co2x1.2 land day1 (K/100 ppm, n=8) | +0.043 +- 0.004 |  |  |
| step | co2x1.2 land d1_3 (K/100 ppm, n=8) | +0.116 +- 0.009 |  |  |
| step | co2x1.2 land d8_14 (K/100 ppm, n=8) | +0.514 +- 0.027 |  |  |
| step | co2x1.2 land d46_60 (K/100 ppm, n=8) | +0.964 +- 0.269 |  | +0.373 |
| step | co2x2 land day1 (K/100 ppm, n=8) | +0.122 +- 0.003 |  |  |
| step | co2x2 land d1_3 (K/100 ppm, n=8) | +0.243 +- 0.007 |  |  |
| step | co2x2 land d8_14 (K/100 ppm, n=8) | +0.702 +- 0.022 |  |  |
| step | co2x2 land d46_60 (K/100 ppm, n=8) | +0.858 +- 0.014 |  |  |
| step | co2x4 land day1 (K/100 ppm, n=8) | +0.273 +- 0.003 |  |  |
| step | co2x4 land d1_3 (K/100 ppm, n=8) | +0.472 +- 0.012 |  |  |
| step | co2x4 land d8_14 (K/100 ppm, n=8) | +0.940 +- 0.038 |  |  |
| step | co2x4 land d46_60 (K/100 ppm, n=8) | +1.279 +- 0.017 |  |  |
| step | sst1 land day1 (K/K SST, n=8) | -0.002 +- 0.004 |  |  |
| step | sst1 land d1_3 (K/K SST, n=8) | +0.011 +- 0.008 |  |  |
| step | sst1 land d8_14 (K/K SST, n=8) | +0.262 +- 0.029 |  |  |
| step | sst1 land d46_60 (K/K SST, n=8) | +0.885 +- 0.161 |  |  |
| step | co2x1.2 ocean T2m d1_3 (K/100 ppm, n=8) | +0.163 +- 0.003 |  |  |
| step | co2x1.2 ocean T2m d8_14 (K/100 ppm, n=8) | +0.322 +- 0.012 |  |  |
| step | co2x1.2 ocean T2m d46_60 (K/100 ppm, n=8) | +0.374 +- 0.035 |  |  |
| step | sst1 ocean T2m d1_3 (K/K SST, n=8) | +0.272 +- 0.001 |  |  |
| step | sst1 ocean T2m d8_14 (K/K SST, n=8) | +0.534 +- 0.006 |  |  |
| step | sst1 ocean T2m d46_60 (K/K SST, n=8) | +0.644 +- 0.024 |  |  |
| step | sst1 land adjustment fraction d8-14 / d46-60 | +0.297 |  |  |
| step | co2x1.2 growth d8-14 / d1-3 | +4.431 |  |  |
| step | linearity co2x2 / x1.2 per 100 ppm (d8-14; d46-60) | 1.37; 0.89 |  |  |
| step | linearity co2x4 / x1.2 per 100 ppm (d8-14; d46-60) | 1.83; 1.33 |  |  |
| erf | x1p25 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +1.55 +- 0.05; +0.586 +- 0.008 |  | +1.84; +0.265 |
| erf | F1 (ERF355 1.46-2.18, ERF426 2.47-3.70): n/a | +1.55 |  | +1.84 |
| erf | x1.25: LW share; land/ERF (K per W m-2); marine air | 0.71; 0.378; +0.221 |  | -; 0.144; - |
| p4k | t2m_land per K (n=4) [min, max] | +0.730 [+0.723, +0.740] |  | +1.384 |
| p4k | t2m_ocn per K (n=4) [min, max] | +0.659 [+0.656, +0.662] |  | +1.014 |
| p4k | land_ocean_ratio per K (n=4) [min, max] | +1.107 [+1.095, +1.123] |  |  |
| p4k | t2m_glob per K (n=4) [min, max] | +0.683 [+0.680, +0.686] |  | +1.121 |
| p4k | UT_amp_glob per K (n=4) [min, max] | +1.372 [+1.366, +1.378] |  | +1.237 |
| p4k | UT_amp_trop per K (n=4) [min, max] | +1.804 [+1.795, +1.813] |  |  |
| p4k | dT_0 per K (n=4) [min, max] | +0.160 [+0.158, +0.162] |  | +0.550 |
| p4k | dT0_trop per K (n=4) [min, max] | -0.034 [-0.044, -0.027] |  |  |
| p4k | dT0_ext per K (n=4) [min, max] | +0.258 [+0.253, +0.260] |  |  |
| p4k | pr_pct_per_K per K (n=4) [min, max] | +2.797 [+2.760, +2.824] |  | +3.685 |
| p4k | FLUT per K (n=4) [min, max] | +2.168 [+2.151, +2.179] |  | +2.460 |
| p4k | toa per K (n=4) [min, max] | +1.930 [+1.910, +1.954] |  | +1.853 |
| p4k | damping per K (n=4) [min, max] | +1.976 [+1.954, +1.997] |  | +1.934 |
