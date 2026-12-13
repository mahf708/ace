# CO2-response battery: a2e8

checkpoint `/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/runs/atm-s2/training_checkpoints/ema_ckpt_0008.tar`; scorer eval/co2.py; references eval/ref/co2-reference.md

| test | quantity | this | old ACE (same ckpt) | E3SM |
|---|---|---|---|---|
| step | co2x1.2 land day1 (K/100 ppm, n=8) | +0.113 +- 0.004 |  |  |
| step | co2x1.2 land d1_3 (K/100 ppm, n=8) | +0.204 +- 0.007 |  |  |
| step | co2x1.2 land d8_14 (K/100 ppm, n=8) | +0.447 +- 0.055 |  |  |
| step | co2x1.2 land d46_60 (K/100 ppm, n=8) | +0.965 +- 0.394 |  | +0.373 |
| step | co2x2 land day1 (K/100 ppm, n=8) | +0.041 +- 0.003 |  |  |
| step | co2x2 land d1_3 (K/100 ppm, n=8) | +0.114 +- 0.006 |  |  |
| step | co2x2 land d8_14 (K/100 ppm, n=8) | +0.460 +- 0.028 |  |  |
| step | co2x2 land d46_60 (K/100 ppm, n=8) | +0.652 +- 0.082 |  |  |
| step | co2x4 land day1 (K/100 ppm, n=8) | -0.120 +- 0.002 |  |  |
| step | co2x4 land d1_3 (K/100 ppm, n=8) | -0.118 +- 0.007 |  |  |
| step | co2x4 land d8_14 (K/100 ppm, n=8) | +0.129 +- 0.035 |  |  |
| step | co2x4 land d46_60 (K/100 ppm, n=8) | +0.397 +- 0.041 |  |  |
| step | sst1 land day1 (K/K SST, n=8) | -0.055 +- 0.006 |  |  |
| step | sst1 land d1_3 (K/K SST, n=8) | -0.043 +- 0.011 |  |  |
| step | sst1 land d8_14 (K/K SST, n=8) | +0.207 +- 0.037 |  |  |
| step | sst1 land d46_60 (K/K SST, n=8) | +0.828 +- 0.084 |  |  |
| step | co2x1.2 ocean T2m d1_3 (K/100 ppm, n=8) | +0.128 +- 0.009 |  |  |
| step | co2x1.2 ocean T2m d8_14 (K/100 ppm, n=8) | +0.246 +- 0.022 |  |  |
| step | co2x1.2 ocean T2m d46_60 (K/100 ppm, n=8) | +0.253 +- 0.036 |  |  |
| step | sst1 ocean T2m d1_3 (K/K SST, n=8) | +0.320 +- 0.001 |  |  |
| step | sst1 ocean T2m d8_14 (K/K SST, n=8) | +0.606 +- 0.005 |  |  |
| step | sst1 ocean T2m d46_60 (K/K SST, n=8) | +0.709 +- 0.014 |  |  |
| step | sst1 land adjustment fraction d8-14 / d46-60 | +0.250 |  |  |
| step | co2x1.2 growth d8-14 / d1-3 | +2.189 |  |  |
| step | linearity co2x2 / x1.2 per 100 ppm (d8-14; d46-60) | 1.03; 0.68 |  |  |
| step | linearity co2x4 / x1.2 per 100 ppm (d8-14; d46-60) | 0.29; 0.41 |  |  |
| erf | x1p25 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +1.35 +- 0.11; +0.537 +- 0.015 |  | +1.84; +0.265 |
| erf | F1 (ERF355 1.46-2.18, ERF426 2.47-3.70): n/a | +1.35 |  | +1.84 |
| erf | x1.25: LW share; land/ERF (K per W m-2); marine air | 0.76; 0.397; +0.197 |  | -; 0.144; - |
| p4k | t2m_land per K (n=4) [min, max] | +0.781 [+0.764, +0.799] |  | +1.384 |
| p4k | t2m_ocn per K (n=4) [min, max] | +0.736 [+0.733, +0.738] |  | +1.014 |
| p4k | land_ocean_ratio per K (n=4) [min, max] | +1.061 [+1.042, +1.090] |  |  |
| p4k | t2m_glob per K (n=4) [min, max] | +0.755 [+0.748, +0.758] |  | +1.121 |
| p4k | UT_amp_glob per K (n=4) [min, max] | +1.315 [+1.311, +1.322] |  | +1.237 |
| p4k | UT_amp_trop per K (n=4) [min, max] | +1.797 [+1.794, +1.801] |  |  |
| p4k | dT_0 per K (n=4) [min, max] | +0.188 [+0.186, +0.189] |  | +0.550 |
| p4k | dT0_trop per K (n=4) [min, max] | -0.069 [-0.092, -0.032] |  |  |
| p4k | dT0_ext per K (n=4) [min, max] | +0.315 [+0.293, +0.329] |  |  |
| p4k | pr_pct_per_K per K (n=4) [min, max] | +2.467 [+2.457, +2.473] |  | +3.685 |
| p4k | FLUT per K (n=4) [min, max] | +1.925 [+1.912, +1.937] |  | +2.460 |
| p4k | toa per K (n=4) [min, max] | +1.669 [+1.645, +1.697] |  | +1.853 |
| p4k | damping per K (n=4) [min, max] | +1.716 [+1.692, +1.745] |  | +1.934 |
