# CO2-response battery: a5e9

checkpoint `/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/runs/atm-s5/training_checkpoints/ema_ckpt_0009.tar`; scorer eval/co2.py; references eval/ref/co2-reference.md

| test | quantity | this | old ACE (same ckpt) | E3SM |
|---|---|---|---|---|
| step | co2x1.2 land day1 (K/100 ppm, n=8) | +0.067 +- 0.003 |  |  |
| step | co2x1.2 land d1_3 (K/100 ppm, n=8) | +0.155 +- 0.002 |  |  |
| step | co2x1.2 land d8_14 (K/100 ppm, n=8) | +0.576 +- 0.075 |  |  |
| step | co2x1.2 land d46_60 (K/100 ppm, n=8) | +0.874 +- 0.246 |  | +0.373 |
| step | co2x2 land day1 (K/100 ppm, n=8) | +0.012 +- 0.002 |  |  |
| step | co2x2 land d1_3 (K/100 ppm, n=8) | +0.077 +- 0.006 |  |  |
| step | co2x2 land d8_14 (K/100 ppm, n=8) | +0.431 +- 0.041 |  |  |
| step | co2x2 land d46_60 (K/100 ppm, n=8) | +0.665 +- 0.031 |  |  |
| step | co2x4 land day1 (K/100 ppm, n=8) | -0.073 +- 0.006 |  |  |
| step | co2x4 land d1_3 (K/100 ppm, n=8) | -0.055 +- 0.016 |  |  |
| step | co2x4 land d8_14 (K/100 ppm, n=8) | +0.186 +- 0.036 |  |  |
| step | co2x4 land d46_60 (K/100 ppm, n=8) | +0.568 +- 0.011 |  |  |
| step | sst1 land day1 (K/K SST, n=8) | -0.017 +- 0.004 |  |  |
| step | sst1 land d1_3 (K/K SST, n=8) | -0.005 +- 0.008 |  |  |
| step | sst1 land d8_14 (K/K SST, n=8) | +0.243 +- 0.023 |  |  |
| step | sst1 land d46_60 (K/K SST, n=8) | +0.854 +- 0.119 |  |  |
| step | co2x1.2 ocean T2m d1_3 (K/100 ppm, n=8) | +0.084 +- 0.003 |  |  |
| step | co2x1.2 ocean T2m d8_14 (K/100 ppm, n=8) | +0.187 +- 0.011 |  |  |
| step | co2x1.2 ocean T2m d46_60 (K/100 ppm, n=8) | +0.254 +- 0.033 |  |  |
| step | sst1 ocean T2m d1_3 (K/K SST, n=8) | +0.317 +- 0.001 |  |  |
| step | sst1 ocean T2m d8_14 (K/K SST, n=8) | +0.581 +- 0.010 |  |  |
| step | sst1 ocean T2m d46_60 (K/K SST, n=8) | +0.711 +- 0.030 |  |  |
| step | sst1 land adjustment fraction d8-14 / d46-60 | +0.284 |  |  |
| step | co2x1.2 growth d8-14 / d1-3 | +3.715 |  |  |
| step | linearity co2x2 / x1.2 per 100 ppm (d8-14; d46-60) | 0.75; 0.76 |  |  |
| step | linearity co2x4 / x1.2 per 100 ppm (d8-14; d46-60) | 0.32; 0.65 |  |  |
| erf | x1p25 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +1.45 +- 0.09; +0.585 +- 0.054 |  | +1.84; +0.265 |
| erf | F1 (ERF355 1.46-2.18, ERF426 2.47-3.70): n/a | +1.45 |  | +1.84 |
| erf | x1.25: LW share; land/ERF (K per W m-2); marine air | 0.71; 0.403; +0.189 |  | -; 0.144; - |
| p4k | t2m_land per K (n=4) [min, max] | +0.754 [+0.735, +0.767] |  | +1.384 |
| p4k | t2m_ocn per K (n=4) [min, max] | +0.704 [+0.704, +0.705] |  | +1.014 |
| p4k | land_ocean_ratio per K (n=4) [min, max] | +1.072 [+1.043, +1.089] |  |  |
| p4k | t2m_glob per K (n=4) [min, max] | +0.723 [+0.717, +0.726] |  | +1.121 |
| p4k | UT_amp_glob per K (n=4) [min, max] | +1.321 [+1.309, +1.329] |  | +1.237 |
| p4k | UT_amp_trop per K (n=4) [min, max] | +1.868 [+1.860, +1.874] |  |  |
| p4k | dT_0 per K (n=4) [min, max] | +0.182 [+0.178, +0.185] |  | +0.550 |
| p4k | dT0_trop per K (n=4) [min, max] | -0.032 [-0.046, -0.017] |  |  |
| p4k | dT0_ext per K (n=4) [min, max] | +0.290 [+0.281, +0.298] |  |  |
| p4k | pr_pct_per_K per K (n=4) [min, max] | +2.574 [+2.528, +2.642] |  | +3.685 |
| p4k | FLUT per K (n=4) [min, max] | +1.926 [+1.909, +1.941] |  | +2.460 |
| p4k | toa per K (n=4) [min, max] | +1.778 [+1.748, +1.802] |  | +1.853 |
| p4k | damping per K (n=4) [min, max] | +1.819 [+1.788, +1.848] |  | +1.934 |
