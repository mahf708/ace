# CO2-response battery: a5e4

checkpoint `/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/runs/atm-s5/training_checkpoints/ema_ckpt_0004.tar`; scorer eval/co2.py; references eval/ref/co2-reference.md

| test | quantity | this | old ACE (same ckpt) | E3SM |
|---|---|---|---|---|
| step | co2x1.2 land day1 (K/100 ppm, n=8) | +0.043 +- 0.004 |  |  |
| step | co2x1.2 land d1_3 (K/100 ppm, n=8) | +0.117 +- 0.010 |  |  |
| step | co2x1.2 land d8_14 (K/100 ppm, n=8) | +0.473 +- 0.087 |  |  |
| step | co2x1.2 land d46_60 (K/100 ppm, n=8) | +0.500 +- 0.054 |  | +0.373 |
| step | co2x2 land day1 (K/100 ppm, n=8) | -0.031 +- 0.006 |  |  |
| step | co2x2 land d1_3 (K/100 ppm, n=8) | -0.008 +- 0.014 |  |  |
| step | co2x2 land d8_14 (K/100 ppm, n=8) | +0.191 +- 0.061 |  |  |
| step | co2x2 land d46_60 (K/100 ppm, n=8) | +0.183 +- 0.054 |  |  |
| step | co2x4 land day1 (K/100 ppm, n=8) | -0.122 +- 0.013 |  |  |
| step | co2x4 land d1_3 (K/100 ppm, n=8) | -0.188 +- 0.030 |  |  |
| step | co2x4 land d8_14 (K/100 ppm, n=8) | -0.285 +- 0.069 |  |  |
| step | co2x4 land d46_60 (K/100 ppm, n=8) | -0.086 +- 0.028 |  |  |
| step | sst1 land day1 (K/K SST, n=8) | -0.020 +- 0.004 |  |  |
| step | sst1 land d1_3 (K/K SST, n=8) | -0.020 +- 0.006 |  |  |
| step | sst1 land d8_14 (K/K SST, n=8) | +0.174 +- 0.031 |  |  |
| step | sst1 land d46_60 (K/K SST, n=8) | +0.702 +- 0.050 |  |  |
| step | co2x1.2 ocean T2m d1_3 (K/100 ppm, n=8) | +0.097 +- 0.004 |  |  |
| step | co2x1.2 ocean T2m d8_14 (K/100 ppm, n=8) | +0.241 +- 0.013 |  |  |
| step | co2x1.2 ocean T2m d46_60 (K/100 ppm, n=8) | +0.200 +- 0.019 |  |  |
| step | sst1 ocean T2m d1_3 (K/K SST, n=8) | +0.264 +- 0.001 |  |  |
| step | sst1 ocean T2m d8_14 (K/K SST, n=8) | +0.511 +- 0.007 |  |  |
| step | sst1 ocean T2m d46_60 (K/K SST, n=8) | +0.757 +- 0.020 |  |  |
| step | sst1 land adjustment fraction d8-14 / d46-60 | +0.248 |  |  |
| step | co2x1.2 growth d8-14 / d1-3 | +4.034 |  |  |
| step | linearity co2x2 / x1.2 per 100 ppm (d8-14; d46-60) | 0.40; 0.37 |  |  |
| step | linearity co2x4 / x1.2 per 100 ppm (d8-14; d46-60) | -0.60; -0.17 |  |  |
| erf | x1p25 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +1.58 +- 0.06; +0.619 +- 0.010 |  | +1.84; +0.265 |
| erf | F1 (ERF355 1.46-2.18, ERF426 2.47-3.70): n/a | +1.58 |  | +1.84 |
| erf | x1.25: LW share; land/ERF (K per W m-2); marine air | 0.35; 0.392; +0.350 |  | -; 0.144; - |
| p4k | t2m_land per K (n=4) [min, max] | +0.504 [+0.384, +0.572] |  | +1.384 |
| p4k | t2m_ocn per K (n=4) [min, max] | +0.673 [+0.647, +0.688] |  | +1.014 |
| p4k | land_ocean_ratio per K (n=4) [min, max] | +0.748 [+0.593, +0.851] |  |  |
| p4k | t2m_glob per K (n=4) [min, max] | +0.628 [+0.578, +0.648] |  | +1.121 |
| p4k | UT_amp_glob per K (n=4) [min, max] | +1.029 [+0.976, +1.082] |  | +1.237 |
| p4k | UT_amp_trop per K (n=4) [min, max] | +0.965 [+0.940, +1.004] |  |  |
| p4k | dT_0 per K (n=4) [min, max] | +0.219 [+0.198, +0.230] |  | +0.550 |
| p4k | dT0_trop per K (n=4) [min, max] | +0.192 [+0.147, +0.214] |  |  |
| p4k | dT0_ext per K (n=4) [min, max] | +0.233 [+0.188, +0.269] |  |  |
| p4k | pr_pct_per_K per K (n=4) [min, max] | +2.044 [+1.960, +2.124] |  | +3.685 |
| p4k | FLUT per K (n=4) [min, max] | +1.663 [+1.623, +1.761] |  | +2.460 |
| p4k | toa per K (n=4) [min, max] | +0.964 [+0.940, +0.982] |  | +1.853 |
| p4k | damping per K (n=4) [min, max] | +0.999 [+0.976, +1.017] |  | +1.934 |
