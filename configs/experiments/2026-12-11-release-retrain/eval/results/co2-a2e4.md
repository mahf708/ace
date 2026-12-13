# CO2-response battery: a2e4

checkpoint `/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/runs/atm-s2/training_checkpoints/ema_ckpt_0004.tar`; scorer eval/co2.py; references eval/ref/co2-reference.md

| test | quantity | this | old ACE (same ckpt) | E3SM |
|---|---|---|---|---|
| step | co2x1.2 land day1 (K/100 ppm, n=8) | +0.163 +- 0.004 |  |  |
| step | co2x1.2 land d1_3 (K/100 ppm, n=8) | +0.287 +- 0.007 |  |  |
| step | co2x1.2 land d8_14 (K/100 ppm, n=8) | +0.678 +- 0.057 |  |  |
| step | co2x1.2 land d46_60 (K/100 ppm, n=8) | +0.829 +- 0.232 |  | +0.373 |
| step | co2x2 land day1 (K/100 ppm, n=8) | +0.029 +- 0.003 |  |  |
| step | co2x2 land d1_3 (K/100 ppm, n=8) | +0.093 +- 0.005 |  |  |
| step | co2x2 land d8_14 (K/100 ppm, n=8) | +0.430 +- 0.052 |  |  |
| step | co2x2 land d46_60 (K/100 ppm, n=8) | +0.652 +- 0.064 |  |  |
| step | co2x4 land day1 (K/100 ppm, n=8) | -0.205 +- 0.005 |  |  |
| step | co2x4 land d1_3 (K/100 ppm, n=8) | -0.294 +- 0.013 |  |  |
| step | co2x4 land d8_14 (K/100 ppm, n=8) | -0.281 +- 0.081 |  |  |
| step | co2x4 land d46_60 (K/100 ppm, n=8) | -0.044 +- 0.068 |  |  |
| step | sst1 land day1 (K/K SST, n=8) | -0.042 +- 0.005 |  |  |
| step | sst1 land d1_3 (K/K SST, n=8) | -0.048 +- 0.009 |  |  |
| step | sst1 land d8_14 (K/K SST, n=8) | +0.175 +- 0.023 |  |  |
| step | sst1 land d46_60 (K/K SST, n=8) | +0.545 +- 0.113 |  |  |
| step | co2x1.2 ocean T2m d1_3 (K/100 ppm, n=8) | +0.114 +- 0.009 |  |  |
| step | co2x1.2 ocean T2m d8_14 (K/100 ppm, n=8) | +0.268 +- 0.032 |  |  |
| step | co2x1.2 ocean T2m d46_60 (K/100 ppm, n=8) | +0.278 +- 0.045 |  |  |
| step | sst1 ocean T2m d1_3 (K/K SST, n=8) | +0.282 +- 0.002 |  |  |
| step | sst1 ocean T2m d8_14 (K/K SST, n=8) | +0.547 +- 0.006 |  |  |
| step | sst1 ocean T2m d46_60 (K/K SST, n=8) | +0.641 +- 0.012 |  |  |
| step | sst1 land adjustment fraction d8-14 / d46-60 | +0.321 |  |  |
| step | co2x1.2 growth d8-14 / d1-3 | +2.367 |  |  |
| step | linearity co2x2 / x1.2 per 100 ppm (d8-14; d46-60) | 0.63; 0.79 |  |  |
| step | linearity co2x4 / x1.2 per 100 ppm (d8-14; d46-60) | -0.41; -0.05 |  |  |
| erf | x1p25 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +1.46 +- 0.00; +0.694 +- 0.009 |  | +1.84; +0.265 |
| erf | F1 (ERF355 1.46-2.18, ERF426 2.47-3.70): n/a | +1.46 |  | +1.84 |
| erf | x1.25: LW share; land/ERF (K per W m-2); marine air | 0.67; 0.475; +0.250 |  | -; 0.144; - |
| p4k | t2m_land per K (n=4) [min, max] | +0.634 [+0.626, +0.643] |  | +1.384 |
| p4k | t2m_ocn per K (n=4) [min, max] | +0.644 [+0.643, +0.646] |  | +1.014 |
| p4k | land_ocean_ratio per K (n=4) [min, max] | +0.985 [+0.974, +0.998] |  |  |
| p4k | t2m_glob per K (n=4) [min, max] | +0.646 [+0.643, +0.649] |  | +1.121 |
| p4k | UT_amp_glob per K (n=4) [min, max] | +1.340 [+1.336, +1.347] |  | +1.237 |
| p4k | UT_amp_trop per K (n=4) [min, max] | +1.743 [+1.737, +1.748] |  |  |
| p4k | dT_0 per K (n=4) [min, max] | +0.170 [+0.167, +0.171] |  | +0.550 |
| p4k | dT0_trop per K (n=4) [min, max] | +0.032 [+0.027, +0.037] |  |  |
| p4k | dT0_ext per K (n=4) [min, max] | +0.239 [+0.236, +0.242] |  |  |
| p4k | pr_pct_per_K per K (n=4) [min, max] | +2.629 [+2.610, +2.643] |  | +3.685 |
| p4k | FLUT per K (n=4) [min, max] | +1.937 [+1.930, +1.942] |  | +2.460 |
| p4k | toa per K (n=4) [min, max] | +1.787 [+1.766, +1.820] |  | +1.853 |
| p4k | damping per K (n=4) [min, max] | +1.839 [+1.810, +1.873] |  | +1.934 |
