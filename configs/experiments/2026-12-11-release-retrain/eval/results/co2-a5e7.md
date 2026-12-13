# CO2-response battery: a5e7

checkpoint `/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/runs/atm-s5/training_checkpoints/ema_ckpt_0007.tar`; scorer eval/co2.py; references eval/ref/co2-reference.md

| test | quantity | this | old ACE (same ckpt) | E3SM |
|---|---|---|---|---|
| step | co2x1.2 land day1 (K/100 ppm, n=8) | +0.060 +- 0.003 |  |  |
| step | co2x1.2 land d1_3 (K/100 ppm, n=8) | +0.143 +- 0.003 |  |  |
| step | co2x1.2 land d8_14 (K/100 ppm, n=8) | +0.421 +- 0.068 |  |  |
| step | co2x1.2 land d46_60 (K/100 ppm, n=8) | +0.564 +- 0.151 |  | +0.373 |
| step | co2x2 land day1 (K/100 ppm, n=8) | -0.003 +- 0.003 |  |  |
| step | co2x2 land d1_3 (K/100 ppm, n=8) | +0.047 +- 0.006 |  |  |
| step | co2x2 land d8_14 (K/100 ppm, n=8) | +0.316 +- 0.030 |  |  |
| step | co2x2 land d46_60 (K/100 ppm, n=8) | +0.618 +- 0.014 |  |  |
| step | co2x4 land day1 (K/100 ppm, n=8) | -0.089 +- 0.007 |  |  |
| step | co2x4 land d1_3 (K/100 ppm, n=8) | -0.100 +- 0.017 |  |  |
| step | co2x4 land d8_14 (K/100 ppm, n=8) | +0.045 +- 0.038 |  |  |
| step | co2x4 land d46_60 (K/100 ppm, n=8) | +0.437 +- 0.016 |  |  |
| step | sst1 land day1 (K/K SST, n=8) | -0.009 +- 0.004 |  |  |
| step | sst1 land d1_3 (K/K SST, n=8) | +0.005 +- 0.007 |  |  |
| step | sst1 land d8_14 (K/K SST, n=8) | +0.234 +- 0.036 |  |  |
| step | sst1 land d46_60 (K/K SST, n=8) | +0.438 +- 0.118 |  |  |
| step | co2x1.2 ocean T2m d1_3 (K/100 ppm, n=8) | +0.077 +- 0.003 |  |  |
| step | co2x1.2 ocean T2m d8_14 (K/100 ppm, n=8) | +0.204 +- 0.012 |  |  |
| step | co2x1.2 ocean T2m d46_60 (K/100 ppm, n=8) | +0.247 +- 0.024 |  |  |
| step | sst1 ocean T2m d1_3 (K/K SST, n=8) | +0.316 +- 0.001 |  |  |
| step | sst1 ocean T2m d8_14 (K/K SST, n=8) | +0.579 +- 0.008 |  |  |
| step | sst1 ocean T2m d46_60 (K/K SST, n=8) | +0.693 +- 0.023 |  |  |
| step | sst1 land adjustment fraction d8-14 / d46-60 | +0.535 |  |  |
| step | co2x1.2 growth d8-14 / d1-3 | +2.948 |  |  |
| step | linearity co2x2 / x1.2 per 100 ppm (d8-14; d46-60) | 0.75; 1.09 |  |  |
| step | linearity co2x4 / x1.2 per 100 ppm (d8-14; d46-60) | 0.11; 0.77 |  |  |
| erf | x1p25 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +1.20 +- 0.51; +0.557 +- 0.587 |  | +1.84; +0.265 |
| erf | F1 (ERF355 1.46-2.18, ERF426 2.47-3.70): n/a | +1.20 |  | +1.84 |
| erf | x1.25: LW share; land/ERF (K per W m-2); marine air | 0.68; 0.463; +0.262 |  | -; 0.144; - |
| p4k | t2m_land per K (n=4) [min, max] | +0.967 [+0.842, +1.088] |  | +1.384 |
| p4k | t2m_ocn per K (n=4) [min, max] | +0.855 [+0.802, +0.883] |  | +1.014 |
| p4k | land_ocean_ratio per K (n=4) [min, max] | +1.130 [+0.978, +1.232] |  |  |
| p4k | t2m_glob per K (n=4) [min, max] | +0.914 [+0.851, +0.981] |  | +1.121 |
| p4k | UT_amp_glob per K (n=4) [min, max] | +0.999 [+0.962, +1.064] |  | +1.237 |
| p4k | UT_amp_trop per K (n=4) [min, max] | +1.137 [+1.093, +1.186] |  |  |
| p4k | dT_0 per K (n=4) [min, max] | +0.271 [+0.234, +0.307] |  | +0.550 |
| p4k | dT0_trop per K (n=4) [min, max] | +0.134 [+0.068, +0.160] |  |  |
| p4k | dT0_ext per K (n=4) [min, max] | +0.323 [+0.269, +0.355] |  |  |
| p4k | pr_pct_per_K per K (n=4) [min, max] | +3.951 [+3.315, +4.558] |  | +3.685 |
| p4k | FLUT per K (n=4) [min, max] | +1.905 [+1.734, +2.116] |  | +2.460 |
| p4k | toa per K (n=4) [min, max] | +0.674 [+0.437, +0.849] |  | +1.853 |
| p4k | damping per K (n=4) [min, max] | +0.719 [+0.501, +0.877] |  | +1.934 |
