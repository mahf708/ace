# CO2-response battery: a4e4

checkpoint `/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/runs/atm-s4/training_checkpoints/ema_ckpt_0004.tar`; scorer eval/co2.py; references eval/ref/co2-reference.md

| test | quantity | this | old ACE (same ckpt) | E3SM |
|---|---|---|---|---|
| step | co2x1.2 land day1 (K/100 ppm, n=8) | +0.069 +- 0.004 |  |  |
| step | co2x1.2 land d1_3 (K/100 ppm, n=8) | +0.141 +- 0.008 |  |  |
| step | co2x1.2 land d8_14 (K/100 ppm, n=8) | +0.421 +- 0.063 |  |  |
| step | co2x1.2 land d46_60 (K/100 ppm, n=8) | +0.790 +- 0.149 |  | +0.373 |
| step | co2x2 land day1 (K/100 ppm, n=8) | +0.034 +- 0.004 |  |  |
| step | co2x2 land d1_3 (K/100 ppm, n=8) | +0.096 +- 0.013 |  |  |
| step | co2x2 land d8_14 (K/100 ppm, n=8) | +0.454 +- 0.072 |  |  |
| step | co2x2 land d46_60 (K/100 ppm, n=8) | +0.747 +- 0.057 |  |  |
| step | co2x4 land day1 (K/100 ppm, n=8) | -0.048 +- 0.011 |  |  |
| step | co2x4 land d1_3 (K/100 ppm, n=8) | -0.011 +- 0.023 |  |  |
| step | co2x4 land d8_14 (K/100 ppm, n=8) | +0.254 +- 0.066 |  |  |
| step | co2x4 land d46_60 (K/100 ppm, n=8) | +0.499 +- 0.050 |  |  |
| step | sst1 land day1 (K/K SST, n=8) | -0.039 +- 0.004 |  |  |
| step | sst1 land d1_3 (K/K SST, n=8) | -0.049 +- 0.007 |  |  |
| step | sst1 land d8_14 (K/K SST, n=8) | +0.086 +- 0.036 |  |  |
| step | sst1 land d46_60 (K/K SST, n=8) | +0.582 +- 0.160 |  |  |
| step | co2x1.2 ocean T2m d1_3 (K/100 ppm, n=8) | +0.125 +- 0.003 |  |  |
| step | co2x1.2 ocean T2m d8_14 (K/100 ppm, n=8) | +0.291 +- 0.011 |  |  |
| step | co2x1.2 ocean T2m d46_60 (K/100 ppm, n=8) | +0.344 +- 0.028 |  |  |
| step | sst1 ocean T2m d1_3 (K/K SST, n=8) | +0.278 +- 0.001 |  |  |
| step | sst1 ocean T2m d8_14 (K/K SST, n=8) | +0.508 +- 0.003 |  |  |
| step | sst1 ocean T2m d46_60 (K/K SST, n=8) | +0.635 +- 0.016 |  |  |
| step | sst1 land adjustment fraction d8-14 / d46-60 | +0.147 |  |  |
| step | co2x1.2 growth d8-14 / d1-3 | +2.986 |  |  |
| step | linearity co2x2 / x1.2 per 100 ppm (d8-14; d46-60) | 1.08; 0.95 |  |  |
| step | linearity co2x4 / x1.2 per 100 ppm (d8-14; d46-60) | 0.60; 0.63 |  |  |
| erf | x1p25 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +2.21 +- 0.08; +0.388 +- 0.166 |  | +1.84; +0.265 |
| erf | F1 (ERF355 1.46-2.18, ERF426 2.47-3.70): n/a | +2.21 |  | +1.84 |
| erf | x1.25: LW share; land/ERF (K per W m-2); marine air | 0.56; 0.175; +0.284 |  | -; 0.144; - |
| p4k | t2m_land per K (n=4) [min, max] | +0.436 [+0.263, +0.626] |  | +1.384 |
| p4k | t2m_ocn per K (n=4) [min, max] | +0.574 [+0.556, +0.601] |  | +1.014 |
| p4k | land_ocean_ratio per K (n=4) [min, max] | +0.766 [+0.438, +1.128] |  |  |
| p4k | t2m_glob per K (n=4) [min, max] | +0.519 [+0.481, +0.571] |  | +1.121 |
| p4k | UT_amp_glob per K (n=4) [min, max] | +1.486 [+1.419, +1.568] |  | +1.237 |
| p4k | UT_amp_trop per K (n=4) [min, max] | +1.715 [+1.700, +1.744] |  |  |
| p4k | dT_0 per K (n=4) [min, max] | +0.305 [+0.271, +0.325] |  | +0.550 |
| p4k | dT0_trop per K (n=4) [min, max] | +0.066 [+0.022, +0.091] |  |  |
| p4k | dT0_ext per K (n=4) [min, max] | +0.396 [+0.380, +0.412] |  |  |
| p4k | pr_pct_per_K per K (n=4) [min, max] | +2.765 [+2.626, +2.932] |  | +3.685 |
| p4k | FLUT per K (n=4) [min, max] | +1.837 [+1.694, +2.036] |  | +2.460 |
| p4k | toa per K (n=4) [min, max] | +2.021 [+1.968, +2.142] |  | +1.853 |
| p4k | damping per K (n=4) [min, max] | +2.046 [+1.995, +2.184] |  | +1.934 |
