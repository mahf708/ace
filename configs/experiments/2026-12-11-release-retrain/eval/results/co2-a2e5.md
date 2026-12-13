# CO2-response battery: a2e5

checkpoint `/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/runs/atm-s2/training_checkpoints/ema_ckpt_0005.tar`; scorer eval/co2.py; references eval/ref/co2-reference.md

| test | quantity | this | old ACE (same ckpt) | E3SM |
|---|---|---|---|---|
| step | co2x1.2 land day1 (K/100 ppm, n=8) | +0.165 +- 0.003 |  |  |
| step | co2x1.2 land d1_3 (K/100 ppm, n=8) | +0.287 +- 0.008 |  |  |
| step | co2x1.2 land d8_14 (K/100 ppm, n=8) | +0.526 +- 0.045 |  |  |
| step | co2x1.2 land d46_60 (K/100 ppm, n=8) | +1.047 +- 0.197 |  | +0.373 |
| step | co2x2 land day1 (K/100 ppm, n=8) | +0.051 +- 0.002 |  |  |
| step | co2x2 land d1_3 (K/100 ppm, n=8) | +0.129 +- 0.006 |  |  |
| step | co2x2 land d8_14 (K/100 ppm, n=8) | +0.438 +- 0.034 |  |  |
| step | co2x2 land d46_60 (K/100 ppm, n=8) | +0.785 +- 0.072 |  |  |
| step | co2x4 land day1 (K/100 ppm, n=8) | -0.163 +- 0.005 |  |  |
| step | co2x4 land d1_3 (K/100 ppm, n=8) | -0.205 +- 0.012 |  |  |
| step | co2x4 land d8_14 (K/100 ppm, n=8) | -0.059 +- 0.062 |  |  |
| step | co2x4 land d46_60 (K/100 ppm, n=8) | +0.224 +- 0.063 |  |  |
| step | sst1 land day1 (K/K SST, n=8) | -0.044 +- 0.005 |  |  |
| step | sst1 land d1_3 (K/K SST, n=8) | -0.042 +- 0.008 |  |  |
| step | sst1 land d8_14 (K/K SST, n=8) | +0.164 +- 0.045 |  |  |
| step | sst1 land d46_60 (K/K SST, n=8) | +0.679 +- 0.251 |  |  |
| step | co2x1.2 ocean T2m d1_3 (K/100 ppm, n=8) | +0.105 +- 0.008 |  |  |
| step | co2x1.2 ocean T2m d8_14 (K/100 ppm, n=8) | +0.247 +- 0.016 |  |  |
| step | co2x1.2 ocean T2m d46_60 (K/100 ppm, n=8) | +0.311 +- 0.022 |  |  |
| step | sst1 ocean T2m d1_3 (K/K SST, n=8) | +0.298 +- 0.002 |  |  |
| step | sst1 ocean T2m d8_14 (K/K SST, n=8) | +0.571 +- 0.005 |  |  |
| step | sst1 ocean T2m d46_60 (K/K SST, n=8) | +0.699 +- 0.018 |  |  |
| step | sst1 land adjustment fraction d8-14 / d46-60 | +0.242 |  |  |
| step | co2x1.2 growth d8-14 / d1-3 | +1.834 |  |  |
| step | linearity co2x2 / x1.2 per 100 ppm (d8-14; d46-60) | 0.83; 0.75 |  |  |
| step | linearity co2x4 / x1.2 per 100 ppm (d8-14; d46-60) | -0.11; 0.21 |  |  |
| erf | x1p25 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +1.37 +- 0.01; +0.622 +- 0.016 |  | +1.84; +0.265 |
| erf | F1 (ERF355 1.46-2.18, ERF426 2.47-3.70): n/a | +1.37 |  | +1.84 |
| erf | x1.25: LW share; land/ERF (K per W m-2); marine air | 0.72; 0.454; +0.232 |  | -; 0.144; - |
| p4k | t2m_land per K (n=4) [min, max] | +0.672 [+0.652, +0.684] |  | +1.384 |
| p4k | t2m_ocn per K (n=4) [min, max] | +0.685 [+0.684, +0.687] |  | +1.014 |
| p4k | land_ocean_ratio per K (n=4) [min, max] | +0.981 [+0.950, +1.000] |  |  |
| p4k | t2m_glob per K (n=4) [min, max] | +0.685 [+0.680, +0.689] |  | +1.121 |
| p4k | UT_amp_glob per K (n=4) [min, max] | +1.354 [+1.342, +1.368] |  | +1.237 |
| p4k | UT_amp_trop per K (n=4) [min, max] | +1.776 [+1.772, +1.782] |  |  |
| p4k | dT_0 per K (n=4) [min, max] | +0.177 [+0.176, +0.180] |  | +0.550 |
| p4k | dT0_trop per K (n=4) [min, max] | +0.044 [+0.037, +0.061] |  |  |
| p4k | dT0_ext per K (n=4) [min, max] | +0.245 [+0.234, +0.252] |  |  |
| p4k | pr_pct_per_K per K (n=4) [min, max] | +2.595 [+2.540, +2.649] |  | +3.685 |
| p4k | FLUT per K (n=4) [min, max] | +1.861 [+1.857, +1.873] |  | +2.460 |
| p4k | toa per K (n=4) [min, max] | +1.630 [+1.604, +1.660] |  | +1.853 |
| p4k | damping per K (n=4) [min, max] | +1.680 [+1.653, +1.714] |  | +1.934 |
