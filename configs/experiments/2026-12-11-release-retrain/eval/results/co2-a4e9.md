# CO2-response battery: a4e9

checkpoint `/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/runs/atm-s4/training_checkpoints/ema_ckpt_0009.tar`; scorer eval/co2.py; references eval/ref/co2-reference.md

| test | quantity | this | old ACE (same ckpt) | E3SM |
|---|---|---|---|---|
| step | co2x1.2 land day1 (K/100 ppm, n=8) | +0.097 +- 0.010 |  |  |
| step | co2x1.2 land d1_3 (K/100 ppm, n=8) | +0.195 +- 0.019 |  |  |
| step | co2x1.2 land d8_14 (K/100 ppm, n=8) | +0.522 +- 0.045 |  |  |
| step | co2x1.2 land d46_60 (K/100 ppm, n=8) | +1.191 +- 0.059 |  | +0.373 |
| step | co2x2 land day1 (K/100 ppm, n=8) | +0.090 +- 0.010 |  |  |
| step | co2x2 land d1_3 (K/100 ppm, n=8) | +0.195 +- 0.021 |  |  |
| step | co2x2 land d8_14 (K/100 ppm, n=8) | +0.606 +- 0.073 |  |  |
| step | co2x2 land d46_60 (K/100 ppm, n=8) | +1.120 +- 0.039 |  |  |
| step | co2x4 land day1 (K/100 ppm, n=8) | +0.036 +- 0.013 |  |  |
| step | co2x4 land d1_3 (K/100 ppm, n=8) | +0.127 +- 0.026 |  |  |
| step | co2x4 land d8_14 (K/100 ppm, n=8) | +0.458 +- 0.068 |  |  |
| step | co2x4 land d46_60 (K/100 ppm, n=8) | +1.002 +- 0.018 |  |  |
| step | sst1 land day1 (K/K SST, n=8) | -0.035 +- 0.004 |  |  |
| step | sst1 land d1_3 (K/K SST, n=8) | -0.031 +- 0.008 |  |  |
| step | sst1 land d8_14 (K/K SST, n=8) | +0.197 +- 0.015 |  |  |
| step | sst1 land d46_60 (K/K SST, n=8) | +0.669 +- 0.023 |  |  |
| step | co2x1.2 ocean T2m d1_3 (K/100 ppm, n=8) | +0.113 +- 0.002 |  |  |
| step | co2x1.2 ocean T2m d8_14 (K/100 ppm, n=8) | +0.243 +- 0.012 |  |  |
| step | co2x1.2 ocean T2m d46_60 (K/100 ppm, n=8) | +0.259 +- 0.018 |  |  |
| step | sst1 ocean T2m d1_3 (K/K SST, n=8) | +0.319 +- 0.001 |  |  |
| step | sst1 ocean T2m d8_14 (K/K SST, n=8) | +0.591 +- 0.010 |  |  |
| step | sst1 ocean T2m d46_60 (K/K SST, n=8) | +0.741 +- 0.008 |  |  |
| step | sst1 land adjustment fraction d8-14 / d46-60 | +0.294 |  |  |
| step | co2x1.2 growth d8-14 / d1-3 | +2.675 |  |  |
| step | linearity co2x2 / x1.2 per 100 ppm (d8-14; d46-60) | 1.16; 0.94 |  |  |
| step | linearity co2x4 / x1.2 per 100 ppm (d8-14; d46-60) | 0.88; 0.84 |  |  |
| erf | x1p25 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +0.93 +- 0.18; +0.594 +- 0.004 |  | +1.84; +0.265 |
| erf | F1 (ERF355 1.46-2.18, ERF426 2.47-3.70): n/a | +0.93 |  | +1.84 |
| erf | x1.25: LW share; land/ERF (K per W m-2); marine air | 0.48; 0.640; +0.241 |  | -; 0.144; - |
| p4k | t2m_land per K (n=4) [min, max] | +0.454 [+0.444, +0.461] |  | +1.384 |
| p4k | t2m_ocn per K (n=4) [min, max] | +0.642 [+0.639, +0.646] |  | +1.014 |
| p4k | land_ocean_ratio per K (n=4) [min, max] | +0.706 [+0.691, +0.718] |  |  |
| p4k | t2m_glob per K (n=4) [min, max] | +0.586 [+0.582, +0.590] |  | +1.121 |
| p4k | UT_amp_glob per K (n=4) [min, max] | +0.829 [+0.824, +0.839] |  | +1.237 |
| p4k | UT_amp_trop per K (n=4) [min, max] | +0.780 [+0.754, +0.805] |  |  |
| p4k | dT_0 per K (n=4) [min, max] | +0.275 [+0.260, +0.286] |  | +0.550 |
| p4k | dT0_trop per K (n=4) [min, max] | +0.138 [+0.087, +0.169] |  |  |
| p4k | dT0_ext per K (n=4) [min, max] | +0.344 [+0.331, +0.350] |  |  |
| p4k | pr_pct_per_K per K (n=4) [min, max] | +1.688 [+1.674, +1.710] |  | +3.685 |
| p4k | FLUT per K (n=4) [min, max] | +1.313 [+1.302, +1.321] |  | +2.460 |
| p4k | toa per K (n=4) [min, max] | +0.789 [+0.750, +0.820] |  | +1.853 |
| p4k | damping per K (n=4) [min, max] | +0.823 [+0.789, +0.857] |  | +1.934 |
