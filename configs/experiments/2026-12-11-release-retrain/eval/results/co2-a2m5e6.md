# CO2-response battery: a2m5e6

checkpoint `/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/runs/atm-2m-s5/training_checkpoints/ema_ckpt_0006.tar`; scorer eval/co2.py; references eval/ref/co2-reference.md

| test | quantity | this | old ACE (same ckpt) | E3SM |
|---|---|---|---|---|
| step | co2x1.2 land day1 (K/100 ppm, n=8) | +0.020 +- 0.003 |  |  |
| step | co2x1.2 land d1_3 (K/100 ppm, n=8) | +0.084 +- 0.005 |  |  |
| step | co2x1.2 land d8_14 (K/100 ppm, n=8) | +0.351 +- 0.049 |  |  |
| step | co2x1.2 land d46_60 (K/100 ppm, n=8) | +0.834 +- 0.049 |  | +0.373 |
| step | co2x2 land day1 (K/100 ppm, n=8) | -0.033 +- 0.003 |  |  |
| step | co2x2 land d1_3 (K/100 ppm, n=8) | -0.005 +- 0.007 |  |  |
| step | co2x2 land d8_14 (K/100 ppm, n=8) | +0.252 +- 0.032 |  |  |
| step | co2x2 land d46_60 (K/100 ppm, n=8) | +0.720 +- 0.011 |  |  |
| step | co2x4 land day1 (K/100 ppm, n=8) | -0.095 +- 0.008 |  |  |
| step | co2x4 land d1_3 (K/100 ppm, n=8) | -0.123 +- 0.019 |  |  |
| step | co2x4 land d8_14 (K/100 ppm, n=8) | -0.023 +- 0.043 |  |  |
| step | co2x4 land d46_60 (K/100 ppm, n=8) | +0.618 +- 0.021 |  |  |
| step | sst1 land day1 (K/K SST, n=8) | +0.005 +- 0.005 |  |  |
| step | sst1 land d1_3 (K/K SST, n=8) | +0.018 +- 0.008 |  |  |
| step | sst1 land d8_14 (K/K SST, n=8) | +0.232 +- 0.063 |  |  |
| step | sst1 land d46_60 (K/K SST, n=8) | +0.466 +- 0.031 |  |  |
| step | co2x1.2 ocean T2m d1_3 (K/100 ppm, n=8) | +0.087 +- 0.004 |  |  |
| step | co2x1.2 ocean T2m d8_14 (K/100 ppm, n=8) | +0.213 +- 0.007 |  |  |
| step | co2x1.2 ocean T2m d46_60 (K/100 ppm, n=8) | +0.340 +- 0.011 |  |  |
| step | sst1 ocean T2m d1_3 (K/K SST, n=8) | +0.301 +- 0.001 |  |  |
| step | sst1 ocean T2m d8_14 (K/K SST, n=8) | +0.560 +- 0.006 |  |  |
| step | sst1 ocean T2m d46_60 (K/K SST, n=8) | +0.748 +- 0.006 |  |  |
| step | sst1 land adjustment fraction d8-14 / d46-60 | +0.499 |  |  |
| step | co2x1.2 growth d8-14 / d1-3 | +4.172 |  |  |
| step | linearity co2x2 / x1.2 per 100 ppm (d8-14; d46-60) | 0.72; 0.86 |  |  |
| step | linearity co2x4 / x1.2 per 100 ppm (d8-14; d46-60) | -0.07; 0.74 |  |  |
| erf | x0p5 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | -1.67 +- 0.48; -0.889 +- 0.179 |  |  |
| erf | x1p25 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +16.95 +- 14.56; +nan +- nan |  | +1.84; +0.265 |
| erf | x1p5 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +1.84 +- 0.62; +1.420 +- 0.262 |  | +3.15; +0.435 |
| erf | x2 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +3.43 +- 0.65; +2.544 +- 0.258 |  |  |
| erf | x4 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +10.90 +- 0.56; +7.463 +- 0.306 |  |  |
| erf | F1 (ERF355 1.46-2.18, ERF426 2.47-3.70): FAIL | +16.95 |  | +1.84 |
| erf | 4xCO2 ERF (ClimateBench 6.5-9.0) | +10.90 |  | +6.30 |
| erf | x1.25: LW share; land/ERF (K per W m-2); marine air | 6.76; nan; +nan |  | -; 0.144; - |
| erf | x1.5: LW share; land/ERF (K per W m-2); marine air | 0.43; 0.770; +0.538 |  | 0.90; 0.138; +0.053 |
| p4k | t2m_land per K (n=4) [min, max] | +0.304 [+0.285, +0.324] |  | +1.384 |
| p4k | t2m_ocn per K (n=4) [min, max] | +0.640 [+0.620, +0.672] |  | +1.014 |
| p4k | land_ocean_ratio per K (n=4) [min, max] | +0.475 [+0.451, +0.489] |  |  |
| p4k | t2m_glob per K (n=4) [min, max] | +0.536 [+0.520, +0.569] |  | +1.121 |
| p4k | UT_amp_glob per K (n=4) [min, max] | +0.761 [+0.720, +0.786] |  | +1.237 |
| p4k | UT_amp_trop per K (n=4) [min, max] | +0.753 [+0.690, +0.797] |  |  |
| p4k | dT_0 per K (n=4) [min, max] | +0.188 [+0.183, +0.194] |  | +0.550 |
| p4k | dT0_trop per K (n=4) [min, max] | +0.188 [+0.180, +0.200] |  |  |
| p4k | dT0_ext per K (n=4) [min, max] | +0.185 [+0.175, +0.196] |  |  |
| p4k | pr_pct_per_K per K (n=4) [min, max] | +1.293 [+1.192, +1.381] |  | +3.685 |
| p4k | FLUT per K (n=4) [min, max] | +1.220 [+1.207, +1.246] |  | +2.460 |
| p4k | toa per K (n=4) [min, max] | +0.906 [+0.710, +1.040] |  | +1.853 |
| p4k | damping per K (n=4) [min, max] | +0.943 [+0.739, +1.071] |  | +1.934 |
