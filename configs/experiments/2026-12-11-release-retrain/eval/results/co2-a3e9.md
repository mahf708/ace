# CO2-response battery: a3e9

checkpoint `/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/runs/atm-s3/training_checkpoints/ema_ckpt_0009.tar`; scorer eval/co2.py; references eval/ref/co2-reference.md

| test | quantity | this | old ACE (same ckpt) | E3SM |
|---|---|---|---|---|
| step | co2x1.2 land day1 (K/100 ppm, n=8) | +0.056 +- 0.004 |  |  |
| step | co2x1.2 land d1_3 (K/100 ppm, n=8) | +0.132 +- 0.009 |  |  |
| step | co2x1.2 land d8_14 (K/100 ppm, n=8) | +0.555 +- 0.048 |  |  |
| step | co2x1.2 land d46_60 (K/100 ppm, n=8) | +0.818 +- 0.159 |  | +0.373 |
| step | co2x2 land day1 (K/100 ppm, n=8) | +0.121 +- 0.004 |  |  |
| step | co2x2 land d1_3 (K/100 ppm, n=8) | +0.221 +- 0.007 |  |  |
| step | co2x2 land d8_14 (K/100 ppm, n=8) | +0.642 +- 0.052 |  |  |
| step | co2x2 land d46_60 (K/100 ppm, n=8) | +0.874 +- 0.046 |  |  |
| step | co2x4 land day1 (K/100 ppm, n=8) | +0.258 +- 0.004 |  |  |
| step | co2x4 land d1_3 (K/100 ppm, n=8) | +0.412 +- 0.004 |  |  |
| step | co2x4 land d8_14 (K/100 ppm, n=8) | +0.906 +- 0.031 |  |  |
| step | co2x4 land d46_60 (K/100 ppm, n=8) | +1.194 +- 0.027 |  |  |
| step | sst1 land day1 (K/K SST, n=8) | -0.010 +- 0.004 |  |  |
| step | sst1 land d1_3 (K/K SST, n=8) | +0.011 +- 0.007 |  |  |
| step | sst1 land d8_14 (K/K SST, n=8) | +0.301 +- 0.023 |  |  |
| step | sst1 land d46_60 (K/K SST, n=8) | +0.764 +- 0.082 |  |  |
| step | co2x1.2 ocean T2m d1_3 (K/100 ppm, n=8) | +0.163 +- 0.004 |  |  |
| step | co2x1.2 ocean T2m d8_14 (K/100 ppm, n=8) | +0.294 +- 0.013 |  |  |
| step | co2x1.2 ocean T2m d46_60 (K/100 ppm, n=8) | +0.322 +- 0.019 |  |  |
| step | sst1 ocean T2m d1_3 (K/K SST, n=8) | +0.315 +- 0.002 |  |  |
| step | sst1 ocean T2m d8_14 (K/K SST, n=8) | +0.591 +- 0.005 |  |  |
| step | sst1 ocean T2m d46_60 (K/K SST, n=8) | +0.698 +- 0.022 |  |  |
| step | sst1 land adjustment fraction d8-14 / d46-60 | +0.394 |  |  |
| step | co2x1.2 growth d8-14 / d1-3 | +4.197 |  |  |
| step | linearity co2x2 / x1.2 per 100 ppm (d8-14; d46-60) | 1.16; 1.07 |  |  |
| step | linearity co2x4 / x1.2 per 100 ppm (d8-14; d46-60) | 1.63; 1.46 |  |  |
| erf | x1p25 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +1.40 +- 0.06; +0.526 +- 0.038 |  | +1.84; +0.265 |
| erf | F1 (ERF355 1.46-2.18, ERF426 2.47-3.70): n/a | +1.40 |  | +1.84 |
| erf | x1.25: LW share; land/ERF (K per W m-2); marine air | 0.67; 0.377; +0.207 |  | -; 0.144; - |
| p4k | t2m_land per K (n=4) [min, max] | +0.777 [+0.763, +0.800] |  | +1.384 |
| p4k | t2m_ocn per K (n=4) [min, max] | +0.709 [+0.706, +0.710] |  | +1.014 |
| p4k | land_ocean_ratio per K (n=4) [min, max] | +1.097 [+1.074, +1.129] |  |  |
| p4k | t2m_glob per K (n=4) [min, max] | +0.735 [+0.731, +0.738] |  | +1.121 |
| p4k | UT_amp_glob per K (n=4) [min, max] | +1.343 [+1.328, +1.356] |  | +1.237 |
| p4k | UT_amp_trop per K (n=4) [min, max] | +1.822 [+1.820, +1.824] |  |  |
| p4k | dT_0 per K (n=4) [min, max] | +0.212 [+0.210, +0.215] |  | +0.550 |
| p4k | dT0_trop per K (n=4) [min, max] | -0.017 [-0.031, -0.010] |  |  |
| p4k | dT0_ext per K (n=4) [min, max] | +0.318 [+0.314, +0.326] |  |  |
| p4k | pr_pct_per_K per K (n=4) [min, max] | +2.638 [+2.607, +2.665] |  | +3.685 |
| p4k | FLUT per K (n=4) [min, max] | +2.139 [+2.136, +2.141] |  | +2.460 |
| p4k | toa per K (n=4) [min, max] | +1.924 [+1.899, +1.956] |  | +1.853 |
| p4k | damping per K (n=4) [min, max] | +1.968 [+1.946, +1.997] |  | +1.934 |
