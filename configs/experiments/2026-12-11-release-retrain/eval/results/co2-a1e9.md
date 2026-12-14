# CO2-response battery: a1e9

checkpoint `/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/runs/atm-s1/training_checkpoints/ema_ckpt_0009.tar`; scorer eval/co2.py; references eval/ref/co2-reference.md

| test | quantity | this | old ACE (same ckpt) | E3SM |
|---|---|---|---|---|
| step | co2x1.2 land day1 (K/100 ppm, n=8) | +0.106 +- 0.004 |  |  |
| step | co2x1.2 land d1_3 (K/100 ppm, n=8) | +0.203 +- 0.008 |  |  |
| step | co2x1.2 land d8_14 (K/100 ppm, n=8) | +0.406 +- 0.061 |  |  |
| step | co2x1.2 land d46_60 (K/100 ppm, n=8) | +0.584 +- 0.280 |  | +0.373 |
| step | co2x2 land day1 (K/100 ppm, n=8) | +0.108 +- 0.005 |  |  |
| step | co2x2 land d1_3 (K/100 ppm, n=8) | +0.212 +- 0.011 |  |  |
| step | co2x2 land d8_14 (K/100 ppm, n=8) | +0.499 +- 0.031 |  |  |
| step | co2x2 land d46_60 (K/100 ppm, n=8) | +0.740 +- 0.053 |  |  |
| step | co2x4 land day1 (K/100 ppm, n=8) | +0.084 +- 0.009 |  |  |
| step | co2x4 land d1_3 (K/100 ppm, n=8) | +0.196 +- 0.019 |  |  |
| step | co2x4 land d8_14 (K/100 ppm, n=8) | +0.534 +- 0.039 |  |  |
| step | co2x4 land d46_60 (K/100 ppm, n=8) | +0.729 +- 0.029 |  |  |
| step | sst1 land day1 (K/K SST, n=8) | -0.023 +- 0.005 |  |  |
| step | sst1 land d1_3 (K/K SST, n=8) | -0.008 +- 0.009 |  |  |
| step | sst1 land d8_14 (K/K SST, n=8) | +0.232 +- 0.028 |  |  |
| step | sst1 land d46_60 (K/K SST, n=8) | +0.673 +- 0.114 |  |  |
| step | co2x1.2 ocean T2m d1_3 (K/100 ppm, n=8) | +0.108 +- 0.002 |  |  |
| step | co2x1.2 ocean T2m d8_14 (K/100 ppm, n=8) | +0.199 +- 0.006 |  |  |
| step | co2x1.2 ocean T2m d46_60 (K/100 ppm, n=8) | +0.262 +- 0.030 |  |  |
| step | sst1 ocean T2m d1_3 (K/K SST, n=8) | +0.332 +- 0.001 |  |  |
| step | sst1 ocean T2m d8_14 (K/K SST, n=8) | +0.608 +- 0.005 |  |  |
| step | sst1 ocean T2m d46_60 (K/K SST, n=8) | +0.763 +- 0.019 |  |  |
| step | sst1 land adjustment fraction d8-14 / d46-60 | +0.345 |  |  |
| step | co2x1.2 growth d8-14 / d1-3 | +1.999 |  |  |
| step | linearity co2x2 / x1.2 per 100 ppm (d8-14; d46-60) | 1.23; 1.27 |  |  |
| step | linearity co2x4 / x1.2 per 100 ppm (d8-14; d46-60) | 1.32; 1.25 |  |  |
| erf | x1p25 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +1.55 +- 0.02; +0.566 +- 0.009 |  | +1.84; +0.265 |
| erf | F1 (ERF355 1.46-2.18, ERF426 2.47-3.70): n/a | +1.55 |  | +1.84 |
| erf | x1.25: LW share; land/ERF (K per W m-2); marine air | 0.68; 0.365; +0.181 |  | -; 0.144; - |
| p4k | t2m_land per K (n=4) [min, max] | +0.728 [+0.721, +0.737] |  | +1.384 |
| p4k | t2m_ocn per K (n=4) [min, max] | +0.722 [+0.720, +0.725] |  | +1.014 |
| p4k | land_ocean_ratio per K (n=4) [min, max] | +1.008 [+0.998, +1.024] |  |  |
| p4k | t2m_glob per K (n=4) [min, max] | +0.730 [+0.726, +0.732] |  | +1.121 |
| p4k | UT_amp_glob per K (n=4) [min, max] | +1.362 [+1.351, +1.375] |  | +1.237 |
| p4k | UT_amp_trop per K (n=4) [min, max] | +1.909 [+1.898, +1.918] |  |  |
| p4k | dT_0 per K (n=4) [min, max] | +0.181 [+0.181, +0.183] |  | +0.550 |
| p4k | dT0_trop per K (n=4) [min, max] | +0.074 [+0.058, +0.100] |  |  |
| p4k | dT0_ext per K (n=4) [min, max] | +0.229 [+0.215, +0.238] |  |  |
| p4k | pr_pct_per_K per K (n=4) [min, max] | +2.474 [+2.450, +2.492] |  | +3.685 |
| p4k | FLUT per K (n=4) [min, max] | +2.006 [+1.986, +2.019] |  | +2.460 |
| p4k | toa per K (n=4) [min, max] | +1.762 [+1.724, +1.789] |  | +1.853 |
| p4k | damping per K (n=4) [min, max] | +1.813 [+1.770, +1.852] |  | +1.934 |
