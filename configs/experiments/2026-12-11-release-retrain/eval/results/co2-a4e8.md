# CO2-response battery: a4e8

checkpoint `/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/runs/atm-s4/training_checkpoints/ema_ckpt_0008.tar`; scorer eval/co2.py; references eval/ref/co2-reference.md

| test | quantity | this | old ACE (same ckpt) | E3SM |
|---|---|---|---|---|
| step | co2x1.2 land day1 (K/100 ppm, n=8) | +0.086 +- 0.008 |  |  |
| step | co2x1.2 land d1_3 (K/100 ppm, n=8) | +0.181 +- 0.017 |  |  |
| step | co2x1.2 land d8_14 (K/100 ppm, n=8) | +0.596 +- 0.132 |  |  |
| step | co2x1.2 land d46_60 (K/100 ppm, n=8) | +1.010 +- 0.071 |  | +0.373 |
| step | co2x2 land day1 (K/100 ppm, n=8) | +0.069 +- 0.009 |  |  |
| step | co2x2 land d1_3 (K/100 ppm, n=8) | +0.166 +- 0.019 |  |  |
| step | co2x2 land d8_14 (K/100 ppm, n=8) | +0.587 +- 0.074 |  |  |
| step | co2x2 land d46_60 (K/100 ppm, n=8) | +1.103 +- 0.053 |  |  |
| step | co2x4 land day1 (K/100 ppm, n=8) | +0.011 +- 0.012 |  |  |
| step | co2x4 land d1_3 (K/100 ppm, n=8) | +0.092 +- 0.026 |  |  |
| step | co2x4 land d8_14 (K/100 ppm, n=8) | +0.435 +- 0.068 |  |  |
| step | co2x4 land d46_60 (K/100 ppm, n=8) | +1.351 +- 0.087 |  |  |
| step | sst1 land day1 (K/K SST, n=8) | -0.045 +- 0.004 |  |  |
| step | sst1 land d1_3 (K/K SST, n=8) | -0.047 +- 0.009 |  |  |
| step | sst1 land d8_14 (K/K SST, n=8) | +0.153 +- 0.029 |  |  |
| step | sst1 land d46_60 (K/K SST, n=8) | +0.331 +- 0.047 |  |  |
| step | co2x1.2 ocean T2m d1_3 (K/100 ppm, n=8) | +0.121 +- 0.002 |  |  |
| step | co2x1.2 ocean T2m d8_14 (K/100 ppm, n=8) | +0.243 +- 0.017 |  |  |
| step | co2x1.2 ocean T2m d46_60 (K/100 ppm, n=8) | +0.327 +- 0.013 |  |  |
| step | sst1 ocean T2m d1_3 (K/K SST, n=8) | +0.306 +- 0.001 |  |  |
| step | sst1 ocean T2m d8_14 (K/K SST, n=8) | +0.569 +- 0.005 |  |  |
| step | sst1 ocean T2m d46_60 (K/K SST, n=8) | +0.622 +- 0.011 |  |  |
| step | sst1 land adjustment fraction d8-14 / d46-60 | +0.462 |  |  |
| step | co2x1.2 growth d8-14 / d1-3 | +3.297 |  |  |
| step | linearity co2x2 / x1.2 per 100 ppm (d8-14; d46-60) | 0.99; 1.09 |  |  |
| step | linearity co2x4 / x1.2 per 100 ppm (d8-14; d46-60) | 0.73; 1.34 |  |  |
| erf | x1p25 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +0.43 +- 0.11; +0.573 +- 0.014 |  | +1.84; +0.265 |
| erf | F1 (ERF355 1.46-2.18, ERF426 2.47-3.70): n/a | +0.43 |  | +1.84 |
| erf | x1.25: LW share; land/ERF (K per W m-2); marine air | 0.11; 1.321; +0.303 |  | -; 0.144; - |
| p4k | t2m_land per K (n=4) [min, max] | +0.197 [+0.005, +0.302] |  | +1.384 |
| p4k | t2m_ocn per K (n=4) [min, max] | +0.511 [+0.483, +0.543] |  | +1.014 |
| p4k | land_ocean_ratio per K (n=4) [min, max] | +0.394 [+0.010, +0.625] |  |  |
| p4k | t2m_glob per K (n=4) [min, max] | +0.411 [+0.372, +0.430] |  | +1.121 |
| p4k | UT_amp_glob per K (n=4) [min, max] | +0.831 [+0.757, +0.916] |  | +1.237 |
| p4k | UT_amp_trop per K (n=4) [min, max] | +0.904 [+0.761, +1.238] |  |  |
| p4k | dT_0 per K (n=4) [min, max] | +0.278 [+0.226, +0.322] |  | +0.550 |
| p4k | dT0_trop per K (n=4) [min, max] | +0.330 [+0.228, +0.489] |  |  |
| p4k | dT0_ext per K (n=4) [min, max] | +0.245 [+0.168, +0.306] |  |  |
| p4k | pr_pct_per_K per K (n=4) [min, max] | +1.352 [+1.215, +1.487] |  | +3.685 |
| p4k | FLUT per K (n=4) [min, max] | +1.198 [+1.073, +1.250] |  | +2.460 |
| p4k | toa per K (n=4) [min, max] | +1.085 [+0.759, +1.533] |  | +1.853 |
| p4k | damping per K (n=4) [min, max] | +1.124 [+0.809, +1.569] |  | +1.934 |
