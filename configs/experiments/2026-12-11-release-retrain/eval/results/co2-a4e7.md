# CO2-response battery: a4e7

checkpoint `/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/runs/atm-s4/training_checkpoints/ema_ckpt_0007.tar`; scorer eval/co2.py; references eval/ref/co2-reference.md

| test | quantity | this | old ACE (same ckpt) | E3SM |
|---|---|---|---|---|
| step | co2x1.2 land day1 (K/100 ppm, n=8) | +0.093 +- 0.008 |  |  |
| step | co2x1.2 land d1_3 (K/100 ppm, n=8) | +0.189 +- 0.017 |  |  |
| step | co2x1.2 land d8_14 (K/100 ppm, n=8) | +0.480 +- 0.134 |  |  |
| step | co2x1.2 land d46_60 (K/100 ppm, n=8) | +1.142 +- 0.328 |  | +0.373 |
| step | co2x2 land day1 (K/100 ppm, n=8) | +0.066 +- 0.009 |  |  |
| step | co2x2 land d1_3 (K/100 ppm, n=8) | +0.157 +- 0.019 |  |  |
| step | co2x2 land d8_14 (K/100 ppm, n=8) | +0.554 +- 0.072 |  |  |
| step | co2x2 land d46_60 (K/100 ppm, n=8) | +0.861 +- 0.091 |  |  |
| step | co2x4 land day1 (K/100 ppm, n=8) | -0.004 +- 0.012 |  |  |
| step | co2x4 land d1_3 (K/100 ppm, n=8) | +0.063 +- 0.026 |  |  |
| step | co2x4 land d8_14 (K/100 ppm, n=8) | +0.384 +- 0.063 |  |  |
| step | co2x4 land d46_60 (K/100 ppm, n=8) | +0.656 +- 0.051 |  |  |
| step | sst1 land day1 (K/K SST, n=8) | -0.039 +- 0.004 |  |  |
| step | sst1 land d1_3 (K/K SST, n=8) | -0.039 +- 0.008 |  |  |
| step | sst1 land d8_14 (K/K SST, n=8) | +0.132 +- 0.044 |  |  |
| step | sst1 land d46_60 (K/K SST, n=8) | +0.713 +- 0.199 |  |  |
| step | co2x1.2 ocean T2m d1_3 (K/100 ppm, n=8) | +0.126 +- 0.002 |  |  |
| step | co2x1.2 ocean T2m d8_14 (K/100 ppm, n=8) | +0.283 +- 0.012 |  |  |
| step | co2x1.2 ocean T2m d46_60 (K/100 ppm, n=8) | +0.308 +- 0.036 |  |  |
| step | sst1 ocean T2m d1_3 (K/K SST, n=8) | +0.304 +- 0.001 |  |  |
| step | sst1 ocean T2m d8_14 (K/K SST, n=8) | +0.581 +- 0.007 |  |  |
| step | sst1 ocean T2m d46_60 (K/K SST, n=8) | +0.668 +- 0.022 |  |  |
| step | sst1 land adjustment fraction d8-14 / d46-60 | +0.185 |  |  |
| step | co2x1.2 growth d8-14 / d1-3 | +2.538 |  |  |
| step | linearity co2x2 / x1.2 per 100 ppm (d8-14; d46-60) | 1.15; 0.75 |  |  |
| step | linearity co2x4 / x1.2 per 100 ppm (d8-14; d46-60) | 0.80; 0.57 |  |  |
| erf | x1p25 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +1.38 +- 0.05; +0.624 +- 0.037 |  | +1.84; +0.265 |
| erf | F1 (ERF355 1.46-2.18, ERF426 2.47-3.70): n/a | +1.38 |  | +1.84 |
| erf | x1.25: LW share; land/ERF (K per W m-2); marine air | 0.70; 0.452; +0.203 |  | -; 0.144; - |
| p4k | t2m_land per K (n=4) [min, max] | +0.688 [+0.676, +0.700] |  | +1.384 |
| p4k | t2m_ocn per K (n=4) [min, max] | +0.710 [+0.708, +0.712] |  | +1.014 |
| p4k | land_ocean_ratio per K (n=4) [min, max] | +0.969 [+0.953, +0.987] |  |  |
| p4k | t2m_glob per K (n=4) [min, max] | +0.710 [+0.702, +0.714] |  | +1.121 |
| p4k | UT_amp_glob per K (n=4) [min, max] | +1.321 [+1.315, +1.330] |  | +1.237 |
| p4k | UT_amp_trop per K (n=4) [min, max] | +1.679 [+1.670, +1.694] |  |  |
| p4k | dT_0 per K (n=4) [min, max] | +0.242 [+0.239, +0.245] |  | +0.550 |
| p4k | dT0_trop per K (n=4) [min, max] | +0.030 [-0.004, +0.053] |  |  |
| p4k | dT0_ext per K (n=4) [min, max] | +0.344 [+0.332, +0.363] |  |  |
| p4k | pr_pct_per_K per K (n=4) [min, max] | +2.375 [+2.355, +2.402] |  | +3.685 |
| p4k | FLUT per K (n=4) [min, max] | +1.843 [+1.834, +1.860] |  | +2.460 |
| p4k | toa per K (n=4) [min, max] | +1.550 [+1.515, +1.600] |  | +1.853 |
| p4k | damping per K (n=4) [min, max] | +1.601 [+1.569, +1.646] |  | +1.934 |
