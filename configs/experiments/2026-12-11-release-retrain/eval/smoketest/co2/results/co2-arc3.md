# CO2-response battery: arc3 (SHORT runs: smoke values, not comparable to the designs)

checkpoint `/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/torchcmp/rc3/checkpoints/atmosphere.tar`; scorer eval/co2.py; references eval/ref/co2-reference.md

| test | quantity | this | old ACE (same ckpt) | E3SM |
|---|---|---|---|---|
| aimip | whole-run mean T2m_glob_hist_minus_held (K) | -0.032 |  |  |
| aimip | whole-run mean T2m_glob_hist_minus_truth (K) | +0.012 |  |  |
| aimip | whole-run mean T2m_land_hist_minus_held (K) | -0.175 |  |  |
| aimip | whole-run mean T2m_land_hist_minus_truth (K) | -0.048 |  |  |
| aimip | whole-run mean T2m_landfrac_hist_minus_held (K) | -0.178 |  |  |
| aimip | whole-run mean T2m_landfrac_hist_minus_truth (K) | -0.067 |  |  |
| aimip | whole-run mean T_0_hist_minus_held (K) | +0.012 |  |  |
| aimip | whole-run mean T_0_hist_minus_truth (K) | +0.125 |  |  |
| aimip | whole-run mean T_2_hist_minus_held (K) | -0.074 |  |  |
| aimip | whole-run mean T_2_hist_minus_truth (K) | -0.023 |  |  |
| aimip | whole-run mean T_6_hist_minus_held (K) | -0.025 |  |  |
| aimip | whole-run mean T_6_hist_minus_truth (K) | -0.015 |  |  |
| step | co2x1.2 land day1 (K/100 ppm, n=8) | +0.055 +- 0.003 |  |  |
| step | co2x1.2 land d1_3 (K/100 ppm, n=8) | +0.110 +- 0.005 | +0.110 |  |
| step | co2x1.2 land d8_14 (K/100 ppm, n=8) | +0.405 +- 0.044 | +0.405 |  |
| step | co2x2 land day1 (K/100 ppm, n=1) | +0.055 +- nan |  |  |
| step | co2x2 land d1_3 (K/100 ppm, n=1) | +0.125 +- nan |  |  |
| step | co2x2 land d8_14 (K/100 ppm, n=1) | +0.630 +- nan |  |  |
| step | co2x4 land day1 (K/100 ppm, n=1) | +0.056 +- nan |  |  |
| step | co2x4 land d1_3 (K/100 ppm, n=1) | +0.158 +- nan |  |  |
| step | co2x4 land d8_14 (K/100 ppm, n=1) | +0.608 +- nan |  |  |
| step | sst1 land day1 (K/K SST, n=1) | -0.037 +- nan |  |  |
| step | sst1 land d1_3 (K/K SST, n=1) | -0.022 +- nan |  |  |
| step | sst1 land d8_14 (K/K SST, n=1) | +0.331 +- nan | +0.295 |  |
| step | co2x1.2 growth d8-14 / d1-3 | +3.694 | +3.700 |  |
| step | linearity co2x2 / x1.2 per 100 ppm (d8-14; d46-60) | 1.55; nan |  |  |
| step | linearity co2x4 / x1.2 per 100 ppm (d8-14; d46-60) | 1.50; nan |  |  |
| erf | x1p25 ERF (W m-2); fast land T2m (K) | +1.36; +0.469 | +1.33; +0.496 | +1.84; +0.265 |
| erf | x4 ERF (W m-2); fast land T2m (K) | +19.18; +5.074 | +13.87; +6.210 |  |
| erf | F1 (ERF355 1.46-2.18, ERF426 2.47-3.70): n/a | +1.36 | +1.33 | +1.84 |
| erf | 4xCO2 ERF (ClimateBench 6.5-9.0) | +19.18 | +13.87 | +6.30 |
| p4k | t2m_land per K (n=1) [min, max] | +0.814 [+0.814, +0.814] | +0.870 | +1.384 |
| p4k | t2m_ocn per K (n=1) [min, max] | +0.750 [+0.750, +0.750] | +0.770 | +1.014 |
| p4k | land_ocean_ratio per K (n=1) [min, max] | +1.085 [+1.085, +1.085] | +1.130 |  |
| p4k | t2m_glob per K (n=1) [min, max] | +0.769 [+0.769, +0.769] | +0.800 | +1.121 |
| p4k | UT_amp_glob per K (n=1) [min, max] | +1.396 [+1.396, +1.396] | +1.410 | +1.237 |
| p4k | UT_amp_trop per K (n=1) [min, max] | +1.849 [+1.849, +1.849] | +1.910 |  |
| p4k | dT_0 per K (n=1) [min, max] | +0.261 [+0.261, +0.261] | +0.290 | +0.550 |
| p4k | dT0_trop per K (n=1) [min, max] | +0.106 [+0.106, +0.106] | +0.200 |  |
| p4k | dT0_ext per K (n=1) [min, max] | +0.341 [+0.341, +0.341] | +0.340 |  |
| p4k | pr_pct_per_K per K (n=1) [min, max] | +2.486 [+2.486, +2.486] | +2.460 | +3.685 |
| p4k | FLUT per K (n=1) [min, max] | +2.035 [+2.035, +2.035] | +2.160 | +2.460 |
| p4k | toa per K (n=1) [min, max] | +1.338 [+1.338, +1.338] | +1.510 | +1.853 |
| p4k | damping per K (n=1) [min, max] | +1.881 [+1.881, +1.881] | +1.560 | +1.934 |
