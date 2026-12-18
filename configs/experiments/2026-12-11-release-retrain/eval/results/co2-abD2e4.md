# CO2-response battery: abD2e4

checkpoint `/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/runs/cpl-cft-B-a3e6-De50-s200/atm-ema4.tar`; scorer eval/co2.py; references eval/ref/co2-reference.md

| test | quantity | this | old ACE (same ckpt) | E3SM |
|---|---|---|---|---|
| aimip | W40 land T2m trend hist (K/dec) | +0.402 |  | +0.412 |
| aimip | W40 global T2m trend hist | +0.278 |  | +0.290 |
| aimip | W40 land trend kept with CO2 held (held/hist) | +0.614 |  |  |
| aimip | W40 CO2-input share of land trend | +0.386 |  |  |
| aimip | W40 land T2m [hist-held] (K/dec, +- SE) | +0.155 +- 0.010 |  |  |
| aimip | W40 glob T2m [hist-held] (K/dec, +- SE) | +0.095 +- 0.004 |  |  |
| aimip | radiative share (RR1 const / hist) [uses old RR1 radiative constant; not measured for this checkpoint] | +0.217 |  |  |
| aimip | shortcut S_X (K/dec), share [WR(ii) >= 0.20: False] [uses old RR1 radiative constant; not measured for this checkpoint] | +0.068 (0.17) |  |  |
| aimip | shortcut S_X' = [hist-held] - 0.087 x ERF355/1.33 (K/dec), share [RR1 scaled by this ckpt's ERF355; not measured] | +0.062 (0.15) |  |  |
| aimip | strat marker T_0: hist cooling / E3SM; held cooling (RIGHT PATHWAY) | 1.03; -0.045 |  | +0.351 |
| aimip | R_fast W35 land (90% CI) | 3.15 [1.91, 8.16] |  | den +0.048 K/dec |
| aimip | tropical A2 = tr(T_2)/tr(T_6), ratio to E3SM | 1.81 (ratio 1.03 [0.98, 1.05]) |  | +1.760 |
| aimip | QBO: U_0 10S-10N monthly SD (m/s) | +1.145 |  | +4.439 |
| aimip | W20 (co2-clock) glob trend hist / held | +0.263 / +0.190 |  | +0.340 |
| aimip | W20 (co2-clock) landfrac trend hist / held | +0.346 / +0.229 |  | +0.452 |
| step | co2x1.2 land day1 (K/100 ppm, n=8) | +0.056 +- 0.006 |  |  |
| step | co2x1.2 land d1_3 (K/100 ppm, n=8) | +0.134 +- 0.011 |  |  |
| step | co2x1.2 land d8_14 (K/100 ppm, n=8) | +0.483 +- 0.063 |  |  |
| step | co2x1.2 land d46_60 (K/100 ppm, n=8) | +0.656 +- 0.196 |  | +0.373 |
| step | co2x2 land day1 (K/100 ppm, n=8) | +0.131 +- 0.004 |  |  |
| step | co2x2 land d1_3 (K/100 ppm, n=8) | +0.242 +- 0.008 |  |  |
| step | co2x2 land d8_14 (K/100 ppm, n=8) | +0.642 +- 0.036 |  |  |
| step | co2x2 land d46_60 (K/100 ppm, n=8) | +0.856 +- 0.044 |  |  |
| step | co2x4 land day1 (K/100 ppm, n=8) | +0.292 +- 0.003 |  |  |
| step | co2x4 land d1_3 (K/100 ppm, n=8) | +0.488 +- 0.003 |  |  |
| step | co2x4 land d8_14 (K/100 ppm, n=8) | +1.057 +- 0.027 |  |  |
| step | co2x4 land d46_60 (K/100 ppm, n=8) | +1.362 +- 0.017 |  |  |
| step | sst1 land day1 (K/K SST, n=8) | +0.025 +- 0.003 |  |  |
| step | sst1 land d1_3 (K/K SST, n=8) | +0.059 +- 0.006 |  |  |
| step | sst1 land d8_14 (K/K SST, n=8) | +0.338 +- 0.020 |  |  |
| step | sst1 land d46_60 (K/K SST, n=8) | +0.559 +- 0.174 |  |  |
| step | co2x1.2 ocean T2m d1_3 (K/100 ppm, n=8) | +0.180 +- 0.003 |  |  |
| step | co2x1.2 ocean T2m d8_14 (K/100 ppm, n=8) | +0.306 +- 0.012 |  |  |
| step | co2x1.2 ocean T2m d46_60 (K/100 ppm, n=8) | +0.344 +- 0.017 |  |  |
| step | sst1 ocean T2m d1_3 (K/K SST, n=8) | +0.323 +- 0.002 |  |  |
| step | sst1 ocean T2m d8_14 (K/K SST, n=8) | +0.586 +- 0.004 |  |  |
| step | sst1 ocean T2m d46_60 (K/K SST, n=8) | +0.696 +- 0.020 |  |  |
| step | sst1 land adjustment fraction d8-14 / d46-60 | +0.604 |  |  |
| step | co2x1.2 growth d8-14 / d1-3 | +3.618 |  |  |
| step | linearity co2x2 / x1.2 per 100 ppm (d8-14; d46-60) | 1.33; 1.30 |  |  |
| step | linearity co2x4 / x1.2 per 100 ppm (d8-14; d46-60) | 2.19; 2.07 |  |  |
| erf | x0p5 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | -2.79 +- 0.00; -1.025 +- 0.060 |  |  |
| erf | x1p25 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +1.43 +- 0.03; +0.480 +- 0.048 |  | +1.84; +0.265 |
| erf | x1p5 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +2.77 +- 0.05; +1.018 +- 0.045 |  | +3.15; +0.435 |
| erf | x2 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +5.59 +- 0.01; +2.084 +- 0.014 |  |  |
| erf | x4 ERF (W m-2); fast land T2m (K) (+- SE, 2 seeds) | +15.94 +- 0.02; +6.131 +- 0.026 |  |  |
| erf | F1 (ERF355 1.46-2.18, ERF426 2.47-3.70): FAIL | +1.43 |  | +1.84 |
| erf | 4xCO2 ERF (ClimateBench 6.5-9.0) | +15.94 |  | +6.30 |
| erf | x1.25: LW share; land/ERF (K per W m-2); marine air | 0.79; 0.336; +0.198 |  | -; 0.144; - |
| erf | x1.5: LW share; land/ERF (K per W m-2); marine air | 0.81; 0.368; +0.391 |  | 0.90; 0.138; +0.053 |
| p4k | t2m_land per K (n=4) [min, max] | +0.832 [+0.811, +0.859] |  | +1.384 |
| p4k | t2m_ocn per K (n=4) [min, max] | +0.726 [+0.724, +0.728] |  | +1.014 |
| p4k | land_ocean_ratio per K (n=4) [min, max] | +1.146 [+1.120, +1.186] |  |  |
| p4k | t2m_glob per K (n=4) [min, max] | +0.762 [+0.754, +0.770] |  | +1.121 |
| p4k | UT_amp_glob per K (n=4) [min, max] | +1.422 [+1.416, +1.427] |  | +1.237 |
| p4k | UT_amp_trop per K (n=4) [min, max] | +1.870 [+1.860, +1.882] |  |  |
| p4k | dT_0 per K (n=4) [min, max] | +0.256 [+0.252, +0.258] |  | +0.550 |
| p4k | dT0_trop per K (n=4) [min, max] | +0.052 [+0.014, +0.093] |  |  |
| p4k | dT0_ext per K (n=4) [min, max] | +0.351 [+0.333, +0.375] |  |  |
| p4k | pr_pct_per_K per K (n=4) [min, max] | +2.788 [+2.716, +2.822] |  | +3.685 |
| p4k | FLUT per K (n=4) [min, max] | +2.264 [+2.248, +2.284] |  | +2.460 |
| p4k | toa per K (n=4) [min, max] | +2.108 [+2.080, +2.136] |  | +1.853 |
| p4k | damping per K (n=4) [min, max] | +2.155 [+2.124, +2.181] |  | +1.934 |
