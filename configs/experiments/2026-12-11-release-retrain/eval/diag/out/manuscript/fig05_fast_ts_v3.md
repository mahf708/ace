# fig05 R_fast with E3SM v3 fixed-SST runs (3 members; histaer 1)

Land T2m trend, K/dec (+- SE, AR1-inflated), minus the piClim-control mean. Members in brackets.

| window | v3 histGHG | v3 histall | v3 histaer | histall - histGHG - histaer (O3, LU, solar, volcanic, ...) |
|---|---|---|---|---|
| 1990-2024 (ACE W35) | +0.060 +- 0.013 [+0.048, +0.079, +0.054] | +0.101 +- 0.015 [+0.096, +0.102, +0.105] | -0.000 +- 0.017 [-0.000] | +0.041 +- 0.026 |
| 1990-2024, volcanic yrs dropped | +0.062 +- 0.014 [+0.062, +0.059, +0.064] | +0.090 +- 0.017 [+0.093, +0.095, +0.082] | +0.007 +- 0.020 [+0.007] | +0.021 +- 0.027 |
| 1970-2024, volcanic yrs dropped | +0.049 +- 0.006 [+0.043, +0.055, +0.049] | +0.057 +- 0.008 [+0.066, +0.054, +0.049] | +0.005 +- 0.011 [+0.005] | +0.003 +- 0.013 |
| 1960-2024, volcanic yrs dropped | +0.051 +- 0.005 [+0.046, +0.054, +0.053] | +0.057 +- 0.006 [+0.061, +0.058, +0.052] | +0.001 +- 0.009 [+0.001] | +0.005 +- 0.010 |

ACE numerators (AIMIP [hist - held] land trend 1990-2024, 2 seeds): arc3 +0.159 +- 0.016, a3e6 +0.167 +- 0.018, abD2e4 +0.151 +- 0.011, abS2e4 +0.151 +- 0.013

R_fast = numerator / denominator (W35 numerator over the denominator in each window):

| atm | / GHG 1990-2024 (ACE W35) | / GHG 1990-2024, volcanic yrs dropped | / ALL 1990-2024 (ACE W35) | / ALL 1990-2024, volcanic yrs dropped | / ALL 1970-2024, volcanic yrs dropped | / ALL 1960-2024, volcanic yrs dropped |
|---|---|---|---|---|---|---|
| arc3 | 2.63 | 2.56 | 1.57 | 1.77 | 2.80 | 2.78 |
| a3e6 | 2.77 | 2.70 | 1.65 | 1.86 | 2.95 | 2.93 |
| abD2e4 | 2.50 | 2.44 | 1.49 | 1.68 | 2.67 | 2.65 |
| abS2e4 | 2.50 | 2.43 | 1.49 | 1.68 | 2.66 | 2.64 |
