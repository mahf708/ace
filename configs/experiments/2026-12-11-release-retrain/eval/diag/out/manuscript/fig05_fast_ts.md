# fig05 R_fast: underlying time series and the E3SM denominator

Land T2m OLS trends (K/dec, +- SE with AR1 inflation). W35 = 1990-2024, W25 = 1990-2014 (E3SM-2-0 runs end 2014).

| series | W35 | W25 | members / seeds |
|---|---|---|---|
| E3SM v3 piClim-histGHG (1 member) | +0.048 +- 0.021 | +0.036 +- 0.037 |  |
| E3SM-2-0 piClim-histall (3 members) | - | +0.112 +- 0.028 | +0.136, +0.126, +0.075 |
| E3SM-2-0 piClim-histaer (3 members) | - | +0.024 +- 0.017 | +0.085, -0.022, +0.009 |
| E3SM-2-0 histall - histaer (non-aerosol) (3 members) | - | +0.088 +- 0.032 | +0.051, +0.148, +0.066 |
| ACE arc3 [hist - held] (2 seeds) | +0.159 +- 0.016 | +0.139 +- 0.026 | +0.159, +0.158 |
| ACE a3e6 [hist - held] (2 seeds) | +0.167 +- 0.018 | +0.142 +- 0.032 | +0.156, +0.178 |
| ACE abD2e4 [hist - held] (2 seeds) | +0.151 +- 0.011 | +0.126 +- 0.019 | +0.150, +0.152 |
| ACE abS2e4 [hist - held] (2 seeds) | +0.151 +- 0.013 | +0.114 +- 0.018 | +0.166, +0.135 |
| E3SM 0101 coupled land T2m (truth, total) | +0.440 +- 0.051 | +0.495 +- 0.072 |  |

Control trend noise (sd of OLS trends over all windows of that length; overlapping windows):
- v3 control 35-yr: sd 0.014 K/dec, n = 16
- v3 control 25-yr: sd 0.037 K/dec, n = 26
- E3SM-2-0 control 25-yr: sd 0.026 K/dec, n = 26

R_fast alternatives (ACE [hist-held] trend / E3SM fast trend):

| atm | / v3 histGHG W35 (as published) | / v3 histGHG W25 | / E3SM-2-0 histall W25 | / E3SM-2-0 histall-histaer W25 |
|---|---|---|---|---|
| arc3 | 3.31 | 3.86 | 1.24 | 1.58 |
| a3e6 | 3.48 | 3.93 | 1.26 | 1.60 |
| abD2e4 | 3.15 | 3.50 | 1.12 | 1.43 |
| abS2e4 | 3.14 | 3.16 | 1.02 | 1.29 |

Denominator robustness (land T2m trend, K/dec +- SE; E3SM-2-0 = 3-member means):

| window | E3SM-2-0 histall | E3SM-2-0 histaer | E3SM-2-0 histall - histaer | E3SM v3 histGHG |
|---|---|---|---|---|
| 1990-2014 | +0.112 +- 0.028 | +0.024 +- 0.017 | +0.088 +- 0.032 | +0.036 +- 0.037 |
| 1990-2014, 1991-1995 dropped | +0.074 +- 0.035 | +0.019 +- 0.024 | +0.055 +- 0.043 | +0.064 +- 0.049 |
| 1996-2014 | +0.102 +- 0.039 | +0.022 +- 0.029 | +0.080 +- 0.056 | +0.032 +- 0.057 |
| 1970-2014 | +0.068 +- 0.012 | +0.018 +- 0.007 | +0.051 +- 0.014 | +0.040 +- 0.014 |
| 1960-2014, volcanic years dropped | +0.066 +- 0.007 | +0.014 +- 0.006 | +0.052 +- 0.010 | +0.043 +- 0.011 |
| 1960-2024 (v3 only) | - | - | - | +0.049 +- 0.008 |
