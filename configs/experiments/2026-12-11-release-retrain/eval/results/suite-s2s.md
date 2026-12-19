# Sub-seasonal forecasts: MJO (RMM) and Southern Hemisphere storm-track (BAM) index

Scorer eval/suite_s2s.py. 78 starts (1 May, 1 Nov 1980-2018), 10 members (2011-05: 7), ensemble mean against observations (NOAA OLR, ERA5). Horizon = days with correlation >= 0.5 [90% bootstrap over starts]. The December run used the same checkpoints, starts and seed with the old code: it is a reproduction check, not another model.

| system | RMM horizon (days) | RMM correlation at day 1/5/10/15/20/25/30 | RMM RMSE at day 10/20 | spread at day 10/20 | BAM horizon (days) |
|---|---|---|---|---|---|
| rc3 | 26 [23, 30] | 0.95 / 0.92 / 0.83 / 0.79 / 0.66 / 0.55 / 0.40 | 0.88 / 1.18 | 0.37 / 0.73 | 7 [6, 9] |
| rc3, December run (stored) | 26 [23, 29] | 0.95 / 0.92 / 0.83 / 0.79 / 0.66 / 0.55 / 0.40 | 0.88 / 1.18 | 0.37 / 0.73 | 7 |
| E3SM S2D (stored) | 26 [24, 32] | 0.98 / 0.94 / 0.86 / 0.76 / 0.68 / 0.56 / 0.46 | 0.83 / 1.35 | 0.19 / 0.67 | 7 |

rc3 by start month: RMM horizon May 24 [22, 27], Nov 30 [22, 33] days.
rc3 90% interval of the RMM correlation at day 15: 0.74 to 0.83.
Mean RMM amplitude of single members at day 1/10/20/30: 1.10/1.21/1.19/1.15; observed 1.34/1.47/1.38/1.20.
Known answer: rebuilt observed RMM matches the stored one to 1.6e-08.
