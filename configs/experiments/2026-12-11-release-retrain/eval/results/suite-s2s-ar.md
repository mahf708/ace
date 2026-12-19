# Sub-seasonal forecasts: weekly atmospheric river occurrence at five coasts

Scorer eval/suite_s2s_ar.py. 78 starts, 10 members (2011-05: 7), truth ERA5. Brier skill score (BSS) against the observed frequency of the start month; weeks 1 to 6. December rc3 and E3SM S2D are stored results. Thresholds come from rc3's December free runs. The December run is rc3 itself (same checkpoints, starts and seed, old code) with moisture transport computed every 6 h; here it comes from daily means, which gives about 5% less AR area against the same thresholds. Where they differ, use the December numbers.

| region | rc3 BSS | rc3 December BSS | E3SM S2D BSS | rc3 week 1 90% interval |
|---|---|---|---|---|
| US_West_Coast | +0.20 / -0.06 / -0.14 / -0.09 / -0.12 / -0.13 | +0.21 / -0.06 / -0.12 / -0.06 / -0.15 / -0.15 | -0.00 / -0.26 / -0.17 / -0.09 / -0.04 / -0.07 | +0.06 to +0.34 |
| Western_Europe | +0.37 / -0.08 / -0.14 / -0.16 / -0.14 / -0.16 | +0.38 / -0.06 / -0.14 / -0.18 / -0.10 / -0.14 | +0.10 / -0.21 / -0.10 / -0.12 / -0.16 / -0.17 | +0.27 to +0.46 |
| East_Asia | +0.22 / -0.02 / -0.15 / -0.14 / -0.17 / -0.11 | +0.20 / -0.02 / -0.15 / -0.10 / -0.18 / -0.12 | -0.13 / -0.21 / -0.19 / -0.17 / -0.18 / -0.11 | +0.11 to +0.33 |
| Chile | +0.15 / -0.02 / -0.01 / -0.08 / -0.13 / -0.20 | +0.18 / -0.01 / +0.01 / -0.10 / -0.17 / -0.20 | -0.05 / -0.13 / -0.10 / -0.17 / -0.14 / -0.14 | +0.01 to +0.27 |
| NZ_S_Australia | +0.30 / -0.04 / -0.14 / -0.19 / -0.13 / -0.11 | +0.35 / -0.04 / -0.14 / -0.23 / -0.21 / -0.11 | +0.03 / -0.35 / -0.29 / -0.15 / -0.16 / -0.16 | +0.21 to +0.39 |
| all_regions | +0.27 / -0.05 / -0.13 / -0.15 / -0.14 / -0.14 | +0.29 / -0.04 / -0.12 / -0.15 / -0.16 / -0.14 | -0.00 / -0.24 / -0.17 / -0.14 / -0.15 / -0.14 | +0.22 to +0.32 |

ETS, all regions: rc3 +0.37 / +0.14 / +0.06 / +0.04 / +0.05 / +0.05; December rc3 +0.39 / +0.14 / +0.07 / +0.04 / +0.05 / +0.05; E3SM S2D +0.31 / +0.13 / +0.08 / +0.05 / +0.06 / +0.06.
AR area, 20-60 degrees, percent, at day 1/3/6/30/60: rc3 5.4 / 7.6 / 7.7 / 8.4 / 9.2; ERA5 9.0 / 9.3 / 8.9 / 9.2 / 9.2.
Mean moisture transport inside ARs, 20-60 degrees: 506 kg/m/s.
