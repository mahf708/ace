# Response to El Nino and La Nina SST

Scorer eval/suite_enso.py. All values per K of Nino3.4; prescribed = mean ± standard error over seeds, coupled = regression ± 10-year-block jackknife. Damping and its parts in W m-2, wind stress in 1e-2 N m-2, rain in mm/day.

| quantity per K | prescribed -2 K (4) | prescribed -1 K (4) | prescribed +1 K (4) | prescribed +2 K (4) | E3SM piControl (coupled) | rc3 piControl m5 (coupled) | rc3 piControl m6 (coupled) |
|---|---|---|---|---|---|---|---|
| damping, Nino3.4 | +6.83 ± 0.23 | +9.29 ± 0.60 | +17.77 ± 0.29 | +21.67 ± 0.25 | +3.57 ± 0.40 | +6.52 ± 1.05 | +5.25 ± 1.51 |
| damping, Nino3 | +11.34 ± 0.09 | +12.56 ± 0.44 | +17.38 ± 0.56 | +18.94 ± 0.29 | +10.67 ± 0.29 | +10.72 ± 0.41 | +10.30 ± 0.52 |
| of which latent | +4.86 ± 0.25 | +4.26 ± 0.17 | +6.11 ± 0.18 | +8.50 ± 0.17 | +3.94 ± 0.42 | +5.41 ± 0.34 | +4.87 ± 0.81 |
| of which shortwave | +1.37 ± 0.25 | +4.63 ± 0.51 | +10.88 ± 0.31 | +12.17 ± 0.19 | -1.16 ± 0.53 | +0.23 ± 0.83 | -0.60 ± 0.64 |
| of which longwave | +0.10 ± 0.08 | -0.30 ± 0.12 | -0.49 ± 0.19 | -0.51 ± 0.06 | +0.72 ± 0.15 | +0.47 ± 0.12 | +0.66 ± 0.05 |
| wind stress, Nino4 | -0.85 ± 0.04 | -1.03 ± 0.07 | -1.30 ± 0.06 | -1.28 ± 0.04 | -0.78 ± 0.02 | -0.80 ± 0.03 | -0.81 ± 0.02 |
| rain, Nino3.4 | +1.26 ± 0.03 | +1.70 ± 0.06 | +2.32 ± 0.04 | +2.44 ± 0.05 | +0.91 ± 0.09 | +1.10 ± 0.10 | +0.99 ± 0.06 |
| rain, Nino4 | +2.07 ± 0.04 | +2.36 ± 0.06 | +2.23 ± 0.06 | +2.09 ± 0.03 | +1.66 ± 0.09 | +1.98 ± 0.04 | +1.96 ± 0.09 |
| global T2m | +0.05 ± 0.00 | +0.05 ± 0.01 | +0.08 ± 0.00 | +0.07 ± 0.00 | +0.07 ± 0.00 | +0.05 ± 0.00 | +0.04 ± 0.00 |

## Warm and cold months of the coupled runs

Slopes fitted separately to months above and below normal Nino3.4 (one fit, joined at zero).

| quantity per K | E3SM piControl (coupled): cold / warm / warm - cold | rc3 piControl m5 (coupled): cold / warm / warm - cold | rc3 piControl m6 (coupled): cold / warm / warm - cold |
|---|---|---|---|
| damping, Nino3.4 | +0.95 ± 1.14 / +6.12 ± 0.84 / +5.17 ± 1.78 | +3.48 ± 1.07 / +9.79 ± 2.30 / +6.31 ± 2.98 | +4.11 ± 1.54 / +6.52 ± 1.71 / +2.41 ± 1.07 |
| damping, Nino3 | +9.79 ± 0.69 / +11.53 ± 0.74 / +1.74 ± 1.30 | +10.15 ± 0.40 / +11.35 ± 0.99 / +1.20 ± 1.25 | +10.80 ± 0.48 / +9.74 ± 0.96 / -1.06 ± 1.09 |
| of which latent | +6.01 ± 0.95 / +1.93 ± 0.42 / -4.07 ± 1.32 | +7.81 ± 0.80 / +2.82 ± 1.03 / -4.99 ± 1.62 | +7.80 ± 1.29 / +1.58 ± 0.50 / -6.22 ± 1.22 |
| of which shortwave | -6.74 ± 0.60 / +4.27 ± 1.12 / +11.01 ± 1.59 | -6.22 ± 0.47 / +7.18 ± 1.15 / +13.40 ± 1.37 | -5.58 ± 0.20 / +4.99 ± 1.56 / +10.57 ± 1.69 |
| of which longwave | +2.41 ± 0.29 / -0.94 ± 0.30 / -3.35 ± 0.54 | +1.97 ± 0.21 / -1.15 ± 0.09 / -3.12 ± 0.29 | +1.93 ± 0.22 / -0.75 ± 0.28 / -2.68 ± 0.48 |
| wind stress, Nino4 | -0.76 ± 0.06 / -0.79 ± 0.05 / -0.02 ± 0.11 | -0.75 ± 0.01 / -0.85 ± 0.05 / -0.10 ± 0.05 | -0.74 ± 0.02 / -0.88 ± 0.04 / -0.14 ± 0.05 |
| rain, Nino3.4 | +0.11 ± 0.07 / +1.69 ± 0.14 / +1.58 ± 0.18 | +0.04 ± 0.05 / +2.25 ± 0.09 / +2.21 ± 0.13 | +0.12 ± 0.08 / +1.97 ± 0.19 / +1.85 ± 0.26 |
| rain, Nino4 | +0.60 ± 0.09 / +2.70 ± 0.06 / +2.10 ± 0.14 | +1.06 ± 0.09 / +2.97 ± 0.17 / +1.91 ± 0.21 | +1.11 ± 0.15 / +2.92 ± 0.09 / +1.81 ± 0.22 |
| global T2m | +0.05 ± 0.01 / +0.10 ± 0.01 / +0.05 ± 0.02 | +0.02 ± 0.01 / +0.07 ± 0.01 / +0.05 ± 0.02 | +0.02 ± 0.01 / +0.07 ± 0.01 / +0.05 ± 0.02 |

Nino3.4 SD (K): E3SM piControl (coupled) 1.27, rc3 piControl m5 (coupled) 1.25, rc3 piControl m6 (coupled) 1.17
Mean Nino4 TAUX (1e-2 N m-2, easterly trades): E3SM piControl (coupled) +4.68, rc3 piControl m5 (coupled) +3.86, rc3 piControl m6 (coupled) +3.67
