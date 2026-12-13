# S2D a3e6-orc3 (2026-12-13 09:15)

Set: a3e6-orc3 (78 starts); reference: rc3.
Pipeline: eval/s2d/score_s2d.py (port of the old S2D skill pipeline; eval/README.md S2D).

| quantity | May | Nov |
|---|---|---|
| Nino3.4 ACC L4-9 (in-sample, vs HadISST) | 0.7475 | 0.7729 |
| Nino3.4 ACC L13-24 (in-sample) | 0.3113 | 0.3744 |
| E3SM hindcasts, same metric | 0.8202 | 0.7255 |
| Nino3.4 ACC L4-9 (W4 CV, 1980-2015) | 0.7462 | 0.7694 |
| E3SM, W4 CV | 0.8182 | 0.7211 |

| gate | result | detail |
|---|---|---|
| G1 skill vs rc3 | PASS | L4-9 d +0.018 [-0.034, +0.069]; L13-24 d +0.027 |
| bar3 non-inferiority vs rc3 (May L4-9) | reported | d +0.018, lower90 -0.014, P(d >= -0.02) 0.93; rule d>=-0.02 & lower90>=-0.05: True; rule P>=0.9: True |
| G2 spread/skill | PASS | 0.9156 (May/Nov [0.8117, 1.0194]); per-member pm 0.6413 |
| G3 free-run ENSO | reported | 0.61476470313969 |
| G4 collapse | PASS | 0 members flagged of 78 starts |
| G5 shock (reported) | - | lead-1 bias vs HadISST May 0.5724 / Nov 0.4671 K |

## W4 scorecard (port of fixes_r28/score.py)

```
ACC (CV drift correction, mean monthly ACC) L1-3 / L4-9 / L13-24 (year 2):
  nino34    hadisst          raw  May n=36: a3e6-orc3 0.88/0.746/0.295  rc3 0.87/0.729/0.263  E3SM 0.89/0.818/0.453
  nino34    hadisst          raw  Nov n=36: a3e6-orc3 0.97/0.769/0.370  rc3 0.97/0.786/0.407  E3SM 0.96/0.721/0.458
  pdo       hadisst_pdo      raw  May n=36: a3e6-orc3 0.78/0.677/0.274  rc3 0.74/0.614/0.367  E3SM 0.81/0.734/0.398
  pdo       hadisst_pdo      raw  Nov n=36: a3e6-orc3 0.87/0.668/0.345  rc3 0.86/0.638/0.397  E3SM 0.87/0.769/0.473
  iod       hadisst_iod      raw  May n=36: a3e6-orc3 0.34/0.064/0.108  rc3 0.36/0.141/0.185  E3SM 0.39/0.468/0.209
  iod       hadisst_iod      raw  Nov n=36: a3e6-orc3 0.65/0.156/0.050  rc3 0.63/0.059/0.065  E3SM 0.70/0.193/0.290
  gmt       gmt              detr May n=39: a3e6-orc3 0.67/0.405/0.442  rc3 0.68/0.382/0.342  E3SM 0.76/0.599/0.540
  gmt       gmt              detr Nov n=39: a3e6-orc3 0.71/0.591/0.437  rc3 0.68/0.590/0.321  E3SM 0.72/0.641/0.456
  lmt       lmt              detr May n=39: a3e6-orc3 0.41/0.147/0.262  rc3 0.42/0.143/0.164  E3SM 0.54/0.333/0.283
  lmt       lmt              detr Nov n=39: a3e6-orc3 0.41/0.294/0.192  rc3 0.41/0.314/0.101  E3SM 0.48/0.331/0.231
  gmt       gmt              raw  May n=39: a3e6-orc3 0.90/0.875/0.886  rc3 0.90/0.845/0.861  E3SM 0.92/0.896/0.892
  gmt       gmt              raw  Nov n=39: a3e6-orc3 0.92/0.884/0.894  rc3 0.92/0.870/0.866  E3SM 0.93/0.892/0.885
  lmt       lmt              raw  May n=39: a3e6-orc3 0.80/0.758/0.792  rc3 0.80/0.731/0.738  E3SM 0.84/0.777/0.790
  lmt       lmt              raw  Nov n=39: a3e6-orc3 0.74/0.757/0.796  rc3 0.74/0.722/0.753  E3SM 0.76/0.760/0.783
  nh_extent nsidc_nh_extent  raw  May n=39: a3e6-orc3 0.84/0.804/0.740  rc3 0.85/0.780/0.722  E3SM 0.88/0.874/0.852
  nh_extent nsidc_nh_extent  raw  Nov n=39: a3e6-orc3 0.93/0.828/0.751  rc3 0.92/0.776/0.734  E3SM 0.91/0.821/0.807
  nh_extent nsidc_nh_extent  detr May n=39: a3e6-orc3 0.50/0.105/-0.030  rc3 0.48/0.150/-0.049  E3SM 0.63/0.312/0.115
  nh_extent nsidc_nh_extent  detr Nov n=39: a3e6-orc3 0.57/0.272/-0.083  rc3 0.59/0.219/-0.098  E3SM 0.61/0.254/-0.005
  sh_extent nsidc_sh_extent  raw  May n=39: a3e6-orc3 0.58/0.113/-0.051  rc3 0.57/0.028/-0.020  E3SM 0.62/0.363/0.176
  sh_extent nsidc_sh_extent  raw  Nov n=39: a3e6-orc3 0.43/0.159/-0.038  rc3 0.40/0.193/-0.039  E3SM 0.53/0.483/0.152
  sh_extent nsidc_sh_extent  detr May n=39: a3e6-orc3 0.72/0.274/0.163  rc3 0.70/0.170/0.102  E3SM 0.70/0.474/0.340
  sh_extent nsidc_sh_extent  detr Nov n=39: a3e6-orc3 0.46/0.296/0.166  rc3 0.44/0.312/0.154  E3SM 0.60/0.552/0.315
  sst_spg   hadisst_sst_spg  raw  May n=36: a3e6-orc3 0.72/0.770/0.512  rc3 0.72/0.755/0.386  E3SM 0.79/0.767/0.670
  sst_spg   hadisst_sst_spg  raw  Nov n=36: a3e6-orc3 0.89/0.582/0.500  rc3 0.89/0.541/0.395  E3SM 0.88/0.656/0.664
  t300_glob en4_t300_glob    raw  May n=39: a3e6-orc3 0.90/0.886/0.890  rc3 0.90/0.870/0.878  E3SM 0.88/0.894/0.902
  t300_glob en4_t300_glob    raw  Nov n=39: a3e6-orc3 0.91/0.878/0.886  rc3 0.92/0.877/0.866  E3SM 0.91/0.891/0.908
  t300_spg  en4_t300_spg     raw  May n=39: a3e6-orc3 0.83/0.727/0.226  rc3 0.82/0.671/0.103  E3SM 0.91/0.860/0.748
  t300_spg  en4_t300_spg     raw  Nov n=39: a3e6-orc3 0.78/0.589/0.200  rc3 0.77/0.571/0.124  E3SM 0.84/0.754/0.676
  nino34    nino34_ersst     raw  May n=36: a3e6-orc3 0.88/0.739/0.292  rc3 0.87/0.720/0.251  E3SM 0.89/0.813/0.461
  nino34    nino34_ersst     raw  Nov n=36: a3e6-orc3 0.97/0.766/0.356  rc3 0.97/0.788/0.398  E3SM 0.96/0.702/0.482
  nino34    nino34_oisst     raw  May n=34: a3e6-orc3 0.87/0.765/0.322  rc3 0.85/0.736/0.269  E3SM 0.89/0.844/0.513
  nino34    nino34_oisst     raw  Nov n=35: a3e6-orc3 0.96/0.788/0.365  rc3 0.96/0.801/0.385  E3SM 0.95/0.747/0.527

PAIRED DIFFERENCES (d [95% block bootstrap]) L4-9 | L13-24:
  nino34    raw  May: a3e6-orc3-rc3 +0.017 [-0.025,+0.066] | +0.032; a3e6-orc3-E3SM -0.072 [-0.205,-0.012] | -0.158; rc3-E3SM -0.089 [-0.247,-0.010] | -0.190
  nino34    raw  Nov: a3e6-orc3-rc3 -0.017 [-0.084,+0.032] | -0.037; a3e6-orc3-E3SM +0.048 [-0.021,+0.124] | -0.088; rc3-E3SM +0.065 [+0.010,+0.150] | -0.051
  pdo       raw  May: a3e6-orc3-rc3 +0.063 [+0.018,+0.116] | -0.093; a3e6-orc3-E3SM -0.057 [-0.118,+0.038] | -0.124; rc3-E3SM -0.120 [-0.182,-0.046] | -0.031
  pdo       raw  Nov: a3e6-orc3-rc3 +0.030 [-0.036,+0.083] | -0.052; a3e6-orc3-E3SM -0.101 [-0.179,-0.037] | -0.128; rc3-E3SM -0.130 [-0.228,-0.042] | -0.076
  iod       raw  May: a3e6-orc3-rc3 -0.077 [-0.182,+0.014] | -0.076; a3e6-orc3-E3SM -0.404 [-0.511,-0.239] | -0.101; rc3-E3SM -0.327 [-0.412,-0.154] | -0.025
  iod       raw  Nov: a3e6-orc3-rc3 +0.096 [-0.022,+0.243] | -0.015; a3e6-orc3-E3SM -0.038 [-0.158,+0.099] | -0.240; rc3-E3SM -0.134 [-0.335,+0.069] | -0.225
  gmt       detr May: a3e6-orc3-rc3 +0.023 [-0.038,+0.071] | +0.100; a3e6-orc3-E3SM -0.193 [-0.493,+0.089] | -0.098; rc3-E3SM -0.216 [-0.549,+0.084] | -0.198
  gmt       detr Nov: a3e6-orc3-rc3 +0.001 [-0.053,+0.062] | +0.116; a3e6-orc3-E3SM -0.049 [-0.263,+0.141] | -0.019; rc3-E3SM -0.050 [-0.265,+0.124] | -0.135
  lmt       detr May: a3e6-orc3-rc3 +0.005 [-0.097,+0.110] | +0.098; a3e6-orc3-E3SM -0.185 [-0.420,+0.123] | -0.021; rc3-E3SM -0.190 [-0.471,+0.135] | -0.119
  lmt       detr Nov: a3e6-orc3-rc3 -0.021 [-0.089,+0.064] | +0.091; a3e6-orc3-E3SM -0.038 [-0.289,+0.206] | -0.039; rc3-E3SM -0.017 [-0.231,+0.173] | -0.130
  gmt       raw  May: a3e6-orc3-rc3 +0.030 [+0.002,+0.116] | +0.025; a3e6-orc3-E3SM -0.021 [-0.185,+0.064] | -0.006; rc3-E3SM -0.051 [-0.300,+0.034] | -0.031
  gmt       raw  Nov: a3e6-orc3-rc3 +0.014 [-0.003,+0.060] | +0.027; a3e6-orc3-E3SM -0.009 [-0.104,+0.072] | +0.009; rc3-E3SM -0.023 [-0.145,+0.052] | -0.019
  lmt       raw  May: a3e6-orc3-rc3 +0.027 [-0.005,+0.103] | +0.054; a3e6-orc3-E3SM -0.019 [-0.122,+0.069] | +0.002; rc3-E3SM -0.046 [-0.211,+0.044] | -0.052
  lmt       raw  Nov: a3e6-orc3-rc3 +0.034 [+0.008,+0.086] | +0.043; a3e6-orc3-E3SM -0.004 [-0.111,+0.125] | +0.013; rc3-E3SM -0.038 [-0.160,+0.074] | -0.030
  nh_extent raw  May: a3e6-orc3-rc3 +0.024 [-0.022,+0.119] | +0.018; a3e6-orc3-E3SM -0.070 [-0.165,-0.016] | -0.112; rc3-E3SM -0.094 [-0.264,-0.006] | -0.130
  nh_extent raw  Nov: a3e6-orc3-rc3 +0.052 [+0.020,+0.145] | +0.016; a3e6-orc3-E3SM +0.007 [-0.064,+0.077] | -0.057; rc3-E3SM -0.045 [-0.152,+0.005] | -0.073
  nh_extent detr May: a3e6-orc3-rc3 -0.045 [-0.158,+0.055] | +0.018; a3e6-orc3-E3SM -0.207 [-0.394,+0.007] | -0.145; rc3-E3SM -0.163 [-0.345,+0.083] | -0.163
  nh_extent detr Nov: a3e6-orc3-rc3 +0.053 [-0.074,+0.185] | +0.014; a3e6-orc3-E3SM +0.018 [-0.156,+0.204] | -0.078; rc3-E3SM -0.035 [-0.155,+0.122] | -0.092
  sh_extent raw  May: a3e6-orc3-rc3 +0.086 [-0.045,+0.224] | -0.031; a3e6-orc3-E3SM -0.250 [-0.416,-0.052] | -0.227; rc3-E3SM -0.336 [-0.493,-0.081] | -0.196
  sh_extent raw  Nov: a3e6-orc3-rc3 -0.034 [-0.122,+0.001] | +0.001; a3e6-orc3-E3SM -0.324 [-0.584,-0.066] | -0.190; rc3-E3SM -0.290 [-0.518,+0.012] | -0.191
  sh_extent detr May: a3e6-orc3-rc3 +0.104 [-0.057,+0.244] | +0.060; a3e6-orc3-E3SM -0.200 [-0.320,+0.055] | -0.177; rc3-E3SM -0.304 [-0.426,-0.001] | -0.237
  sh_extent detr Nov: a3e6-orc3-rc3 -0.016 [-0.110,+0.026] | +0.011; a3e6-orc3-E3SM -0.257 [-0.428,-0.022] | -0.149; rc3-E3SM -0.241 [-0.411,+0.045] | -0.161

SPREAD/ERROR (sqrt((M+1)/M) spread / RMSE, CV anomalies; median leads 3-12 | 13-24; 1 = calibrated):
  nino34    May: a3e6-orc3 0.79|0.93  rc3 0.78|0.92  E3SM 1.01|0.99
  nino34    Nov: a3e6-orc3 0.99|0.99  rc3 0.96|1.08  E3SM 1.24|0.97
  pdo       May: a3e6-orc3 0.99|0.90  rc3 0.98|0.97  E3SM 1.12|0.98
  pdo       Nov: a3e6-orc3 0.92|0.93  rc3 0.90|1.00  E3SM 1.15|1.07
  iod       May: a3e6-orc3 1.03|1.33  rc3 0.94|1.38  E3SM 1.18|1.35
  iod       Nov: a3e6-orc3 1.11|1.15  rc3 1.04|1.23  E3SM 1.27|1.34
  gmt       May: a3e6-orc3 0.55|0.60  rc3 0.55|0.64  E3SM 0.93|1.11
  gmt       Nov: a3e6-orc3 0.52|0.60  rc3 0.56|0.62  E3SM 0.85|1.05
  lmt       May: a3e6-orc3 0.72|0.73  rc3 0.69|0.71  E3SM 0.92|0.95
  lmt       Nov: a3e6-orc3 0.70|0.71  rc3 0.68|0.68  E3SM 0.87|0.97
  nh_extent May: a3e6-orc3 0.51|0.54  rc3 0.53|0.55  E3SM 0.85|0.93
  nh_extent Nov: a3e6-orc3 0.60|0.54  rc3 0.60|0.56  E3SM 0.65|0.77
  sh_extent May: a3e6-orc3 0.51|0.50  rc3 0.57|0.53  E3SM 0.91|0.98
  sh_extent Nov: a3e6-orc3 0.49|0.52  rc3 0.50|0.57  E3SM 0.78|0.94
  t300_glob May: a3e6-orc3 0.09|0.15  rc3 0.10|0.18  E3SM 0.20|0.27
  t300_glob Nov: a3e6-orc3 0.08|0.14  rc3 0.08|0.14  E3SM 0.15|0.27

SHOCK (lead-L ens-mean Nino3.4 minus model frame, K):
  a3e6-orc3    May L1 +0.975 L6 +1.065 L12 +0.354 L24 -0.359
  a3e6-orc3    Nov L1 +1.237 L6 +0.051 L12 -0.213 L24 -0.133
  rc3          May L1 +0.941 L6 +1.097 L12 +0.137 L24 -0.890
  rc3          Nov L1 +1.213 L6 +0.056 L12 -0.592 L24 -0.446
  E3SM         May L1 +0.461 L6 -2.448 L12 -1.528 L24 -0.660
  E3SM         Nov L1 +0.574 L6 -1.216 L12 -2.578 L24 -0.552
```
