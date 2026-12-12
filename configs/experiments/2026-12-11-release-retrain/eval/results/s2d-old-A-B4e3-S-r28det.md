# S2D old:A-B4e3-S-r28det (2026-12-12 12:45)

Set: old:A-B4e3-S-r28det (78 starts); reference: old:A-B4e3-S.
Pipeline: eval/s2d/score_s2d.py (port of the old S2D skill pipeline; eval/README.md S2D).

| quantity | May | Nov |
|---|---|---|
| Nino3.4 ACC L4-9 (in-sample, vs HadISST) | 0.7392 | 0.7762 |
| Nino3.4 ACC L13-24 (in-sample) | 0.2893 | 0.4153 |
| E3SM hindcasts, same metric | 0.8202 | 0.7255 |
| Nino3.4 ACC L4-9 (W4 CV, 1980-2015) | 0.7395 | 0.778 |
| E3SM, W4 CV | 0.8182 | 0.7211 |

| gate | result | detail |
|---|---|---|
| G1 skill vs old:A-B4e3-S | PASS | L4-9 d -0.010 [-0.049, +0.020]; L13-24 d -0.089 |
| G2 spread/skill | PASS | 0.9268 (May/Nov [0.8012, 1.0525]); per-member pm 0.6535 |
| G3 free-run ENSO | not available (needs free runs: eval/results/<system>.json from eval/score.py) | None |
| G5 shock (reported) | - | lead-1 bias vs HadISST May 0.5422 / Nov 0.4451 K |

## W4 scorecard (port of fixes_r28/score.py)

```
ACC (CV drift correction, mean monthly ACC) L1-3 / L4-9 / L13-24 (year 2):
  nino34    hadisst          raw  May n=36: old-A-B4e3-S-r28det 0.87/0.739/0.272  old-A-B4e3-S 0.87/0.749/0.360  E3SM 0.89/0.818/0.453
  nino34    hadisst          raw  Nov n=36: old-A-B4e3-S-r28det 0.97/0.778/0.408  old-A-B4e3-S 0.97/0.775/0.419  E3SM 0.96/0.721/0.458
  pdo       hadisst_pdo      raw  May n=36: old-A-B4e3-S-r28det 0.76/0.709/0.379  old-A-B4e3-S 0.77/0.676/0.497  E3SM 0.81/0.734/0.398
  pdo       hadisst_pdo      raw  Nov n=36: old-A-B4e3-S-r28det 0.85/0.653/0.345  old-A-B4e3-S 0.86/0.665/0.479  E3SM 0.87/0.769/0.473
  iod       hadisst_iod      raw  May n=36: old-A-B4e3-S-r28det 0.30/0.041/0.072  old-A-B4e3-S 0.30/0.171/0.001  E3SM 0.39/0.468/0.209
  iod       hadisst_iod      raw  Nov n=36: old-A-B4e3-S-r28det 0.69/0.128/0.134  old-A-B4e3-S 0.67/0.157/0.035  E3SM 0.70/0.193/0.290
  gmt       gmt              detr May n=39: old-A-B4e3-S-r28det 0.67/0.364/0.307  old-A-B4e3-S 0.66/0.395/0.350  E3SM 0.76/0.599/0.540
  gmt       gmt              detr Nov n=39: old-A-B4e3-S-r28det 0.70/0.569/0.355  old-A-B4e3-S 0.67/0.554/0.350  E3SM 0.72/0.641/0.456
  lmt       lmt              detr May n=39: old-A-B4e3-S-r28det 0.40/0.123/0.107  old-A-B4e3-S 0.36/0.137/0.162  E3SM 0.54/0.333/0.283
  lmt       lmt              detr Nov n=39: old-A-B4e3-S-r28det 0.41/0.285/0.164  old-A-B4e3-S 0.39/0.246/0.046  E3SM 0.48/0.331/0.231
  gmt       gmt              raw  May n=39: old-A-B4e3-S-r28det 0.90/0.837/0.852  old-A-B4e3-S 0.90/0.847/0.855  E3SM 0.92/0.896/0.892
  gmt       gmt              raw  Nov n=39: old-A-B4e3-S-r28det 0.92/0.866/0.877  old-A-B4e3-S 0.92/0.861/0.876  E3SM 0.93/0.892/0.885
  lmt       lmt              raw  May n=39: old-A-B4e3-S-r28det 0.79/0.709/0.729  old-A-B4e3-S 0.79/0.733/0.731  E3SM 0.84/0.777/0.790
  lmt       lmt              raw  Nov n=39: old-A-B4e3-S-r28det 0.74/0.735/0.771  old-A-B4e3-S 0.74/0.711/0.750  E3SM 0.76/0.760/0.783
  nh_extent nsidc_nh_extent  raw  May n=39: old-A-B4e3-S-r28det 0.85/0.791/0.680  old-A-B4e3-S 0.85/0.803/0.732  E3SM 0.88/0.874/0.852
  nh_extent nsidc_nh_extent  raw  Nov n=39: old-A-B4e3-S-r28det 0.92/0.802/0.734  old-A-B4e3-S 0.93/0.770/0.749  E3SM 0.91/0.821/0.807
  nh_extent nsidc_nh_extent  detr May n=39: old-A-B4e3-S-r28det 0.50/0.102/-0.122  old-A-B4e3-S 0.52/0.166/-0.046  E3SM 0.63/0.312/0.115
  nh_extent nsidc_nh_extent  detr Nov n=39: old-A-B4e3-S-r28det 0.58/0.234/-0.086  old-A-B4e3-S 0.59/0.199/-0.094  E3SM 0.61/0.254/-0.005
  sh_extent nsidc_sh_extent  raw  May n=39: old-A-B4e3-S-r28det 0.58/0.082/-0.104  old-A-B4e3-S 0.59/0.137/0.020  E3SM 0.62/0.363/0.176
  sh_extent nsidc_sh_extent  raw  Nov n=39: old-A-B4e3-S-r28det 0.43/0.257/-0.069  old-A-B4e3-S 0.42/0.093/-0.020  E3SM 0.53/0.483/0.152
  sh_extent nsidc_sh_extent  detr May n=39: old-A-B4e3-S-r28det 0.72/0.212/0.007  old-A-B4e3-S 0.72/0.279/0.167  E3SM 0.70/0.474/0.340
  sh_extent nsidc_sh_extent  detr Nov n=39: old-A-B4e3-S-r28det 0.47/0.384/0.111  old-A-B4e3-S 0.46/0.212/0.194  E3SM 0.60/0.552/0.315
  sst_spg   hadisst_sst_spg  raw  May n=36: old-A-B4e3-S-r28det 0.73/0.751/0.404  old-A-B4e3-S 0.74/0.748/0.474  E3SM 0.79/0.767/0.670
  sst_spg   hadisst_sst_spg  raw  Nov n=36: old-A-B4e3-S-r28det 0.88/0.475/0.489  old-A-B4e3-S 0.90/0.586/0.498  E3SM 0.88/0.656/0.664
  t300_glob en4_t300_glob    raw  May n=39: old-A-B4e3-S-r28det 0.90/0.875/0.872  old-A-B4e3-S 0.90/0.866/0.874  E3SM 0.88/0.894/0.902
  t300_glob en4_t300_glob    raw  Nov n=39: old-A-B4e3-S-r28det 0.92/0.877/0.872  old-A-B4e3-S 0.91/0.872/0.869  E3SM 0.91/0.891/0.908
  t300_spg  en4_t300_spg     raw  May n=39: old-A-B4e3-S-r28det 0.83/0.660/-0.024  old-A-B4e3-S 0.82/0.698/0.081  E3SM 0.91/0.860/0.748
  t300_spg  en4_t300_spg     raw  Nov n=39: old-A-B4e3-S-r28det 0.76/0.512/0.216  old-A-B4e3-S 0.77/0.544/0.147  E3SM 0.84/0.754/0.676
  nino34    nino34_ersst     raw  May n=36: old-A-B4e3-S-r28det 0.87/0.730/0.258  old-A-B4e3-S 0.87/0.744/0.338  E3SM 0.89/0.813/0.461
  nino34    nino34_ersst     raw  Nov n=36: old-A-B4e3-S-r28det 0.97/0.773/0.387  old-A-B4e3-S 0.97/0.772/0.395  E3SM 0.96/0.702/0.482
  nino34    nino34_oisst     raw  May n=34: old-A-B4e3-S-r28det 0.85/0.754/0.262  old-A-B4e3-S 0.86/0.767/0.317  E3SM 0.89/0.844/0.513
  nino34    nino34_oisst     raw  Nov n=35: old-A-B4e3-S-r28det 0.96/0.784/0.384  old-A-B4e3-S 0.96/0.789/0.406  E3SM 0.95/0.747/0.527

PAIRED DIFFERENCES (d [95% block bootstrap]) L4-9 | L13-24:
  nino34    raw  May: old-A-B4e3-S-r28det-old-A-B4e3-S -0.009 [-0.063,+0.020] | -0.089; old-A-B4e3-S-r28det-E3SM -0.079 [-0.207,-0.009] | -0.182; old-A-B4e3-S-E3SM -0.069 [-0.183,+0.004] | -0.093
  nino34    raw  Nov: old-A-B4e3-S-r28det-old-A-B4e3-S +0.003 [-0.029,+0.028] | -0.011; old-A-B4e3-S-r28det-E3SM +0.057 [-0.020,+0.144] | -0.050; old-A-B4e3-S-E3SM +0.054 [-0.010,+0.139] | -0.039
  pdo       raw  May: old-A-B4e3-S-r28det-old-A-B4e3-S +0.033 [-0.020,+0.085] | -0.118; old-A-B4e3-S-r28det-E3SM -0.026 [-0.091,+0.084] | -0.018; old-A-B4e3-S-E3SM -0.058 [-0.110,+0.028] | +0.099
  pdo       raw  Nov: old-A-B4e3-S-r28det-old-A-B4e3-S -0.012 [-0.070,+0.080] | -0.133; old-A-B4e3-S-r28det-E3SM -0.116 [-0.214,-0.028] | -0.127; old-A-B4e3-S-E3SM -0.103 [-0.210,-0.030] | +0.006
  iod       raw  May: old-A-B4e3-S-r28det-old-A-B4e3-S -0.130 [-0.188,-0.030] | +0.070; old-A-B4e3-S-r28det-E3SM -0.428 [-0.518,-0.250] | -0.138; old-A-B4e3-S-E3SM -0.297 [-0.377,-0.175] | -0.208
  iod       raw  Nov: old-A-B4e3-S-r28det-old-A-B4e3-S -0.029 [-0.102,+0.033] | +0.099; old-A-B4e3-S-r28det-E3SM -0.065 [-0.260,+0.125] | -0.156; old-A-B4e3-S-E3SM -0.037 [-0.229,+0.172] | -0.255
  gmt       detr May: old-A-B4e3-S-r28det-old-A-B4e3-S -0.031 [-0.110,+0.030] | -0.043; old-A-B4e3-S-r28det-E3SM -0.234 [-0.523,+0.041] | -0.234; old-A-B4e3-S-E3SM -0.204 [-0.471,+0.065] | -0.191
  gmt       detr Nov: old-A-B4e3-S-r28det-old-A-B4e3-S +0.015 [-0.034,+0.083] | +0.005; old-A-B4e3-S-r28det-E3SM -0.071 [-0.343,+0.136] | -0.101; old-A-B4e3-S-E3SM -0.086 [-0.360,+0.123] | -0.107
  lmt       detr May: old-A-B4e3-S-r28det-old-A-B4e3-S -0.014 [-0.123,+0.088] | -0.055; old-A-B4e3-S-r28det-E3SM -0.210 [-0.422,+0.047] | -0.176; old-A-B4e3-S-E3SM -0.196 [-0.376,+0.041] | -0.121
  lmt       detr Nov: old-A-B4e3-S-r28det-old-A-B4e3-S +0.039 [-0.032,+0.110] | +0.118; old-A-B4e3-S-r28det-E3SM -0.046 [-0.328,+0.177] | -0.067; old-A-B4e3-S-E3SM -0.086 [-0.391,+0.165] | -0.185
  gmt       raw  May: old-A-B4e3-S-r28det-old-A-B4e3-S -0.010 [-0.051,+0.012] | -0.004; old-A-B4e3-S-r28det-E3SM -0.058 [-0.286,+0.014] | -0.040; old-A-B4e3-S-E3SM -0.049 [-0.260,+0.026] | -0.036
  gmt       raw  Nov: old-A-B4e3-S-r28det-old-A-B4e3-S +0.005 [-0.022,+0.034] | +0.001; old-A-B4e3-S-r28det-E3SM -0.026 [-0.182,+0.058] | -0.008; old-A-B4e3-S-E3SM -0.031 [-0.185,+0.050] | -0.009
  lmt       raw  May: old-A-B4e3-S-r28det-old-A-B4e3-S -0.024 [-0.111,+0.008] | -0.001; old-A-B4e3-S-r28det-E3SM -0.068 [-0.251,-0.001] | -0.061; old-A-B4e3-S-E3SM -0.044 [-0.167,+0.015] | -0.059
  lmt       raw  Nov: old-A-B4e3-S-r28det-old-A-B4e3-S +0.024 [-0.019,+0.068] | +0.021; old-A-B4e3-S-r28det-E3SM -0.026 [-0.173,+0.077] | -0.012; old-A-B4e3-S-E3SM -0.050 [-0.210,+0.065] | -0.033
  nh_extent raw  May: old-A-B4e3-S-r28det-old-A-B4e3-S -0.012 [-0.076,+0.023] | -0.052; old-A-B4e3-S-r28det-E3SM -0.084 [-0.237,-0.028] | -0.172; old-A-B4e3-S-E3SM -0.072 [-0.216,-0.004] | -0.120
  nh_extent raw  Nov: old-A-B4e3-S-r28det-old-A-B4e3-S +0.032 [+0.005,+0.115] | -0.015; old-A-B4e3-S-r28det-E3SM -0.019 [-0.113,+0.024] | -0.073; old-A-B4e3-S-E3SM -0.051 [-0.174,-0.006] | -0.058
  nh_extent detr May: old-A-B4e3-S-r28det-old-A-B4e3-S -0.063 [-0.159,+0.054] | -0.076; old-A-B4e3-S-r28det-E3SM -0.210 [-0.374,+0.023] | -0.237; old-A-B4e3-S-E3SM -0.147 [-0.363,+0.083] | -0.161
  nh_extent detr Nov: old-A-B4e3-S-r28det-old-A-B4e3-S +0.035 [-0.049,+0.128] | +0.008; old-A-B4e3-S-r28det-E3SM -0.020 [-0.122,+0.118] | -0.081; old-A-B4e3-S-E3SM -0.055 [-0.145,+0.055] | -0.089
  sh_extent raw  May: old-A-B4e3-S-r28det-old-A-B4e3-S -0.055 [-0.124,+0.067] | -0.125; old-A-B4e3-S-r28det-E3SM -0.281 [-0.423,-0.007] | -0.280; old-A-B4e3-S-E3SM -0.226 [-0.349,-0.025] | -0.156
  sh_extent raw  Nov: old-A-B4e3-S-r28det-old-A-B4e3-S +0.164 [+0.086,+0.240] | -0.048; old-A-B4e3-S-r28det-E3SM -0.226 [-0.430,+0.023] | -0.221; old-A-B4e3-S-E3SM -0.390 [-0.611,-0.122] | -0.172
  sh_extent detr May: old-A-B4e3-S-r28det-old-A-B4e3-S -0.067 [-0.114,+0.087] | -0.160; old-A-B4e3-S-r28det-E3SM -0.261 [-0.369,+0.066] | -0.333; old-A-B4e3-S-E3SM -0.195 [-0.294,+0.029] | -0.173
  sh_extent detr Nov: old-A-B4e3-S-r28det-old-A-B4e3-S +0.171 [+0.066,+0.233] | -0.083; old-A-B4e3-S-r28det-E3SM -0.169 [-0.357,+0.025] | -0.204; old-A-B4e3-S-E3SM -0.340 [-0.524,-0.103] | -0.121

SPREAD/ERROR (sqrt((M+1)/M) spread / RMSE, CV anomalies; median leads 3-12 | 13-24; 1 = calibrated):
  nino34    May: old-A-B4e3-S-r28det 0.78|0.93  old-A-B4e3-S 0.83|1.05  E3SM 1.01|0.99
  nino34    Nov: old-A-B4e3-S-r28det 1.03|1.13  old-A-B4e3-S 1.05|1.13  E3SM 1.24|0.97
  pdo       May: old-A-B4e3-S-r28det 1.07|0.98  old-A-B4e3-S 0.98|1.05  E3SM 1.12|0.98
  pdo       Nov: old-A-B4e3-S-r28det 0.95|0.96  old-A-B4e3-S 0.97|1.03  E3SM 1.15|1.07
  iod       May: old-A-B4e3-S-r28det 0.97|1.27  old-A-B4e3-S 0.97|1.24  E3SM 1.18|1.35
  iod       Nov: old-A-B4e3-S-r28det 1.04|1.23  old-A-B4e3-S 1.11|1.26  E3SM 1.27|1.34
  gmt       May: old-A-B4e3-S-r28det 0.58|0.64  old-A-B4e3-S 0.60|0.62  E3SM 0.93|1.11
  gmt       Nov: old-A-B4e3-S-r28det 0.58|0.68  old-A-B4e3-S 0.57|0.64  E3SM 0.85|1.05
  lmt       May: old-A-B4e3-S-r28det 0.73|0.71  old-A-B4e3-S 0.75|0.72  E3SM 0.92|0.95
  lmt       Nov: old-A-B4e3-S-r28det 0.72|0.75  old-A-B4e3-S 0.69|0.73  E3SM 0.87|0.97
  nh_extent May: old-A-B4e3-S-r28det 0.50|0.55  old-A-B4e3-S 0.49|0.55  E3SM 0.85|0.93
  nh_extent Nov: old-A-B4e3-S-r28det 0.59|0.61  old-A-B4e3-S 0.59|0.58  E3SM 0.65|0.77
  sh_extent May: old-A-B4e3-S-r28det 0.57|0.55  old-A-B4e3-S 0.59|0.49  E3SM 0.91|0.98
  sh_extent Nov: old-A-B4e3-S-r28det 0.52|0.55  old-A-B4e3-S 0.48|0.57  E3SM 0.78|0.94
  t300_glob May: old-A-B4e3-S-r28det 0.10|0.17  old-A-B4e3-S 0.10|0.17  E3SM 0.20|0.27
  t300_glob Nov: old-A-B4e3-S-r28det 0.08|0.14  old-A-B4e3-S 0.08|0.14  E3SM 0.15|0.27

SHOCK (lead-L ens-mean Nino3.4 minus model frame, K):
  old-A-B4e3-S-r28det May L1 +0.942 L6 +1.153 L12 +0.203 L24 -0.838
  old-A-B4e3-S-r28det Nov L1 +1.213 L6 +0.016 L12 -0.633 L24 -0.459
  old-A-B4e3-S May L1 +0.942 L6 +1.040 L12 +0.100 L24 -0.858
  old-A-B4e3-S Nov L1 +1.213 L6 +0.036 L12 -0.696 L24 -0.371
  E3SM         May L1 +0.461 L6 -2.448 L12 -1.528 L24 -0.660
  E3SM         Nov L1 +0.574 L6 -1.216 L12 -2.578 L24 -0.552
```
