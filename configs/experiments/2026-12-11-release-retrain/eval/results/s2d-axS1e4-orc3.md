# S2D axS1e4-orc3 (2026-12-18 00:46)

Set: axS1e4-orc3 (78 starts); reference: rc3.
Pipeline: eval/s2d/score_s2d.py (port of the old S2D skill pipeline; eval/README.md S2D).

| quantity | May | Nov |
|---|---|---|
| Nino3.4 ACC L4-9 (in-sample, vs HadISST) | 0.7453 | 0.7644 |
| Nino3.4 ACC L13-24 (in-sample) | 0.3326 | 0.4163 |
| E3SM hindcasts, same metric | 0.8202 | 0.7255 |
| Nino3.4 ACC L4-9 (W4 CV, 1980-2015) | 0.743 | 0.761 |
| E3SM, W4 CV | 0.8182 | 0.7211 |

| gate | result | detail |
|---|---|---|
| G1 skill vs rc3 | PASS | L4-9 d +0.016 [-0.018, +0.056]; L13-24 d +0.048 |
| bar3 non-inferiority vs rc3 (May L4-9) | reported | d +0.016, lower90 -0.006, P(d >= -0.02) 0.98; rule d>=-0.02 & lower90>=-0.05: True; rule P>=0.9: True |
| G2 spread/skill | PASS | 0.8742 (May/Nov [0.7997, 0.9487]); per-member pm 0.6535 |
| G3 free-run ENSO | reported | 0.7620292535715786 |
| G4 collapse | PASS | 0 members flagged of 78 starts |
| G5 shock (reported) | - | lead-1 bias vs HadISST May 0.558 / Nov 0.4786 K |

## W4 scorecard (port of fixes_r28/score.py)

```
ACC (CV drift correction, mean monthly ACC) L1-3 / L4-9 / L13-24 (year 2):
  nino34    hadisst          raw  May n=36: axS1e4-orc3 0.87/0.743/0.315  rc3 0.87/0.729/0.263  E3SM 0.89/0.818/0.453
  nino34    hadisst          raw  Nov n=36: axS1e4-orc3 0.97/0.761/0.404  rc3 0.97/0.786/0.407  E3SM 0.96/0.721/0.458
  pdo       hadisst_pdo      raw  May n=36: axS1e4-orc3 0.76/0.638/0.468  rc3 0.74/0.614/0.367  E3SM 0.81/0.734/0.398
  pdo       hadisst_pdo      raw  Nov n=36: axS1e4-orc3 0.87/0.686/0.210  rc3 0.86/0.638/0.397  E3SM 0.87/0.769/0.473
  iod       hadisst_iod      raw  May n=36: axS1e4-orc3 0.33/0.178/0.120  rc3 0.36/0.141/0.185  E3SM 0.39/0.468/0.209
  iod       hadisst_iod      raw  Nov n=36: axS1e4-orc3 0.64/0.134/0.048  rc3 0.63/0.059/0.065  E3SM 0.70/0.193/0.290
  gmt       gmt              detr May n=39: axS1e4-orc3 0.68/0.391/0.419  rc3 0.68/0.382/0.342  E3SM 0.76/0.599/0.540
  gmt       gmt              detr Nov n=39: axS1e4-orc3 0.73/0.568/0.354  rc3 0.68/0.590/0.321  E3SM 0.72/0.641/0.456
  lmt       lmt              detr May n=39: axS1e4-orc3 0.40/0.159/0.197  rc3 0.42/0.143/0.164  E3SM 0.54/0.333/0.283
  lmt       lmt              detr Nov n=39: axS1e4-orc3 0.46/0.270/0.139  rc3 0.41/0.314/0.101  E3SM 0.48/0.331/0.231
  gmt       gmt              raw  May n=39: axS1e4-orc3 0.90/0.853/0.879  rc3 0.90/0.845/0.861  E3SM 0.92/0.896/0.892
  gmt       gmt              raw  Nov n=39: axS1e4-orc3 0.93/0.875/0.877  rc3 0.92/0.870/0.866  E3SM 0.93/0.892/0.885
  lmt       lmt              raw  May n=39: axS1e4-orc3 0.80/0.745/0.758  rc3 0.80/0.731/0.738  E3SM 0.84/0.777/0.790
  lmt       lmt              raw  Nov n=39: axS1e4-orc3 0.76/0.737/0.766  rc3 0.74/0.722/0.753  E3SM 0.76/0.760/0.783
  nh_extent nsidc_nh_extent  raw  May n=39: axS1e4-orc3 0.85/0.775/0.735  rc3 0.85/0.780/0.722  E3SM 0.88/0.874/0.852
  nh_extent nsidc_nh_extent  raw  Nov n=39: axS1e4-orc3 0.93/0.784/0.716  rc3 0.92/0.776/0.734  E3SM 0.91/0.821/0.807
  nh_extent nsidc_nh_extent  detr May n=39: axS1e4-orc3 0.50/0.098/-0.067  rc3 0.48/0.150/-0.049  E3SM 0.63/0.312/0.115
  nh_extent nsidc_nh_extent  detr Nov n=39: axS1e4-orc3 0.58/0.177/-0.122  rc3 0.59/0.219/-0.098  E3SM 0.61/0.254/-0.005
  sh_extent nsidc_sh_extent  raw  May n=39: axS1e4-orc3 0.60/0.122/-0.057  rc3 0.57/0.028/-0.020  E3SM 0.62/0.363/0.176
  sh_extent nsidc_sh_extent  raw  Nov n=39: axS1e4-orc3 0.46/0.156/-0.023  rc3 0.40/0.193/-0.039  E3SM 0.53/0.483/0.152
  sh_extent nsidc_sh_extent  detr May n=39: axS1e4-orc3 0.74/0.270/0.065  rc3 0.70/0.170/0.102  E3SM 0.70/0.474/0.340
  sh_extent nsidc_sh_extent  detr Nov n=39: axS1e4-orc3 0.49/0.264/0.163  rc3 0.44/0.312/0.154  E3SM 0.60/0.552/0.315
  sst_spg   hadisst_sst_spg  raw  May n=36: axS1e4-orc3 0.72/0.796/0.488  rc3 0.72/0.755/0.386  E3SM 0.79/0.767/0.670
  sst_spg   hadisst_sst_spg  raw  Nov n=36: axS1e4-orc3 0.91/0.600/0.550  rc3 0.89/0.541/0.395  E3SM 0.88/0.656/0.664
  t300_glob en4_t300_glob    raw  May n=39: axS1e4-orc3 0.90/0.878/0.889  rc3 0.90/0.870/0.878  E3SM 0.88/0.894/0.902
  t300_glob en4_t300_glob    raw  Nov n=39: axS1e4-orc3 0.91/0.879/0.881  rc3 0.92/0.877/0.866  E3SM 0.91/0.891/0.908
  t300_spg  en4_t300_spg     raw  May n=39: axS1e4-orc3 0.83/0.700/0.248  rc3 0.82/0.671/0.103  E3SM 0.91/0.860/0.748
  t300_spg  en4_t300_spg     raw  Nov n=39: axS1e4-orc3 0.77/0.625/0.328  rc3 0.77/0.571/0.124  E3SM 0.84/0.754/0.676
  nino34    nino34_ersst     raw  May n=36: axS1e4-orc3 0.87/0.736/0.308  rc3 0.87/0.720/0.251  E3SM 0.89/0.813/0.461
  nino34    nino34_ersst     raw  Nov n=36: axS1e4-orc3 0.97/0.757/0.399  rc3 0.97/0.788/0.398  E3SM 0.96/0.702/0.482
  nino34    nino34_oisst     raw  May n=34: axS1e4-orc3 0.85/0.756/0.341  rc3 0.85/0.736/0.269  E3SM 0.89/0.844/0.513
  nino34    nino34_oisst     raw  Nov n=35: axS1e4-orc3 0.96/0.783/0.407  rc3 0.96/0.801/0.385  E3SM 0.95/0.747/0.527

PAIRED DIFFERENCES (d [95% block bootstrap]) L4-9 | L13-24:
  nino34    raw  May: axS1e4-orc3-rc3 +0.014 [-0.008,+0.049] | +0.052; axS1e4-orc3-E3SM -0.075 [-0.216,-0.002] | -0.139; rc3-E3SM -0.089 [-0.247,-0.010] | -0.190
  nino34    raw  Nov: axS1e4-orc3-rc3 -0.025 [-0.092,+0.010] | -0.003; axS1e4-orc3-E3SM +0.040 [-0.030,+0.108] | -0.054; rc3-E3SM +0.065 [+0.010,+0.150] | -0.051
  pdo       raw  May: axS1e4-orc3-rc3 +0.024 [-0.048,+0.101] | +0.101; axS1e4-orc3-E3SM -0.096 [-0.152,-0.025] | +0.070; rc3-E3SM -0.120 [-0.182,-0.046] | -0.031
  pdo       raw  Nov: axS1e4-orc3-rc3 +0.048 [-0.002,+0.116] | -0.187; axS1e4-orc3-E3SM -0.083 [-0.147,-0.003] | -0.263; rc3-E3SM -0.130 [-0.228,-0.042] | -0.076
  iod       raw  May: axS1e4-orc3-rc3 +0.036 [-0.016,+0.118] | -0.065; axS1e4-orc3-E3SM -0.291 [-0.362,-0.099] | -0.089; rc3-E3SM -0.327 [-0.412,-0.154] | -0.025
  iod       raw  Nov: axS1e4-orc3-rc3 +0.075 [-0.014,+0.192] | -0.016; axS1e4-orc3-E3SM -0.059 [-0.196,+0.121] | -0.241; rc3-E3SM -0.134 [-0.335,+0.069] | -0.225
  gmt       detr May: axS1e4-orc3-rc3 +0.009 [-0.074,+0.084] | +0.077; axS1e4-orc3-E3SM -0.207 [-0.477,+0.043] | -0.121; rc3-E3SM -0.216 [-0.549,+0.084] | -0.198
  gmt       detr Nov: axS1e4-orc3-rc3 -0.022 [-0.079,+0.019] | +0.033; axS1e4-orc3-E3SM -0.072 [-0.326,+0.121] | -0.102; rc3-E3SM -0.050 [-0.265,+0.124] | -0.135
  lmt       detr May: axS1e4-orc3-rc3 +0.016 [-0.146,+0.136] | +0.033; axS1e4-orc3-E3SM -0.174 [-0.380,+0.063] | -0.087; rc3-E3SM -0.190 [-0.471,+0.135] | -0.119
  lmt       detr Nov: axS1e4-orc3-rc3 -0.044 [-0.141,+0.055] | +0.039; axS1e4-orc3-E3SM -0.061 [-0.337,+0.192] | -0.092; rc3-E3SM -0.017 [-0.231,+0.173] | -0.130
  gmt       raw  May: axS1e4-orc3-rc3 +0.008 [-0.016,+0.071] | +0.019; axS1e4-orc3-E3SM -0.043 [-0.235,+0.031] | -0.013; rc3-E3SM -0.051 [-0.300,+0.034] | -0.031
  gmt       raw  Nov: axS1e4-orc3-rc3 +0.005 [-0.018,+0.026] | +0.011; axS1e4-orc3-E3SM -0.017 [-0.152,+0.058] | -0.008; rc3-E3SM -0.023 [-0.145,+0.052] | -0.019
  lmt       raw  May: axS1e4-orc3-rc3 +0.014 [-0.042,+0.092] | +0.020; axS1e4-orc3-E3SM -0.032 [-0.143,+0.035] | -0.032; rc3-E3SM -0.046 [-0.211,+0.044] | -0.052
  lmt       raw  Nov: axS1e4-orc3-rc3 +0.014 [-0.037,+0.069] | +0.013; axS1e4-orc3-E3SM -0.024 [-0.169,+0.100] | -0.017; rc3-E3SM -0.038 [-0.160,+0.074] | -0.030
  nh_extent raw  May: axS1e4-orc3-rc3 -0.005 [-0.040,+0.043] | +0.012; axS1e4-orc3-E3SM -0.100 [-0.270,+0.009] | -0.117; rc3-E3SM -0.094 [-0.264,-0.006] | -0.130
  nh_extent raw  Nov: axS1e4-orc3-rc3 +0.008 [-0.028,+0.049] | -0.019; axS1e4-orc3-E3SM -0.036 [-0.144,+0.011] | -0.092; rc3-E3SM -0.045 [-0.152,+0.005] | -0.073
  nh_extent detr May: axS1e4-orc3-rc3 -0.051 [-0.158,+0.035] | -0.018; axS1e4-orc3-E3SM -0.214 [-0.412,+0.004] | -0.181; rc3-E3SM -0.163 [-0.345,+0.083] | -0.163
  nh_extent detr Nov: axS1e4-orc3-rc3 -0.043 [-0.174,+0.072] | -0.025; axS1e4-orc3-E3SM -0.078 [-0.184,+0.070] | -0.117; rc3-E3SM -0.035 [-0.155,+0.122] | -0.092
  sh_extent raw  May: axS1e4-orc3-rc3 +0.094 [-0.043,+0.209] | -0.037; axS1e4-orc3-E3SM -0.241 [-0.436,-0.034] | -0.233; rc3-E3SM -0.336 [-0.493,-0.081] | -0.196
  sh_extent raw  Nov: axS1e4-orc3-rc3 -0.037 [-0.114,+0.059] | +0.016; axS1e4-orc3-E3SM -0.327 [-0.484,-0.046] | -0.175; rc3-E3SM -0.290 [-0.518,+0.012] | -0.191
  sh_extent detr May: axS1e4-orc3-rc3 +0.101 [-0.065,+0.214] | -0.038; axS1e4-orc3-E3SM -0.204 [-0.327,+0.035] | -0.275; rc3-E3SM -0.304 [-0.426,-0.001] | -0.237
  sh_extent detr Nov: axS1e4-orc3-rc3 -0.048 [-0.131,+0.094] | +0.009; axS1e4-orc3-E3SM -0.288 [-0.380,+0.007] | -0.152; rc3-E3SM -0.241 [-0.411,+0.045] | -0.161

SPREAD/ERROR (sqrt((M+1)/M) spread / RMSE, CV anomalies; median leads 3-12 | 13-24; 1 = calibrated):
  nino34    May: axS1e4-orc3 0.77|0.87  rc3 0.78|0.92  E3SM 1.01|0.99
  nino34    Nov: axS1e4-orc3 0.91|1.01  rc3 0.96|1.08  E3SM 1.24|0.97
  pdo       May: axS1e4-orc3 0.91|0.92  rc3 0.98|0.97  E3SM 1.12|0.98
  pdo       Nov: axS1e4-orc3 0.97|0.89  rc3 0.90|1.00  E3SM 1.15|1.07
  iod       May: axS1e4-orc3 1.24|1.33  rc3 0.94|1.38  E3SM 1.18|1.35
  iod       Nov: axS1e4-orc3 1.03|1.22  rc3 1.04|1.23  E3SM 1.27|1.34
  gmt       May: axS1e4-orc3 0.51|0.59  rc3 0.55|0.64  E3SM 0.93|1.11
  gmt       Nov: axS1e4-orc3 0.53|0.60  rc3 0.56|0.62  E3SM 0.85|1.05
  lmt       May: axS1e4-orc3 0.68|0.68  rc3 0.69|0.71  E3SM 0.92|0.95
  lmt       Nov: axS1e4-orc3 0.68|0.70  rc3 0.68|0.68  E3SM 0.87|0.97
  nh_extent May: axS1e4-orc3 0.47|0.56  rc3 0.53|0.55  E3SM 0.85|0.93
  nh_extent Nov: axS1e4-orc3 0.57|0.56  rc3 0.60|0.56  E3SM 0.65|0.77
  sh_extent May: axS1e4-orc3 0.55|0.53  rc3 0.57|0.53  E3SM 0.91|0.98
  sh_extent Nov: axS1e4-orc3 0.49|0.59  rc3 0.50|0.57  E3SM 0.78|0.94
  t300_glob May: axS1e4-orc3 0.11|0.16  rc3 0.10|0.18  E3SM 0.20|0.27
  t300_glob Nov: axS1e4-orc3 0.08|0.15  rc3 0.08|0.14  E3SM 0.15|0.27

SHOCK (lead-L ens-mean Nino3.4 minus model frame, K):
  axS1e4-orc3  May L1 +0.960 L6 +1.086 L12 +0.225 L24 -0.625
  axS1e4-orc3  Nov L1 +1.250 L6 -0.143 L12 -0.268 L24 +0.144
  rc3          May L1 +0.941 L6 +1.097 L12 +0.137 L24 -0.890
  rc3          Nov L1 +1.213 L6 +0.056 L12 -0.592 L24 -0.446
  E3SM         May L1 +0.461 L6 -2.448 L12 -1.528 L24 -0.660
  E3SM         Nov L1 +0.574 L6 -1.216 L12 -2.578 L24 -0.552
```
