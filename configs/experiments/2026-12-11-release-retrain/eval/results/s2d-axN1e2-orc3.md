# S2D axN1e2-orc3 (2026-12-18 14:48)

Set: axN1e2-orc3 (78 starts); reference: rc3.
Pipeline: eval/s2d/score_s2d.py (port of the old S2D skill pipeline; eval/README.md S2D).

| quantity | May | Nov |
|---|---|---|
| Nino3.4 ACC L4-9 (in-sample, vs HadISST) | 0.7392 | 0.7343 |
| Nino3.4 ACC L13-24 (in-sample) | 0.36 | 0.3006 |
| E3SM hindcasts, same metric | 0.8202 | 0.7255 |
| Nino3.4 ACC L4-9 (W4 CV, 1980-2015) | 0.7367 | 0.7305 |
| E3SM, W4 CV | 0.8182 | 0.7211 |

| gate | result | detail |
|---|---|---|
| G1 skill vs rc3 | PASS | L4-9 d +0.010 [-0.027, +0.045]; L13-24 d +0.075 |
| bar3 non-inferiority vs rc3 (May L4-9) | reported | d +0.010, lower90 -0.014, P(d >= -0.02) 0.95; rule d>=-0.02 & lower90>=-0.05: True; rule P>=0.9: True |
| G2 spread/skill | PASS | 0.8458 (May/Nov [0.7719, 0.9198]); per-member pm 0.6565 |
| G3 free-run ENSO | reported | 0.7432194626858587 |
| G4 collapse | PASS | 0 members flagged of 78 starts |
| G5 shock (reported) | - | lead-1 bias vs HadISST May 0.547 / Nov 0.4639 K |

## W4 scorecard (port of fixes_r28/score.py)

```
ACC (CV drift correction, mean monthly ACC) L1-3 / L4-9 / L13-24 (year 2):
  nino34    hadisst          raw  May n=36: axN1e2-orc3 0.87/0.737/0.342  rc3 0.87/0.729/0.263  E3SM 0.89/0.818/0.453
  nino34    hadisst          raw  Nov n=36: axN1e2-orc3 0.97/0.730/0.299  rc3 0.97/0.786/0.407  E3SM 0.96/0.721/0.458
  pdo       hadisst_pdo      raw  May n=36: axN1e2-orc3 0.75/0.702/0.465  rc3 0.74/0.614/0.367  E3SM 0.81/0.734/0.398
  pdo       hadisst_pdo      raw  Nov n=36: axN1e2-orc3 0.87/0.682/0.245  rc3 0.86/0.638/0.397  E3SM 0.87/0.769/0.473
  iod       hadisst_iod      raw  May n=36: axN1e2-orc3 0.33/-0.011/0.055  rc3 0.36/0.141/0.185  E3SM 0.39/0.468/0.209
  iod       hadisst_iod      raw  Nov n=36: axN1e2-orc3 0.64/0.082/0.087  rc3 0.63/0.059/0.065  E3SM 0.70/0.193/0.290
  gmt       gmt              detr May n=39: axN1e2-orc3 0.66/0.402/0.435  rc3 0.68/0.382/0.342  E3SM 0.76/0.599/0.540
  gmt       gmt              detr Nov n=39: axN1e2-orc3 0.74/0.594/0.352  rc3 0.68/0.590/0.321  E3SM 0.72/0.641/0.456
  lmt       lmt              detr May n=39: axN1e2-orc3 0.40/0.207/0.220  rc3 0.42/0.143/0.164  E3SM 0.54/0.333/0.283
  lmt       lmt              detr Nov n=39: axN1e2-orc3 0.51/0.306/0.188  rc3 0.41/0.314/0.101  E3SM 0.48/0.331/0.231
  gmt       gmt              raw  May n=39: axN1e2-orc3 0.90/0.860/0.881  rc3 0.90/0.845/0.861  E3SM 0.92/0.896/0.892
  gmt       gmt              raw  Nov n=39: axN1e2-orc3 0.93/0.885/0.878  rc3 0.92/0.870/0.866  E3SM 0.93/0.892/0.885
  lmt       lmt              raw  May n=39: axN1e2-orc3 0.80/0.759/0.778  rc3 0.80/0.731/0.738  E3SM 0.84/0.777/0.790
  lmt       lmt              raw  Nov n=39: axN1e2-orc3 0.77/0.764/0.784  rc3 0.74/0.722/0.753  E3SM 0.76/0.760/0.783
  nh_extent nsidc_nh_extent  raw  May n=39: axN1e2-orc3 0.85/0.817/0.753  rc3 0.85/0.780/0.722  E3SM 0.88/0.874/0.852
  nh_extent nsidc_nh_extent  raw  Nov n=39: axN1e2-orc3 0.93/0.801/0.766  rc3 0.92/0.776/0.734  E3SM 0.91/0.821/0.807
  nh_extent nsidc_nh_extent  detr May n=39: axN1e2-orc3 0.51/0.161/0.015  rc3 0.48/0.150/-0.049  E3SM 0.63/0.312/0.115
  nh_extent nsidc_nh_extent  detr Nov n=39: axN1e2-orc3 0.57/0.255/-0.043  rc3 0.59/0.219/-0.098  E3SM 0.61/0.254/-0.005
  sh_extent nsidc_sh_extent  raw  May n=39: axN1e2-orc3 0.61/0.118/-0.107  rc3 0.57/0.028/-0.020  E3SM 0.62/0.363/0.176
  sh_extent nsidc_sh_extent  raw  Nov n=39: axN1e2-orc3 0.49/0.208/-0.032  rc3 0.40/0.193/-0.039  E3SM 0.53/0.483/0.152
  sh_extent nsidc_sh_extent  detr May n=39: axN1e2-orc3 0.72/0.253/0.012  rc3 0.70/0.170/0.102  E3SM 0.70/0.474/0.340
  sh_extent nsidc_sh_extent  detr Nov n=39: axN1e2-orc3 0.51/0.332/0.146  rc3 0.44/0.312/0.154  E3SM 0.60/0.552/0.315
  sst_spg   hadisst_sst_spg  raw  May n=36: axN1e2-orc3 0.75/0.783/0.442  rc3 0.72/0.755/0.386  E3SM 0.79/0.767/0.670
  sst_spg   hadisst_sst_spg  raw  Nov n=36: axN1e2-orc3 0.90/0.580/0.396  rc3 0.89/0.541/0.395  E3SM 0.88/0.656/0.664
  t300_glob en4_t300_glob    raw  May n=39: axN1e2-orc3 0.90/0.872/0.885  rc3 0.90/0.870/0.878  E3SM 0.88/0.894/0.902
  t300_glob en4_t300_glob    raw  Nov n=39: axN1e2-orc3 0.91/0.880/0.878  rc3 0.92/0.877/0.866  E3SM 0.91/0.891/0.908
  t300_spg  en4_t300_spg     raw  May n=39: axN1e2-orc3 0.83/0.711/0.183  rc3 0.82/0.671/0.103  E3SM 0.91/0.860/0.748
  t300_spg  en4_t300_spg     raw  Nov n=39: axN1e2-orc3 0.76/0.524/0.129  rc3 0.77/0.571/0.124  E3SM 0.84/0.754/0.676
  nino34    nino34_ersst     raw  May n=36: axN1e2-orc3 0.87/0.726/0.329  rc3 0.87/0.720/0.251  E3SM 0.89/0.813/0.461
  nino34    nino34_ersst     raw  Nov n=36: axN1e2-orc3 0.97/0.722/0.287  rc3 0.97/0.788/0.398  E3SM 0.96/0.702/0.482
  nino34    nino34_oisst     raw  May n=34: axN1e2-orc3 0.86/0.749/0.379  rc3 0.85/0.736/0.269  E3SM 0.89/0.844/0.513
  nino34    nino34_oisst     raw  Nov n=35: axN1e2-orc3 0.96/0.764/0.274  rc3 0.96/0.801/0.385  E3SM 0.95/0.747/0.527

PAIRED DIFFERENCES (d [95% block bootstrap]) L4-9 | L13-24:
  nino34    raw  May: axN1e2-orc3-rc3 +0.008 [-0.019,+0.025] | +0.079; axN1e2-orc3-E3SM -0.081 [-0.247,-0.009] | -0.111; rc3-E3SM -0.089 [-0.247,-0.010] | -0.190
  nino34    raw  Nov: axN1e2-orc3-rc3 -0.056 [-0.109,-0.030] | -0.108; axN1e2-orc3-E3SM +0.009 [-0.052,+0.081] | -0.159; rc3-E3SM +0.065 [+0.010,+0.150] | -0.051
  pdo       raw  May: axN1e2-orc3-rc3 +0.088 [+0.035,+0.133] | +0.098; axN1e2-orc3-E3SM -0.032 [-0.099,+0.059] | +0.067; rc3-E3SM -0.120 [-0.182,-0.046] | -0.031
  pdo       raw  Nov: axN1e2-orc3-rc3 +0.044 [-0.025,+0.117] | -0.152; axN1e2-orc3-E3SM -0.087 [-0.149,-0.032] | -0.228; rc3-E3SM -0.130 [-0.228,-0.042] | -0.076
  iod       raw  May: axN1e2-orc3-rc3 -0.152 [-0.287,-0.072] | -0.130; axN1e2-orc3-E3SM -0.479 [-0.610,-0.313] | -0.154; rc3-E3SM -0.327 [-0.412,-0.154] | -0.025
  iod       raw  Nov: axN1e2-orc3-rc3 +0.023 [-0.047,+0.159] | +0.023; axN1e2-orc3-E3SM -0.111 [-0.271,+0.094] | -0.202; rc3-E3SM -0.134 [-0.335,+0.069] | -0.225
  gmt       detr May: axN1e2-orc3-rc3 +0.020 [-0.034,+0.078] | +0.093; axN1e2-orc3-E3SM -0.197 [-0.485,+0.069] | -0.105; rc3-E3SM -0.216 [-0.549,+0.084] | -0.198
  gmt       detr Nov: axN1e2-orc3-rc3 +0.004 [-0.036,+0.046] | +0.031; axN1e2-orc3-E3SM -0.047 [-0.247,+0.123] | -0.104; rc3-E3SM -0.050 [-0.265,+0.124] | -0.135
  lmt       detr May: axN1e2-orc3-rc3 +0.064 [-0.058,+0.169] | +0.056; axN1e2-orc3-E3SM -0.126 [-0.333,+0.133] | -0.063; rc3-E3SM -0.190 [-0.471,+0.135] | -0.119
  lmt       detr Nov: axN1e2-orc3-rc3 -0.008 [-0.071,+0.082] | +0.087; axN1e2-orc3-E3SM -0.025 [-0.191,+0.161] | -0.043; rc3-E3SM -0.017 [-0.231,+0.173] | -0.130
  gmt       raw  May: axN1e2-orc3-rc3 +0.015 [-0.007,+0.074] | +0.021; axN1e2-orc3-E3SM -0.036 [-0.225,+0.039] | -0.011; rc3-E3SM -0.051 [-0.300,+0.034] | -0.031
  gmt       raw  Nov: axN1e2-orc3-rc3 +0.015 [-0.001,+0.059] | +0.011; axN1e2-orc3-E3SM -0.007 [-0.101,+0.066] | -0.007; rc3-E3SM -0.023 [-0.145,+0.052] | -0.019
  lmt       raw  May: axN1e2-orc3-rc3 +0.028 [-0.007,+0.105] | +0.040; axN1e2-orc3-E3SM -0.018 [-0.116,+0.058] | -0.012; rc3-E3SM -0.046 [-0.211,+0.044] | -0.052
  lmt       raw  Nov: axN1e2-orc3-rc3 +0.041 [-0.005,+0.120] | +0.031; axN1e2-orc3-E3SM +0.003 [-0.069,+0.107] | +0.001; rc3-E3SM -0.038 [-0.160,+0.074] | -0.030
  nh_extent raw  May: axN1e2-orc3-rc3 +0.037 [-0.002,+0.136] | +0.031; axN1e2-orc3-E3SM -0.058 [-0.162,+0.010] | -0.099; rc3-E3SM -0.094 [-0.264,-0.006] | -0.130
  nh_extent raw  Nov: axN1e2-orc3-rc3 +0.025 [-0.026,+0.083] | +0.032; axN1e2-orc3-E3SM -0.020 [-0.147,+0.050] | -0.041; rc3-E3SM -0.045 [-0.152,+0.005] | -0.073
  nh_extent detr May: axN1e2-orc3-rc3 +0.012 [-0.094,+0.129] | +0.064; axN1e2-orc3-E3SM -0.151 [-0.327,+0.089] | -0.099; rc3-E3SM -0.163 [-0.345,+0.083] | -0.163
  nh_extent detr Nov: axN1e2-orc3-rc3 +0.036 [-0.109,+0.182] | +0.055; axN1e2-orc3-E3SM +0.001 [-0.203,+0.218] | -0.037; rc3-E3SM -0.035 [-0.155,+0.122] | -0.092
  sh_extent raw  May: axN1e2-orc3-rc3 +0.090 [+0.007,+0.220] | -0.088; axN1e2-orc3-E3SM -0.245 [-0.390,+0.004] | -0.283; rc3-E3SM -0.336 [-0.493,-0.081] | -0.196
  sh_extent raw  Nov: axN1e2-orc3-rc3 +0.014 [-0.154,+0.085] | +0.008; axN1e2-orc3-E3SM -0.276 [-0.490,-0.111] | -0.184; rc3-E3SM -0.290 [-0.518,+0.012] | -0.191
  sh_extent detr May: axN1e2-orc3-rc3 +0.084 [-0.022,+0.177] | -0.090; axN1e2-orc3-E3SM -0.220 [-0.331,+0.048] | -0.328; rc3-E3SM -0.304 [-0.426,-0.001] | -0.237
  sh_extent detr Nov: axN1e2-orc3-rc3 +0.020 [-0.181,+0.093] | -0.009; axN1e2-orc3-E3SM -0.220 [-0.404,-0.086] | -0.169; rc3-E3SM -0.241 [-0.411,+0.045] | -0.161

SPREAD/ERROR (sqrt((M+1)/M) spread / RMSE, CV anomalies; median leads 3-12 | 13-24; 1 = calibrated):
  nino34    May: axN1e2-orc3 0.75|0.85  rc3 0.78|0.92  E3SM 1.01|0.99
  nino34    Nov: axN1e2-orc3 0.89|0.95  rc3 0.96|1.08  E3SM 1.24|0.97
  pdo       May: axN1e2-orc3 0.95|0.95  rc3 0.98|0.97  E3SM 1.12|0.98
  pdo       Nov: axN1e2-orc3 0.96|0.85  rc3 0.90|1.00  E3SM 1.15|1.07
  iod       May: axN1e2-orc3 1.07|1.25  rc3 0.94|1.38  E3SM 1.18|1.35
  iod       Nov: axN1e2-orc3 1.00|1.35  rc3 1.04|1.23  E3SM 1.27|1.34
  gmt       May: axN1e2-orc3 0.51|0.58  rc3 0.55|0.64  E3SM 0.93|1.11
  gmt       Nov: axN1e2-orc3 0.49|0.56  rc3 0.56|0.62  E3SM 0.85|1.05
  lmt       May: axN1e2-orc3 0.66|0.69  rc3 0.69|0.71  E3SM 0.92|0.95
  lmt       Nov: axN1e2-orc3 0.66|0.67  rc3 0.68|0.68  E3SM 0.87|0.97
  nh_extent May: axN1e2-orc3 0.49|0.55  rc3 0.53|0.55  E3SM 0.85|0.93
  nh_extent Nov: axN1e2-orc3 0.55|0.52  rc3 0.60|0.56  E3SM 0.65|0.77
  sh_extent May: axN1e2-orc3 0.54|0.50  rc3 0.57|0.53  E3SM 0.91|0.98
  sh_extent Nov: axN1e2-orc3 0.48|0.58  rc3 0.50|0.57  E3SM 0.78|0.94
  t300_glob May: axN1e2-orc3 0.10|0.15  rc3 0.10|0.18  E3SM 0.20|0.27
  t300_glob Nov: axN1e2-orc3 0.09|0.13  rc3 0.08|0.14  E3SM 0.15|0.27

SHOCK (lead-L ens-mean Nino3.4 minus model frame, K):
  axN1e2-orc3  May L1 +0.949 L6 +0.830 L12 -0.045 L24 -0.509
  axN1e2-orc3  Nov L1 +1.235 L6 -0.329 L12 -0.521 L24 +0.196
  rc3          May L1 +0.941 L6 +1.097 L12 +0.137 L24 -0.890
  rc3          Nov L1 +1.213 L6 +0.056 L12 -0.592 L24 -0.446
  E3SM         May L1 +0.461 L6 -2.448 L12 -1.528 L24 -0.660
  E3SM         Nov L1 +0.574 L6 -1.216 L12 -2.578 L24 -0.552
```
