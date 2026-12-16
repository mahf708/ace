# ENS25 metrics, le-rc3

EMU = le-rc3 (n=25, members [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25]), all-member coverage 1950-2063.
OLD = manuscript rc3 ENS25 (25 x 1950-2064 from 0101), T1/T2/T3 = snapshot score.json (not recomputed);
T3r = T3 recomputed here from le_series/le_extra (port check). Values: mean (sd, n) over members.

| metric | EMU new | OLD rc3 ENS25 | T1 | T2 | T3 (snapshot) | T3r (recomputed) |
|---|---|---|---|---|---|---|
| trend_t2m_1950_2014 | +0.1254 (sd 0.0086, n=25) | +0.1221 (sd 0.0099, n=25) | +0.1451 (sd 0.0244, n=3) | +0.1510 (sd 0.0192, n=4) | +0.1551 (sd 0.0179, n=25) | +0.1551 (sd 0.0179, n=25) |
| trend_t2m_1979_2014 | +0.1687 (sd 0.0270, n=25) | +0.1625 (sd 0.0283, n=25) | +0.2424 (sd 0.0339, n=3) | +0.2373 (sd 0.0271, n=4) | +0.2571 (sd 0.0309, n=25) | +0.2571 (sd 0.0309, n=25) |
| trend_t2m_2015_2063 | +0.3796 (sd 0.0256, n=25) | +0.3692 (sd 0.0278, n=25) | +0.3348 (n=1) | +0.3279 (sd 0.0247, n=4) | - | - |
| trend_sst_1950_2014 | +0.0688 (sd 0.0068, n=25) | +0.0671 (sd 0.0091, n=25) | +0.0990 (sd 0.0058, n=2) | +0.0889 (sd 0.0112, n=4) | +0.0938 (sd 0.0109, n=25) | +0.0938 (sd 0.0109, n=25) |
| trend_sst_1979_2014 | +0.1026 (sd 0.0254, n=25) | +0.0976 (sd 0.0247, n=25) | +0.1557 (sd 0.0193, n=2) | +0.1444 (sd 0.0140, n=4) | +0.1604 (sd 0.0223, n=25) | +0.1604 (sd 0.0223, n=25) |
| resid_sd_t2m_1950_1989 | 0.0741 | 0.0708 | 0.1580 | 0.1157 | 0.1164 | 0.1164 |
| resid_sd_t2m_1990_2014 | 0.0918 | 0.0931 | 0.2352 | 0.0936 | 0.1107 | 0.1107 |
| resid_sd_sst_1950_1989 | 0.0533 | 0.0504 | nan | 0.0766 | 0.0865 | 0.0865 |
| ice_Sep_mean_1981_2010 | +4.2157 (sd 0.2228, n=25) | +4.3130 (sd 0.2115, n=25) | +3.4204 (sd 0.0729, n=2) | +3.5703 (sd 0.3876, n=4) | +3.6470 (sd 0.2562, n=25) | +3.6515 (sd 0.2560, n=25) |
| ice_Sep_trend_1979_2014 | -0.3211 (sd 0.1970, n=25) | -0.2376 (sd 0.2027, n=25) | -0.9399 (sd 0.2056, n=2) | -0.9235 (sd 0.0935, n=4) | -0.9602 (sd 0.1929, n=25) | -0.9594 (sd 0.1926, n=25) |
| ice_Mar_mean_1981_2010 | +15.2619 (sd 0.1255, n=25) | +15.2718 (sd 0.1275, n=25) | +14.8913 (sd 0.0793, n=2) | +15.0752 (sd 0.2915, n=4) | +15.5183 (sd 0.2200, n=25) | +15.5180 (sd 0.2200, n=25) |
| ice_Mar_trend_1979_2014 | -0.2321 (sd 0.1187, n=25) | -0.2014 (sd 0.1267, n=25) | -0.4394 (sd 0.2126, n=2) | -0.4214 (sd 0.2223, n=4) | -0.4874 (sd 0.1535, n=25) | -0.4873 (sd 0.1535, n=25) |
| ice_Sep_trend_2015_2063 | -0.7295 (sd 0.1781, n=25) | -0.7296 (sd 0.1531, n=25) | -0.3723 (n=1) | -0.3946 (sd 0.0634, n=4) | - | - |
| nino34_sd_1950_2014 | +1.2828 (sd 0.1460, n=25) | +1.3043 (sd 0.1031, n=25) | +1.3343 (sd 0.0445, n=2) | +1.2251 (sd 0.0486, n=4) | +1.2928 (sd 0.1129, n=25) | +1.2917 (sd 0.1128, n=25) |
| nino34_spectrum_1950_2014 | peak 2.60 yr, 2-3yr share 0.663 | peak 2.83 yr, 2-3yr share 0.669 | peak 3.10 yr, 2-3yr share 0.546 | peak 2.41 yr, 2-3yr share 0.517 | peak 3.10 yr, 2-3yr share 0.516 | peak 3.10 yr, 2-3yr share 0.516 |
| sst_map2_resid_sd_ratio_T3_1950_2014 | land_median 0.799, ocean_median 0.887, trop_ocean_median 0.894 | land_median 0.799, ocean_median 0.893, trop_ocean_median 0.903 | | | - | |
| t2m_map2_resid_sd_ratio_T3_1950_2014 | land_median 0.809, ocean_median 0.841, trop_ocean_median 0.851 | land_median 0.810, ocean_median 0.846, trop_ocean_median 0.859 | | | - | |
| toe_land_fraction_emerged | 2000 0.003, 2010 0.275, 2024 0.864, 2040 0.978, 2050 1.000 | 2000 0.008, 2010 0.233, 2024 0.885, 2040 0.991, 2050 0.998 | | | 2000 0.048, 2010 0.399, 2024 0.790 | |

## Ratios (new EMU vs references; old ratios from the snapshot for the same key)

| key | new | old (rc3 ENS25) |
|---|---|---|
| EMU/T1:trend_t2m_1950_2014:ref_inside_5_95 | 1/3 | 1/3 |
| EMU/T1:trend_t2m_1950_2014:mean_ratio | 0.864 | 0.842 |
| EMU/T1:trend_t2m_1950_2014:sd_ratio | 0.351 | 0.405 |
| EMU/T1:trend_t2m_1979_2014:ref_inside_5_95 | 0/3 | 0/3 |
| EMU/T1:trend_t2m_1979_2014:mean_ratio | 0.696 | 0.670 |
| EMU/T1:trend_t2m_1979_2014:sd_ratio | 0.795 | 0.835 |
| EMU/T1:trend_t2m_2015_2024:ref_inside_5_95 | 3/3 | 1/3 |
| EMU/T1:trend_t2m_2015_2024:mean_ratio | 0.555 | 0.721 |
| EMU/T1:trend_t2m_2015_2024:sd_ratio | 2.028 | 1.530 |
| EMU/T1:resid_sd_t2m_1950_1989 | 0.469 | 0.448 |
| EMU/T1:resid_sd_t2m_1990_2014 | 0.390 | 0.396 |
| EMU/T1:trend_sst_1950_2014:ref_inside_5_95 | 0/2 | 0/2 |
| EMU/T1:trend_sst_1950_2014:mean_ratio | 0.695 | 0.678 |
| EMU/T1:trend_sst_1979_2014:ref_inside_5_95 | 0/2 | 1/2 |
| EMU/T1:trend_sst_1979_2014:mean_ratio | 0.658 | 0.627 |
| EMU/T1:trend_sst_2015_2024:ref_inside_5_95 | 2/2 | 2/2 |
| EMU/T1:trend_sst_2015_2024:mean_ratio | 0.537 | 0.743 |
| EMU/T1:ice_Sep_mean_1981_2010:ref_inside_5_95 | 0/2 | 0/2 |
| EMU/T1:ice_Sep_mean_1981_2010:mean_ratio | 1.232 | 1.261 |
| EMU/T1:ice_Sep_trend_1979_2014:ref_inside_5_95 | 0/2 | 0/2 |
| EMU/T1:ice_Sep_trend_1979_2014:mean_ratio | 0.342 | 0.253 |
| EMU/T1:ice_Sep_trend_2015_2024:ref_inside_5_95 | 2/2 | 1/2 |
| EMU/T1:ice_Sep_trend_2015_2024:mean_ratio | -1.784 | -3.617 |
| EMU/T1:ice_Mar_mean_1981_2010:ref_inside_5_95 | 0/2 | 0/2 |
| EMU/T1:ice_Mar_mean_1981_2010:mean_ratio | 1.025 | 1.026 |
| EMU/T1:ice_Mar_trend_1979_2014:ref_inside_5_95 | 1/2 | 1/2 |
| EMU/T1:ice_Mar_trend_1979_2014:mean_ratio | 0.528 | 0.458 |
| EMU/T1:ice_Mar_trend_2015_2024:ref_inside_5_95 | 1/2 | 0/2 |
| EMU/T1:ice_Mar_trend_2015_2024:mean_ratio | 0.674 | 1.250 |
| EMU/T1:nino34_sd_1950_2014:mean_ratio | 0.961 | None |
| EMU/T2:trend_t2m_1950_2014:ref_inside_5_95 | 1/4 | 1/4 |
| EMU/T2:trend_t2m_1950_2014:mean_ratio | 0.830 | 0.809 |
| EMU/T2:trend_t2m_1950_2014:sd_ratio | 0.448 | 0.516 |
| EMU/T2:trend_t2m_1979_2014:ref_inside_5_95 | 0/4 | 1/4 |
| EMU/T2:trend_t2m_1979_2014:mean_ratio | 0.711 | 0.685 |
| EMU/T2:trend_t2m_1979_2014:sd_ratio | 0.995 | 1.044 |
| EMU/T2:trend_t2m_2015_2024:ref_inside_5_95 | 4/4 | 2/4 |
| EMU/T2:trend_t2m_2015_2024:mean_ratio | 0.602 | 0.782 |
| EMU/T2:trend_t2m_2015_2024:sd_ratio | 3.903 | 2.943 |
| EMU/T2:trend_t2m_2015_2063:ref_inside_5_95 | 1/4 | 2/4 |
| EMU/T2:trend_t2m_2015_2063:mean_ratio | 1.157 | 1.126 |
| EMU/T2:trend_t2m_2015_2063:sd_ratio | 1.037 | 1.126 |
| EMU/T2:resid_sd_t2m_1950_1989 | 0.641 | 0.612 |
| EMU/T2:resid_sd_t2m_1990_2014 | 0.981 | 0.995 |
| EMU/T2:trend_sst_1950_2014:ref_inside_5_95 | 1/4 | 1/4 |
| EMU/T2:trend_sst_1950_2014:mean_ratio | 0.774 | 0.755 |
| EMU/T2:trend_sst_1950_2014:sd_ratio | 0.603 | 0.811 |
| EMU/T2:trend_sst_1979_2014:ref_inside_5_95 | 1/4 | 3/4 |
| EMU/T2:trend_sst_1979_2014:mean_ratio | 0.710 | 0.676 |
| EMU/T2:trend_sst_1979_2014:sd_ratio | 1.821 | 1.766 |
| EMU/T2:trend_sst_2015_2024:ref_inside_5_95 | 4/4 | 4/4 |
| EMU/T2:trend_sst_2015_2024:mean_ratio | 0.576 | 0.797 |
| EMU/T2:trend_sst_2015_2024:sd_ratio | 2.960 | 2.444 |
| EMU/T2:trend_sst_2015_2063:ref_inside_5_95 | 1/4 | 2/4 |
| EMU/T2:trend_sst_2015_2063:mean_ratio | 1.203 | 1.161 |
| EMU/T2:trend_sst_2015_2063:sd_ratio | 1.464 | 1.686 |
| EMU/T2:resid_sd_sst_1950_1989 | 0.696 | 0.657 |
| EMU/T2:resid_sd_sst_1990_2014 | 1.034 | 1.022 |
| EMU/T2:ice_Sep_mean_1981_2010:ref_inside_5_95 | 0/4 | 0/4 |
| EMU/T2:ice_Sep_mean_1981_2010:mean_ratio | 1.181 | 1.208 |
| EMU/T2:ice_Sep_mean_1981_2010:sd_ratio | 0.575 | 0.546 |
| EMU/T2:ice_Sep_trend_1979_2014:ref_inside_5_95 | 0/4 | 0/4 |
| EMU/T2:ice_Sep_trend_1979_2014:mean_ratio | 0.348 | 0.257 |
| EMU/T2:ice_Sep_trend_1979_2014:sd_ratio | 2.108 | 2.168 |
| EMU/T2:ice_Sep_trend_2015_2063:ref_inside_5_95 | 1/4 | 0/4 |
| EMU/T2:ice_Sep_trend_2015_2063:mean_ratio | 1.849 | 1.849 |
| EMU/T2:ice_Sep_trend_2015_2063:sd_ratio | 2.809 | 2.415 |
| EMU/T2:ice_Sep_trend_2015_2024:ref_inside_5_95 | 4/4 | 4/4 |
| EMU/T2:ice_Sep_trend_2015_2024:mean_ratio | 0.386 | 0.783 |
| EMU/T2:ice_Sep_trend_2015_2024:sd_ratio | 8.441 | 8.648 |
| EMU/T2:ice_Mar_mean_1981_2010:ref_inside_5_95 | 2/4 | 2/4 |
| EMU/T2:ice_Mar_mean_1981_2010:mean_ratio | 1.012 | 1.013 |
| EMU/T2:ice_Mar_mean_1981_2010:sd_ratio | 0.431 | 0.437 |
| EMU/T2:ice_Mar_trend_1979_2014:ref_inside_5_95 | 3/4 | 3/4 |
| EMU/T2:ice_Mar_trend_1979_2014:mean_ratio | 0.551 | 0.478 |
| EMU/T2:ice_Mar_trend_1979_2014:sd_ratio | 0.534 | 0.570 |
| EMU/T2:ice_Mar_trend_2015_2063:ref_inside_5_95 | 2/4 | 2/4 |
| EMU/T2:ice_Mar_trend_2015_2063:mean_ratio | 1.259 | 1.242 |
| EMU/T2:ice_Mar_trend_2015_2063:sd_ratio | 0.920 | 0.778 |
| EMU/T2:ice_Mar_trend_2015_2024:ref_inside_5_95 | 3/4 | 3/4 |
| EMU/T2:ice_Mar_trend_2015_2024:mean_ratio | 0.351 | 0.650 |
| EMU/T2:ice_Mar_trend_2015_2024:sd_ratio | 0.920 | 0.776 |
| EMU/T2:nino34_sd_1950_2014:mean_ratio | 1.047 | None |
| EMU/T3:trend_t2m_1950_2014:ref_inside_5_95 | 5/25 | 6/25 |
| EMU/T3:trend_t2m_1950_2014:mean_ratio | 0.808 | 0.787 |
| EMU/T3:trend_t2m_1950_2014:sd_ratio | 0.481 | 0.554 |
| EMU/T3:trend_t2m_1979_2014:ref_inside_5_95 | 0/25 | 2/25 |
| EMU/T3:trend_t2m_1979_2014:mean_ratio | 0.656 | 0.632 |
| EMU/T3:trend_t2m_1979_2014:sd_ratio | 0.872 | 0.915 |
| EMU/T3:trend_t2m_2015_2024:ref_inside_5_95 | 22/25 | 16/25 |
| EMU/T3:trend_t2m_2015_2024:mean_ratio | 0.750 | 0.974 |
| EMU/T3:trend_t2m_2015_2024:sd_ratio | 0.907 | 0.684 |
| EMU/T3:resid_sd_t2m_1950_1989 | 0.637 | 0.608 |
| EMU/T3:resid_sd_t2m_1990_2014 | 0.829 | 0.842 |
| EMU/T3:trend_sst_1950_2014:ref_inside_5_95 | 2/25 | 3/25 |
| EMU/T3:trend_sst_1950_2014:mean_ratio | 0.734 | 0.716 |
| EMU/T3:trend_sst_1950_2014:sd_ratio | 0.618 | 0.829 |
| EMU/T3:trend_sst_1979_2014:ref_inside_5_95 | 2/25 | 9/25 |
| EMU/T3:trend_sst_1979_2014:mean_ratio | 0.639 | 0.609 |
| EMU/T3:trend_sst_1979_2014:sd_ratio | 1.138 | 1.105 |
| EMU/T3:trend_sst_2015_2024:ref_inside_5_95 | 20/25 | 18/25 |
| EMU/T3:trend_sst_2015_2024:mean_ratio | 0.670 | 0.927 |
| EMU/T3:trend_sst_2015_2024:sd_ratio | 0.918 | 0.758 |
| EMU/T3:resid_sd_sst_1950_1989 | 0.616 | 0.583 |
| EMU/T3:resid_sd_sst_1990_2014 | 0.806 | 0.796 |
| EMU/T3:ice_Sep_mean_1981_2010:ref_inside_5_95 | 3/25 | 3/25 |
| EMU/T3:ice_Sep_mean_1981_2010:mean_ratio | 1.156 | 1.183 |
| EMU/T3:ice_Sep_mean_1981_2010:sd_ratio | 0.869 | 0.826 |
| EMU/T3:ice_Sep_trend_1979_2014:ref_inside_5_95 | 1/25 | 1/25 |
| EMU/T3:ice_Sep_trend_1979_2014:mean_ratio | 0.334 | 0.247 |
| EMU/T3:ice_Sep_trend_1979_2014:sd_ratio | 1.022 | 1.051 |
| EMU/T3:ice_Sep_trend_2015_2024:ref_inside_5_95 | 23/25 | 25/25 |
| EMU/T3:ice_Sep_trend_2015_2024:mean_ratio | 0.551 | 1.118 |
| EMU/T3:ice_Sep_trend_2015_2024:sd_ratio | 1.497 | 1.533 |
| EMU/T3:ice_Mar_mean_1981_2010:ref_inside_5_95 | 10/25 | 14/25 |
| EMU/T3:ice_Mar_mean_1981_2010:mean_ratio | 0.983 | 0.984 |
| EMU/T3:ice_Mar_mean_1981_2010:sd_ratio | 0.571 | 0.580 |
| EMU/T3:ice_Mar_trend_1979_2014:ref_inside_5_95 | 7/25 | 6/25 |
| EMU/T3:ice_Mar_trend_1979_2014:mean_ratio | 0.476 | 0.413 |
| EMU/T3:ice_Mar_trend_1979_2014:sd_ratio | 0.773 | 0.825 |
| EMU/T3:ice_Mar_trend_2015_2024:ref_inside_5_95 | 17/25 | 16/25 |
| EMU/T3:ice_Mar_trend_2015_2024:mean_ratio | 0.570 | 1.056 |
| EMU/T3:ice_Mar_trend_2015_2024:sd_ratio | 0.827 | 0.697 |
| EMU/T3:nino34_sd_1950_2014:mean_ratio | 0.992 | None |
| EMU/T3r:trend_t2m_1950_2014:ref_inside_5_95 | 5/25 | 6/25 |
| EMU/T3r:trend_t2m_1950_2014:mean_ratio | 0.808 | 0.787 |
| EMU/T3r:trend_t2m_1950_2014:sd_ratio | 0.481 | 0.554 |
| EMU/T3r:trend_t2m_1979_2014:ref_inside_5_95 | 0/25 | 2/25 |
| EMU/T3r:trend_t2m_1979_2014:mean_ratio | 0.656 | 0.632 |
| EMU/T3r:trend_t2m_1979_2014:sd_ratio | 0.872 | 0.915 |
| EMU/T3r:trend_t2m_2015_2024:ref_inside_5_95 | 22/25 | 16/25 |
| EMU/T3r:trend_t2m_2015_2024:mean_ratio | 0.750 | 0.974 |
| EMU/T3r:trend_t2m_2015_2024:sd_ratio | 0.907 | 0.684 |
| EMU/T3r:resid_sd_t2m_1950_1989 | 0.636 | 0.608 |
| EMU/T3r:resid_sd_t2m_1990_2014 | 0.829 | 0.842 |
| EMU/T3r:trend_sst_1950_2014:ref_inside_5_95 | 2/25 | 3/25 |
| EMU/T3r:trend_sst_1950_2014:mean_ratio | 0.734 | 0.716 |
| EMU/T3r:trend_sst_1950_2014:sd_ratio | 0.618 | 0.829 |
| EMU/T3r:trend_sst_1979_2014:ref_inside_5_95 | 2/25 | 9/25 |
| EMU/T3r:trend_sst_1979_2014:mean_ratio | 0.639 | 0.609 |
| EMU/T3r:trend_sst_1979_2014:sd_ratio | 1.138 | 1.105 |
| EMU/T3r:trend_sst_2015_2024:ref_inside_5_95 | 20/25 | 18/25 |
| EMU/T3r:trend_sst_2015_2024:mean_ratio | 0.670 | 0.927 |
| EMU/T3r:trend_sst_2015_2024:sd_ratio | 0.918 | 0.758 |
| EMU/T3r:resid_sd_sst_1950_1989 | 0.617 | 0.583 |
| EMU/T3r:resid_sd_sst_1990_2014 | 0.806 | 0.796 |
| EMU/T3r:ice_Sep_mean_1981_2010:ref_inside_5_95 | 3/25 | 3/25 |
| EMU/T3r:ice_Sep_mean_1981_2010:mean_ratio | 1.155 | 1.183 |
| EMU/T3r:ice_Sep_mean_1981_2010:sd_ratio | 0.870 | 0.826 |
| EMU/T3r:ice_Sep_trend_1979_2014:ref_inside_5_95 | 1/25 | 1/25 |
| EMU/T3r:ice_Sep_trend_1979_2014:mean_ratio | 0.335 | 0.247 |
| EMU/T3r:ice_Sep_trend_1979_2014:sd_ratio | 1.023 | 1.051 |
| EMU/T3r:ice_Sep_trend_2015_2024:ref_inside_5_95 | 23/25 | 25/25 |
| EMU/T3r:ice_Sep_trend_2015_2024:mean_ratio | 0.553 | 1.118 |
| EMU/T3r:ice_Sep_trend_2015_2024:sd_ratio | 1.499 | 1.533 |
| EMU/T3r:ice_Mar_mean_1981_2010:ref_inside_5_95 | 10/25 | 14/25 |
| EMU/T3r:ice_Mar_mean_1981_2010:mean_ratio | 0.983 | 0.984 |
| EMU/T3r:ice_Mar_mean_1981_2010:sd_ratio | 0.571 | 0.580 |
| EMU/T3r:ice_Mar_trend_1979_2014:ref_inside_5_95 | 7/25 | 6/25 |
| EMU/T3r:ice_Mar_trend_1979_2014:mean_ratio | 0.476 | 0.413 |
| EMU/T3r:ice_Mar_trend_1979_2014:sd_ratio | 0.773 | 0.825 |
| EMU/T3r:ice_Mar_trend_2015_2024:ref_inside_5_95 | 17/25 | 16/25 |
| EMU/T3r:ice_Mar_trend_2015_2024:mean_ratio | 0.570 | 1.056 |
| EMU/T3r:ice_Mar_trend_2015_2024:sd_ratio | 0.827 | 0.697 |
| EMU/T3r:nino34_sd_1950_2014:mean_ratio | 0.993 | None |
