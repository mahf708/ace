# ENS25 metrics, SMOKE-roll-rc3  (SMOKE TEST: stand-in runs, NOT the ENS25 design)

EMU = roll-rc3 (n=8, members [1, 2, 3, 4, 5, 6, 7, 8]), all-member coverage 1940-2063.
OLD = manuscript rc3 ENS25 (25 x 1950-2064 from 0101), T1/T2/T3 = snapshot score.json (not recomputed);
T3r = T3 recomputed here from le_series/le_extra (port check). Values: mean (sd, n) over members.

| metric | EMU new | OLD rc3 ENS25 | T1 | T2 | T3 (snapshot) | T3r (recomputed) |
|---|---|---|---|---|---|---|
| trend_t2m_1950_2014 | +0.1259 (sd 0.0112, n=8) | +0.1221 (sd 0.0099, n=25) | +0.1451 (sd 0.0244, n=3) | +0.1510 (sd 0.0192, n=4) | +0.1551 (sd 0.0179, n=25) | +0.1551 (sd 0.0179, n=25) |
| trend_t2m_1979_2014 | +0.1751 (sd 0.0384, n=8) | +0.1625 (sd 0.0283, n=25) | +0.2424 (sd 0.0339, n=3) | +0.2373 (sd 0.0271, n=4) | +0.2571 (sd 0.0309, n=25) | +0.2571 (sd 0.0309, n=25) |
| trend_t2m_2015_2063 | +0.3424 (sd 0.0375, n=8) | +0.3692 (sd 0.0278, n=25) | +0.3348 (n=1) | +0.3279 (sd 0.0247, n=4) | - | - |
| trend_sst_1950_2014 | +0.0715 (sd 0.0097, n=8) | +0.0671 (sd 0.0091, n=25) | +0.0990 (sd 0.0058, n=2) | +0.0889 (sd 0.0112, n=4) | +0.0938 (sd 0.0109, n=25) | +0.0938 (sd 0.0109, n=25) |
| trend_sst_1979_2014 | +0.1123 (sd 0.0315, n=8) | +0.0976 (sd 0.0247, n=25) | +0.1557 (sd 0.0193, n=2) | +0.1444 (sd 0.0140, n=4) | +0.1604 (sd 0.0223, n=25) | +0.1604 (sd 0.0223, n=25) |
| resid_sd_t2m_1950_1989 | 0.0773 | 0.0708 | 0.1580 | 0.1157 | 0.1164 | 0.1164 |
| resid_sd_t2m_1990_2014 | 0.0974 | 0.0931 | 0.2352 | 0.0936 | 0.1107 | 0.1107 |
| resid_sd_sst_1950_1989 | 0.0564 | 0.0504 | nan | 0.0766 | 0.0865 | 0.0865 |
| ice_Sep_mean_1981_2010 | +4.2114 (sd 0.2414, n=8) | +4.3130 (sd 0.2115, n=25) | +3.4204 (sd 0.0729, n=2) | +3.5703 (sd 0.3876, n=4) | +3.6470 (sd 0.2562, n=25) | +3.6515 (sd 0.2560, n=25) |
| ice_Sep_trend_1979_2014 | -0.3251 (sd 0.2385, n=8) | -0.2376 (sd 0.2027, n=25) | -0.9399 (sd 0.2056, n=2) | -0.9235 (sd 0.0935, n=4) | -0.9602 (sd 0.1929, n=25) | -0.9594 (sd 0.1926, n=25) |
| ice_Mar_mean_1981_2010 | +15.1502 (sd 0.1261, n=8) | +15.2718 (sd 0.1275, n=25) | +14.8913 (sd 0.0793, n=2) | +15.0752 (sd 0.2915, n=4) | +15.5183 (sd 0.2200, n=25) | +15.5180 (sd 0.2200, n=25) |
| ice_Mar_trend_1979_2014 | -0.2271 (sd 0.1118, n=8) | -0.2014 (sd 0.1267, n=25) | -0.4394 (sd 0.2126, n=2) | -0.4214 (sd 0.2223, n=4) | -0.4874 (sd 0.1535, n=25) | -0.4873 (sd 0.1535, n=25) |
| ice_Sep_trend_2015_2063 | -0.5164 (sd 0.2652, n=8) | -0.7296 (sd 0.1531, n=25) | -0.3723 (n=1) | -0.3946 (sd 0.0634, n=4) | - | - |
| nino34_sd_1950_2014 | +1.2995 (sd 0.0702, n=8) | +1.3043 (sd 0.1031, n=25) | +1.3343 (sd 0.0445, n=2) | +1.2251 (sd 0.0486, n=4) | +1.2928 (sd 0.1129, n=25) | +1.2917 (sd 0.1128, n=25) |
| nino34_spectrum_1950_2014 | peak 2.95 yr, 2-3yr share 0.638 | peak 2.83 yr, 2-3yr share 0.669 | peak 3.10 yr, 2-3yr share 0.546 | peak 2.41 yr, 2-3yr share 0.517 | peak 3.10 yr, 2-3yr share 0.516 | peak 3.10 yr, 2-3yr share 0.516 |
| sst_map2_resid_sd_ratio_T3_1950_2014 | land_median 0.794, ocean_median 0.890, trop_ocean_median 0.901 | land_median 0.799, ocean_median 0.893, trop_ocean_median 0.903 | | | - | |
| t2m_map2_resid_sd_ratio_T3_1950_2014 | land_median 0.795, ocean_median 0.841, trop_ocean_median 0.858 | land_median 0.810, ocean_median 0.846, trop_ocean_median 0.859 | | | - | |
| toe_land_fraction_emerged | 2000 0.007, 2010 0.268, 2024 0.899, 2040 0.980, 2050 0.998 | 2000 0.008, 2010 0.233, 2024 0.885, 2040 0.991, 2050 0.998 | | | 2000 0.048, 2010 0.399, 2024 0.790 | |
| toe_note | 8 members (old: 25); noise threshold not size-matched | - | | | - | |

## Ratios (new EMU vs references; old ratios from the snapshot for the same key)

| key | new | old (rc3 ENS25) |
|---|---|---|
| EMU/T1:trend_t2m_1950_2014:ref_inside_5_95 | 1/3 | 1/3 |
| EMU/T1:trend_t2m_1950_2014:mean_ratio | 0.868 | 0.842 |
| EMU/T1:trend_t2m_1950_2014:sd_ratio | 0.457 | 0.405 |
| EMU/T1:trend_t2m_1979_2014:ref_inside_5_95 | 2/3 | 0/3 |
| EMU/T1:trend_t2m_1979_2014:mean_ratio | 0.722 | 0.670 |
| EMU/T1:trend_t2m_1979_2014:sd_ratio | 1.130 | 0.835 |
| EMU/T1:trend_t2m_2015_2024:ref_inside_5_95 | 1/3 | 1/3 |
| EMU/T1:trend_t2m_2015_2024:mean_ratio | 0.751 | 0.721 |
| EMU/T1:trend_t2m_2015_2024:sd_ratio | 0.692 | 1.530 |
| EMU/T1:resid_sd_t2m_1950_1989 | 0.489 | 0.448 |
| EMU/T1:resid_sd_t2m_1990_2014 | 0.414 | 0.396 |
| EMU/T1:trend_sst_1950_2014:ref_inside_5_95 | 0/2 | 0/2 |
| EMU/T1:trend_sst_1950_2014:mean_ratio | 0.722 | 0.678 |
| EMU/T1:trend_sst_1979_2014:ref_inside_5_95 | 1/2 | 1/2 |
| EMU/T1:trend_sst_1979_2014:mean_ratio | 0.721 | 0.627 |
| EMU/T1:trend_sst_2015_2024:ref_inside_5_95 | 0/2 | 2/2 |
| EMU/T1:trend_sst_2015_2024:mean_ratio | 0.737 | 0.743 |
| EMU/T1:ice_Sep_mean_1981_2010:ref_inside_5_95 | 0/2 | 0/2 |
| EMU/T1:ice_Sep_mean_1981_2010:mean_ratio | 1.231 | 1.261 |
| EMU/T1:ice_Sep_trend_1979_2014:ref_inside_5_95 | 0/2 | 0/2 |
| EMU/T1:ice_Sep_trend_1979_2014:mean_ratio | 0.346 | 0.253 |
| EMU/T1:ice_Sep_trend_2015_2024:ref_inside_5_95 | 1/2 | 1/2 |
| EMU/T1:ice_Sep_trend_2015_2024:mean_ratio | -2.980 | -3.617 |
| EMU/T1:ice_Mar_mean_1981_2010:ref_inside_5_95 | 0/2 | 0/2 |
| EMU/T1:ice_Mar_mean_1981_2010:mean_ratio | 1.017 | 1.026 |
| EMU/T1:ice_Mar_trend_1979_2014:ref_inside_5_95 | 1/2 | 1/2 |
| EMU/T1:ice_Mar_trend_1979_2014:mean_ratio | 0.517 | 0.458 |
| EMU/T1:ice_Mar_trend_2015_2024:ref_inside_5_95 | 0/2 | 0/2 |
| EMU/T1:ice_Mar_trend_2015_2024:mean_ratio | 1.478 | 1.250 |
| EMU/T1:nino34_sd_1950_2014:mean_ratio | 0.974 | None |
| EMU/T2:trend_t2m_1950_2014:ref_inside_5_95 | 1/4 | 1/4 |
| EMU/T2:trend_t2m_1950_2014:mean_ratio | 0.834 | 0.809 |
| EMU/T2:trend_t2m_1950_2014:sd_ratio | 0.583 | 0.516 |
| EMU/T2:trend_t2m_1979_2014:ref_inside_5_95 | 2/4 | 1/4 |
| EMU/T2:trend_t2m_1979_2014:mean_ratio | 0.738 | 0.685 |
| EMU/T2:trend_t2m_1979_2014:sd_ratio | 1.415 | 1.044 |
| EMU/T2:trend_t2m_2015_2024:ref_inside_5_95 | 2/4 | 2/4 |
| EMU/T2:trend_t2m_2015_2024:mean_ratio | 0.814 | 0.782 |
| EMU/T2:trend_t2m_2015_2024:sd_ratio | 1.332 | 2.943 |
| EMU/T2:trend_t2m_2015_2063:ref_inside_5_95 | 4/4 | 2/4 |
| EMU/T2:trend_t2m_2015_2063:mean_ratio | 1.044 | 1.126 |
| EMU/T2:trend_t2m_2015_2063:sd_ratio | 1.519 | 1.126 |
| EMU/T2:resid_sd_t2m_1950_1989 | 0.668 | 0.612 |
| EMU/T2:resid_sd_t2m_1990_2014 | 1.041 | 0.995 |
| EMU/T2:trend_sst_1950_2014:ref_inside_5_95 | 1/4 | 1/4 |
| EMU/T2:trend_sst_1950_2014:mean_ratio | 0.804 | 0.755 |
| EMU/T2:trend_sst_1950_2014:sd_ratio | 0.868 | 0.811 |
| EMU/T2:trend_sst_1979_2014:ref_inside_5_95 | 3/4 | 3/4 |
| EMU/T2:trend_sst_1979_2014:mean_ratio | 0.778 | 0.676 |
| EMU/T2:trend_sst_1979_2014:sd_ratio | 2.256 | 1.766 |
| EMU/T2:trend_sst_2015_2024:ref_inside_5_95 | 2/4 | 4/4 |
| EMU/T2:trend_sst_2015_2024:mean_ratio | 0.791 | 0.797 |
| EMU/T2:trend_sst_2015_2024:sd_ratio | 0.987 | 2.444 |
| EMU/T2:trend_sst_2015_2063:ref_inside_5_95 | 4/4 | 2/4 |
| EMU/T2:trend_sst_2015_2063:mean_ratio | 1.055 | 1.161 |
| EMU/T2:trend_sst_2015_2063:sd_ratio | 2.050 | 1.686 |
| EMU/T2:resid_sd_sst_1950_1989 | 0.736 | 0.657 |
| EMU/T2:resid_sd_sst_1990_2014 | 1.186 | 1.022 |
| EMU/T2:ice_Sep_mean_1981_2010:ref_inside_5_95 | 0/4 | 0/4 |
| EMU/T2:ice_Sep_mean_1981_2010:mean_ratio | 1.180 | 1.208 |
| EMU/T2:ice_Sep_mean_1981_2010:sd_ratio | 0.623 | 0.546 |
| EMU/T2:ice_Sep_trend_1979_2014:ref_inside_5_95 | 0/4 | 0/4 |
| EMU/T2:ice_Sep_trend_1979_2014:mean_ratio | 0.352 | 0.257 |
| EMU/T2:ice_Sep_trend_1979_2014:sd_ratio | 2.551 | 2.168 |
| EMU/T2:ice_Sep_trend_2015_2063:ref_inside_5_95 | 4/4 | 0/4 |
| EMU/T2:ice_Sep_trend_2015_2063:mean_ratio | 1.308 | 1.849 |
| EMU/T2:ice_Sep_trend_2015_2063:sd_ratio | 4.181 | 2.415 |
| EMU/T2:ice_Sep_trend_2015_2024:ref_inside_5_95 | 3/4 | 4/4 |
| EMU/T2:ice_Sep_trend_2015_2024:mean_ratio | 0.645 | 0.783 |
| EMU/T2:ice_Sep_trend_2015_2024:sd_ratio | 4.057 | 8.648 |
| EMU/T2:ice_Mar_mean_1981_2010:ref_inside_5_95 | 1/4 | 2/4 |
| EMU/T2:ice_Mar_mean_1981_2010:mean_ratio | 1.005 | 1.013 |
| EMU/T2:ice_Mar_mean_1981_2010:sd_ratio | 0.433 | 0.437 |
| EMU/T2:ice_Mar_trend_1979_2014:ref_inside_5_95 | 2/4 | 3/4 |
| EMU/T2:ice_Mar_trend_1979_2014:mean_ratio | 0.539 | 0.478 |
| EMU/T2:ice_Mar_trend_1979_2014:sd_ratio | 0.503 | 0.570 |
| EMU/T2:ice_Mar_trend_2015_2063:ref_inside_5_95 | 4/4 | 2/4 |
| EMU/T2:ice_Mar_trend_2015_2063:mean_ratio | 0.987 | 1.242 |
| EMU/T2:ice_Mar_trend_2015_2063:sd_ratio | 0.959 | 0.778 |
| EMU/T2:ice_Mar_trend_2015_2024:ref_inside_5_95 | 2/4 | 3/4 |
| EMU/T2:ice_Mar_trend_2015_2024:mean_ratio | 0.769 | 0.650 |
| EMU/T2:ice_Mar_trend_2015_2024:sd_ratio | 0.499 | 0.776 |
| EMU/T2:nino34_sd_1950_2014:mean_ratio | 1.061 | None |
| EMU/T3:trend_t2m_1950_2014:ref_inside_5_95 | 6/25 | 6/25 |
| EMU/T3:trend_t2m_1950_2014:mean_ratio | 0.812 | 0.787 |
| EMU/T3:trend_t2m_1950_2014:sd_ratio | 0.626 | 0.554 |
| EMU/T3:trend_t2m_1979_2014:ref_inside_5_95 | 5/25 | 2/25 |
| EMU/T3:trend_t2m_1979_2014:mean_ratio | 0.681 | 0.632 |
| EMU/T3:trend_t2m_1979_2014:sd_ratio | 1.240 | 0.915 |
| EMU/T3:trend_t2m_2015_2024:ref_inside_5_95 | 8/25 | 16/25 |
| EMU/T3:trend_t2m_2015_2024:mean_ratio | 1.014 | 0.974 |
| EMU/T3:trend_t2m_2015_2024:sd_ratio | 0.310 | 0.684 |
| EMU/T3:resid_sd_t2m_1950_1989 | 0.664 | 0.608 |
| EMU/T3:resid_sd_t2m_1990_2014 | 0.880 | 0.842 |
| EMU/T3:trend_sst_1950_2014:ref_inside_5_95 | 7/25 | 3/25 |
| EMU/T3:trend_sst_1950_2014:mean_ratio | 0.762 | 0.716 |
| EMU/T3:trend_sst_1950_2014:sd_ratio | 0.890 | 0.829 |
| EMU/T3:trend_sst_1979_2014:ref_inside_5_95 | 10/25 | 9/25 |
| EMU/T3:trend_sst_1979_2014:mean_ratio | 0.700 | 0.609 |
| EMU/T3:trend_sst_1979_2014:sd_ratio | 1.410 | 1.105 |
| EMU/T3:trend_sst_2015_2024:ref_inside_5_95 | 10/25 | 18/25 |
| EMU/T3:trend_sst_2015_2024:mean_ratio | 0.919 | 0.927 |
| EMU/T3:trend_sst_2015_2024:sd_ratio | 0.306 | 0.758 |
| EMU/T3:resid_sd_sst_1950_1989 | 0.652 | 0.583 |
| EMU/T3:resid_sd_sst_1990_2014 | 0.925 | 0.796 |
| EMU/T3:ice_Sep_mean_1981_2010:ref_inside_5_95 | 3/25 | 3/25 |
| EMU/T3:ice_Sep_mean_1981_2010:mean_ratio | 1.155 | 1.183 |
| EMU/T3:ice_Sep_mean_1981_2010:sd_ratio | 0.942 | 0.826 |
| EMU/T3:ice_Sep_trend_1979_2014:ref_inside_5_95 | 2/25 | 1/25 |
| EMU/T3:ice_Sep_trend_1979_2014:mean_ratio | 0.339 | 0.247 |
| EMU/T3:ice_Sep_trend_1979_2014:sd_ratio | 1.236 | 1.051 |
| EMU/T3:ice_Sep_trend_2015_2024:ref_inside_5_95 | 17/25 | 25/25 |
| EMU/T3:ice_Sep_trend_2015_2024:mean_ratio | 0.921 | 1.118 |
| EMU/T3:ice_Sep_trend_2015_2024:sd_ratio | 0.719 | 1.533 |
| EMU/T3:ice_Mar_mean_1981_2010:ref_inside_5_95 | 6/25 | 14/25 |
| EMU/T3:ice_Mar_mean_1981_2010:mean_ratio | 0.976 | 0.984 |
| EMU/T3:ice_Mar_mean_1981_2010:sd_ratio | 0.573 | 0.580 |
| EMU/T3:ice_Mar_trend_1979_2014:ref_inside_5_95 | 5/25 | 6/25 |
| EMU/T3:ice_Mar_trend_1979_2014:mean_ratio | 0.466 | 0.413 |
| EMU/T3:ice_Mar_trend_1979_2014:sd_ratio | 0.728 | 0.825 |
| EMU/T3:ice_Mar_trend_2015_2024:ref_inside_5_95 | 14/25 | 16/25 |
| EMU/T3:ice_Mar_trend_2015_2024:mean_ratio | 1.249 | 1.056 |
| EMU/T3:ice_Mar_trend_2015_2024:sd_ratio | 0.449 | 0.697 |
| EMU/T3:nino34_sd_1950_2014:mean_ratio | 1.005 | None |
| EMU/T3r:trend_t2m_1950_2014:ref_inside_5_95 | 6/25 | 6/25 |
| EMU/T3r:trend_t2m_1950_2014:mean_ratio | 0.812 | 0.787 |
| EMU/T3r:trend_t2m_1950_2014:sd_ratio | 0.626 | 0.554 |
| EMU/T3r:trend_t2m_1979_2014:ref_inside_5_95 | 5/25 | 2/25 |
| EMU/T3r:trend_t2m_1979_2014:mean_ratio | 0.681 | 0.632 |
| EMU/T3r:trend_t2m_1979_2014:sd_ratio | 1.240 | 0.915 |
| EMU/T3r:trend_t2m_2015_2024:ref_inside_5_95 | 8/25 | 16/25 |
| EMU/T3r:trend_t2m_2015_2024:mean_ratio | 1.014 | 0.974 |
| EMU/T3r:trend_t2m_2015_2024:sd_ratio | 0.310 | 0.684 |
| EMU/T3r:resid_sd_t2m_1950_1989 | 0.664 | 0.608 |
| EMU/T3r:resid_sd_t2m_1990_2014 | 0.880 | 0.842 |
| EMU/T3r:trend_sst_1950_2014:ref_inside_5_95 | 7/25 | 3/25 |
| EMU/T3r:trend_sst_1950_2014:mean_ratio | 0.762 | 0.716 |
| EMU/T3r:trend_sst_1950_2014:sd_ratio | 0.890 | 0.829 |
| EMU/T3r:trend_sst_1979_2014:ref_inside_5_95 | 10/25 | 9/25 |
| EMU/T3r:trend_sst_1979_2014:mean_ratio | 0.700 | 0.609 |
| EMU/T3r:trend_sst_1979_2014:sd_ratio | 1.410 | 1.105 |
| EMU/T3r:trend_sst_2015_2024:ref_inside_5_95 | 10/25 | 18/25 |
| EMU/T3r:trend_sst_2015_2024:mean_ratio | 0.919 | 0.927 |
| EMU/T3r:trend_sst_2015_2024:sd_ratio | 0.306 | 0.758 |
| EMU/T3r:resid_sd_sst_1950_1989 | 0.652 | 0.583 |
| EMU/T3r:resid_sd_sst_1990_2014 | 0.925 | 0.796 |
| EMU/T3r:ice_Sep_mean_1981_2010:ref_inside_5_95 | 3/25 | 3/25 |
| EMU/T3r:ice_Sep_mean_1981_2010:mean_ratio | 1.153 | 1.183 |
| EMU/T3r:ice_Sep_mean_1981_2010:sd_ratio | 0.943 | 0.826 |
| EMU/T3r:ice_Sep_trend_1979_2014:ref_inside_5_95 | 2/25 | 1/25 |
| EMU/T3r:ice_Sep_trend_1979_2014:mean_ratio | 0.339 | 0.247 |
| EMU/T3r:ice_Sep_trend_1979_2014:sd_ratio | 1.238 | 1.051 |
| EMU/T3r:ice_Sep_trend_2015_2024:ref_inside_5_95 | 17/25 | 25/25 |
| EMU/T3r:ice_Sep_trend_2015_2024:mean_ratio | 0.923 | 1.118 |
| EMU/T3r:ice_Sep_trend_2015_2024:sd_ratio | 0.720 | 1.533 |
| EMU/T3r:ice_Mar_mean_1981_2010:ref_inside_5_95 | 6/25 | 14/25 |
| EMU/T3r:ice_Mar_mean_1981_2010:mean_ratio | 0.976 | 0.984 |
| EMU/T3r:ice_Mar_mean_1981_2010:sd_ratio | 0.573 | 0.580 |
| EMU/T3r:ice_Mar_trend_1979_2014:ref_inside_5_95 | 5/25 | 6/25 |
| EMU/T3r:ice_Mar_trend_1979_2014:mean_ratio | 0.466 | 0.413 |
| EMU/T3r:ice_Mar_trend_1979_2014:sd_ratio | 0.728 | 0.825 |
| EMU/T3r:ice_Mar_trend_2015_2024:ref_inside_5_95 | 14/25 | 16/25 |
| EMU/T3r:ice_Mar_trend_2015_2024:mean_ratio | 1.249 | 1.056 |
| EMU/T3r:ice_Mar_trend_2015_2024:sd_ratio | 0.449 | 0.697 |
| EMU/T3r:nino34_sd_1950_2014:mean_ratio | 1.006 | None |
