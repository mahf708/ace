# ENS25 metrics, SMOKE-roll-a3e6-orc3  (SMOKE TEST: stand-in runs, NOT the ENS25 design)

EMU = roll-a3e6-orc3 (n=8, members [1, 2, 3, 4, 5, 6, 7, 8]), all-member coverage 1940-2063.
OLD = manuscript rc3 ENS25 (25 x 1950-2064 from 0101), T1/T2/T3 = snapshot score.json (not recomputed);
T3r = T3 recomputed here from le_series/le_extra (port check). Values: mean (sd, n) over members.

| metric | EMU new | OLD rc3 ENS25 | T1 | T2 | T3 (snapshot) | T3r (recomputed) |
|---|---|---|---|---|---|---|
| trend_t2m_1950_2014 | +0.1250 (sd 0.0075, n=8) | +0.1221 (sd 0.0099, n=25) | +0.1451 (sd 0.0244, n=3) | +0.1510 (sd 0.0192, n=4) | +0.1551 (sd 0.0179, n=25) | +0.1551 (sd 0.0179, n=25) |
| trend_t2m_1979_2014 | +0.1701 (sd 0.0185, n=8) | +0.1625 (sd 0.0283, n=25) | +0.2424 (sd 0.0339, n=3) | +0.2373 (sd 0.0271, n=4) | +0.2571 (sd 0.0309, n=25) | +0.2571 (sd 0.0309, n=25) |
| trend_t2m_2015_2063 | +0.3551 (sd 0.0173, n=8) | +0.3692 (sd 0.0278, n=25) | +0.3348 (n=1) | +0.3279 (sd 0.0247, n=4) | - | - |
| trend_sst_1950_2014 | +0.0694 (sd 0.0065, n=8) | +0.0671 (sd 0.0091, n=25) | +0.0990 (sd 0.0058, n=2) | +0.0889 (sd 0.0112, n=4) | +0.0938 (sd 0.0109, n=25) | +0.0938 (sd 0.0109, n=25) |
| trend_sst_1979_2014 | +0.1072 (sd 0.0232, n=8) | +0.0976 (sd 0.0247, n=25) | +0.1557 (sd 0.0193, n=2) | +0.1444 (sd 0.0140, n=4) | +0.1604 (sd 0.0223, n=25) | +0.1604 (sd 0.0223, n=25) |
| resid_sd_t2m_1950_1989 | 0.0588 | 0.0708 | 0.1580 | 0.1157 | 0.1164 | 0.1164 |
| resid_sd_t2m_1990_2014 | 0.0692 | 0.0931 | 0.2352 | 0.0936 | 0.1107 | 0.1107 |
| resid_sd_sst_1950_1989 | 0.0509 | 0.0504 | nan | 0.0766 | 0.0865 | 0.0865 |
| ice_Sep_mean_1981_2010 | +4.1795 (sd 0.1624, n=8) | +4.3130 (sd 0.2115, n=25) | +3.4204 (sd 0.0729, n=2) | +3.5703 (sd 0.3876, n=4) | +3.6470 (sd 0.2562, n=25) | +3.6515 (sd 0.2560, n=25) |
| ice_Sep_trend_1979_2014 | -0.2739 (sd 0.1244, n=8) | -0.2376 (sd 0.2027, n=25) | -0.9399 (sd 0.2056, n=2) | -0.9235 (sd 0.0935, n=4) | -0.9602 (sd 0.1929, n=25) | -0.9594 (sd 0.1926, n=25) |
| ice_Mar_mean_1981_2010 | +15.0036 (sd 0.1248, n=8) | +15.2718 (sd 0.1275, n=25) | +14.8913 (sd 0.0793, n=2) | +15.0752 (sd 0.2915, n=4) | +15.5183 (sd 0.2200, n=25) | +15.5180 (sd 0.2200, n=25) |
| ice_Mar_trend_1979_2014 | -0.1795 (sd 0.0624, n=8) | -0.2014 (sd 0.1267, n=25) | -0.4394 (sd 0.2126, n=2) | -0.4214 (sd 0.2223, n=4) | -0.4874 (sd 0.1535, n=25) | -0.4873 (sd 0.1535, n=25) |
| ice_Sep_trend_2015_2063 | -0.5813 (sd 0.1066, n=8) | -0.7296 (sd 0.1531, n=25) | -0.3723 (n=1) | -0.3946 (sd 0.0634, n=4) | - | - |
| nino34_sd_1950_2014 | +1.0112 (sd 0.0883, n=8) | +1.3043 (sd 0.1031, n=25) | +1.3343 (sd 0.0445, n=2) | +1.2251 (sd 0.0486, n=4) | +1.2928 (sd 0.1129, n=25) | +1.2917 (sd 0.1128, n=25) |
| nino34_spectrum_1950_2014 | peak 2.41 yr, 2-3yr share 0.661 | peak 2.83 yr, 2-3yr share 0.669 | peak 3.10 yr, 2-3yr share 0.546 | peak 2.41 yr, 2-3yr share 0.517 | peak 3.10 yr, 2-3yr share 0.516 | peak 3.10 yr, 2-3yr share 0.516 |
| sst_map2_resid_sd_ratio_T3_1950_2014 | land_median 0.734, ocean_median 0.825, trop_ocean_median 0.804 | land_median 0.799, ocean_median 0.893, trop_ocean_median 0.903 | | | - | |
| t2m_map2_resid_sd_ratio_T3_1950_2014 | land_median 0.739, ocean_median 0.766, trop_ocean_median 0.743 | land_median 0.810, ocean_median 0.846, trop_ocean_median 0.859 | | | - | |
| toe_land_fraction_emerged | 2000 0.153, 2010 0.465, 2024 0.938, 2040 0.996, 2050 1.000 | 2000 0.008, 2010 0.233, 2024 0.885, 2040 0.991, 2050 0.998 | | | 2000 0.048, 2010 0.399, 2024 0.790 | |
| toe_note | 8 members (old: 25); noise threshold not size-matched | - | | | - | |

## Ratios (new EMU vs references; old ratios from the snapshot for the same key)

| key | new | old (rc3 ENS25) |
|---|---|---|
| EMU/T1:trend_t2m_1950_2014:ref_inside_5_95 | 1/3 | 1/3 |
| EMU/T1:trend_t2m_1950_2014:mean_ratio | 0.862 | 0.842 |
| EMU/T1:trend_t2m_1950_2014:sd_ratio | 0.307 | 0.405 |
| EMU/T1:trend_t2m_1979_2014:ref_inside_5_95 | 0/3 | 0/3 |
| EMU/T1:trend_t2m_1979_2014:mean_ratio | 0.701 | 0.670 |
| EMU/T1:trend_t2m_1979_2014:sd_ratio | 0.546 | 0.835 |
| EMU/T1:trend_t2m_2015_2024:ref_inside_5_95 | 3/3 | 1/3 |
| EMU/T1:trend_t2m_2015_2024:mean_ratio | 0.826 | 0.721 |
| EMU/T1:trend_t2m_2015_2024:sd_ratio | 2.078 | 1.530 |
| EMU/T1:resid_sd_t2m_1950_1989 | 0.372 | 0.448 |
| EMU/T1:resid_sd_t2m_1990_2014 | 0.294 | 0.396 |
| EMU/T1:trend_sst_1950_2014:ref_inside_5_95 | 0/2 | 0/2 |
| EMU/T1:trend_sst_1950_2014:mean_ratio | 0.702 | 0.678 |
| EMU/T1:trend_sst_1979_2014:ref_inside_5_95 | 0/2 | 1/2 |
| EMU/T1:trend_sst_1979_2014:mean_ratio | 0.688 | 0.627 |
| EMU/T1:trend_sst_2015_2024:ref_inside_5_95 | 2/2 | 2/2 |
| EMU/T1:trend_sst_2015_2024:mean_ratio | 0.895 | 0.743 |
| EMU/T1:ice_Sep_mean_1981_2010:ref_inside_5_95 | 0/2 | 0/2 |
| EMU/T1:ice_Sep_mean_1981_2010:mean_ratio | 1.222 | 1.261 |
| EMU/T1:ice_Sep_trend_1979_2014:ref_inside_5_95 | 0/2 | 0/2 |
| EMU/T1:ice_Sep_trend_1979_2014:mean_ratio | 0.291 | 0.253 |
| EMU/T1:ice_Sep_trend_2015_2024:ref_inside_5_95 | 1/2 | 1/2 |
| EMU/T1:ice_Sep_trend_2015_2024:mean_ratio | -4.633 | -3.617 |
| EMU/T1:ice_Mar_mean_1981_2010:ref_inside_5_95 | 1/2 | 0/2 |
| EMU/T1:ice_Mar_mean_1981_2010:mean_ratio | 1.008 | 1.026 |
| EMU/T1:ice_Mar_trend_1979_2014:ref_inside_5_95 | 0/2 | 1/2 |
| EMU/T1:ice_Mar_trend_1979_2014:mean_ratio | 0.408 | 0.458 |
| EMU/T1:ice_Mar_trend_2015_2024:ref_inside_5_95 | 0/2 | 0/2 |
| EMU/T1:ice_Mar_trend_2015_2024:mean_ratio | 1.927 | 1.250 |
| EMU/T1:nino34_sd_1950_2014:mean_ratio | 0.758 | None |
| EMU/T2:trend_t2m_1950_2014:ref_inside_5_95 | 1/4 | 1/4 |
| EMU/T2:trend_t2m_1950_2014:mean_ratio | 0.828 | 0.809 |
| EMU/T2:trend_t2m_1950_2014:sd_ratio | 0.391 | 0.516 |
| EMU/T2:trend_t2m_1979_2014:ref_inside_5_95 | 0/4 | 1/4 |
| EMU/T2:trend_t2m_1979_2014:mean_ratio | 0.717 | 0.685 |
| EMU/T2:trend_t2m_1979_2014:sd_ratio | 0.684 | 1.044 |
| EMU/T2:trend_t2m_2015_2024:ref_inside_5_95 | 4/4 | 2/4 |
| EMU/T2:trend_t2m_2015_2024:mean_ratio | 0.896 | 0.782 |
| EMU/T2:trend_t2m_2015_2024:sd_ratio | 3.998 | 2.943 |
| EMU/T2:trend_t2m_2015_2063:ref_inside_5_95 | 2/4 | 2/4 |
| EMU/T2:trend_t2m_2015_2063:mean_ratio | 1.083 | 1.126 |
| EMU/T2:trend_t2m_2015_2063:sd_ratio | 0.701 | 1.126 |
| EMU/T2:resid_sd_t2m_1950_1989 | 0.508 | 0.612 |
| EMU/T2:resid_sd_t2m_1990_2014 | 0.740 | 0.995 |
| EMU/T2:trend_sst_1950_2014:ref_inside_5_95 | 1/4 | 1/4 |
| EMU/T2:trend_sst_1950_2014:mean_ratio | 0.781 | 0.755 |
| EMU/T2:trend_sst_1950_2014:sd_ratio | 0.579 | 0.811 |
| EMU/T2:trend_sst_1979_2014:ref_inside_5_95 | 2/4 | 3/4 |
| EMU/T2:trend_sst_1979_2014:mean_ratio | 0.742 | 0.676 |
| EMU/T2:trend_sst_1979_2014:sd_ratio | 1.661 | 1.766 |
| EMU/T2:trend_sst_2015_2024:ref_inside_5_95 | 4/4 | 4/4 |
| EMU/T2:trend_sst_2015_2024:mean_ratio | 0.960 | 0.797 |
| EMU/T2:trend_sst_2015_2024:sd_ratio | 3.232 | 2.444 |
| EMU/T2:trend_sst_2015_2063:ref_inside_5_95 | 3/4 | 2/4 |
| EMU/T2:trend_sst_2015_2063:mean_ratio | 1.067 | 1.161 |
| EMU/T2:trend_sst_2015_2063:sd_ratio | 1.269 | 1.686 |
| EMU/T2:resid_sd_sst_1950_1989 | 0.665 | 0.657 |
| EMU/T2:resid_sd_sst_1990_2014 | 0.874 | 1.022 |
| EMU/T2:ice_Sep_mean_1981_2010:ref_inside_5_95 | 0/4 | 0/4 |
| EMU/T2:ice_Sep_mean_1981_2010:mean_ratio | 1.171 | 1.208 |
| EMU/T2:ice_Sep_mean_1981_2010:sd_ratio | 0.419 | 0.546 |
| EMU/T2:ice_Sep_trend_1979_2014:ref_inside_5_95 | 0/4 | 0/4 |
| EMU/T2:ice_Sep_trend_1979_2014:mean_ratio | 0.297 | 0.257 |
| EMU/T2:ice_Sep_trend_1979_2014:sd_ratio | 1.331 | 2.168 |
| EMU/T2:ice_Sep_trend_2015_2063:ref_inside_5_95 | 1/4 | 0/4 |
| EMU/T2:ice_Sep_trend_2015_2063:mean_ratio | 1.473 | 1.849 |
| EMU/T2:ice_Sep_trend_2015_2063:sd_ratio | 1.681 | 2.415 |
| EMU/T2:ice_Sep_trend_2015_2024:ref_inside_5_95 | 4/4 | 4/4 |
| EMU/T2:ice_Sep_trend_2015_2024:mean_ratio | 1.002 | 0.783 |
| EMU/T2:ice_Sep_trend_2015_2024:sd_ratio | 9.335 | 8.648 |
| EMU/T2:ice_Mar_mean_1981_2010:ref_inside_5_95 | 0/4 | 2/4 |
| EMU/T2:ice_Mar_mean_1981_2010:mean_ratio | 0.995 | 1.013 |
| EMU/T2:ice_Mar_mean_1981_2010:sd_ratio | 0.428 | 0.437 |
| EMU/T2:ice_Mar_trend_1979_2014:ref_inside_5_95 | 1/4 | 3/4 |
| EMU/T2:ice_Mar_trend_1979_2014:mean_ratio | 0.426 | 0.478 |
| EMU/T2:ice_Mar_trend_1979_2014:sd_ratio | 0.281 | 0.570 |
| EMU/T2:ice_Mar_trend_2015_2063:ref_inside_5_95 | 1/4 | 2/4 |
| EMU/T2:ice_Mar_trend_2015_2063:mean_ratio | 1.100 | 1.242 |
| EMU/T2:ice_Mar_trend_2015_2063:sd_ratio | 0.516 | 0.778 |
| EMU/T2:ice_Mar_trend_2015_2024:ref_inside_5_95 | 2/4 | 3/4 |
| EMU/T2:ice_Mar_trend_2015_2024:mean_ratio | 1.003 | 0.650 |
| EMU/T2:ice_Mar_trend_2015_2024:sd_ratio | 0.482 | 0.776 |
| EMU/T2:nino34_sd_1950_2014:mean_ratio | 0.825 | None |
| EMU/T3:trend_t2m_1950_2014:ref_inside_5_95 | 4/25 | 6/25 |
| EMU/T3:trend_t2m_1950_2014:mean_ratio | 0.807 | 0.787 |
| EMU/T3:trend_t2m_1950_2014:sd_ratio | 0.421 | 0.554 |
| EMU/T3:trend_t2m_1979_2014:ref_inside_5_95 | 0/25 | 2/25 |
| EMU/T3:trend_t2m_1979_2014:mean_ratio | 0.661 | 0.632 |
| EMU/T3:trend_t2m_1979_2014:sd_ratio | 0.599 | 0.915 |
| EMU/T3:trend_t2m_2015_2024:ref_inside_5_95 | 21/25 | 16/25 |
| EMU/T3:trend_t2m_2015_2024:mean_ratio | 1.116 | 0.974 |
| EMU/T3:trend_t2m_2015_2024:sd_ratio | 0.929 | 0.684 |
| EMU/T3:resid_sd_t2m_1950_1989 | 0.505 | 0.608 |
| EMU/T3:resid_sd_t2m_1990_2014 | 0.625 | 0.842 |
| EMU/T3:trend_sst_1950_2014:ref_inside_5_95 | 1/25 | 3/25 |
| EMU/T3:trend_sst_1950_2014:mean_ratio | 0.741 | 0.716 |
| EMU/T3:trend_sst_1950_2014:sd_ratio | 0.594 | 0.829 |
| EMU/T3:trend_sst_1979_2014:ref_inside_5_95 | 4/25 | 9/25 |
| EMU/T3:trend_sst_1979_2014:mean_ratio | 0.668 | 0.609 |
| EMU/T3:trend_sst_1979_2014:sd_ratio | 1.038 | 1.105 |
| EMU/T3:trend_sst_2015_2024:ref_inside_5_95 | 20/25 | 18/25 |
| EMU/T3:trend_sst_2015_2024:mean_ratio | 1.116 | 0.927 |
| EMU/T3:trend_sst_2015_2024:sd_ratio | 1.002 | 0.758 |
| EMU/T3:resid_sd_sst_1950_1989 | 0.589 | 0.583 |
| EMU/T3:resid_sd_sst_1990_2014 | 0.682 | 0.796 |
| EMU/T3:ice_Sep_mean_1981_2010:ref_inside_5_95 | 3/25 | 3/25 |
| EMU/T3:ice_Sep_mean_1981_2010:mean_ratio | 1.146 | 1.183 |
| EMU/T3:ice_Sep_mean_1981_2010:sd_ratio | 0.634 | 0.826 |
| EMU/T3:ice_Sep_trend_1979_2014:ref_inside_5_95 | 0/25 | 1/25 |
| EMU/T3:ice_Sep_trend_1979_2014:mean_ratio | 0.285 | 0.247 |
| EMU/T3:ice_Sep_trend_1979_2014:sd_ratio | 0.645 | 1.051 |
| EMU/T3:ice_Sep_trend_2015_2024:ref_inside_5_95 | 23/25 | 25/25 |
| EMU/T3:ice_Sep_trend_2015_2024:mean_ratio | 1.432 | 1.118 |
| EMU/T3:ice_Sep_trend_2015_2024:sd_ratio | 1.655 | 1.533 |
| EMU/T3:ice_Mar_mean_1981_2010:ref_inside_5_95 | 1/25 | 14/25 |
| EMU/T3:ice_Mar_mean_1981_2010:mean_ratio | 0.967 | 0.984 |
| EMU/T3:ice_Mar_mean_1981_2010:sd_ratio | 0.568 | 0.580 |
| EMU/T3:ice_Mar_trend_1979_2014:ref_inside_5_95 | 1/25 | 6/25 |
| EMU/T3:ice_Mar_trend_1979_2014:mean_ratio | 0.368 | 0.413 |
| EMU/T3:ice_Mar_trend_1979_2014:sd_ratio | 0.407 | 0.825 |
| EMU/T3:ice_Mar_trend_2015_2024:ref_inside_5_95 | 11/25 | 16/25 |
| EMU/T3:ice_Mar_trend_2015_2024:mean_ratio | 1.628 | 1.056 |
| EMU/T3:ice_Mar_trend_2015_2024:sd_ratio | 0.433 | 0.697 |
| EMU/T3:nino34_sd_1950_2014:mean_ratio | 0.782 | None |
| EMU/T3r:trend_t2m_1950_2014:ref_inside_5_95 | 4/25 | 6/25 |
| EMU/T3r:trend_t2m_1950_2014:mean_ratio | 0.807 | 0.787 |
| EMU/T3r:trend_t2m_1950_2014:sd_ratio | 0.421 | 0.554 |
| EMU/T3r:trend_t2m_1979_2014:ref_inside_5_95 | 0/25 | 2/25 |
| EMU/T3r:trend_t2m_1979_2014:mean_ratio | 0.661 | 0.632 |
| EMU/T3r:trend_t2m_1979_2014:sd_ratio | 0.599 | 0.915 |
| EMU/T3r:trend_t2m_2015_2024:ref_inside_5_95 | 21/25 | 16/25 |
| EMU/T3r:trend_t2m_2015_2024:mean_ratio | 1.116 | 0.974 |
| EMU/T3r:trend_t2m_2015_2024:sd_ratio | 0.929 | 0.684 |
| EMU/T3r:resid_sd_t2m_1950_1989 | 0.505 | 0.608 |
| EMU/T3r:resid_sd_t2m_1990_2014 | 0.626 | 0.842 |
| EMU/T3r:trend_sst_1950_2014:ref_inside_5_95 | 1/25 | 3/25 |
| EMU/T3r:trend_sst_1950_2014:mean_ratio | 0.741 | 0.716 |
| EMU/T3r:trend_sst_1950_2014:sd_ratio | 0.594 | 0.829 |
| EMU/T3r:trend_sst_1979_2014:ref_inside_5_95 | 4/25 | 9/25 |
| EMU/T3r:trend_sst_1979_2014:mean_ratio | 0.668 | 0.609 |
| EMU/T3r:trend_sst_1979_2014:sd_ratio | 1.038 | 1.105 |
| EMU/T3r:trend_sst_2015_2024:ref_inside_5_95 | 20/25 | 18/25 |
| EMU/T3r:trend_sst_2015_2024:mean_ratio | 1.116 | 0.927 |
| EMU/T3r:trend_sst_2015_2024:sd_ratio | 1.002 | 0.758 |
| EMU/T3r:resid_sd_sst_1950_1989 | 0.589 | 0.583 |
| EMU/T3r:resid_sd_sst_1990_2014 | 0.682 | 0.796 |
| EMU/T3r:ice_Sep_mean_1981_2010:ref_inside_5_95 | 3/25 | 3/25 |
| EMU/T3r:ice_Sep_mean_1981_2010:mean_ratio | 1.145 | 1.183 |
| EMU/T3r:ice_Sep_mean_1981_2010:sd_ratio | 0.635 | 0.826 |
| EMU/T3r:ice_Sep_trend_1979_2014:ref_inside_5_95 | 0/25 | 1/25 |
| EMU/T3r:ice_Sep_trend_1979_2014:mean_ratio | 0.286 | 0.247 |
| EMU/T3r:ice_Sep_trend_1979_2014:sd_ratio | 0.646 | 1.051 |
| EMU/T3r:ice_Sep_trend_2015_2024:ref_inside_5_95 | 23/25 | 25/25 |
| EMU/T3r:ice_Sep_trend_2015_2024:mean_ratio | 1.435 | 1.118 |
| EMU/T3r:ice_Sep_trend_2015_2024:sd_ratio | 1.658 | 1.533 |
| EMU/T3r:ice_Mar_mean_1981_2010:ref_inside_5_95 | 1/25 | 14/25 |
| EMU/T3r:ice_Mar_mean_1981_2010:mean_ratio | 0.967 | 0.984 |
| EMU/T3r:ice_Mar_mean_1981_2010:sd_ratio | 0.568 | 0.580 |
| EMU/T3r:ice_Mar_trend_1979_2014:ref_inside_5_95 | 1/25 | 6/25 |
| EMU/T3r:ice_Mar_trend_1979_2014:mean_ratio | 0.368 | 0.413 |
| EMU/T3r:ice_Mar_trend_1979_2014:sd_ratio | 0.407 | 0.825 |
| EMU/T3r:ice_Mar_trend_2015_2024:ref_inside_5_95 | 11/25 | 16/25 |
| EMU/T3r:ice_Mar_trend_2015_2024:mean_ratio | 1.629 | 1.056 |
| EMU/T3r:ice_Mar_trend_2015_2024:sd_ratio | 0.433 | 0.697 |
| EMU/T3r:nino34_sd_1950_2014:mean_ratio | 0.783 | None |
