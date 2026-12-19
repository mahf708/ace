# Cess +4 K feedback, rc3 atmosphere

lambda = -(change in net TOA) / (change in global T2m), W m-2 K-1, positive = damping: the usual Cess convention divides by the
global air warming, not by the 4 K added to the sea. Both are given. Standard error over seeds (paired by seed).
Net TOA comes from the model's own budget diagnostic (annual_diagnostics). Land and sea T2m need monthly maps: time means of those.
    python eval/cess.py  -> eval/results/cess.{md,json}


| base state | seeds | years | net TOA (W m-2) | global T2m (K) | per K of air warming | per K of SST | OLR | reflected SW | precip (% per K air) |
|---|---|---|---|---|---|---|---|---|---|
| 0101 SST 1979-2014 | 4 | 35 | -6.17 ± 0.02 | +3.21 ± 0.00 | +1.92 ± 0.00 | +1.54 ± 0.01 | +8.72 ± 0.02 | -2.55 ± 0.01 | +3.14 ± 0.00 |
| 0101 SST 1990-1994 (years 2-5) | 4 | 4 | -6.04 ± 0.04 | +3.22 ± 0.01 | +1.88 ± 0.01 | +1.51 ± 0.01 | +8.66 ± 0.03 | -2.62 ± 0.02 | +3.09 ± 0.01 |
| preindustrial SST, 10 yr (years 2-10) | 2 | 9 | -6.54 ± 0.05 | +3.26 ± 0.00 | +2.01 ± 0.02 | +1.63 ± 0.01 | +8.77 ± 0.01 | -2.23 ± 0.06 | +3.21 ± 0.02 |
| E3SMv3 (v3b02, F2010, years 2-11) | 1 | 10 | -7.41 | +4.49 | +1.65 | +1.85 | +9.84 | -2.43 | +3.29 |
