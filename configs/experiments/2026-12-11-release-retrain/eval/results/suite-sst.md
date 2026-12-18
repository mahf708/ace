# rc3 atmosphere: uniform SST steps and CO2 at fixed SST

Scorer eval/suite_sst.py. Paired with p0 by seed; mean ± standard error over seeds (number of seeds). Global means are years 2-5. E3SM +4 K: damping 1.934, TOA 1.853, land T2m 1.384 per K.

| SST step (K) | damping, global (W m-2 K-1) | damping, sea 50S-50N | TOA, global | land T2m per K | sea T2m per K | precip (% per K) |
|---|---|---|---|---|---|---|
| -4 | +1.96 ± 0.01 (4) | +3.53 ± 0.02 (4) | +1.91 ± 0.01 (4) | +0.88 ± 0.00 (4) | +0.79 ± 0.00 (4) | +2.92 ± 0.01 (4) |
| -2 | +1.97 ± 0.04 (4) | +3.63 ± 0.05 (4) | +1.91 ± 0.04 (4) | +0.89 ± 0.01 (4) | +0.79 ± 0.00 (4) | +2.77 ± 0.03 (4) |
| -1 | +1.91 ± 0.03 (4) | +3.52 ± 0.07 (4) | +1.86 ± 0.04 (4) | +0.89 ± 0.04 (4) | +0.78 ± 0.00 (4) | +2.69 ± 0.05 (4) |
| +1 | +1.90 ± 0.08 (4) | +3.32 ± 0.15 (4) | +1.87 ± 0.07 (4) | +0.91 ± 0.03 (4) | +0.78 ± 0.01 (4) | +2.68 ± 0.08 (4) |
| +2 | +1.81 ± 0.02 (4) | +3.30 ± 0.04 (4) | +1.75 ± 0.02 (4) | +0.89 ± 0.01 (4) | +0.78 ± 0.00 (4) | +2.62 ± 0.01 (4) |

## Slope between neighbouring steps

| from → to (K) | damping, global | damping, sea 50S-50N | TOA, global |
|---|---|---|---|
| -4 → -2 | +1.96 ± 0.02 (4) | +3.43 ± 0.05 (4) | +1.91 ± 0.02 (4) |
| -2 → -1 | +2.03 ± 0.05 (4) | +3.74 ± 0.04 (4) | +1.95 ± 0.04 (4) |
| -1 → +0 | +1.91 ± 0.03 (4) | +3.52 ± 0.07 (4) | +1.86 ± 0.04 (4) |
| +0 → +1 | +1.90 ± 0.08 (4) | +3.32 ± 0.15 (4) | +1.87 ± 0.07 (4) |
| +1 → +2 | +1.71 ± 0.06 (4) | +3.27 ± 0.15 (4) | +1.63 ± 0.06 (4) |

## CO2 at fixed SST

Net downward TOA change (W m-2), positive = warming. Same years and seeds.

| arm | minus | net TOA | surface (into the sea surface) | land T2m (K) |
|---|---|---|---|---|

Runs used: m4 4/4, m2 4/4, m1 4/4, p0 4/4, p0p5 0/4, p1 4/4, p1p5 0/4, p2 4/4, p3 0/4, p4 0/4, p6 0/4, x2 0/4, x4 0/4, c313 0/4, c473 0/4, p4x4 0/4
