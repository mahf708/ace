# CO2-response battery at atm epoch 3 (2026-12-12 19:30)

Scorer: eval/co2.py; per-checkpoint tables in eval/results/co2-<tag>.md; references in eval/ref/co2-reference.md.
- rc3 reproduces every old value (e.g. x4 ERF 13.98 vs 13.87, W20 land hist/held 0.389/0.251 vs 0.365/0.262, +4K land 0.874 vs 0.870).
- The smoke test's x4 ERF of 19.2 was a year-1 artifact.

CAVEAT: rc3 and E66S06e9 are epoch-9 checkpoints (rc3 also has the coupled fine-tune); ours are epoch 3. Part of every
difference below may be epoch, not recipe. Re-run at later epochs before concluding.

CORRECTED 12-12 22:30 after review (notes/review/2026-12-12-co2/SYNTHESIS.md):
- The right comparator for an atmosphere-only checkpoint is E66S06e9, not rc3 (rc3 includes the CFT; e.g. step x1.2
  land d46-60 is 0.96 for rc3 vs 0.39 for E66S06e9).
- S_X subtracts a constant radiative term measured on old B4e3 (0.087 K/dec, eval/co2.py), so it is not a measurement
  for new checkpoints. Read hist-held and the ERF-scaled S_X' instead.
- s5's AIMIP trend and x1.25 ERF (-1.60 +/- 3.31) are noise-limited; do not read them.

| metric | E3SM | rc3 | E66S06e9 | a1e3 | a2e3 | a3e3 | a4e3 | a5e3 |
|---|---|---|---|---|---|---|---|---|
| AIMIP 1990-2029 land T2m trend (K/dec) | 0.412 | 0.407 | 0.415 | 0.391 | 0.372 | 0.407 | 0.294 | 0.405 |
| AIMIP global T2m trend | 0.290 | 0.281 | 0.285 | 0.273 | 0.268 | 0.279 | 0.263 | 0.323 |
| CO2-input share of land trend | | 0.37 | 0.41 | 0.50 | 0.44 | 0.51 | 0.64 | 0.40 |
| shortcut S_X (K/dec) (share) | | 0.063 (0.16) | 0.084 (0.20) | 0.108 (0.28) | 0.077 (0.21) | 0.121 (0.30) | 0.101 (0.34) | 0.077 (0.19) |
| R_fast (non-SST fast land response / E3SM) | 1 | 3.3 | 3.7 | 3.9 | 4.7 | 4.3 | 3.3 | 3.0 |
| step x1.2: land d1-3 (K/100 ppm) | | 0.110 | 0.085 | 0.271 | 0.336 | 0.153 | 0.181 | 0.146 |
| step x1.2: land d46-60 (K/100 ppm) | 0.373 | 0.96 | 0.39 | 0.89 | 0.71 | 0.91 | 1.20 | 0.32 |
| step SST +1 K: land d8-14 (K/K) | | 0.295 | 0.273 | 0.175 | 0.044 | 0.211 | 0.041 | 0.184 |
| ERF x1.25 (W m-2) (F1 band 1.46-2.18) | 1.84 | 1.32 | 1.46 | 1.57 | 1.46 | 1.58 | 1.80 | -1.60 |
| ERF x4 (W m-2) (ClimateBench 6.5-9.0) | 6.3 | 13.98 | 16.75 | 19.73 | 18.60 | 18.14 | 13.45 | 21.72 |
| +4K land T2m per K SST | 1.38 | 0.87 | 0.88 | 0.61 | 0.58 | 0.74 | 0.32 | 0.49 |
| +4K precip %/K | 3.69 | 2.49 | 2.54 | 2.67 | 2.73 | 2.96 | 2.73 | 2.72 |
| +4K damping (W m-2 K-1) | 1.93 | 1.56 | 1.58 | 2.01 | 1.88 | 2.19 | 2.12 | 1.37 |

Reading (provisional, epoch 3):
- Worse:
  - The new atmospheres lean more on CO2 and less on SST over land. The fast CO2 land response is 1.5-3x rc3's (d1-3).
  - The response to an SST change is weaker and slower, over land AND ocean (so not land-specific):
    sst1 land d8-14 0.04-0.21 K/K vs 0.27-0.30; sst1 ocean-air d8-14 0.46-0.52 vs 0.61-0.63; +4K land 0.32-0.74 vs 0.87 (E3SM 1.38).
  - At d46-60, a1e3/a3e3 catch up with E66S06e9 (sst1 land 0.82/1.03 vs 0.86): slower adjustment more than missing coupling.
  - L6 fell on all 5 seeds from e3 to e4, so part of this is epoch. Old E66 e3 seeds were still lower (0.005-0.110):
    a residual shift remains; the 0301c data change is a plausible cause, unproven.
- Better or similar:
  - The AIMIP land trend matches E3SM for s1, s3 and s5. s2 is slightly low; s4 is low (0.29).
  - ERF at x1.25 is closer to E3SM: 4 of 5 are inside the F1 band (rc3 fails it).
  - +4K damping is closer to E3SM (s1, s2, s3, s4: 1.9-2.2 vs rc3 1.56).
  - Precipitation %/K is slightly better.
- Outliers:
  - s5: negative x1.25 ERF and a stratospheric marker 0.73; it is also the seed whose damping is falling (1.26 at e3, 1.00 at e4, with a collapse month at e4).
  - s4: weak land-SST coupling and tropical amplification 1.39x E3SM.
- All overshoot the x4 ERF; rc3 does too. This is an existing ACE failure (out-of-range CO2).
