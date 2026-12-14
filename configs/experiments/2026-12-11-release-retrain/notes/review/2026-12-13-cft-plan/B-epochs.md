# CFT arm B: per-epoch evaluation (cft/eval_epoch.py score, 2026-12-14 00:12)

Atmospheres extracted from the EMA checkpoints of runs/cpl-cft-B-a3e6-{De50,Se50}-s{100,200} (tokens bD1/bS1 = De50/Se50 seed 100, bD2/bS2 = seed 200); coupled = with orc3 (Se50).

Columns: damping = +-1 K probe (W m-2 K-1, band 1.8-2.2); L6 = |day-1| land T2m CO2x1.2 (K, <=0.1; seed 1, mean of seeds 1-3 in brackets); (iii) = damping band and L6 seed 1; ERF = x1.25 ERF (F1 band 1.46-2.18); p4K = +4 K damping; RMSE = median 10-yr coupled SST RMSE of 6 seeds (101-106); ice = max spurious open-ocean ice over seeds (Mkm2); coll = seeds with collapse months or non-finite; SD = median Nino3.4 SD of the 6 coupled seeds (ENSO script); ratio = median stage-C nino_std_ratio (vs E3SM 0101); noise = residual eq. Pacific wind-stress noise noise_eqp (1e-3 N m-2; coupled median / atm-alone gate); a_sw = Nino3 SW feedback (W m-2 K-1; coupled median / atm-alone); mini d = mini-S2D L4-9 ACC paired diff vs rc3.

E3SM targets, 1990-99 (6 members): Nino3.4 SD 1.16-1.51 (median 1.35); noise_eqp 3.92-4.62; a_sw -0.95-2.72. 40-yr targets (ENSO README): noise_eqp 4.1-4.9, a_sw ~2.7 (atm-alone E3SM 4.63 / 2.70). rc3 (old CFT B4e3) for reference (README): SD 1.13, noise 3.89 / 4.44, a_sw 1.63 / 1.18.

| model | damping | L6 d1 [mean] | (iii) | ERF | p4K | RMSE (n) | ice | coll | SD | ratio | noise cpl/alone | a_sw cpl/alone | mini d | kill rule |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a3e6 (parent) | 2.05 | 0.060 [0.061, n3] | PASS | 1.44 | 2.05 | 0.984 (6) | 0.009 | 0 | 1.06 | 0.74 | 3.53 / 4.13 | 1.81 / 1.95 | -0.036 | parent |
| bD1 (B-a3e6-De50-s100) e1 | 2.18 | 0.068 [0.069, n3] | PASS | 1.42 | 2.13 | 1.008 (6) | 0.013 | 0 | 1.00 | 0.70 | 3.68 / 3.90 | 0.66 / 1.29 | -0.028 | KILL: Nino SD 1.00 < parent 1.06 |
| bS1 (B-a3e6-Se50-s100) e1 | 2.07 | 0.071 [0.071, n3] | PASS | - | - | 0.991 (6) | 0.007 | 0 | 1.16 | 0.81 | 3.71 / 3.90 | 0.85 / 1.33 | 0.019 | keep |
| bD2 (B-a3e6-De50-s200) e1 | 2.09 | 0.066 [0.066, n3] | PASS | - | - | 1.004 (6) | 0.007 | 0 | 1.13 | 0.78 | 3.98 / 4.07 | -0.42 / 1.32 | 0.002 | keep |
| bS2 (B-a3e6-Se50-s200) e1 | 2.17 | 0.065 [0.065, n3] | PASS | - | - | 0.994 (6) | 0.009 | 0 | 1.01 | 0.71 | 3.48 / 3.79 | 0.55 / 1.15 | -0.003 | KILL: Nino SD 1.01 < parent 1.06 |
| bD1 (B-a3e6-De50-s100) e2 | 2.18 | 0.070 [0.071, n3] | PASS | - | - | 0.994 (6) | 0.011 | 0 | 1.04 | 0.73 | 3.52 / 3.84 | 0.21 / 1.44 | - | KILL: Nino SD 1.04 < parent 1.06 |
| bS1 (B-a3e6-Se50-s100) e2 | 1.99 | 0.073 [0.073, n3] | PASS | - | - | 0.976 (6) | 0.018 | 0 | 0.97 | 0.68 | 3.51 / 4.08 | 0.90 / 1.09 | - | KILL: Nino SD 0.97 < parent 1.06 |
| bD2 (B-a3e6-De50-s200) e2 | 1.85 | 0.067 [0.068, n3] | PASS | - | - | 1.004 (4) | 0.009 | 0 | 1.26 | 0.91 | 3.63 / 4.17 | -0.36 / 1.34 | - | pending |
| bS2 (B-a3e6-Se50-s200) e2 | 2.22 | 0.068 [0.068, n3] | FAIL | - | - | - (0) | - | - | - | - | - / 4.08 | - / 1.43 | - | pending |

Kill rule (synthesis, agy): (iii) fails at e1 and e2, any collapse, coupled RMSE worse than the parent by > 0.05, or Nino3.4 SD below the parent. 'pending' = results incomplete. Report only: runs are stopped by the user / check-in, not by this script.
Noise caveat: the per-seed Nino3.4 SD ratio of a 10-yr screen spreads by ~0.2 (e1: a3e6-orc3 0.47-0.80, abS1e1 0.49-1.08), so the SD of a 6-seed median is uncertain by ~0.05-0.08; an 'SD < parent' trigger by < 0.08 is within noise and should be confirmed at the next epoch before stopping a run.
