# Manuscript figs 3, 5, 6 (+ SI le_nino34_members) on the retrain campaign

Written 2026-12-14 ~23:45. Code: `eval/diag/manuscript/{ens25.py, fig06_ensemble.py, fig05_physics.py, rerun_figs_3_5_6.sh}`.
Manuscript repo and old campaign were only read. Nothing was committed.

| manuscript figure | old source | new script | state now |
|---|---|---|---|
| fig03 `ens25_timeseries.png` | O/scripts/ens25/score.py `plot()` | `ens25.py` -> `ens25/<label>/ens25_timeseries.png` | smoke only (8 x 1950-1989 `-po` runs) |
| SI `le_nino34_members.png` | O/scripts/manuscript_part4/le_compare*.py | `ens25.py` -> `ens25/<label>/le_nino34_members.png` | smoke only |
| fig06(a) variability ratios | MACHINE-EFFECT-CHECK.md rc3 table (`own` method) | `fig06_ensemble.py` -> `variability_<label>.{md,json}` | smoke only (1960-1989 window) |
| fig06(b) member T2m trends 1950-2014 | ens25 score.json | `fig06_ensemble.py` (reads `ens25/<label>/score.json`) | smoke only (1950-1989 span) |
| fig05 AIMIP physics | evidence/runs/aimip | `fig05_physics.py` -> `fig05_physics.{png,pdf,md}` | **done** (arc3, a3e6) |

## Rerun once the LE runs are DONE (one command)

Queue the pool task (collect on a compute node, then all figures):

    mv eval/pending-tasks/56-ms-le.sh pool/tasks/

It collects every DONE `le-rc3-m*` and `le-abD2e4-orc3-m*` run (and the 0101 target from m1), then runs
`bash eval/diag/manuscript/rerun_figs_3_5_6.sh le-rc3 le-abD2e4-orc3`. If the caches already exist, the scoring step
alone runs on the login node (~2 min per set, npz only):

    bash eval/diag/manuscript/rerun_figs_3_5_6.sh le-rc3 le-abD2e4-orc3

Outputs: `ens25/le-rc3/{compare_old.md, score.json, summary.txt, ens25_timeseries.png, le_nino34_members.png}`,
`fig06_ensemble_le-rc3.{png,pdf}`, `variability_le-rc3.{md,json}` (same for le-abD2e4-orc3), `fig05_physics.*`.
`compare_old.md` holds the old-vs-new table for every ENS25 metric; the variability md holds new vs old fig06(a).

Stand-in now: `mv eval/pending-tasks/56-ms-collect-roll.sh pool/tasks/` collects the 16 DONE `roll-*` runs
(8 x 1940-2064 per system, one 1940 state) and scores them as `SMOKE-roll-rc3` / `SMOKE-roll-a3e6-orc3`. These are the
same caches `fig04_heat_uptake.py` expects (`roll-<SYS>-m<k>.npz`, `roll-<SYS>-m1.target.npz`): queue it once for both.

## What is recomputed and what is reused

- **EMU** (the emulator): recomputed from `eval/diag/collect.py` caches. The metric code is the old scorer's code.
- **T1/T2/T3 statistics** (per-member trends, SDs, ice and ENSO numbers): taken unchanged from the snapshot
  `manuscript/evidence/runs/ens25/score/score.json`. The old `runs/refhier` reductions are deleted.
- **T3 recomputed** from `eval/ref/diag/le_series.npz` (the port of the old le_collect.py) and the old `le_extra.npz` on
  CFS. These supply the fig03 time series, windows the snapshot does not have, and the fig06(a) denominators.
  **Port check:**
  - Trends and residual SDs match the snapshot exactly (T2m 1950-2014 trend 0.1551, sd 0.0179; SST 0.0938; resid_sd
    T2m 1950-1989 0.1164).
  - Ice and Niño3.4 numbers match to within 0.1 % (Sep ice trend 1979-2014 -0.9594 vs -0.9602; Niño3.4 SD 1.2917 vs
    1.2928).
  - The 1950-2014 GMST SDs match MACHINE-EFFECT-CHECK: own 0.1068 vs 0.107, linear 0.1654 vs 0.165, quadratic 0.1159
    vs 0.116.
- **OLD** column = the snapshot's EMU group (rc3 ENS25, 25 x 1950-2064 from 0101).
- **EMU-side port test** (label `PORTTEST-old-noramp-S2D-m9-25`): the new scripts were run on 17 surviving old
  collect caches (old NORAMP / rc2 members m9-m25, 1940-2064, in `paper-analyses/emulator-le/cache` on CFS, read
  through `--cache-dir`).
  - `ens25.py` reproduces the snapshot NORAMP per-member values **exactly**, with a max difference of 0.0 for T2m and SST
    trends, ice, Niño3.4 SD and 2015-2063 trends.
  - `fig06_ensemble.py` gives own-forced EMU/T3 (EMU/T2) over 1960-2014 of GMST 0.82 (0.88), ocean 0.76 (0.80), land
    0.96 (1.00) and Niño3.4 0.86 (0.94).
  - MACHINE-EFFECT-CHECK's rc2 column (50 members) has GMST 0.82 (0.89), ocean 0.79 (0.84), land 0.96 (1.00) and Niño3.4
    0.87 (0.95). Only the ocean index differs, by 0.03, from the measure change in item 3 of the list below.
  - In that port-test table the "old" column is the rc3 table, not rc2. Ignore it there.

## fig05: new vs old (complete now)

W40 is 1990-2029, from 0101 SST and sea ice, as the mean of 2 seeds. E3SM truth is unchanged (0101; E3SM
piClim-histGHG fast trend 0.048 K/dec). arc3 is the same rc3 atmosphere checkpoint (B4e3) re-run in N, so its column is
a reproduction test.

| quantity | E3SM | old B4e3 (manuscript) | arc3 (N) | a3e6 (N) |
|---|---|---|---|---|
| land T2m trend, transient CO2 (K/dec) | 0.412 | 0.404 | 0.407 | 0.391 |
| land T2m trend, CO2 held (K/dec) | - | 0.244 | 0.256 | 0.215 |
| share retained when held | - | 0.60 | 0.63 | 0.55 |
| [hist-held] W40 land (K/dec) | - | 0.160 | 0.150 | 0.176 |
| fast response W35 numerator (K/dec) | 0.048 (den) | 0.149 | 0.159 | 0.167 |
| R_fast [90 %] | 1 | 3.11 [1.88, 8.06] | 3.31 [2.00, 8.65] | 3.48 [2.10, 9.04] |
| tropical A2 ratio to E3SM [90 %] | 1 | 1.02 [0.99, 1.06] | 1.02 [0.97, 1.04] | 1.00 [0.95, 1.01] |
| T_2 hist / held (K/dec) | 0.421 | 0.420 / 0.332 | 0.415 / 0.321 | 0.407 / 0.265 |

- arc3 reproduces the manuscript within seed noise.
- a3e6 depends more on the CO2 input: it keeps 55 % of the land trend when CO2 is held (old 60 %), and R_fast is 3.5.
- Its tropical profile stays E3SM-like (A2 1.00).
- All 13 atmospheres with an aimip arm are in `fig05_physics.md`.
- **Not reproducible now:** the CFT atmospheres (abD2e4, abS*, abN*, acS*, ...). Their CO2 results hold only the core set
  (erf/p4k/step), with no aimip arm. Adding one takes GPU time (4 x 40-yr atmosphere-only runs):
  `python -I eval/make_co2.py bD2e4 --only aimip`, then make_task, then `python -I eval/co2.py bD2e4`. Not queued.

## ENS25 / fig06 smoke test (stand-in: 8 x 1950-1989 `-po` runs from 0101; NOT the 25-member LE)

The old ENS25 used the same start (0101, 1950-01-06), so the 1950-1989 residual SD lines up like-for-like (n = 8 vs
25). The trend and Niño3.4 spans are 1950-1989, so they are compared with T3 recomputed on the same span.

| metric | old rc3 ENS25 | rc3 (N, 8) | a3e6-orc3 (N, 8) | T3 |
|---|---|---|---|---|
| resid_sd T2m 1950-1989 (K) | 0.0708 (0.608 of T3) | 0.0690 (0.593) | 0.0588 (0.505) | 0.1164 |
| resid_sd SST 1950-1989 (K) | 0.0504 (0.583) | 0.0499 (0.577) | 0.0501 (0.580) | 0.0865 |
| T2m trend 1950-1989 mean, sd across members (K/dec) | n/a | 0.087, 0.012 | 0.086, 0.013 | 0.066, 0.032 |
| Niño3.4 SD 1950-1989 (K) | n/a (1950-2014: 1.30) | 1.27 | 0.99 | 1.24 (1950-2014: 1.29) |
| Niño3.4 2-3 yr share of 2-7 yr (1950-1989) | n/a (1950-2014: 0.67) | 0.67 | 0.62 | 0.51 (1950-2014: 0.52) |
| T2m map resid-SD ratio to T3, land / ocean | 0.81 / 0.85 (1950-2014) | 0.78 / 0.81 | 0.73 / 0.75 | 1 |

fig06(a) on the smoke set uses the own-forced SD ratio over 1960-1989. A 1970-2014 window needs runs that reach 2014.
The old rc3 values below are for 1970-2014, so the windows differ:

| index | old rc3 EMU/T3 (EMU/T2), 1970-2014 | rc3 smoke EMU/T3 [90 %], 1960-1989 | a3e6 smoke EMU/T3 [90 %], 1960-1989 |
|---|---|---|---|
| Global T2m | 0.78 (0.85) | 0.74 [0.68, 0.79] | 0.61 [0.55, 0.66] |
| Ocean surface T | 0.72 (0.78) | 0.63 [0.56, 0.70] | 0.63 [0.58, 0.68] |
| Global-land T2m | 0.91 (0.95) | 0.93 [0.85, 1.01] | 0.78 [0.72, 0.83] |
| Annual Niño3.4 | 0.90 (1.00) | 0.89 [0.82, 0.96] | 0.72 [0.66, 0.78] |

**Reading:**
- rc3 in N reproduces the old ENS25 year-to-year spread on the like-for-like window: 0.069 vs 0.071 K for T2m, 0.050 vs
  0.050 K for SST.
- a3e6-orc3 has about 15 % less T2m and land variability and about 20 % less ENSO amplitude.
- This matches notes/review/2026-12-13-enso (a3e6 Niño3.4 about 20 % low).
- These are 8-member, 40-yr numbers from a single start. The ENS25 headline numbers (C11/C12 1950-2014 trend
  0.122 vs 0.155 K/dec, C18 trend SD ratio 0.55, C16 2-3 yr share, fig06(a) at 1970-2014) need the roll or LE runs.

## What cannot be reproduced, and why

1. **T2 time series and T1 trajectories other than 0101.** fig03 shows only the 0101 trajectory, which comes from the
   set's own target cache or the old `E3SM-0101.npz` collect on CFS.
   - The old figure drew the 0201, 0301 and T2 (0051c, 0151c, 0251c, 0301c) trajectories from `runs/refhier`, and those
     reductions were deleted.
   - T2 and T1 **statistics** (fig06(b) dots, compare_old.md) are reused from the snapshot.
2. **T2 denominator in fig06(a).** The T2 annual series are gone, so T2 = T3_recomputed x (T2/T3)_old. Here
   (T2/T3)_old = (EMU/T3)/(EMU/T2) from the MACHINE-EFFECT-CHECK rc3 table. Its 2-digit ratios add about ±1-2 %. Only the
   three tabulated windows (1960-, 1970-, 1990-2014) have a derived T2.
3. **Ocean index in fig06(a).** The old check used refhier `ts_ocn` (ocean TS including the ice surface), and those files
   are deleted. The new run uses SST with freezing point under ice for both sets: EMU `O_sst` and T3 `le_series sst_all`,
   which is the old ENS25 scorer's T3 SST. The land, GMST and Niño3.4 indices are as before.
4. **Old EMU time series.** The old ENS25 reductions (`runs/ens25/red`) are deleted, and only their statistics survive.
   The old-vs-new comparison is therefore statistic by statistic, with no old EMU curve in fig03. The NORAMP group (old
   no-ramp release) is left out of the new fig03.
5. **ToE land fraction (`toe_land_fraction_emerged`).** This is computed only when the set covers 1950-2024. It is not
   size-matched when n < 25, as with the roll stand-in.
6. **The `T3 0.1069` own-forced GMST quoted for 1970-2014** in O/notes/plan-1207 cannot be reproduced. The recomputation
   gives 0.1031 for 1970-2014 and 0.1068 for 1950-2014, so the log line most likely carries the 1950-2014 value. The rc3
   ratio table itself is reused as is.
7. **Tier note.** 0301 is now in N's training set, so N re-tiers T2 to 0051/0151/0251 (ANALYSIS-CATALOG 0.3). As
   instructed, the snapshot T2 (which includes 0301c) is kept unchanged.

## Files

- Code: `eval/diag/manuscript/ens25.py`, `fig06_ensemble.py`, `fig05_physics.py`, `rerun_figs_3_5_6.sh`.
- Pool tasks (not queued): `eval/pending-tasks/56-ms-collect-roll.sh` (now), `eval/pending-tasks/56-ms-le.sh` (after
  the LE runs).
- Outputs now: `fig05_physics.{png,pdf,md}`; `ens25/SMOKE-ens-{rc3,a3e6-orc3}-1950-po/*`;
  `fig06_ensemble_SMOKE-ens-{rc3,a3e6-orc3}-1950-po.{png,pdf}`; `variability_SMOKE-*.{md,json}`; port test
  `ens25/PORTTEST-old-noramp-S2D-m9-25/*`, `fig06_ensemble_PORTTEST-*`, `variability_PORTTEST-*`.
- Options for tests: `--cache-dir D` (read collect caches elsewhere, e.g. old CFS caches) and `--members k1-k2`.
