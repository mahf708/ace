# Manuscript Figs. 2, 4 and 7 on the retrain systems

Written 2026-12-14. Code is in `eval/diag/manuscript/`: `style.py` (rcParams, colours and `save()` copied from the
manuscript's `scripts/make_overview_figures.py`), `fig02_mean_climate.py`, `fig04_heat_uptake.py` and
`fig07_prediction.py`. Outputs are in this directory. "Old" values are the manuscript evidence snapshots, read only from
`/pscratch/sd/m/mahf708/e3sm-v3lr-emus/manuscript/evidence/`.

The systems are rc3 (the released model re-run with N code) and a3e6-orc3 (the candidate). Fig. 7 also shows
abD2e2-orc3.

| figure | status | pending task |
|---|---|---|
| Fig. 7 (S2D Niño3.4 ACC) | **final** | none |
| Fig. 4 (OHU) and the SI ohc_toa analogue | **preliminary**: from `annual_diagnostics.nc` | `eval/pending-tasks/56-ms-collect-roll.sh`: collects the roll caches, then reruns fig04 on the old input path |
| Fig. 2 (RMSE ratios vs obs) | **not yet run**: pipeline smoke-tested | `eval/pending-tasks/56-ms-e3smdiags.sh`: climatologies, then e3sm_diags, then table and figure |

---

## Fig. 7 analogue: `fig07_prediction.{png,pdf,json,tsv}`

**Setup.** Niño3.4 vs HadISST. Starts in May and Nov, 1980-2015 (n = 36). In-sample monthly ACC of the 10-member mean.

**Data sources.**
- New systems: `eval/s2d/skill/<SYS>/skill_indices.nc`, `init_acc` with `index=nino34` and `init_set=max`, leads 1-24.
  - Its L4-9 mean equals `scorecard_scores.tsv acc_in_4-9` (the script asserts this).
  - N's scorecard reproduces the old emulator value (0.749) and the old E3SM value (0.820), so the convention is the
    W4 convention.
- E3SM, persistence, XRO-cv and the earlier emulator curve: the evidence snapshots `scores_all.json` and
  `scores_xro.tsv`, reused unchanged.
- Check: N's own persistence matches the evidence curve to 5e-5 at every lead.

Each cell is the mean of the monthly ACCs over the window.

| start | window | old emulator (B4e3+Se50, no ramp) | rc3 (N) | a3e6-orc3 | abD2e2-orc3 | E3SM | persistence | XRO-cv |
|---|---|---|---|---|---|---|---|---|
| May | L4-9 | **0.749** | **0.729** | **0.748** | 0.748 | 0.820 | 0.285 | 0.759 |
| May | L13-24 | 0.379 | 0.285 | 0.311 | 0.307 | 0.453 | -0.198 | - |
| Nov | L4-9 | **0.774** | **0.786** | **0.773** | 0.760 | 0.725 | 0.539 | 0.750 |
| Nov | L13-24 | 0.423 | 0.414 | 0.374 | 0.234 | 0.455 | -0.199 | - |

**Paired differences, May L4-9** (from `scorecard_diffs.tsv`, 95 % block bootstrap):

| pair | difference | 95 % interval |
|---|---|---|
| a3e6-orc3 - rc3 | +0.017 | [-0.025, +0.066] |
| a3e6-orc3 - E3SM | -0.072 | [-0.205, -0.012] |
| rc3 - E3SM | -0.089 | [-0.247, -0.010] |
| old emulator - E3SM (manuscript) | -0.071 | [-0.184, +0.003] |

**Paired differences, Nov L4-9:**

| pair | difference | 95 % interval |
|---|---|---|
| rc3 - E3SM | +0.065 | [+0.010, +0.150] |
| a3e6-orc3 - E3SM | +0.048 | [-0.021, +0.124] |
| abD2e2-orc3 - rc3 | -0.027 | [-0.064, -0.005] |

**Caveats.**
- These are the existing in-sample S2D sets. The old curve is the no-ramp B4e3+Se50 that the manuscript plots. The rc3
  that shipped with the ramp gave 0.739 / 0.778 in the old campaign.
- The XRO point is the old held-out XRO. It was not refit.
- abD2e2-orc3 loses Nov year-2 skill: L20-24 is negative. This is visible in the figure.

---

## Fig. 4 analogue: `fig04_heat_uptake.{png,pdf,json,tsv}` and `ohc_toa_si.{png,pdf}`

**Definition.** Copied verbatim from the old `e3smv3_gap/a3_ohc_toa.py`:
- OHC_k = rho cp dz_k sum(T_k area), over the 19 coarse levels.
- Depth bands: 0-700 m and 0-2000 m use partial levels; full depth uses all 19 levels.
- OHU = OLS slope of the annual OHC, in W m-2 of Earth's surface.

**Data sources.**
- Emulator: `roll-<SYS>-m1..8`. These are the uninterrupted 1940-2064 runs. rc3 m1-4 are the re-runs; all 16 have DONE.
- E3SM 0101: the target of the same runs.
- Native E3SM: the 5 original members, full-depth MPAS `ohc` from `post/ocn/glb` on CFS. This reproduces the evidence
  exactly (0.2739 [0.2416, 0.3163]).

**Numbers are preliminary.**
- The roll runs have no `collect.py` cache yet. The script falls back to `ocean/annual_diagnostics.nc` x wet area of
  each level (the scorer's OHC).
- On that path the recomputed E3SM 0101 is 0.8-0.9 % below the manuscript value in every band: 0.2963 / 0.3642 / 0.3568
  vs 0.2988 / 0.3672 / 0.3599.
- After `56-ms-collect-roll.sh` runs, the script uses the caches. That is the old input path, so the E3SM 0101 value
  should then match the manuscript value. The ratios below are against the recomputed 0101, so they are like for like.

**1970-2014 OHU (W m-2):** 8 members, mean [min, max], and ratio to E3SM 0101 (coarse).

| band | old no-ramp (25) | old no-ramp (8) | old rc3 ramp (8) | old E3SM 0101 | new E3SM 0101 | rc3 (N) | a3e6-orc3 |
|---|---|---|---|---|---|---|---|
| 0-700 m | 0.286 | 0.313 | 0.293 | 0.299 | 0.296 | **0.273** [0.238, 0.313], 0.92 | **0.286** [0.259, 0.321], 0.96 |
| 0-2000 m | 0.367 | 0.399 | 0.373 | 0.367 | 0.364 | **0.354** [0.310, 0.401], 0.97 | **0.376** [0.327, 0.430], 1.03 |
| full depth | 0.427 | 0.454 | 0.411 | 0.360 | 0.357 | **0.423** [0.338, 0.519], 1.19 | **0.440** [0.327, 0.518], 1.23 |

The other windows (1990-2024, 1955-2014 and 2015-2063) and dOHC 1990-2022 are in the json and tsv.
- dOHC 1990-2022, full depth (1e23 J):
  - rc3: 2.84
  - a3e6-orc3: 3.13
  - E3SM 0101: 2.41
  - old no-ramp (8): 2.90
- Full depth vs native E3SM, 1970-2014:
  - rc3 / native mean: 1.54
  - a3e6-orc3 / native mean: 1.61
  - old no-ramp (8) / native mean (manuscript): 1.66

**The manuscript's conclusion still holds.** The excess uptake sits below 2000 m, and the upper 2000 m is matched:
- 0-2000 m ratio: 0.97 for rc3 and 1.03 for a3e6-orc3.
- Full-depth ratio: 1.19 for rc3 and 1.23 for a3e6-orc3.
- a3e6-orc3 is not better than rc3 on full depth. This differs from the tier-2 1990-start numbers in MANUSCRIPT-REPRO
  C13. The member ranges are wide and overlap.

**Net TOA (SI panel c and the json `toa`).**
- LE25 is from `eval/ref/diag/le_series.npz`. It reproduces the evidence LE25 1985-2014 value exactly (0.323).
- The E3SM 0101 target from `annual_diagnostics` is 0.297 for 1985-2014. The manuscript value is 0.346, from the
  6-hourly `mean_diagnostics`. The offset is about -0.045 W m-2 and is the same in every window.
- The emulator TOA numbers therefore cannot be compared with the old ones until the cache, which carries
  mean_diagnostics `toa_net`, is used. Annual-path values for 1985-2014:
  - rc3 0.388 vs old ramp (8) 0.380.
  - a3e6-orc3 0.317.

---

## Fig. 2 analogue: `fig02_mean_climate.*` (written by the pending task)

**Pipeline.**
- The script imports the old `O/scripts/e3sm_diags/{make_climo,run_diags}.py` read-only, with no bytecode written, and
  only redirects their paths. The climatology derivations, obs directory and cfg filter are therefore the old ones.
- e3sm_diags runs the lat_lon set, ANN season, for the same 14 (ref, var) rows. ERA5 TAUXY again produces no metric,
  as in the old table.
- E3SM 0101 is rebuilt from the target of `ens-rc3-1990-po-m1` and scored in the same run. The target is checked to be
  identical to a3e6's.

**Smoke test** (1990 only, 1 member, scratch dir): every stage ran, and all 14 metrics came out for both E3SM and the
emulator. The obs means equal the old table to 3 decimals (SST 18.742, PRECT 2.811, ...). Obs files and the period
convention are therefore the same.

**Emulator sets.**
- `<SYS>-po2`: 1990-start m1-2. Only m1-m2 kept raw monthly files.
- `<SYS>-roll4`: roll m1-4, 1990-2014. This has the old member count.
- `<SYS>-roll8`: roll m1-8.

The old value was a 4-member 1990-start mean. Ensemble-mean RMSE falls as members are added, so compare roll4 with the
old value and treat po2 as a sensitivity check.

**Old values** (`diags_vs_obs.tsv`, ratio emulator / E3SM 0101):

| SST | PRECT | TREFHT | FLUT | FSNTOA | RESTOM | FLDS | FSNS | FLUS | LHFLX | SHFLX | PSL | TS | PRECST |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1.021 | 1.020 | 1.008 | 1.012 | 0.995 | 1.026 | 1.010 | 1.009 | 1.006 | 1.014 | 1.017 | 1.061 | 1.013 | 0.991 |

New values are in `fig02_mean_climate.tsv` / `.json` after the task. Columns: old E3SM RMSE, recomputed E3SM RMSE, and
RMSE and ratio for each set.

**Caveats.**
- e3sm_diags version: E3SM-Unified latest is 1.14.0 (e3sm_diags 3.3.0). `load_latest` has pointed there since 11-22,
  so the 12-05 run most likely used the same version. The old code's docstring mentions 3.2.
- The eam.h0 path changed to `/pscratch/sd/m/mahf708/e3sm-members/v3.LR.historical_0101.aigo/run`. It is the same case;
  the old path no longer holds the files.

---

## Files written

**Code**
- `eval/diag/manuscript/style.py`
- `eval/diag/manuscript/fig02_mean_climate.py`
- `eval/diag/manuscript/fig04_heat_uptake.py`
- `eval/diag/manuscript/fig07_prediction.py`

**Outputs** (this directory)
- Fig. 7: `fig07_prediction.*`
- Fig. 4: `fig04_heat_uptake.*` and `ohc_toa_si.*`
- `cache_native_ohc.npz`
- This README

**Pool tasks to queue** (both 1 node, backfill)
- `eval/pending-tasks/56-ms-collect-roll.sh`: collect on the 16 roll runs + roll-rc3-m1 target, no janitor; then
  `fig04_heat_uptake.py --source cache`.
- `eval/pending-tasks/56-ms-e3smdiags.sh`: `fig02_mean_climate.py` climo → diags → table, about 1 h. Writes only under
  `out/manuscript/e3sm_diags/`.
