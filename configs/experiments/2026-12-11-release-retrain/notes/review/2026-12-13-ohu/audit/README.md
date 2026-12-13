# OHU flux-definition audit (SYNTHESIS.md plan step 1), 2026-12-13

CPU only, login node. No existing file, job, pool task or git state was touched. Every number below can be regenerated
from the scripts in this directory. Paths: `E/` = `configs/experiments/2026-12-11-release-retrain`, `F/` = the
repository's `fme/`.

## Files

| file | what it does |
|---|---|
| `scan_budget.py` | Scans E3SM truth into per-5-day-window global terms: MPAS `fmeDerivedFields5D` / `fmeDepthCoarsening5D`, MPAS-SI `fmeSeaiceDerivedFields5D` and the 6-hourly `eam.h0` fluxes. Writes `out/scan_<member>_<year0>.npz`. |
| `run_scans.sh` | The scans that were run: 0101 for 1950, 1970, 1990, 2010, 2030 (10 yr) and 2040; 0201 for 1950, 1990, 2010 and 2040-2055 (its data stop in 2056-03). Each 20-yr window takes about 7.5 min on 10 processes. No subsampling was needed. |
| `report.py` | Builds the window tables and the correction fits. Writes `out/tables.md` (the full tables, including the 1970 and 2030 windows) and `out/windows.json`. |
| `check_emulator.py` | Task (b) on existing evaluator output. Writes `out/emu/*.json` and the summary `out/emu/summary.md`. |
| `co2_by_year.py` | Annual-mean `co2vmr` for 1950-2059 (`out/co2_by_year.json`). |
| `out/ckpt_geometry.npz` | `idepth`, the level masks and `mask_2d`, read from the ocn-s1 checkpoint's `dataset_info`. `mask_2d` equals `mask_0`, and the rc3 ocean checkpoint has the identical mask. |

Run: `P=.venv/bin/python; bash run_scans.sh $PWD; $P -I co2_by_year.py out/co2_by_year.json; $P -I report.py out`, then
`$P -I check_emulator.py <run_dir> out/ckpt_geometry.npz out/emu/<run>.json`.

## Definitions

These are reproduced exactly from the code.

- **(1) Coupled hfds, C.** C = FSNS + FLDS − FLUS − LHFLX − SHFLX − 334000 · frozen_precipitation_rate, with
  frozen_precipitation_rate = 1000 · PRECST.
  - Source: `E/eval/configs/ens-arc3-o1e50-1950-m1.yaml:19-28`.
  - The coupler averages the atmosphere steps of each 5-day ocean step and adds `ocean_forcings_from_atmosphere_offsets`
    (`F/coupled/stepper.py:1399-1407`). The eval configs set that offset to 0.
  - In the scan, C is the mean of the EAM 6-hourly records whose interval ends inside the window.
- **(2) MPAS training hfds, M.** M is the 9-term `combine` (`E/runs/ocn-s1/job/train.yaml:43-53`): SW, LW↓, LW↑, LH,
  SH, seaIceHeatFlux, icebergHeatFlux, −snowFluxLf and −iceRunoffFluxLf.
- **Corrector weighting.**
  - Formula: F_glob = Σ w·s·mask_2d·hfds, where s = `sea_surface_fraction` (landfrac5d, static) and w = cos(lat)
    normalised to 1 over the sphere (`F/core/metrics.py:14-32`, `F/core/corrector/ocean.py:918-951`).
  - The mask is `mask_2d` because `name="ocean_heat_content"` falls through to it (`F/core/spatial_mask_provider.py:122-136`).
  - The global means are per m² of mask_2d area. In this audit every global number is per m² of Earth: Σ w·s·m0 =
    0.7026 of Earth and Σ w·m0 = 0.7441.
  - **/ocn** means divided by 0.7026.
- **(3) dOHC/dt in the corrector metric.**
  - OHC = ρc_p Σ_k dz_k T_k, with NaN treated as 0, ρc_p = 1026·3996 and full-cell dz (`F/core/coordinates.py:410-436`).
    It is weighted by w·s·m0 (`F/core/corrector/ocean.py:1233-1247`).
  - The change is step-matched: from the label Y‑01‑06 (the coupled runs' IC) to (Y+n)‑01‑01. It is compared with the
    flux windows that end inside that span, because hfds is a next-step forcing.
- **(4) The scorer's metric** (`E/eval/metrics.py:68-85, 137-151, 171-173`).
  - OHC = ρc_p Σ_k dz_k A_k · mean_k(T). A_k is the regular-band cell area summed over finite cells. There is no
    weighting by s.
  - (4a) is step-matched; (4b) is score.py's own annual-mean first/last formula.
  - Check: my (4b) on 0101 reproduces score.py's E3SM OHU exactly: 0.0947 for 1950-89 and 0.4906 for 1990-2029
    (Table 8 vs `selection_reduce.npz`).

**Training vs evaluation years.**
- ocn-s1 trains on 1940‑01‑06 to 2040‑01‑01 for members 0101, 0201 and 0301 (`E/runs/ocn-s1/job/train.yaml:133-135`
  etc.), and validates on 2045.
- atm-s3 uses the same years (`E/runs/atm-s3/job/train.yaml:40-41, 81-82, 122-123, 163-164`), and validates on 2045-01
  to 2045-07 (`:214-215`).
- So 1950-69, 1990-2009 and 2010-29 are **training years**; 2040-59 is **beyond training**. The 1950 and 1990 eval
  ensembles (40 yr) lie entirely in training years, and score criterion (ii) uses only the 1990 start
  (`E/eval/score.py:79, 114-116`).

## (a) Budget on E3SM truth

Units are W m⁻² of Earth; the /ocn column is per m² of corrector ocean area.

| window | (1) C | C /ocn | (2) M | M /ocn | (3) dOHC/dt corr. | (3) /ocn | (4a) scorer step | (4b) scorer annual |
|---|---|---|---|---|---|---|---|---|
| 0101 1950-69 (train) | +0.003 | +0.004 | +0.072 | +0.102 | −0.115 | −0.164 | −0.102 | −0.095 |
| 0101 1990-2009 (train) | +0.507 | +0.722 | +0.583 | +0.830 | +0.399 | +0.567 | +0.404 | +0.423 |
| 0101 2010-29 (train) | +0.613 | +0.872 | +0.704 | +1.002 | +0.544 | +0.774 | +0.569 | +0.556 |
| 0101 2040-59 (beyond) | +0.916 | +1.303 | +1.044 | +1.485 | +0.876 | +1.246 | +0.914 | +0.903 |
| 0201 1950-69 (train) | +0.103 | +0.147 | +0.169 | +0.240 | −0.029 | −0.042 | −0.037 | −0.024 |
| 0201 1990-2009 (train) | +0.481 | +0.684 | +0.556 | +0.791 | +0.373 | +0.531 | +0.381 | +0.414 |
| 0201 2010-29 (train) | +0.703 | +1.001 | +0.797 | +1.135 | +0.616 | +0.876 | +0.654 | +0.656 |
| 0201 2040-55 (beyond) | +0.957 | +1.362 | +1.080 | +1.537 | +0.920 | +1.309 | +0.953 | +1.009 |

Residuals and the terms that might explain them (W m⁻² Earth; fw = freshwater enthalpy carried at SST relative to 0 °C):

| window | (1)−(3) | (2)−(3) | (1)−(2) | (3)−(4a) | (3)−(4b) | fw total (MPAS: evap / rain / river) | fw from ACE fields | (2)+fw−(3) | (1)+fw−(3) | −ice/snow latent storage | −Lf·snow: C vs M |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0101 1950-69 | **+0.118** | +0.187 | −0.069 | −0.013 | −0.020 | −0.213 (−2.61/+2.19/+0.20) | −0.396 | −0.026 | −0.095 | −0.004 | −0.479 vs −0.306 |
| 0101 1990-2009 | **+0.108** | +0.185 | −0.076 | −0.006 | −0.025 | −0.216 (−2.65/+2.23/+0.20) | −0.399 | −0.032 | −0.108 | −0.008 | −0.448 vs −0.290 |
| 0101 2010-29 | **+0.069** | +0.160 | −0.091 | −0.025 | −0.012 | −0.218 | −0.404 | −0.058 | −0.149 | −0.001 | −0.415 vs −0.270 |
| 0101 2040-59 | **+0.040** | +0.168 | −0.128 | −0.038 | −0.027 | −0.227 (−2.85/+2.41/+0.20) | −0.412 | −0.059 | −0.187 | −0.003 | −0.359 vs −0.236 |
| 0201 1950-69 | **+0.132** | +0.198 | −0.066 | +0.008 | −0.005 | −0.212 | −0.394 | −0.014 | −0.080 | −0.005 | −0.475 vs −0.301 |
| 0201 1990-2009 | **+0.108** | +0.183 | −0.075 | −0.007 | −0.041 | −0.214 | −0.393 | −0.032 | −0.107 | −0.003 | −0.447 vs −0.288 |
| 0201 2010-29 | **+0.088** | +0.182 | −0.094 | −0.039 | −0.040 | −0.221 | −0.398 | −0.039 | −0.133 | −0.005 | −0.429 vs −0.278 |
| 0201 2040-55 | **+0.037** | +0.160 | −0.123 | −0.034 | −0.090 | −0.227 | −0.411 | −0.067 | −0.190 | −0.005 | −0.361 vs −0.239 |

Other terms:
- The sea-ice heat flux contained in M is −0.77 (1950s) to −0.55 (2040s).
- −iceRunoffFluxLf is −0.043 to −0.045, constant.
- The iceberg flux is 0.
- Flux falling outside mask_2d where s > 0 is ≤ 0.002.
- Ice and snow latent-heat storage is ≤ 0.008, so it is negligible.

Splitting C−M by cell class (`out/tables.md` Table 5):

| cell class | C−M, 1950s | C−M, 2040s |
|---|---|---|
| coastal (s < 0.999) | −0.05 | −0.08 |
| icy | +0.09 | +0.07 |
| open | −0.11 | −0.12 |

Findings:
1. **The MPAS training flux (2) is explained by freshwater enthalpy, as O found.** (2)−(3) = +0.16 to +0.20; freshwater
   enthalpy is −0.21 to −0.23, which leaves −0.01 to −0.07. That remainder (frazil, ice-shelf melt, top-layer vs SST)
   grows more negative with time. This reproduces O's numbers: C 0.507 vs O's 0.509, (3) 0.399 vs 0.395 (`O/LOG.md:2848`).
2. **The coupled formula (1) is NOT closed by adding freshwater enthalpy.**
   - C already sits 0.07-0.13 *below* M, so adding fw overshoots to −0.08 to −0.19.
   - Its net excess over (3) is +0.12/+0.13 (1950s), +0.11 (1990s), +0.07/+0.09 (2010s) and **+0.04 (2040s)**: a
     state-dependent drift of about −0.08 W m⁻² over a century.
   - The drift decomposes into C−M −0.06 (coastal −0.03, icy −0.02, open −0.01), the MPAS remainder −0.03, and the fw
     change +0.01.
   - The 1990 excess of 1.27× matches SYNTHESIS fact 2. It is 1.05× in 2040.
3. **The stepper docstring has the wrong sign for the configured formula.** `F/coupled/stepper.py:328-336` says the
   combination "exceeds the MPAS net flux into the ocean by about 0.5 W/m**2" and should be fit to the MPAS flux.
   - That holds only *without* the −334000·PRECST term: C + Lf·snow − M = +0.37 Earth = +0.53 per m² of ocean (1990).
   - With the snow term, as configured, C is 0.11-0.18 W m⁻² per m² of ocean *below* M.
   - Following the docstring recipe (target = MPAS flux) would therefore *add* about +0.11 to +0.18 W m⁻² per m² of
     ocean and make OHU worse. The right target is E3SM's own dOHC/dt (3), not M, because M itself overstates (3) by
     0.16-0.20.
4. **Scorer vs corrector metric.**
   - (4a) exceeds (3) by up to 0.045 W m⁻² (1.5-5 %), growing with time. The scorer counts partial-ocean coastal cells
     at full area and applies no s weighting.
   - Single-member annual endpoints, (4b), add noise of up to 0.06 on 20-yr windows; on the scorer's 40-yr windows the
     noise is ≤ 0.003.

## (b) Scorer OHU vs the corrector integral of hfds, from existing emulator output

Recipe:
- `initial_condition.nc` and `restart.nc` give OHC at the IC label and after the last step, in both metrics.
- The run-mean coupled hfds is rebuilt from `atmosphere/time_mean_diagnostics.nc` `gen_map-*`. Because the combination
  is linear and s is static, this is exact.
- The scorer OHU comes from `selection_reduce.npz`.

All 12 m1 runs with output (rc3, a3e6-orc3, a3e6-o1e50 × 1950/1990/2040/0201) are in `out/emu/summary.md`. Selected rows:

| run | X1 scorer OHU | X2 corrector ΔOHC/Δt | X4 ∫hfds (corrector) | X2−X4 | X3−X2 (metric) | X1−X3 (annual span) | X1−X4 |
|---|---|---|---|---|---|---|---|
| rc3-1990-m1 | 0.6254 | 0.6090 | 0.6088 | +0.0002 | +0.0142 | +0.0023 | **+0.0166** |
| rc3-1950-m1 | 0.1616 | 0.1564 | 0.1564 | 0.0000 | +0.0082 | −0.0030 | +0.0052 |
| rc3-2040-m1 | 1.1621 | 1.1486 | 1.1488 | −0.0002 | +0.0081 | +0.0054 | +0.0132 |
| a3e6-orc3-1990-m1 | 0.5024 | 0.4906 | 0.4903 | +0.0002 | +0.0114 | +0.0004 | +0.0121 |
| rc3-0201-m1 | 0.7514 | 0.7061 | 0.7062 | −0.0001 | +0.0170 | +0.0283 | +0.0452 |

- **The corrector identity holds.** |X2−X4| ≤ 0.0002 in all 12 runs: global OHU in the corrector metric is exactly
  ∫ s·hfds.
- **The scorer's OHU does not equal it within 0.01.** X1−X4 ranges from +0.005 to +0.045.
  - The metric accounts for +0.006 to +0.017: a ratio of 1.007-1.05.
  - Annual-mean endpoints vs IC/end account for −0.006 to +0.028.
- **This is a definitional offset, not a scorer bug.** E3SM is scored in the same metric. Over 1990-2029, E3SM's
  scorer/corrector ratio is 1.032 (0.488/0.473, Table 8), against 1.014-1.024 for the 1990 emulator runs. So the OHU
  *ratio* moves by only about 1 %.
- **No need to "fix the scorer first".** If exact consistency is wanted, score OHU from IC/restart OHC in the corrector
  metric, and from the 5-day E3SM files for truth.
- **Feasibility of per-member checks.** The (b) check needs only the files the evaluator already writes. A per-year
  check would need annual ∫ s·hfds, which is not saved (annual diagnostics are full-sphere means).

## (c) Correction derived from E3SM training years only

- Fit set: windows 0101 1950/1970/2010/2030 and 0201 1950/2010.
- Test set: 1990-2009 (held out) and 2040-59 (beyond training), both members.
- Target: (3) − C.
- Pass rule: |residual| ≤ 0.02 in every test window.

Full table with fit residuals: `out/tables.md` Table 6. Robustness on other fit subsets: Table 7.

| candidate (W m⁻² Earth) | parameters | 1990 0101 / 0201 | 2040 0101 / 0201 | pass |
|---|---|---|---|---|
| A constant (stepper-docstring recipe, target = (3)) | k = −0.095 | −0.014 / −0.013 | +0.055 / +0.058 | FAIL |
| B fw from ACE fields + const | const +0.304 | −0.014 / −0.018 | +0.068 / +0.071 | FAIL |
| C B − ice latent storage | const +0.307 | −0.009 / −0.018 | +0.068 / +0.073 | FAIL |
| D a + b·(ice area, Earth fraction) | a +0.115, b −5.85 | −0.015 / −0.011 | +0.004 / +0.001 | PASS |
| E a + b·(mean SST, °C) | a −1.135, b +0.056 | −0.009 / −0.009 | −0.003 / −0.001 | PASS |
| F a + b·fw(ACE) | a −2.18, b −5.24 | −0.014 / +0.015 | −0.014 / −0.009 | PASS (marginal) |
| **G a + b·ln(CO2/280 ppm)** | **a −0.1423, b +0.1655** | −0.012 / −0.011 | +0.004 / +0.009 | **PASS** |

- **A constant cannot close both periods.** Any constant fit on the training years leaves +0.05 to +0.08 in 2040, and
  the "early" or "late" constants fail 1990 or 2040 by 0.03-0.04.
- **The physical terms do not fix the drift.** Freshwater enthalpy and ice/snow storage fail like the constant (B, C).
- **The drift is a smooth function of the forced state.** Any warming index closes it: D, E and G pass, also when
  refitted on 0101 only, 0201 only or 2010-39 only. Fits on 1950-89 alone fail for all of them, because that span is
  too narrow to set the slope.
- **Recommendation: G.** G depends only on a forcing, not on the emulator's own (possibly biased) ice or SST, so it has
  no state feedback. It uses no emulator output and no historical OHU.
  - In config units per m² of ocean (the offset is multiplied by s): **hfds offset = −0.2025 + 0.2356·ln(CO2/280 ppm)
    W m⁻²**.
  - Equivalent `constant_unaccounted_heating` (per m² of mask_2d area, added after the global mean):
    −0.1912 + 0.2224·ln(CO2/280).
  - CO2 in 2040-63 (476-545 ppm) is a mild extrapolation beyond the training range, which ends near 470 ppm in 2039.
- **Code change needed.** `ocean_forcings_from_atmosphere_offsets` takes scalars only (`F/coupled/stepper.py:349-354,
  1404-1406`). The change:
  - add an optional log-CO2 term in `_get_ocean_forcings`, using the window mean of the atmosphere forcing
    `global_mean_co2`, which is already in `atmos_forcings` (eval configs rename `co2vmr`);
  - for example `ocean_forcings_from_atmosphere_offsets_log_co2: {hfds: {coefficient: 0.2356, reference: 2.8e-4}}`
    next to the constant −0.2025.
- **No-code stand-in: G averaged over each scorer window** (`hfds` offset; `constant_unaccounted_heating` in brackets):

  | start | window | hfds offset (W m⁻² per m² of ocean) | `constant_unaccounted_heating` |
  |---|---|---|---|
  | 1950 | 1950-89 | **−0.166** | −0.156 |
  | 1990 | 1990-2029 | **−0.124** | −0.117 |
  | 2040 | 2040-59 | **−0.063** | −0.060 |

  On the 40-yr E3SM windows, G leaves −0.005 (1950) and +0.002 (1990) (Table 8).

**First-order expectation, not a result.** Adding G to the ensembles in `E/eval/results/*.json` (×1.02 for the metric,
ignoring feedback) changes the OHU ratio as follows:

| system | 1990 | 2040 | 1950 |
|---|---|---|---|
| rc3 | 1.21 → 1.03 | 1.34 → 1.29 | 1.61 → 0.36 |
| a3e6-orc3 | 1.10 → 0.92 | 1.16 → 1.11 | 1.12 → −0.13 |
| a3e6-o1e50 | 1.52 → 1.33 | 1.36 → 1.30 | 2.04 → 0.79 |

- The bookkeeping term is about +0.09 of rc3's +0.10 excess in 1990, but only about 0.04 of its +0.30 excess in 2040,
  where the excess is atmosphere and feedback (SYNTHESIS fact 3).
- In 1950, the emulator atmospheres deliver *less* flux than E3SM's formula (emulator C 0.14-0.16 vs E3SM 0.19), so the
  fix would undershoot. The 1950 denominator, 0.095, is too small for a ratio to mean much.
- O's offsets degraded SST trends (`O/LOG.md:2856, 2870`). Step 3 of the SYNTHESIS plan (paired coupled test) is still
  required before adopting anything.
