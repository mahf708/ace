# EVAL-INVENTORY: how rc3 (B4e3 + Se50) and its candidates were evaluated, and how to re-run that here

Written 2026-12-12 (read-only survey; nothing in the old campaign was changed, no job submitted).

- O = `/pscratch/sd/m/mahf708/ace/configs/experiments/2026-10-30-e3sm-hist-v2026.10.0` (old campaign; code `/pscratch/sd/m/mahf708/ace`)
- N = this campaign dir. C = `/global/cfs/cdirs/m5451/mahf708/hist-v2026.10/runs` (CFS working copy of old runs, see section 0).
- "LOG n" means line n of `O/LOG.md`. Sizes/costs are on 4 x A100 nodes. Numbers marked **[re-derived]** I recomputed
  today from surviving files. Numbers marked **[not checked]** are copied from the file named and were not verified.

---------------------------------------------------------------------------------------------------------------------
## 0. Read this first: where the old data is now

- **Old scratch outputs are gone.** On 12-11 all 54 HPSS-verified bundles were deleted from `O/runs` (LOG 4348-4349:
  3.1 M entries, 74.6 TiB). `O/runs/s2d/hc/<set>/<yyyymm>/` are empty shells. Also gone: `O/runs/gates-summary.txt`,
  `O/runs/dashboard/`, `O/runs/.gate-stage/*` (frozen code stages), `O/runs/s2d/ic/` (hindcast ICs),
  all `runs/<arm>/training_checkpoints/` (incl. `atm-S-cft-B4`, `ocn-prod-stoch-2m-s1`).
- **CFS working copy (complete for the focus configs):** `C/` (2,248 entries). It has:
  - `C/dashboard/score.tsv` + `score.md` (12-01 21:18; the last campaign_score output),
  - the rc3 ensembles with `selection_reduce.npz` (see 1.4 for which members),
  - the B4e3 gate runs `C/atm-Scft-B4-e3-alone-10y`, `C/cpl-Lnoflus-noshf-fsds-ohc0-exp250-d1d2-Scft-B4-e3-10y`
    (`yearly.txt`), `C/l6-Scft-B4-e3/l6.txt`, `C/sstprobe-Scft-B4-e3-{p0,p1,m1}`, `C/sstprobe5-Scft-B4-e3-{p0,p1,m1,p4}-s1..4`,
  - S2D: `C/s2d/e3sm_baseline/` (E3SM hindcast baseline: `data/hindcast_e3sm.nc`, `obs.nc`, `skill_indices*.tsv`),
    `C/s2d/hc/{A-B4e3-S, A-B4e3-S-g277, P-B4e3-S, ...}` (full outputs + `hindcast_emu*.nc`), `C/s2d_cand/` (`s2d_extra.json`,
    `s2d_metrics.json`, `g3_enso.json`, scorecard),
  - `C/fixes/r28-final/` (the rc3-ramp S2D scorecard), `C/fixes/ice/summary.txt`, `C/plus4k/`, `C/paper-compare/`.
- **HPSS only** (`/home/m/mahf708/hist-v2026.10/<bundle>`; manifests in `O/notes/archive-survey/hpss-manifests/`;
  restore one file: `hsi -q 'get - : <dir>/<T>.tar' | tar -xvf - --occurrence=1 <path>`):
  - `gates-summary.txt` (3.4 MB, 12-02) and `e3sm-member-spread.txt`: `r3-000-top` data_006.tar
  - frozen stages `.gate-stage/20261121T095254-0ed963e9d` (campaign), `...-icefix`, `20261201T1253-190f4ab3f-r28`: `r3-000-top` data_000.tar
  - S2D ICs/forcing/template (`runs/s2d/ic/...`): `r3-033-s2d`
  - `refhier/` reductions (T1/T2/T3 reference series): `r3-019-picontrol-Scft-RR0-e3-S-`; `ens25/`: `r3-010-ens-extremes`
- **E3SM member data:** the old path `/pscratch/sd/m/mahf708/v3.LR.historical_0101.aigo/run` now has **0 eam.h0 files**
  (1 mpaso file). Every old config (`ens-*`, gates, S2D) reads it, so every old config fails as is.
  `.../v3.LR.historical_0201.aigo_cpl/run-links` are symlinks into `run-scratch`, which is also gone.
  The re-staged members are in `/pscratch/sd/m/mahf708/e3sm-members/<case>/run/` (0101 has 1501 eam.h0 files; 0301 is
  the CFS 0301 = "0301c", NOT the pscratch 0301 that rc3 was trained on, LOG 3628).
- `/pscratch/sd/m/mahf708/s2d-revive/ops/env.sh` (sourced by `gate_report.sh:5`, `cft6-driver.sh:18`,
  `scripts/s2d_ic/run_all_starts.sh:6`) no longer exists.

---------------------------------------------------------------------------------------------------------------------
## 1. Release criteria (i)-(iv)

### 1.1 Definition (authoritative: `O/scripts/campaign_score.py:1-23` docstring)

| crit | rule | code |
|---|---|---|
| (i) | every 20-yr window's **ensemble-mean** global SST trend within 2 x 0.043 = **±0.086 K/dec** of E3SM's member (the run's own target). "SE-aware" variant `|d| <= 2 sqrt(0.043² + SE²)` reported (column `i_se`), not the criterion | `campaign_score.py:91-99,119-120`; `TOL` line 43 |
| (ii) | 40-yr heat uptake (1990 start, 0101) within 25 % of E3SM's: `|OHU_emu/OHU_e3sm - 1| <= 0.25` | `campaign_score.py:121-126` |
| (iii) | screening gates of the epoch: `|l6/day1| <= 0.1 K` AND `1.8 <= probe/damping <= 2.2 W m-2 K-1` | `campaign_score.py:127-133` |
| (iv) | every configured member of every start finished, finite; max annual global SST bias <= 1 K, max annual global T2m bias <= 2 K | `campaign_score.py:134-136` |
| qualifies | tier 2 complete (all `tier2.members`, lengths, periods) AND (i)-(iv) PASS | `:100-118,137` |
| score | ranking only: RMS of z over 1990-start windows (trend err/0.043) + 1990 OHU (ratio-1)/0.25 | `:84-90`; `metrics.py:193-202`; `selection.yaml:51` |

- Trend = OLS slope x10 of the annual **MPAS `sst` global ocean mean** from `ocean/annual_diagnostics.nc`
  (`O/scripts/selection/metrics.py:64-104,138-160`). Ensemble mean = trend of the member-mean series.
- OHU = (OHC[last]-OHC[first]) / ((ny-1) yr) / A_earth, OHC from the 19 `temperatureCoarsened_k` x level area x DZ
  (`metrics.py:84-86,101-103`). It is an end-to-end difference of annual means, not a fitted trend.
- Diagnostics in the same row (not criteria): Nino3.4 SD ratio / peak period (`metrics._nino_stats`, lines 106-122),
  Pinatubo FSUTOA 1992-1990, sea-ice trend ratio.
- E3SM reference = the run's own `target` source (0101 for 1950/1990/2040 starts; 0201 for the 0201 start), i.e. one member.

### 1.2 Runs that feed it (`O/configs/selection.yaml`)

| start key | member, first day | length | windows | tier-1 n | tier-2 n | seeds |
|---|---|---|---|---|---|---|
| 1990 | 0101, 1990-01-06 | 40 yr (2920 steps of 5 d) | 1990-2009, 2010-2029 | 4 | 8 | 101 + m - 1 |
| 1950 | 0101, 1950-01-06 | 40 yr | 1950-1969, 1970-1989 | - | 8 | 201 + m - 1 |
| 2040 | 0101, 2040-01-06 | 24 yr (0101 ends 2064-12) | 2040-2059 | - | 8 | 301 + m - 1 |
| 0201 | 0201, 1990-01-06 | 40 yr (0201 ends 2055-12) | 1990-2009, 2010-2029 | - | 4 | 401 + m - 1 |

(`selection.yaml:20-28` starts; `:31-47` tiers; `:11` candidate epochs `{first: 6, every: 3}`; `:14-16` oceans.)

- Run name pattern: `ens-<tag>-e<E>-<start>-<OCEAN LETTER>-m<k>` (regex `campaign_score.py:42`). Only names that END in
  `-m<k>` are scored; suffixed sets (`-n13`, `-icefix`, `-po`, `-tb`, `-g277`, `0201y1950`) are ignored by campaign_score and
  were scored by ad-hoc scripts (`scripts/prereg/score_fresh.py`, etc.).
- `<tag>` for an ACE arm `atm-S-xyz` is `Sxyz` (B4 = `Scft-B4`). `gate_metrics()` maps it back with `"atm-S-" + tag[1:]`
  (`campaign_score.py:147`) and reads `runs/gates-summary.txt` via `gates_to_wandb.collect`.
- Ocean letters: D = `ocn-prod-det-2m-s1` ema e50 (De50); **S = `ocn-prod-stoch-2m-s1` ema e50 (Se50)**; J = O3 e4;
  G = O5 e9; K = O7 e7; W = O15 e6; N = n4 e70; X = x150 e70 (HANDOFF.md:154-155; `notes/finetunes.yaml`).
- Entry point: `python -m fme.coupled.evaluator <cfg>` (targets loaded, `source=['target','prediction']`).
- The rc3 member config (example `O/configs/ens-Scft-B4-e3-1990-S-m1.yaml`): `n_coupled_steps: 2920`, `seed: 101`, ocean
  stepper override = ocean_corrector with `additive_profile`, exponential, e-fold 250 m, `constant_unaccounted_heating 0.0`,
  hfds offset 0.0, **no `freezing_excess_ramp`, no `max_sst_for_sea_ice`, no `noise_scale`** (default 1.0), code
  `0ed963e9d` (`C/ens-Scft-B4-e3-1990-S-m1/src/COMMIT`). **So every criteria number for rc3 is from the rc2 form (no
  ramp).** The only rc3-as-shipped (ramp) free-run sets are ENS25 (1.5) and the 4 AMOC members.

### 1.3 Generators

| generator | what it writes |
|---|---|
| `O/scripts/selection/ensembles.py` (called by `sbatch/gate_queue.py` on every scan) | tier-1/tier-2 `ens-*` configs for every `atm-S-*` arm from `selection.yaml`; `screening_configs()` lines 120-143 copies the nearest gated epoch's gate configs; `screen_pass()` 146-157 |
| `O/scripts/selection/copy_ens_epoch.py <src arm> <src ep> <dst arm> <dst ep> [starts] [--oceans] [--skip-existing]` | copies an existing epoch's ens configs swapping ckpt/tag (HANDOFF.md:294) |
| `O/scripts/selection/make_ft_epoch.py`, `make_sibling_epoch.py`, `make_volc_*` | fine-tune / sibling-seed epoch configs (HANDOFF.md:122,127,129) |
| `O/scripts/cft/make_cft_atm_arm.py B4 <E> atm-S-prod-p2-3m-resA-s6 9` | extracts the CFT atmosphere (`/pscratch/sd/m/mahf708/ace/scripts/coupled/create_decoupled_checkpoint.py`) into `runs/atm-S-cft-B4/`, copies the parent's gate configs and `ens-*-1990-[DS]-m1..4` (lines 27, 58-82) |
| `O/scripts/cft/cft6-driver.sh` (cron) | per B4 epoch: wait for `ema_ckpt_000E` stable 5 min, run make_cft_atm_arm, then `copy_ens_epoch.py ... 2040 --oceans D` |
| `O/scripts/paper_outputs/outputs.py` (`add_paper_outputs`) | the `-po` monthly/daily output variants |

### 1.4 Scoring and the rc3 rows

- Scorer: `python -I O/scripts/campaign_score.py [--exp DIR] --out PREFIX` on a CPU node (first pass reads every run's
  netCDF; cached in `<run>/selection_reduce.npz`). Outputs `PREFIX.{md,tsv}`; dashboard copy `runs/dashboard/score.tsv`.
- **rc3 row (B4e3 + S), `C/dashboard/score.tsv`, 12-01 21:18, rank 125 of the table:**
  tier 2, score 1.57; 1990-2009 **-0.090 ± 0.007 (n=24)**, 2010-29 +0.060 ± 0.010 (24), 1950-69 +0.071 ± 0.007 (24),
  1970-89 -0.047 ± 0.007 (24), 2040-59 **-0.093 ± 0.007 (24)**; 0201: 1990-2009 -0.030 ± 0.010 (16), 2010-29 +0.063 ± 0.012 (16);
  **OHU ratio 1.25**; L6 +0.075; damping 2.09; **(i) FAIL, (i)-SE FAIL, (ii) FAIL, (iii) PASS, (iv) PASS; qualifies no.**
- **[re-derived]** today from `C/ens-Scft-B4-e3-*-S-m*/selection_reduce.npz` (script in the Claude scratchpad, same
  formulas as `metrics.py`): 1990 n=24: 1990-2009 **-0.090**, 2010-29 **+0.060**, OHU ratio **1.254** (so (ii) fails by
  0.004); 2040 n=24: **-0.093**. Matches score.tsv exactly. 1950 and 0201 could not be fully re-derived: CFS holds only
  1950 S m1-8 (n=8 gives +0.076 / -0.052) and 0201 S m1-4 (n=4: -0.032 / +0.083); the other members are HPSS-only.
  E3SM 0101 target trends (same file): 1950-69 -0.023, 1970-89 +0.096, 1990-2009 +0.218, 2010-29 +0.171, 2040-59 +0.283;
  0201 target 1990-2009 +0.103, 2010-29 +0.206.
- History of the rc3 numbers (prefer the latest):
  - LOG 2870 (11-27 21:25) tier 1 n=4: 1990 -0.053, 2010 +0.028, **OHU 1.20 "passes ii"** -> superseded by n=24 (OHU 1.25, FAIL).
  - LOG 3051 (11-29 01:28) n=17-24: 1990 -0.090, 2040 -0.093, 2010 +0.060, 1950 +0.070.
  - `O/notes/SHORTLIST-20261129.md:52-53` fresh-only (m9+): 1990-2009 **-0.099 ± 0.017**, 2040-59 **-0.094 ± 0.019**;
    OHC trend ratio 1.70 (1950 starts), 1.40 (2040 starts); `notes/provenance/B4e3+Se50.yaml:112` "OHU 1.40-1.70 (fails (ii))".
  - rc3 was chosen as the **S2D model**, not by (i)-(iv) (SHORTLIST:43-58; N `notes/review/2026-12-12-gates/SYNTHESIS.md` item 1).
    The pairs that did qualify: B4e3 + J (rank 1, score 0.54) and B4e3 + D (rank 11, OHU 1.05; with the 277 K guard,
    LOG 2981). B4e3 + D 2040-59 -0.076 unguarded vs -0.055 guarded (spurious open-ocean ice, LOG 2924-2936).
- Parent without the coupled fine-tune (useful comparator for N, whose atmospheres have no CFT): E66S06 e9 + Se50
  1990 -0.089, 2040 -0.079 (LOG 3051); E66S06 e9 + De50 = first qualifier 11-26 (provenance yaml:97); with Se50 only (ii)
  failed (OHU 1.26).
- (iv) extras used for rc3 but NOT in campaign_score: G4 uninterrupted 1940-2064 audit (8/8 collapse-free, but 7/8 grow
  spurious open-ocean ice after 2038-2062 without guard; LOG 3096, `scripts/rollouts_deep/a7_stability.py`);
  piControl 70 yr x2 SST drift (B4e3+Se50 +0.007 K/dec, LOG 3084; tie-break limit 0.025, `notes/PREREG-TIEBREAK-20261128.md`).

### 1.5 rc3-as-shipped (ramp) forced-response numbers: ENS25

- `O/notes/ENS25.md`, prereg `O/notes/PREREG-RELEASE-ENS25-20261206.txt`; LOG 3784 (queued), 3845 (result).
- 25 members, 0101 state 1950-01-06 -> 2064-01-06 (8322 steps), seeds 2501-2525, `fme.coupled.evaluator`, stage r28 (190f4ab3f),
  configs `runs/ens25/configs/` from `scripts/ens25/make_configs.py` (template `runs/amoc-release/configs/hist-m1-a.yaml`);
  runner `scripts/ens25/run_member.sh`; scorer `python -I scripts/ens25/score.py --reduce 16` then `--stats` (needs `runs/refhier/`).
- Results (ENS25.md "Result"): T2m trend 1950-2014 0.122 vs T1 0.145 / T2 0.151 / T3 0.155; SST 0.067 vs 0.099 / 0.089 / 0.094;
  Sept NH ice trend 1979-2014 -0.24 vs -0.94 / -0.92 / -0.96 (0.25 of E3SM); Nino3.4 SD 1.30 vs 1.29 (T3); 2-3 yr share 0.67 vs 0.52.
- Outputs are HPSS-only (`r3-010-ens-extremes`); not on CFS.

---------------------------------------------------------------------------------------------------------------------
## 2. Per-epoch screening gates

### 2.1 What runs per atmosphere epoch (task list: `O/sbatch/gate_queue.py:129-213`; dispatcher `O/sbatch/gate-dispatch.sh`)

| gate | config (B4e3 example) | entry | what | scored by |
|---|---|---|---|---|
| atm alone 10 yr | `O/configs/atm-Scft-B4-e3-alone-10y.yaml` | `fme.ace.evaluator` | 14600 steps (10 yr), 1990-01-06, 0101 EAM, E3SM SST/ice prescribed, no seed | `O/scripts/gate_report.sh` (collapse month = LH bias < -10 W/m2 and |tau| ratio < 0.8, lines 2,10) |
| coupled 10 yr | `O/configs/cpl-Lnoflus-noshf-fsds-ohc0-exp250-d1d2-Scft-B4-e3-10y.yaml` | `fme.coupled.evaluator` | 730 steps, 1990-01-06, seed 101; **ocean = fixed reference** `/pscratch/sd/m/mahf708/ohcprof-20261101/ckpts/noflus-noshf-fsds-ema7-ohcprof-exp500.tar` (exists), e-fold 250, unaccounted heating -0.25, hfds offset -0.57 | `O/scripts/cpl_summary.py` -> `yearly.txt`; `scripts/flux_budget.py` |
| coupled 20 yr from 2010 | `...-from2010-20y` (only some epochs, `make_bundle_configs.py` when e%3==0) | same | | same |
| fixed-SST damping | `sstprobe-<T>-{p0,p1,m1}` | `fme.ace.evaluator` | alone config, 2 yr (`n_forward_steps 2920`), seed 950, `overwrite.add_scalar.sst` 273.15 +0/+1/-1 K, sea ice held | `O/scripts/gates_to_wandb.py:83-108`: (p1-m1)/2 of daily `weighted_mean_gen-*`, mean of days 365-730; damping = LHFLX+SHFLX+FLUS-FLDS-FSNS; also toa = FLUT+FSUTOA, t2m/K. `scripts/drift/gpu3/score_sstprobe.py` for 30 d / yr1 / yr2 / asymmetry |
| L6 CO2 probe | built on the fly by `O/scripts/l6_co2_probe.py` | `fme.ace.evaluator` | 2 runs, 40 steps (10 d), seed 1, start 1985-07-01, `overwrite.multiply_scalar.global_mean_co2` 1.0 vs 1.2 | land (LANDFRAC>0.5 from hard-coded `...0101.aigo.eam.h0.1985-07.nc`, lines 27-30) cos-lat mean of dTat2m at step 3 ("day 1") and last step; FAIL if |day1|>0.1 K (line 31) -> `runs/l6-<T>/l6.txt` |
| P1 | `p1-<T>` | | from the alone config | `scripts/s2d/p1/run_p1.sh` |

- Config writers: `O/scripts/make_bundle_configs.py:158-204` (`ace_gates`, copies from `atm-Sblend-full-e2-alone-10y` and
  `cpl-Lnoflus-noshf-fsds-ohc0-exp250-d1d2-Sblend-full-e2-20y-m1`; probes 173-188, `shift_sst` 139-155);
  later arms: `selection/ensembles.py:120-143`; CFT arms: `cft/make_cft_atm_arm.py`. Early variants:
  `scripts/run_scratch_gates.sh` (+ `make_smoke_configs.scratch_gates`), `make_bundle_d_gates.py`.
- Collection: `O/scripts/gates_to_wandb.py <arm>` reads `runs/gates-summary.txt` (last line per gate wins, 47-53),
  `runs/<cpl gate>/yearly.txt` (56-69), `runs/sstprobe-*/mean_diagnostics.nc`; `collect()` 111-148 gives keys
  `l6/day1, l6/day10, p1/pass, alone/{collapse_months,min_tau_ratio,min_lh_bias,last_t2m_bias}, cpl/{sst_rmse_mean,
  sst_bias_trend, sst_bias_last, t2m_bias_last, g3_mean, southern_ocean_mean}, cpl2010/..., probe/{damping,toa,t2m_per_k}`;
  writes `runs/<arm>/gates_by_epoch.tsv` (151-158) and `ens_by_epoch.tsv`; W&B entity e3sm-aig, project
  e3sm-exps-hist-v2026.10.0 (256-257).
- **Tier-1 screen** (gates an epoch into 4-member 1990 ensembles), `selection.yaml:35-38`, applied in `ensembles.py:146-157`:
  `|cpl/sst_bias_last| <= 0.5 K`, `|cpl/g3_mean| <= 5.0`, `alone/collapse_months == 0`. L6/damping are not in the screen;
  they are criterion (iii) at scoring time.
- Damping replicates (used for B4): `O/scripts/damping/replicates.py`, configs `configs/sstprobe5-<T>-{p1,m1,p0,p4}-s<k>.yaml`
  (5 yr, seeds 951-954; p4 = +4 K). Reports yr 2 (pooled with the 2-yr gate pair) and yr 2-5 mean ± SD. Replicate noise
  ~0.1-0.14 (LOG 2850).

### 2.2 B4e3 gate values

| gate | value | source |
|---|---|---|
| L6 day 1 / day 10 | **+0.075 / +0.164 K** (PASS) | `C/l6-Scft-B4-e3/l6.txt` **[re-read]**; LOG 2905 |
| damping (2-yr gate) | **2.09** | LOG 2870; score.tsv |
| damping replicates | 2.00 (yr 2, n=5) / 1.92 (yr 2-5) | LOG 2903 (11-28 02:18) **[not checked]** |
| damping other B4 epochs | e1 1.85, e2 1.99 (repl 1.94 / 1.91), e4 2.03 | LOG 2870, 2892, 2903 |
| coupled 10-yr gate (ref ocean) | yr-10 SST bias **-0.05 K**, rmse 1.08; T2m bias -0.10 (yr 1-10 SST bias -0.09..+0.25) | `C/cpl-Lnoflus-...-Scft-B4-e3-10y/yearly.txt` **[re-read]** |
| G3 mean, collapse months | not in LOG; `gates-summary.txt` / `gates_by_epoch.tsv` are HPSS-only | - |

### 2.3 How the B4 coupled fine-tune was gated

- Recipe: arm B4 in `O/scripts/cft/make_cft_configs.py:121`: atmosphere E66S06 e9 (`atm-S-prod-p2-3m-resA-s6` ema 9)
  trained coupled against **frozen ocean D**, 4 epochs, B2 windows, warm-up 100; config `O/configs/cpl-cft-B4.yaml`; real
  train config `runs/cpl-cft-B4/job/train.yaml` (provenance note: atm-S-cft-B4 has no job/); job 62111352 (LOG 2827).
- Per epoch (cft6-driver.sh): gates above with the copied parent configs, 1990 D/S m1-4 (tier 1), 2040 D; then tier 2 by
  hand (LOG 2870 promoted B4 e2/e3). Epoch 3 picked on (i)/(ii)/(iii) of the D pairing (qualifier LOG 2905) and S2D for S.
- No gate selected Se50: it is the last EMA epoch of a 50-epoch run (`O/configs/ocn-prod-stoch-2m-s1.yaml:8`;
  LOG 3089 "epoch picks for ... ocean e50 undocumented"). Post-hoc OCN-EPOCH-COUPLED (B4e3 + Se20/30/40/50r) found no
  better epoch (LOG 3771, 3806).

### 2.4 Ocean gates (Samudra epochs)

- `make_bundle_configs.py:207-233` (`ocean_gates`), epochs 10, 20, 30, 40, 50:
  - `<arm>-eN-alone-10y`: `fme.ace.evaluator`, 730 steps of 5 d from 1990-01-06, E3SM 0101 fluxes (`window_mean`, hfds
    combine), e.g. `O/configs/ocn-prod-stoch-2m-s1-e50-alone-10y.yaml`. Scored by `O/scripts/ocn_trend_share.py`
    (SST trend share vs E3SM %, all / yr 1-5 / yr 6-10, bias) -> keys `alone/share_*`, `alone/bias`.
  - `cpl-<arm>-eN-10y`: coupled to a fixed reference ACE `runs/atm-S-blend-full/.../ema_ckpt_0002.tar` (deleted; HPSS
    `c1-ckpt-03/04-atm-S-blend`), exp250.
- Se50 early numbers: alone share 107 / 106 / 74 %, bias +0.02, coupled 0.89-1.26 (LOG 300, 11-08) **[not checked]**.
- Later ocean fine-tunes used `O/scripts/oft/oft-driver.sh` + `oft/summarize.py` (SST trend err, bias, OHU split 0-230 m,
  >230 m) -> `runs/oft/summary.tsv`.
- Stochastic ocean specifics: gated exactly like D (no noise-specific gate); the stochastic effect showed up only in (i)/(ii)
  (S hurts trends/OHU, LOG/HANDOFF 4.8) and in S2D (S gives the spread/skill). Noise-scale tests (x1.3, x1.6) shifted
  forced trends and caused piControl warming drift (+0.052/+0.066, +0.119 K/dec; LOG 3064, 3084) -> ship 1.0.
- Freezing ramp R28 was validated as an inference-only fix by the fix-4 battery (`C/fixes/ice/summary.txt`,
  `O/notes/fixes-20261130/PREREG-ICE.txt`): T0 warm-ice screen 0.02x release, P1 free-run spurious ice 0/8 members,
  P2 piControl, P3 extent, P4 S2D no-harm D -0.032 [-0.066, +0.006], P5 Nino3.4 SD/LE 0.92 -> FIX (LOG 3361, 3379).

### 2.5 Mapping to N

- N trains the ocean WITH the ramp on (SYNTHESIS item 4) and adds CFS-0301; Se50 trained without it. N atmospheres get no
  coupled fine-tune; rc3's atmosphere is the 3-epoch CFT B4e3. Gate both raw N epochs and (if run) a B4-style CFT.
- The coupled 10-yr gate used a fixed reference ocean, so it screens the atmosphere only. For N's 5 x 3 pairing add a
  coupled 10-yr gate with each candidate ocean (old tier-1 1990 m1-4 served that role).

---------------------------------------------------------------------------------------------------------------------
## 3. S2D hindcast evaluation

### 3.1 Design

- Prereg `O/notes/PREREG-S2D-SHORTLIST-20261128.md` (gates lines 11-19, amendment 29-33, HadISST deviation 35-38).
  `O/drafts/s2d-gates.md` is the older P0-P7 design (10-30/31), superseded, but its sections 1 and 6 explain the E3SM data,
  the 5-day grid traps and batching.
- **Variant A** (default; E3SM's own protocol): ICs = E3SM FOSIRL S2D initial states (CFS
  `/global/cfs/cdirs/e3smdata/simulations/S2S2D/`, case `WCYCL20TR_ne30pg2_r05_IcoswISC30E3r5_JRA55_FOSIRL_{init}0100`),
  converted by `scripts/s2d_ic/run_all_starts.sh` -> `runs/s2d/ic/full/<ym>`, then `scripts/s2d_hc/make_variant_a.py`
  (STW_0/1 swapped from the 0101 tape because ERA5 strat. water is ~+18 SD; header 1-6, line 21, 35-37) -> `runs/s2d/ic/A/<ym>`.
- **78 starts** (May 1 and Nov 1, 1980-2018), **10 members** (E3SM EN00-09; 201105 has 7), **24 months** (`n_coupled_steps: 146`,
  `make_configs.py:109`), `n_ensemble_per_ic: 1`, seed 101; all members of a start as samples in one
  `python -m fme.coupled.inference` process. Nov starts read ocean forcing shifted -1 day
  (`runs/s2d/ic/forcing/landfrac5d-minus1d`, `scripts/s2d_ic/make_shifted_landfrac.py`; `make_configs.py:114-115`).
- Other variants: P (all fields from the 0101 tape, perfect model, `make_variant_p.py`; seasonal `P-B4e3-S-g277-{jan..dec}`),
  N (anomaly init), Aq (STW ablation), P0201/P0301, W1 never-trained members 0051/0151/0251 (`scripts/deep_w1/`).
- Configs: `scripts/s2d_hc/make_configs.py <variant> <system>`; `SYSTEMS["B4e3-S"]` lines 75-76 point at the deleted
  `runs/atm-S-cft-B4/.../ema_ckpt_0003.tar` + `runs/ocn-prod-stoch-2m-s1/.../ema_ckpt_0050.tar`; template
  `runs/s2d/ic/199005/inference-EN00.yaml` (line 98, HPSS r3-033). Runners `run_hindcasts.sh` / `run_hindcasts_stage.sh`
  (`STAGE=${S2D_STAGE:-$EXP/runs/.gate-stage/20261121T095254-0ed963e9d}`, line 10), `hc-batch.sh`, `interactive-fill.sh`.
  Output `runs/s2d/hc/<variant>-<system>/{configs,claims,done,failed,logs,<ym>/...,hindcast_emu{,_extra}.nc}`.

### 3.2 Skill pipeline and gates

- `scripts/s2d_hc/pipeline_sets.sh` (waits for 78 done, then `assemble.py` -> `compute_skill.py --hindcast $B/hindcast_emu.nc
  --tag emuA-<set>` -> `assemble_extra.py` -> `compute_skill_extra.py`); `scripts/s2d_cand/run_sets2.sh` adds `collapse_scan.py`.
- `scripts/s2d_skill/common.py`: obs `/global/cfs/cdirs/e3sm/diagnostics/observations/Atm/time-series`, `OUT=EXP/runs/s2d/e3sm_baseline`.
  `metrics.py`: `acc` (75), `spread_ratio` (140), `spread_ratio_adj` x sqrt((m+1)/m) (143). Probabilistic:
  `scripts/s2d_cand/s2d_metrics.py` (fair CRPS, CRPSS vs Gaussian climatology, rank histograms).
- Gates (`scripts/s2d_cand/s2d_extra.py`, `g3_enso.py`):
  - G1: May Nino3.4 ACC, mean of leads 4-9 (and 13-24) vs HadISST; fail only if cand - ref <= -0.10 AND 95 % CI excludes 0;
    paired bootstrap over start years, 10,000 resamples, seed 20261128 (`s2d_extra.py:57,228`; `REF="E66S06e9-S"` line 55).
  - G2 (amended): spread / RMSE(ens mean vs HadISST) x sqrt((m+1)/m), median over leads 3-12, May/Nov averaged, within 0.7-1.3 (238-245).
  - G3: free-run Nino3.4 SD within 0.85-1.15 of LE and E3SM piControl (`g3_enso.py:148`).
  - G4: no collapse (hindcasts + 40-yr runs; `collapse_scan.py`). G5: lead-1 shock, reported only.
  - Later release-grade S2D scorecard: `O/scripts/fixes_r28/score.py` (W4 CV drift-corrected ACC for nino34, PDO, IOD, gmt/lmt
    raw+detrended, NH/SH extent, SPG SST, T300; vs HadISST/ERSST/OISST/NSIDC/EN4; paired block bootstrap; seed-2 null).

### 3.3 rc3 S2D numbers

| quantity | value | source |
|---|---|---|
| May Nino3.4 ACC L4-9 (variant A, no ramp) | **0.749**; E3SM hindcasts **0.820**; ref E66S06e9+Se50 0.740; G1 d +0.009 [-0.026,+0.052] | LOG 3030 (11-28 22:09); `C/s2d_cand/s2d_extra.json` |
| year-2 (L13-24) | 0.379 (G1 d +0.062) | same |
| G2 spread/skill | 0.973 (May 0.857, Nov 1.089); per-member 0.690 (reported) | s2d_extra.json |
| CRPSS yr1/yr2 | 0.28 / 0.00 | LOG 3030 |
| vs E3SM | d -0.07 [-0.17, +0.00]; climpred reproduces 0.749/0.820 | LOG 3125, 3215 |
| **rc3 as shipped (ramp, `A-B4e3-S-r28det`, deterministic)** | May Nino3.4 L4-9 0.739 (R 0.749, seed-2 null R2 0.718, E3SM 0.818); Nov 0.778 (E3SM 0.721); Rd-R -0.009 [-0.063,+0.020]; beyond-null: SH extent Nov gain, PDO Nov yr-2 harm | `C/fixes/r28-final/scorecard.txt` (12-01 14:22) **[re-read]** |
| W1 never-trained members (variant P, pooled 0051/0151/0251) | 0.853 [0.795, 0.896] vs threshold 0.84 (held narrowly); per member 0.81/0.87/0.88; in-sample 0.94 | LOG 3244 |
| G4 | 0 flagged of 78 starts; uninterrupted 8/8 collapse-free | s2d_extra.json; LOG 3096 |
| shock month 1 | +0.54 K May, +0.45 K Nov | LOG 3167 |

### 3.4 E3SM baseline files

- Built 11-23 (LOG 1977) from the raw S2S2D members (still on CFS). Copy: `C/s2d/e3sm_baseline/` (`data/hindcast_e3sm.nc`
  486 MB, `obs.nc`, `uninit_e3sm.nc`, `*_extra.nc`, `members{3,4}_e3sm.nc`, `skill_indices.tsv`, `skill_indices_emuA-B4e3-S.tsv`).
  `hindcast_e3sm.nc`/`obs.nc` were not found in the HPSS manifests: the CFS copy may be the only archived copy.

---------------------------------------------------------------------------------------------------------------------
## 4. Inference configs that reproduce rc3

- **Shipped:** `O/release-staging/public-rc3/configs/{inference,hindcast,evaluator}.yaml` (same files in `N/torchcmp/rc3/configs/`).
  `inference.yaml:39-85` ocean stepper override:
  - `noise_scale: 1.0`
  - ocean_corrector: `force_positive_names` = salinityCoarsened_0..18 + iceVolumeTotal;
    `sea_ice_fraction_correction` (`remove_negative_ocean_fraction: false`, `zero_where_ice_free_names: [iceVolumeTotal]`,
    **`freezing_excess_ramp: [2.0, 8.0]`**); `ocean_heat_content_correction`: `additive_profile`, exponential,
    **`e_folding_depth: 250.0`**, density 1026, cp 3996, `constant_unaccounted_heating: 0.0`.
  - no `max_sst_for_sea_ice` (277 K guard OFF); hfds = FSNS+FLDS-FLUS-LHFLX-SHFLX-334000*frozen precip, offset 0.0;
    `ocean_fraction_prediction` with `land_off_ocean_mask: true`.
- Checkpoints: `public-rc3/checkpoints/atmosphere.tar` (md5 d12230f4...) and `ocean.tar` (md5 61c459bb...); bitwise
  equal in tensors to atm-S-cft-B4 ema e3 / ocn-prod-stoch-2m-s1 ema e50 (LOG 3089 provenance).
- fme commit `190f4ab3f` (ramp); verified by `public-rc3-verify_configs.txt` (strict parse; ramp on; override to null
  reproduces rc2). Campaign criteria/S2D used `0ed963e9d` (no ramp); guarded variants used the icefix stage (`max_sst_for_sea_ice: 277`).
- Variants that were evaluated and their name suffix: `-g277` (guard 277 K), `-r28` (ramp), `-n13`/`-n16` (noise 1.3/1.6),
  `-det` (deterministic=true).
- Under N's env: `N/torchcmp/run.sh` runs `fme.coupled.inference configs/inference.yaml` with
  `--override experiment_dir=... n_coupled_steps=<2|73> seed=0 deterministic=true` in the old venv (torch 2.10) and
  the N venv (torch 2.14.1). Result (N LOG 12-11 20:00): not bitwise, version difference ~ seed-to-seed SD over 1 yr.
- To rebuild old-style evaluator configs (with targets) for rc3 under N: take `O/configs/ens-Scft-B4-e3-<start>-S-m<k>.yaml`,
  replace the two checkpoint paths with the release tars, the data paths with `/pscratch/sd/m/mahf708/e3sm-members/...`,
  and add `freezing_excess_ramp: [2.0, 8.0]` under `sea_ice_fraction_correction`. `O/scripts/fixes_r28/make_configs.py`
  and `scripts/ens25/make_configs.py` already do the ramp insertion.

---------------------------------------------------------------------------------------------------------------------
## 5. Porting: path dependencies and cost

### 5.1 What to change

| item | where | change |
|---|---|---|
| EXP root | derived from `__file__` in `campaign_score.py:35-36`, `metrics.py:27-28`, `gates_to_wandb.py:35`, `l6_co2_probe.py:24`, `make_cft_atm_arm.py:23`, `replicates.py:107`, `make_bundle_configs.py:22` | copy scripts into N/scripts and they follow. Hard-coded O in `run_cft_gates.sh:8`, `run_gates_live.sh:8`, `gates/run_extra_gates.sh:10`, `cft6-driver.sh:14`, `s2d_hc/{hc-batch.sh:7, run_hindcasts*.sh:9, pipeline_sets.sh:7, interactive-fill.sh:10, hc_then_gates.sh:9}`, `s2d_cand/{run_sets,run_sets2,wait_score}.sh:5-6`, `s2d_ic/s2d_common.py:23`, `run_all_starts.sh:5` |
| frozen code stage | `runs/.gate-stage/20261121T095254-0ed963e9d` (gate scripts, `run_hindcasts_stage.sh:10`, `oft/summarize.py:10`) | use N's frozen `runs/<name>/src` or a `git archive` of N HEAD; N has its own `pool/` instead of `gate-dispatch.sh` + `runs/.gate-queue/` |
| member data | every config: `/pscratch/sd/m/mahf708/v3.LR.historical_0101.aigo/run` (empty), `.../0201.aigo_cpl/run-links` (dangling) | `/pscratch/sd/m/mahf708/e3sm-members/<case>/run` (0301 -> run-seg1/run-seg2, and it is 0301c) |
| L6 land mask | `l6_co2_probe.py:27-30` hard-coded 0101 eam.h0 1985-07 | point at e3sm-members 0101 |
| checkpoints | `selection.yaml:15-16`, `make_cft_*`, `s2d_hc/make_configs.py:75-76`, gate configs | N `runs/<name>/training_checkpoints/ema_ckpt_00NN.tar`; rc3 tars for the reference |
| reference ACE for ocean gates | `runs/atm-S-blend-full/.../ema_ckpt_0002.tar` (deleted) | restore from HPSS or use rc3 atmosphere.tar as the fixed partner |
| coupled-gate reference ocean | `/pscratch/sd/m/mahf708/ohcprof-20261101/ckpts/noflus-noshf-fsds-ema7-ohcprof-exp500.tar` | exists |
| gate summary | `campaign_score.gate_metrics` needs `runs/gates-summary.txt` | restore from HPSS r3-000-top for old rows; for N write a new summary or feed (iii) directly |
| naming | `atm-S-` -> `S` (`gate_queue.py:114-116`, `gates_to_wandb.py:43-44`, `campaign_score.py:147`, `make_cft_atm_arm.py:30-31`); `ens-<tag>-e<E>-<start>-<L>-m<k>` regex; ocean arms `ocn-` | N names `atm-s1..s5`, `ocn-s1..s3`: either adopt tags `Sretrain-s1` with symlinked arm dirs, or patch the regex/mapping |
| S2D ICs, forcing, template | `runs/s2d/ic/{A,P,...}`, `ic/forcing/landfrac5d-minus1d`, `ic/199005/inference-EN00.yaml` | restore from HPSS `r3-033-s2d` (cheaper than rebuilding from S2S2D) |
| S2D baseline | `s2d_skill/common.py` OUT | point at `C/s2d/e3sm_baseline/` |
| S2D reference system | `s2d_extra.py:55 REF="E66S06e9-S"` | set REF to the rc3-under-N set |
| env.sh | `/pscratch/sd/m/mahf708/s2d-revive/ops/env.sh` (gone) | `N/tools/env.sh` |
| other | `assemble_extra.py:40` LANDFRAC `e3sm-hist-inputs/landfrac5d/landfrac5d.1990.nc` (exists); W&B project; accounts m5451_g/_CAP_histaigs (gone) -> e3sm_g pools | |

### 5.2 Cost per item (node = 4 A100; one run per GPU, 4 per node)

Measured rates: coupled free run 0.077 GPU-h per simulated year at 4/node (LOG 1744) = **~0.02 node-h/yr**
(ENS25: 114 yr in 8.4 h on one GPU each, LOG/ENS25.md, consistent); one S2D start (10 members x 24 months) ~69 GPU-min
(28.5 s/window, `C/s2d/hc/A-B4e3-S/logs/199005.log`); screening set 3.7 GPU-h per atm epoch (`O/sbatch/dashboard/criteria.html:86`).
The "4150 SYPD/GPU batched" benchmark (LOG 3102) is pure inference without output; real S2D sets ran ~10x slower.

| item | sim-yr | node-h (estimate) |
|---|---|---|
| screening set per atm epoch (alone 10 y, coupled 10 y, 3 probes x 2 y, L6, P1) | ~18 | ~1 |
| damping replicates + 4 K probe (4 seeds x {p1,m1,p0,p4} x 5 y) | 80 (ACE-alone) | ~2 (estimate, ACE-alone rate not measured here) |
| ocean-alone 10 y per ocean epoch | 10 | ~0.1 |
| tier 1 per pair (1990 x4 x 40 y) | 160 | ~3-4 |
| tier 2 per pair (8x40 + 8x40 + 8x24 + 4x40) | 992 | ~20-25 (LOG 1713 quotes 37 node-h per checkpoint for the full selection appendix) |
| rc3-grade confirmation n=24 per window (+0201 n=16) | ~3,100 | ~60-80 |
| piControl 70 y x 2 | 140 | ~3 |
| uninterrupted 1940-2064 x 8 (G4, spurious-ice check) | 1,000 | ~20-25 |
| ENS25-type 25 x 1950-2063 | 2,850 | ~55-60 packed (it ran 1 member/node = 210 node-h) |
| S2D variant A set (78 starts) | 1,560 | **~22.5** (90 GPU-h) |
| S2D variant P set | 1,560 | ~22.5 |
| W1 never-trained (3 members x ~65 starts) | ~3,900 | ~55 |
| decadal hindcasts (35 starts x 10 x 10 yr) | 3,500 | ~55 (5.8-6.2 h per start-task, LOG 3129) |
| CPU scoring (campaign_score first pass, S2D assemble+skill) | - | 0.5 CPU node-h per S2D set; campaign_score minutes once cached |

---------------------------------------------------------------------------------------------------------------------
## 6. Reference values (E3SM / LE / obs) used by gates and analyses

Tiers (notes/refhier/README.md): T1 = training members 0101/0201/pscratch-0301; T2 = never-trained 0051c/0151c/0251c/CFS-0301c;
T3 = 25-member v3.XLE (atm only, to 2024). In N, 0101/0201/CFS-0301 are all training members (SYNTHESIS item 2).

| reference | value | source | how computed | later correction? | checked today? |
|---|---|---|---|---|---|
| 20-yr global SST trend SD (criterion (i) unit) | **0.043 K/dec [0.034, 0.061]** | `metrics.py:32`; LOG 245 (11-05) `runs/e3sm-member-spread.txt` (HPSS r3-000-top) | SD over **5 standard v3 members, TS 50S-50N**; 0101-vs-0201 tape 0.047; AR(1) 0.043 | not corrected, but it is applied to a different measure (MPAS global `sst`) than it was estimated on. LE per-window SDs from paper-compare: 1950-69 ±0.051 (all~), 1990-09 ±0.039 (open water) | **NOT re-derived** (file on HPSS). Mismatch of measure flagged |
| E3SM target trends (0101) | 1950-69 -0.023, 1970-89 +0.096, 1990-09 +0.218, 2010-29 +0.171, 2040-59 +0.283; 0201 1990-09 +0.103, 2010-29 +0.206 | run `target` source | OLS of annual MPAS global sst | - | **re-derived** from rc3 npz (matches paper-compare table) |
| LE mean trends (all~ measure) | 1950-69 -0.037 [-0.110,+0.045]; 1970-89 +0.091; 1990-09 +0.199 [+0.133,+0.267]; 2005-24 +0.217; 2031-50 (50S-50N) +0.255 | `C/paper-compare/README.md:34-60` | 25 LE members, TS under open water, 271.35 K under ice, over 1-LANDFRAC | 11-25 10:45 correction (LOG 2457): 0101 is within +0.014/+0.005/+0.019 of LE mean (not "40-57 % noise") | not re-derived |
| sst_all~ vs ts_ocn | measure 'all' (MPAS) vs all~: agree within 0.0005 K/dec; **ts_ocn (TS over all ocean) trends ~30 % faster**: 1950-2014 T1 0.130 vs sst_glb 0.099; T3 ts_ocn 0.122 | `C/paper-compare/README.md:44-52`; `O/notes/refhier/RELEASE-HIERARCHY.tables.md:13-18` | refhier reductions | codex's citation "LOG 3628" for this is wrong (3628 is about 0301); the numbers themselves hold | **spot-checked** in the tables (ratio 1.31). Use all~ for LE comparisons, never ts_ocn |
| OHU reference ((ii)) | each run's own target OHC change (0101, 1990-2029) | `metrics.py:166-167` | 19-level OHC end-to-end | - | ratio re-derived for rc3 (1.254) |
| E3SM +4 K damping | **1.93** W m-2 K-1 per K SST (v3b02 F2010 +4K, yrs 2-11); 1.76 per K TS; other pairs 1.89-2.07; toa 1.85; T2m 1.12 K/K | `C/plus4k/README.md`, `plus4k_responses.tsv` | from saved e3sm_diags ANN tables (`compute_plus4k.py`) | the gate band 1.8-2.2 comes from a free-running regression (2.22 / 1.82 without lnCO2), not from +4K (HANDOFF.md:141-146); ±1 K probe overstates +4 K (E66S06e9 1.87 -> 1.59, LOG 2903) | **re-derived**: re-ran `compute_plus4k.py` on `raw/` into the scratchpad: identical tsv, 1.934. Raw tables not re-fetched from LCRC |
| CO2 L6 threshold | 0.1 K land T2m at day 1 | campaign_score | design choice | day-1 test misses the multi-week CO2 shortcut (STATUS-20261208.md:42) | n/a |
| Nino3.4 SD | LE evaluator index 1950-89 1.155 [0.88,1.39], 1990-2024 1.270; raw 1950-89 1.236; ENS25 tiers 1950-2014: T1 1.33, T2 1.23, T3 1.29; biennial share LE 0.386 | paper-compare README 120-162; ENS25.md | 5S-5N 190-240E, climatology + detrend, 5-month mean | 0101 target unusual (biennial 0.68 > LE max), deflates per-run ratios | not re-derived |
| piControl Nino3.4 (G3) | E3SM piControl SD; rc3 0.96 [0.86,1.07] of E3SM | `g3_enso.py`; SHORTLIST:48 | | | not checked |
| Arctic Sept ice trend | LE 1990-09 -1.35 [-2.13,-0.62], 1990-2024 -1.16; 1979-2014 T1 -0.94, T2 -0.92, T3 -0.96 (1e6 km2/dec) | paper-compare README 194-222; ENS25.md | LE ice = 1-LANDFRAC-OCNFRAC (+0.7 %/+6 % vs ICEFRAC) | ENS25 reconciliation: rc3 0.25 of E3SM (1979-2014 from 1950) vs 0.63 (1990-2029 from 1990 state): window, not start/ramp/measure | not re-derived |
| TOA imbalance 1985-2014 | LE **+0.32 [0.26, 0.39]** W m-2; target 0101 +0.29; (Golaz paper +0.38) | paper-compare README 164-192 | LE glb FSNTOA - FLUT | LE's own value is 0.32, not the paper's 0.38 (definition FSNTOA vs FSNT or member count) | not re-derived |
| AMOC | coarsened-velocity index 6 E3SM members 1950-2014 **22.6 [22.1, 23.5] Sv**; native MPAS mocAtlantic26 9.7 Sv (ratio 2.34); pscratch 0301 36 Sv (anomalous) | LOG 3687, 3800; `runs/e3smv3-gap/amoc.json` | `scripts/e3smv3_gap/{amoc_coarse,a1_amoc}.py` | v18 caveat (LOG 3686): coarsened index ~2x native; do not compare across definitions | not checked (files HPSS) |
| S2D E3SM baseline | May Nino3.4 L4-9 **0.820** (G1 file) / 0.818 (CV, r28 scorecard); Nov 0.721; year 2 0.453; detrended May gmt 0.599 | `C/s2d_cand/s2d_extra.json`; `C/fixes/r28-final/scorecard.txt` | E3SM S2S2D 10-member hindcasts scored like the emulator vs HadISST | ERSST/OISST change <= 0.025 (W4, LOG 3215) | **re-read** scorecard; not recomputed |
| LE forced warming (ENS25 table) | T2m 1950-2014 T3 0.155, SST T3 0.094 (all~), 1979-2014 T2m 0.257 | ENS25.md | refhier | the 12-06 "variability 0.72 / 0.62" metric was ~60 % forced curvature (MODEL-STRENGTHS:167) | not re-derived |

---------------------------------------------------------------------------------------------------------------------
## 7. Recommended batteries (ordered by value)

The question "rc3-like or not" has two parts: (A) S2D, rc3's actual use, and (B) whether forced response is no worse than
rc3. rc3 itself fails (i) and (ii) (section 1.4), so the bar for (B) is non-inferiority to rc3 re-measured under N code,
not "passes (i)-(iv)".

### MINIMAL (~170 node-h)

| # | item | runs | node-h |
|---|---|---|---|
| 0 | rc3 reference under N code (ramp on, release tars): S2D variant A set + 1990 m1-8 + 2040 m1-8 + piControl 70 y x1 | 78 starts; 16 + 1 free runs | 22.5 + 10 + 1.5 = **~34** |
| 1 | per-epoch screens for N atm (alone 10 y, L6, ±1 K damping 2 yr) on candidate epochs e4, e6, e8, e10 x 5 seeds | 20 sets | **~15** (coupled 10-yr gate optional with ref ocean) |
| 2 | ocean-alone 10 y for ocn-s1..s3 at e30, e40, e50 | 9 | **~1** |
| 3 | coupled tier-1 screen, 1990 x4 x 40 y, for the 15 pairs (best atm epoch x ocean e50) | 60 | **~50**; cut to ~20 by running only atm epochs that pass L6/damping and the 3 oceans e50 |
| 4 | for the top 2-3 pairs: S2D variant A + 2040 x8 + piControl 70 y | | 3 x ~30 = **~70-90** |

Decision rule for minimal: G1-style paired bootstrap vs rc3-under-N on May Nino3.4 L4-9 (non-inferiority margin -0.10),
G2 spread/skill 0.7-1.3, no collapse; 1990-2009 / 2040-59 ensemble-mean SST trend error and OHU ratio no worse than rc3's
(-0.090 / -0.093 / 1.25) beyond the n=8 SE; L6 <= 0.1 K; damping 1.8-2.2.

### FULL (additional ~600-800 node-h), in order of value

1. Tier 2 for finalists (1950 x8, 0201 x4 -> SE-aware (i)) ~25 each.
2. Fresh-seed confirmation n=24 + held-out members 0051/0151/0251 (S2D variant P, W1 design) ~60-80 + ~55 per finalist.
3. Uninterrupted 1940-2064 x8 with collapse + spurious-ice + Antarctic monitors (G4) ~25.
4. Damping replicates (4 seeds, yr 2-5) and +4 K probe per finalist epoch ~2 each.
5. ENS25-type 25-member 1950-2063 against T1/T2/T3 tiers (Arctic, ENSO, forced warming) ~55.
6. rc3-ramp scorecard style S2D (`fixes_r28/score.py`: PDO, IOD, extents, T300, CV drift, seed-2 null: needs a second-seed set, +22.5).
7. S2D seasons (P Jan..Dec) and decadal (May/Nov 10-yr) ~55 each; extremes (ens-extremes 16 runs 1980-2010, ~10).

### Practical order of operations

1. Restore from HPSS: `r3-033-s2d` (S2D ICs/template/shifted forcing) and `gates-summary.txt` (r3-000-top data_006); copy
   `C/s2d/e3sm_baseline/` locally. No GPU.
2. Port the scripts into N/scripts (section 5.1), produce N gate/ens/S2D configs, and validate them against rc3 first (item 0):
   rc3-under-N should reproduce 0.749 ± ~0.03 (seed-2 null range 0.718-0.749) and 1990-2009 -0.090 ± ~0.02 (n=8 SE ~0.015).
3. Pre-register the funnel before reading any coupled result (SYNTHESIS item 3).

---------------------------------------------------------------------------------------------------------------------
## 8. Contradictions and errata found

- OHU of B4e3+S: "1.20, passes (ii)" (LOG 2870, tier 1 n=4) is superseded: n=24 gives 1.25 (1.254 re-derived) = FAIL; other starts 1.40-1.70.
- `campaign_score` scores only names ending in `-m<k>`; fresh/n13/icefix/po sets are not in score.tsv (scored by prereg scripts). SHORTLIST's
  fresh-only -0.099 (1990-2009) differs from score.tsv's pooled -0.090 for this reason.
- Criteria ensembles for rc3 ran without the ramp (code 0ed963e9d); rc3 ships with the ramp (190f4ab3f). The ramp's effect on (i)/(ii)
  was never measured in a matched set; ENS25 vs NORAMP mixes ramp with start year (ENS25.md caveat).
- NEW-CAMPAIGN.md claimed rc3 has the 277 K guard: wrong, fixed 12-12 (SYNTHESIS). Shipped: ramp ON, guard OFF, noise 1.0, e-fold 250 m.
- 0.043 K/dec was estimated on TS 50S-50N (5 members), applied to global MPAS sst.
- codex cites LOG 3628 for sst_all vs ts_ocn; that line is about 0301. The claim is right (refhier tables).
- The coupled 10-yr screening gate used a fixed, non-release reference ocean; it screens the atmosphere only.
- Throughput 4150 SYPD/GPU (LOG 3102) is not the S2D production rate (~10x slower with output).
- The pscratch 0301 that rc3 trained on is not the CFS 0301 staged in N (LOG 3628); in-sample definitions differ between campaigns.
