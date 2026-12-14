# DIAG-PORT-PLAN: recreating the old campaign's diagnostics on the retrain systems

Written 2026-12-13 (~21:00) as a read-only plan. Nothing was ported, queued or run. User priorities (LOG 12-13 20:15
and 20:35): ENSO first, OHU second, then recreate the old dashboard and manuscript diagnostics on idle pool nodes.

**Abbreviations**
- **O** = `/pscratch/sd/m/mahf708/ace/configs/experiments/2026-10-30-e3sm-hist-v2026.10.0` (old campaign, read-only).
- **N** = this campaign directory.
- **W** = the old site `/global/cfs/cdirs/m5451/www/mahf708/hist-v2026.10/`.
- **W'** = the new site `.../hist-v2026.10-retrain/`, built by `N/tools/dashboard.py`. It has index, co2 and s2d now.
- **MS** = `O/notes/manuscript-part4/manuscript_draft.tex` (v43). Figure labels are `\figph{label}{file}`. The
  script for each figure is in `figure_inventory_v9.tsv` in the same directory.
- Catalog IDs (FT1, EB2, EN1, S3, ...) are the rows of `N/notes/ANALYSIS-CATALOG.md`. That file also holds the old
  headline numbers, the reference-value caveats (its section 2) and the dashboard build notes (its section 3).
  This plan does not repeat them.

**Cost basis (measured in N)**
- Coupled emulator: about 4.5 GPU-min per simulated year. A 40-yr member takes 3.0 h on one GPU (`ens-rc3-1990-m1`
  `timing.txt`: 10,838 s), and ENS25 ran 114 yr in 8.4 h. So 1 node-h is about 53 simulated years.
- S2D: one 78-start set (10 members x 24 months) is 90 GPU-h, about 23 node-h, or about 3.5 h on 8 nodes.
- fme inference does not resume mid-run. Any single run must finish well within the remaining pool walltime.
- Pool tasks for this work: use priority **56-59** with `#POOL backfill=yes`, so the work fills idle nodes and never
  blocks training or the 50-55 eval tasks. Pools have 1-7 free nodes of 4 GPUs; see `pool/OPERATING.md`.

**State of O's data**
- O's `runs/` was emptied on 12-11 (ANALYSIS-CATALOG 0.1).
- Every old diagnostic therefore needs (a) its script ported to N's paths and (b) N runs that carry the fields.
- The old **scripts** survive under `O/scripts/`. One exception: the W3 mechanism code lived in
  `runs/deep/w3-mechanism/scripts` and is gone. The ENSO agent re-implements it in
  `notes/review/2026-12-13-enso/common.py`.

---

## 0. What N already has (no port needed)

| N component | covers old diagnostic(s) |
|---|---|
| `eval/score.py` -> `results/<SYS>.{json,md}` | Release criteria (i)-(iv). Trend windows 1950/1970/1990/2010/2040 and 0201. OHU ratio by depth band (0-700/700-2000/>2000 m). Niño3.4 SD ratio. Spurious open-ocean ice. Collapse months. Covers the old `campaign_score.py`, refs_1 and Table 5 (`tab:trends`) in criteria form. |
| `eval/gates.py` | Damping (CS1), L6 (CS2), alone and coupled 10-yr screens, Niño SD and OHU at 10 yr. |
| `eval/s2d/score_s2d.py` and friends | S1/S2: ACC/RMSE/spread by lead and window, G1-G5 and the r28 scorecard (Niño3.4/PDO/IOD/GMT/LMT/ice/SPG/T300), with the known answer reproduced. `score_oos.py` = W1 (`fig:w1`). `score_mini.py` = per-epoch mini-S2D. |
| `eval/co2.py` | CS3 battery: aimip held/hist (AM1 core), step x1.2/x2/x4, ERF ladder x0.5-x4, +4K (CS4 core). Known answer reproduced. W' co2 page. |
| `notes/review/2026-12-13-ohu/` | EB2/EB7 rebuilt. `audit/scan_budget.py` = `hfds_closure.py` on E3SM; `check_emulator.py` = scorer OHU vs corrector integral. Gave `common.HFDS_FIX` and the `-vfx<start>` ensembles. |
| `notes/review/2026-12-13-enso/` | **IN PROGRESS (other agent).** CLIVAR/W3-style feedbacks (Bjerknes, SW/LH/net heat flux, recharge) for rc3 vs a3e6 vs E3SM, extracted from the existing `ens-*` monthly files (`extract_emu.py`, `extract_e3sm.py`). |
| Existing runs, `eval/runs/` | Tier-2 `ens-*` (1990x8, 1950x8, 2040x8, 0201x4) for rc3, a3e6-orc3, a3e6-o1e50, a2e8/a3e8-orc3, arc3 x o{1,2,3}e50/e75/onr, and the `-vfx` arms. 10-yr `cpl-*` screens (6 seeds for finalists). S2D sets in `eval/s2d/runs/`: rc3, a3e6-orc3 (scored 09:15), a3e6-o1e50, and rc3-oos0051/0151/0251. CO2 battery for a1-a5 e3-e8, arc3, E66S06e9. |

**Fields the existing `ens-*` runs carry** (`make_ens.MONTHLY`):
- Monthly 2-D maps, prediction and target: ocean `sst`, `ocean_sea_ice_fraction`; atmosphere `Tat2m`, `FSUTOA`, `TS`,
  `TAUX`, `TAUY`, `LHFLX`.
- Annual global means of **every** variable (`*/annual_diagnostics.nc`). This includes all 19 `temperatureCoarsened_k`
  levels, net TOA, every surface flux, `total_energy_ace2_path` and precipitation.
- `ocean/enso_index_diagnostics.nc` (Niño3.4 SST, prediction and target).
- About 2.2 GB per 40-yr member.

**S2D runs** carry the old A-set (`s2d/make_s2d.py`): 26 atmosphere fields plus sst, ssh, ice, iceVolumeTotal,
salinity_0, T_0..18, u_0 and v_0, monthly. So S2D-based diagnostics are CPU-only on existing sets.

---

## 1. Inventory

Columns:
- **Compute.** CPU = reduction of runs that exist in N now. CPU* = CPU, but only after a GPU run in the "paper output"
  form (section 2). GPU = needs a dedicated run design.
- **Cost.** Analysis cost only. GPU runs are costed in section 3.
- **N has?** yes / partial / no.
- **Paths.** Old scripts are under `O/scripts/` unless stated. The old outputs listed are gone; numbers survive in
  O/LOG and the notes.

### 1A. ENSO (priority 1)

| ID | diagnostic (where shown) | old script(s) | inputs: runs; fields/freq; refs | compute | cost | N has? |
|---|---|---|---|---|---|---|
| E1 | Niño3.4 amplitude, skewness, period in 30-yr windows (MS `fig:enso`, s4_enso_windows) | `rollouts_deep/a4_variability.py` (+`collect.py`) | Uninterrupted 1940-2064 runs (R2); monthly sst; 0101 target, LE TS | CPU on 40-yr ens now; CPU* for 30-yr windows to 2064 | 0.2 CPU node-h | partial: score.py SD ratio, LOG spectral peaks (12-13 20:15) |
| E2 | Per-member Niño3.4 SD vs 25 LE members (MS `fig:ensole`) | `manuscript_part4/le_compare*.py` | R1 (25 x 1950-2063); monthly sst; LE `v3.XLE` TS | CPU* | 0.5 | no |
| E3 | piControl spectra, phase locking, skewness vs E3SM blocks (inventory Fig 5c) | `paper_analyses/v2/wu/wu_s2d_extra.py` | R4 piControl 4x40 yr; monthly sst; CFS `v3.LR.piControl.aigo` | CPU* | 0.2 | no |
| E4 | **ENSO feedbacks** (MS `fig:ensomech`): CLIVAR-2020 Bjerknes, SW/LH/net heat flux, thermocline, WWV lead, RO period and growth | W3 `w3_metrics.py` (deleted); re-implemented in `notes/review/2026-12-13-enso/` | ens/R2/R4; monthly sst, TAUX, FSNS, FLDS, FLUS, LHFLX, SHFLX, **ssh, T_0..12 (thermocline/WWV)**; 0101 target, piControl, obs (HadISST, ERA5) | **IN PROGRESS elsewhere** on the fields that exist. Thermocline and WWV need CPU* | 1 | in progress |
| E5 | ENSO paper reproduction, 11 figure groups (W `enso_paper.html`, `enso_paper_fig*.png`): mean state, CLIVAR stats, persistence, RONI, E/C, coastal Niño, process metrics, RO, mixed-layer heat budget, teleconnections, TNA, du/dx | `enso_paper/{extract,prep,diag,budget,show,common}.py`, `run_extract.sh` | R1 or ens 1950-2014, R4; monthly sst, ssh, TAUX, qnet (FSNS+FLDS-FLUS-LHFLX-SHFLX), T_0..12 (d20/t100), u_0, v_0, precip; LE TS, piControl raw MPAS, HadISST/GPCP/ERA5 | CPU* | 3 (extract) + 1 | no |
| E6 | ENSO regime stats P1 (kurtosis, transitions, Q) (W `litcompare.html` section 4) | `lit1205/{p1_extract,p1_stats}.py` | E5 cache; LE25; piControl | CPU* | 0.5 | no |
| E7 | Recharge-oscillator bootstrap (LIT-1206 #8) | `lit1206/{ro_bootstrap,ro_extract0201}.py` | R1/ens x 3 windows; sst + WWV (ssh or T_0..12) | CPU* | 2-5 | no (E4 overlaps) |
| E8 | LIM diagnostics: noise vs operator (W `slowvar.html`) | `slowvar/diag3/` | R2/R4 monthly sst (+ssh) | CPU* | 1 | no |
| E9 | Teleconnections on own Niño3.4 (inventory Fig 6; Duncan EN9) | `paper_analyses/v2/wu/wu_s2d_extra.py`, `v2/duncan.py` | R4, ens; monthly Tat2m, precip, PS; LE | CPU* (precip and PS are not saved now) | 0.3 | no |
| E10 | **S2D Niño3.4 skill**: ACC vs lead May/Nov (MS `fig:acc`, `tab:n34pers`, `tab:y2`) | `s2d_skill/*`, `manuscript_part4/s2d_figs.py` | S2D sets; HadISST; E3SM S2S2D | done | 0 | **yes** (score_s2d; plot only) |
| E11 | Spring barrier: ACC/MSSS by target month (MS `fig:spring`) | `s2d_paper/a4_spring_barrier.py` | S2D sets | CPU | 0.2 | no |
| E12 | W4 benchmark vs model-analog/LIM/persistence (MS `fig:bench`) | `runs/deep/w4-verification/scripts/score_all.py` (**deleted**). `s2d/lib_w4.py` has the CV drift part | S2D sets; `ref/s2d-baseline/data/obs_products.nc`; training tapes for the analogs | CPU (rewrite the analog/LIM part) | 1 | partial |
| E13 | Hindcast DJF teleconnections (MS `fig:telecon`) | `s2d_paper/a7_teleconnections.py` | S2D sets (tas, pr, PS); obs | CPU | 0.3 | no |
| E14 | Start-month x lead skill, perfect model (MS `fig:startlead`) | `s2d_hc/score_seasons_p.py` | Variant-P sets from 0101 tapes, 12 start months | GPU (about 12 sets) | - | no |
| E15 | Wu suite (W `wu/`, `wu2/`; MS Fig S3): RMSB, Niño ratio, Nordic SST, WBC, MIZ | `O/notes/wu2/wu2.py`, `paper_analyses/v2/wu/` | R4 4x40 yr + 1990 ens; full monthly set incl. T_0..18, ssh | CPU* | 0.2 per run | no |

### 1B. Ocean heat uptake and energy budget (priority 1b)

| ID | diagnostic | old script(s) | inputs | compute | cost | N has? |
|---|---|---|---|---|---|---|
| B1 | OHU by layer, 0-700/700-2000/>2000 m ratio | `scripts/campaign_score.py` | ens annual global T_k | done | 0 | **yes** (score.py) |
| B2 | OHC change by layer, budget closure, TOA series (MS `fig:ohc`, s2_ohc_layers, s2_budget, a3_toa_series) | `rollouts_deep/a2_ocean.py`, `a5_energy.py`, `paper_analyses/v2/mcgibbon/` | Global: ens annual (T_k, net TOA, sfc fluxes) **now**. By basin or latitude band: monthly T_0..18 maps (CPU*). R2 for 1940-2064 | CPU now (global) / CPU* (regional) | 0.3 | partial |
| B3 | OHC/TOA vs LE and native E3SM (W `e3smv3_checks_ohc_toa.png`, MS Golaz Fig 14 analogue) | `e3smv3_gap/{emu_series,e3sm_refs,a3_ohc_toa,reduce_ramp}.py` | R2 or ens; 0101 coarsened; native `mpaso.glb` OHC of 5 members (CFS `post`); LE glb | CPU (ens) / CPU* (R2) | 0.5 | no |
| B4 | Global energy and water budget table 1985-2014 (MS `tab:budget`) | new in O (from the rollouts-deep caches) | ens 1950 + 1990 annual global means (all present) | CPU | 0.1 | no |
| B5 | hfds closure, E3SM side | `budget/hfds_closure.py` | E3SM 5-day MPAS + eam.h0 | done | 0 | **yes** (ohu audit) |
| B6 | Heat-uptake efficiency kappa, hydrological sensitivity, AA by month (MS `fig:aa`, Fig 16) | `rollouts_deep/a5_energy.py`, `e3smv3_gap/a6_aa.py`, `paper_analyses/v2/clark.py` | R2 (kappa, dP/dT), monthly Tat2m maps (AA: present), precip (CPU*); ERA5, LE | CPU (AA) / CPU* | 0.3 | no |
| B7 | piControl drift: SST, OHC, TOA (MS `fig:drift`, Fig 4b) | `picontrol/analyze.py`, `rollouts_deep/a7_stability.py`, `v2/duncan.py pi_drift` | R4 (4x40 + 2x70 yr); E3SM piControl (CFS, 0401-0531) | CPU* | 0.2 | no (EVAL-PLAN section 4 wants <= 0.025 K/dec) |
| B8 | TOA imbalance vs LE (refs_4); Clark energy residual and land/ocean ratio (EB1, EB4) | `paper_compare/refs_4_toa.py`, `paper_analyses/v2/clark.py` | ens annual or monthly; LE glb FSNTOA-FLUT | CPU | 0.2 | no |
| B9 | Mean meridional heat transport, ITCZ-EFE (CB2 Tier I, EB5) | `evalguide/{zonal_reduce,tier1}.py` | R4 piControl; monthly sfc fluxes + TOA maps | CPU* | 0.3 | no |

### 1C. Manuscript core (priority 2)

| ID | MS figure / table | old script(s) | inputs | compute | cost | N has? |
|---|---|---|---|---|---|---|
| C1 | `fig:bias`: time-mean bias maps T2m/SST, precip, ice, plus obs and LE noise floor | `paper_analyses/v2/duncan.py` | ens 1990 m1-4 1990-2009; monthly Tat2m, sst, ice (present), precip (CPU*); `.../observations/Atm/time-series`; LE | CPU (T2m/SST/ice) / CPU* | 0.3 | no |
| C2 | Zonal-mean T/U, SH vortex cycle (inventory Fig 3) | `paper_analyses/v2/daily/analyze.py` (zonal) | monthly U_0..3, T_0 (CPU*) | CPU* | 0.2 | no |
| C3 | `fig:drift`, s1_drift: drift of uninterrupted runs | `rollouts_deep/a1_trajectory.py` | R2 | CPU* | 0.2 | no |
| C4 | `fig:gmst`, `fig:le`, `fig:conv`, `fig:dist`, Table 6: LE forced response, SNR/ToE, convergence, trend PDFs | `manuscript_part4/le_compare{,_25,_release}.py`, `le_draws25.py`, `le_toe_draws.py`, `run_cpu.sbatch` | R1 25 x 1950-2063; monthly Tat2m, sst, ice; LE | CPU* | 2 | no |
| C5 | `fig:pattern`: trend maps 1950-99 / 2000-49 and zonal evolution | `rollouts_deep/a1_trajectory.py` | R2 (or ens 1950 + 2040 for partial windows); monthly Tat2m, sst | CPU now (partial) / CPU* | 0.2 | no |
| C6 | `tab:trends` (fresh-member trend errors) | `paper_analyses/v2/mcgibbon/a8_fresh_trends.py`, `prereg/score_fresh.py` | ens | done (criteria form) | 0 | **yes** (score.py) |
| C7 | PDO, SAM/NAM amplitude and patterns (inventory Fig 7) | `rollouts_deep/a4_variability.py` | monthly sst (PDO: present), PS (SAM/NAM: CPU*) | CPU / CPU* | 0.2 | no |
| C8 | Interannual calibration: spread vs LE, rank histograms (Fig 10; V1) | `paper_analyses/v2/clark.py`, `paper_compare/refs_{6,11}*` | ens; LE | CPU | 0.3 | no |
| C9 | **AMOC** 26.5N, Drake (MS `fig:amoc`, inventory Fig 14b/22; W `e3smv3_checks_amoc.png`) | `amoc_release/{make,reduce*,summarize*}.py`, `e3smv3_gap/{amoc_coarse,a1_amoc}.py`, `rollouts_deep/e3sm_amoc.py` | R2 + R4 with **monthly 19-level v (and u, T)**; E3SM aigo members coarsened; native `mocTimeSeries` (CFS post) | CPU* (needs 3-D) | 0.5 | no |
| C10 | **Sea ice**: Sep/Mar series, trends, crossing years, spurious ice (MS `fig:ice`, `fig:icepapers`, `fig:ocnepoch`; W `e3smv3_checks_seaice.png`) | `rollouts_deep/{a3_seaice,a3b_spurious_maps}.py`, `e3smv3_gap/a5_seaice.py` | Monthly ice (present), iceVolumeTotal (CPU*); R2 for 1979-2064; NSIDC v4; LE (1-LANDFRAC-OCNFRAC) | CPU (ens) / CPU* (R2, volume) | 0.3 | partial (score.py spurious ice) |
| C11 | **Pinatubo / volcanic** composite (MS `fig:forcing` panel c, refs_2; CS6) | `paper_compare/refs_2_volcanic.py`, `paper_analyses/v2/mcgibbon/` | ens 1990 (covers 1991-93): monthly FSUTOA, Tat2m (present), FLUT (CPU*); LE | CPU | 0.1 | no |
| C12 | `fig:forcing` panels a/b: +-1/+4 K damping, CO2 x1.2 day 1 | `paper_analyses/v2/clark.py` | gates + co2 battery | CPU (plot) | 0.1 | **yes** (numbers) |
| C13 | Stratospheric T series (Fig 13b) | `paper_analyses/v2/clark.py` | annual T_0 (present) or monthly T_0 | CPU | 0.1 | no |
| C14 | **CO2 response** (MS `fig:co2path`, `co2probe`, `co2hold`, `co2step`, `co2ladder`, `co2truth`, `tab:co2exps`, `tab:co2synth`) | `interp_co2/report.py`, `co2_clock/analyze.py`, `idealized_co2/analyze2.py`, `deep_w6/fig_truth.py` | co2 battery runs; encoder weights (interp, CPU); coupled step 312.8 -> 473 ppm (GPU: not in the battery) | CPU (plots), GPU (coupled step/ladder) | 0.5 | **mostly** (co2.py) |
| C15 | AIMIP tests (MS `tab:aimip`, `fig:aimipland`, `fig:aimipp`) | `aimip/{reduce,reduce2,analyze,calib_d8}.py` | co2 battery `aimip` arms; E3SM amip_0101 (AM2: GPU, new) | CPU | 0.3 | partial |
| C16 | S2D paper set: `fig:heatmap` A1, `fig:spread` A2, ens-size A3, `fig:initgain` A5, `fig:accmap` A6, guard census A8 | `s2d_paper/a{1..8}*.py`, `lib_paper.py`, `heavy_extract.py` | S2D sets (`eval/s2d/skill/<set>/hindcast_emu*.nc`, `skill_maps.nc`); uninitialized = ens runs (A5); E3SM S2S2D | CPU (A5 needs matching free runs: ens 1950/1990) | 2-4 | partial (scorecard) |
| C17 | W2 drift and rank vs 780 E3SM members (MS `fig:w2drift`, `fig:w2rank`) | `deep_w2/*` | S2D sets; S2S2D raw | CPU | 2 | no |
| C18 | W8 tercile reliability, beyond ENSO (MS `fig:w8`; S9) | `deep_w8/*` | S2D sets; ERA5/GPCP | CPU | 0.5 | no |
| C19 | `tab:t2m` (window T2m ACC vs ERA5) | `s2d_skill/compute_skill_extra.py` | S2D | done | 0 | **yes** |
| C20 | `tab:refhier`, `fig:refhier` (T1/T2/T3 reference hierarchy) | `refhier/*` (`release_report.py`, `reduce_e3sm.py` with absolute paths) | R1 + R2; T1 = 0101/0201/0301(CFS), T2 = 0051/0151/0251 (**re-tier**, ANALYSIS-CATALOG 0.3); LE | CPU* | 2 | no |
| C21 | `tab:cb2t1`, `fig:cb2eof`/`cb2skill`/`cb2pm` (ClimateBench v2 I-III) | `evalguide/*` | R2, R4, never-trained members (CFS), HadCRUT5/GISTEMP/ERA5/GPCP/CERES/NSIDC | CPU* | 1 | no |
| C22 | `tab:lineage`, `tab:use`, `tab:exps`, `tab:alt`, `tab:prereg`, `tab:fixes`, `tab:code`, `tab:nextgen`, `tab:co2cand`, `tab:co2rt` | hand / registry | N LOG + results | doc | - | rewrite for N |
| C23 | Cost table (Table 8, O1) | `manuscript_part4/{bench_*,cost_table}.py` | 1 node benchmark | GPU, tiny | 1 node-h | no |

### 1D. Rest: variability, extremes, process, packages (priority 3)

| ID | diagnostic (page / MS) | old script(s) | inputs | compute | N has? |
|---|---|---|---|---|---|
| D1 | MJO / WK spectra / RMM / daily precip PDF / TCs (MS `fig:daily`; W `process.html`) | `paper_analyses/v2/daily/analyze.py`, `wh_diags/*`, `rollouts_deep/a6_extremes.py` | GPU: daily DAILY_ATM on ens m1-8, plus a 6-h TC block 1995-2004 | no |
| D2 | Ensemble extremes x1980 (MS `fig:exmaps`, `exmem`, `exprec`; W `ensemble.html`) plus GEV/memory (X2/X3) | `ens_extremes/*` (`make_page.py`), `spread/djf_fix_*`, `lit1206/{gev_matched,landmem_*,hwpersist*}` | GPU: 22 coupled 1980-2010 runs from 0101/0201/0301 with 6-h T2m, daily precip and wind | no |
| D3 | S2S W9: RMM/BAM/AR skill (MS `fig:s2s`, `fig:s2sar`) | `deep_w9/*` | GPU: S2S hindcast sets with daily output | no |
| D4 | Decadal hindcasts, variant N, CO2-counterfactual S2D (S5, S6, S13) | `s2d_decadal/*`, `s2d_hc/*`, `lit1206/*s2d_co2*` | GPU: 21-190 node-h each | no |
| D5 | e3sm_diags (W `e3sm_diags/`), MPAS-Analysis pages (W `mpas_analysis/`), Explorer (W `explorer/`), compare (W `compare/`) | `e3sm_diags/*`, `e3smv3_gap/diags_release.py`, `mpas_analysis/*`, `explorer/build_explorer.py`, `compare/build_compare.py` | CPU*: monthly full set (e3sm_diags wants the `-po` atmosphere); **change the hard-coded WEB paths** (ANALYSIS-CATALOG 3.6) | no |
| D6 | litcompare P3 (SMYLE reliability), P6 (ocean epoch), P8; S2D gallery (S8) | `lit1205/p3_*`, `p6/*`, `s2d_gallery/*` | S2D sets (P3, S8: CPU); P6/P8 GPU | no |
| D7 | Variance by timescale, machine effect, forced vs internal by band, memorisation (V3-V5, V7) | `var_timescale/*`, `spread/machine_effect_check.py`, `fable_diag/d{1,5,6}*.py` | R1 + T1-T3 | no. **V7 matters in N** (0301 is now trained) |
| D8 | Attribution of the 1990-2020 lag, deficit vs member mean (FT4, FT6, FT7) | `e3smv3_gap/{aod,a4_attrib}.py`, `swgap/deficit_vs_members.py` | R2/R1 annual T2m; AOD | no |
| D9 | Old dashboard pages that are campaign history, **not ported**: candidate, candidates_s2d, finetunes, fixes, co2fix*, co2_reroute, tendency_oceans, rollouts, rollouts_cand (replaced by the new pages), criteria, experiments, code, compare | `candidate/`, `finetunes/`, `s2d_cand/dash_hook.py`, `dash_deep/build.py` | - | replaced by W' index/score |

**Old dashboard page -> N plan** (W page: builder -> where it goes in W')
- deep.html, s2d_e3sm.html: `dash_deep/build.py` -> W' `s2d_paper.html` (C16-C18, E11-E13).
- enso_paper.html: static page; `enso_paper/show.py` makes the PNGs -> W' `enso.html` (E1-E9).
- e3smv3_checks.html: static; `e3smv3_gap/a*.py` makes the PNGs -> W' `climate.html` (B3, B6, C9, C10, D8).
- rollouts_cand/: `rollouts_deep/build_page.py` -> W' `climate.html`.
- litcompare.html, evalguide.html, refhier.html: `night1206/plot_e*`, `lit120{5,6}/*`, `evalguide/cb2_figures.py`,
  `refhier/make_page.py` -> W' `bench.html` (phase 3).
- references.html (refs/): `paper_compare/refs_*.py` -> folded into `climate.html`.
- process.html, ensemble.html, slowvar.html -> phase 3.
- co2.html -> W' `co2` (exists).
- s2d.html, s2d_gallery -> W' `s2d` (exists); gallery in phase 3.

---

## 2. Output-field gaps and the config change

**Gap table**: old standard block `O/scripts/paper_outputs/outputs.py` (11-28) vs N `eval/make_ens.py MONTHLY`.

| block (old name) | old fields | N ens saves | missing in N | needed by |
|---|---|---|---|---|
| MONTHLY_ATM (26) | TS, Tat2m, Qat2m, PS, FLUT, FSUTOA, FSDS, FSNS, FLDS, FLUS, LHFLX, SHFLX, surface_precipitation_rate, frozen_precipitation_rate, TAUX, TAUY, Uat10m, Vat10m, U_0, U_1, U_2, U_3, U_6, V_6, T_0, STW_0 | Tat2m, FSUTOA, TS, TAUX, TAUY, LHFLX | **20**: Qat2m, PS, FLUT, FSDS, FSNS, FLDS, FLUS, SHFLX, both precip, Uat10m, Vat10m, U_0..3, U_6, V_6, T_0, STW_0 | E4 heat-flux feedback (FSNS, FLDS, FLUS, SHFLX), E5 qnet/pr, E9/C1 precip, C7 SAM/NAM (PS), C2 (U, T_0), B6/B9 maps, C11 (FLUT), D5 |
| MONTHLY_OCN (26) | sst, ssh, ocean_sea_ice_fraction, iceVolumeTotal, velocityZonal_0, velocityMeridional_0, salinity_0, temperatureCoarsened_0..18 | sst, ocean_sea_ice_fraction | **24**: ssh, iceVolumeTotal, u_0, v_0, salinity_0, T_0..18 maps | E4/E7 WWV and thermocline (ssh, T_0..12), E5 (d20, t100, u0, v0), B2 regional OHC, C10 volume, E15 |
| MONTHLY_OCN_3D (54) | u/v/salinity levels 1-18 (old: piControl/roll kinds only) | none | all | C9 AMOC/Drake, E5 heat budget advection, B9 ocean MHT |
| DAILY_ATM (6, 4x6 h mean) | precip, FLUT, U_3, U_6, Uat10m, Vat10m | none | all | D1 (MJO/WK/precip PDF) |
| TC_ATM (6-hourly, 1995-2004) | PS, Uat10m, Vat10m, TS | none | all | D1/D2 TCs |

The S2D configs already save MONTHLY_ATM plus MONTHLY_OCN. The gate and CO2 configs keep their own short lists, and
those are adequate for what they do.

**Proposed config change** (to make after review; nothing edited yet):

1. New `N/eval/outputs.py`, a port of `O/scripts/paper_outputs/outputs.py`. Keep the field lists and `_file()`
   verbatim, and keep the asserts against ATM_OUT/OCN_OUT. Re-check ATM_OUT/OCN_OUT against the new checkpoints'
   `out_names`: atm-s* and ocn-s* must still emit every name. Export:

       PAPER = {"atmosphere": MONTHLY_ATM, "ocean": MONTHLY_OCN}          # 26 + 26
       PAPER3D = {"atmosphere": MONTHLY_ATM, "ocean": MONTHLY_OCN + MONTHLY_OCN_3D}
       def add_paper_outputs(cfg, member, kind, daily=False, tc=False)   # as old; save_reference only for member 1

2. `N/eval/common.py`:
   - Add `OUTPUT_SETS = {"criteria": make_ens.MONTHLY, "paper": PAPER, "paper3d": PAPER3D}`.
   - Add a piControl member: `"pi": {"case": "v3.LR.piControl.aigo", "segments": [("run", "0401-01-06", "0531-12-27",
     <landfrac-pi>)]}`, with root `/global/cfs/cdirs/e3smdata/simulations`. It has 1561 eam.h0 and 1562 MPAS 5-day
     files, 0401-0531. This needs `MEMBER_ROOT` per member, plus a piControl landfrac5d made by porting
     `O/scripts/picontrol/make_landfrac5d.py` into `eval/ref/`.
   - Add the 0301 cut landfrac. It is needed for D2 and for T1 tiers.
3. `N/eval/make_ens.py`:
   - Add `--outputs {criteria,paper,paper3d}` and `--daily` (members 1-8), plus `--tc`.
   - The run name gets a suffix: `ens-<SYS>-<start>-po-m<k>` / `-po3-m<k>`. The criteria runs are never
     overwritten, and score.py still scores `-po` runs (check its name regex).
   - **Keep the criteria seeds** (seed0 + k - 1). Then a `-po` member is the same trajectory as the existing `ens-`
     member: the S2D work showed bit-identical reproduction with the same code. That way the paper diagnostics and
     the criteria describe the same runs. Verify on m1 by comparing `annual_diagnostics` (expect max |diff| ~0) before
     scaling up.
4. New `N/eval/make_long.py SYSTEM --kind roll|pi`:
   - **roll** (R2): from 0101 1940-01-06 to 2064-12, 124 yr. Run it in two chained halves, as the old
     `amoc_release/make.py` did: `roll-<SYS>-m<k>-a` (1940-1990, evaluator, 50 yr, about 3.8 h) and
     `roll-<SYS>-m<k>-b` (1990-2064, evaluator, initial_condition = a's `restart.nc`, 74 yr, about 5.6 h).
     The two halves must go in separate pool tasks (b after a), because `node-eval.sh` workers would claim b before a
     finishes.
   - **pi** (R4): from the piControl member, starts 0400/0410/0420/0430 (x 40 yr) and 0440/0460 (x 70 yr). Output set
     paper3d.
   - Seeds: R2 m1-8 = 501-508; pi = 601-606.
5. **Storage and reduction.** One 2-D field-month at 1 degree is 259 kB, so 3.1 MB per field per year.
   - Paper set, 52 fields: about 6.5 GB per 40-yr member (13 GB for m1 with targets).
   - Paper3d, 106 fields: about 13 GB per 40 yr.
   - Tier-2 at paper: about 170 GB per system. R2 at paper3d: about 330 GB per system. R4: about 55 GB.
   - Port `rollouts_deep/collect.py` as `eval/diag/collect.py`, writing an npz cache per run. Run it in the same pool
     task, right after each run's DONE, then delete everything except m1-m2 raw, the npz and DONE (the mini-S2D
     janitor pattern). This keeps a system at about 50 GB.

---

## 3. Port plan by phase

**Common layout**
- Code goes in `N/eval/diag/<group>/`, outputs in `N/eval/diag/out/<group>/<SYSTEM>/`, run lists in
  `N/eval/diag/runs.yaml`. `runs.yaml` maps each old run name (S2D-m1, ens25/mNN, roll-Scft-B4-e3-...) to an N run
  name per system, as ANALYSIS-CATALOG 0.5 recommends.
- References are extracted once to `N/eval/ref/diag/`: 0101 monthly target maps from the `-po` m1 runs; LE25 monthly
  TS/TREFHT/ice/precip; piControl; native MPAS ohc/moc of 0051-0251; obs.
- Every port follows the recipe: copy, then replace EXP, run names, member paths and venv
  (`$REPO/.venv/bin/python -I`). Rewrite only where the old code read a deleted cache with no source left.
- Each phase ends with a W' page, added to `tools/dashboard.py` as a static page with PNGs and a JSON of headline
  numbers, kept public-safe (`_scrub`).

### Phase 0: infrastructure (CPU, about 1 working day, no GPU)
- `eval/outputs.py`, the `common.py` additions, `make_ens.py --outputs`, `make_long.py`, the piControl landfrac and
  the 0301 landfrac. Run `check_configs.py --build` on one config of each kind (CPU node).
- 1-node smoke through `smoketest/pool-emulator.sbatch`: rc3 `-po3` for 1 yr and pi for 1 yr. Confirm that every name
  is written, measure step-time overhead (expect under 10 %), and check the bit-identity to `ens-rc3-1990-m1` over that
  year.
- `eval/diag/collect.py`, a port of `rollouts_deep/collect.py`. Keep its cache layout so `a1`-`a7` port with path
  edits only.
- `eval/ref/diag/` reference extraction:
  - LE: `paper_compare/le_collect.py` and `rollouts_deep/le_extra.py`.
  - E3SM piControl: `enso_paper/extract.py e3pi`.
  - Native ohc/moc: `e3smv3_gap/e3sm_refs.py`. Do **not** reuse its AOD keys (catalog R25).
  - Obs.
  - 1 CPU node, about 4 h.

### Phase 1: ENSO and ocean heat (priority 1)

**1a. CPU on existing runs (start now, in parallel with Phase 0)**
- E1 partial: windows inside 40-yr ens runs, plus spectra/skew/phase locking from `enso_index_diagnostics.nc` and the
  monthly sst for every tier-2 system.
  - Port the SD, skew and spectrum parts of `a4_variability.py` (copy + path edits).
- E11, E13, C16 (A1/A2/A4/A6/A7): `s2d_paper/*` reads the N `skill/<set>/hindcast_emu*.nc`.
  - Edit `lib_paper.py`: sys.path to `N/eval/s2d`; systems rc3, a3e6-orc3, a3e6-o1e50.
  - Paired bootstrap vs rc3 instead of vs the old A-B4e3-S.
  - 1 CPU node, about 2 h per set (A6 maps are the heavy part, `run_a6.sbatch`).
- E12: rebuild the W4 benchmark. The CV drift correction is already in `s2d/lib_w4.py`. Rewrite the model-analog and
  LIM parts from the MS description; the old `score_all.py` is gone. About 1 day of work.
- B2 global part, B4, B8, C11, C13: from `annual_diagnostics.nc` plus the monthly FSUTOA/Tat2m of the existing ens.
  - Budget table (1985-2014 from the 1950 and 1990 starts), TOA series vs LE, OHC by layer vs time, Pinatubo composite.
  - Port `a2_ocean.py`'s global path and `refs_2_volcanic.py` / `refs_4_toa.py`.
  - Coordinate with `notes/review/2026-12-13-ohu/audit/check_emulator.py`: use its OHU definition, which is checked
    against the corrector integral.
- E4: **in progress** in `notes/review/2026-12-13-enso/`. Do not duplicate it. Phase 1b only supplies the missing
  fields (ssh, T_0..12, FSNS/FLDS/FLUS/SHFLX) so the agent can finish thermocline, WWV and net heat-flux feedbacks.

**1b. GPU: paper-output ensembles and piControl**
- Per system:
  - `make_ens.py <SYS> --starts 1950,1990 --members 8 --outputs paper --daily`. That is 16 x 40 yr with the criteria
    seeds, so the runs are the same trajectories as the criteria runs.
  - `make_long.py <SYS> --kind pi`: 4 x 40 yr plus 2 x 70 yr, paper3d.
- Cost per system: 640 + 300 = 940 yr, which is 70 GPU-h, or about **18 node-h**.
- Task shape:
  - Task `56-diag-po-<SYS>`: `--nodes 4`, 16 runs, one round, about 3.3 h wall (daily output adds I/O; allow 3.5 h).
  - Task `56-diag-pi-<SYS>`: `--nodes 2`, 6 runs, the longest 70 yr is about 5.3 h. This task needs a pool with
    at least 7 h left.
  - Each task ends with `collect.py` + janitor on its own nodes (CPU, about 10 min per run).
- Then run CPU* (1 CPU node, about 6 h per system for all of these):
  - E2: on R1, later.
  - E3, E4 (finish), E5 (`enso_paper/extract.py emu:<k>`, then `diag/budget/show`), E6, E7, E8, E9, E15.
  - B2 regional, B6, B7, B9.
- Outputs:
  - W' `enso.html`: amplitude/skew/period table vs E3SM 0101, LE and piControl; spectra; phase locking; feedback bar
    chart (from the ENSO agent); the ENSO-paper figure groups; S2D Niño panels.
  - W' `budget.html`: budget table, OHC by layer and time, TOA vs LE, piControl drift, MHT.

### Phase 2: manuscript core (priority 2)

**2a. CPU after 1b**
- C1, C2, C7, C8, C10 (ens part), C5 (partial).
- C15 from the co2 aimip arms.
- C17 (W2 vs S2S2D raw, 2 CPU node-h per set), C18 (W8).
- C16 A5 init-gain: uses the 1950/1990 `-po` runs as the uninitialized baseline.
- C14 plots from `results/co2-*.json` and the runs: port the `co2_clock/analyze.py` and `idealized_co2/analyze2.py`
  figure code.
- `interp_co2/report.py` (encoder probe, CPU, needs only checkpoints).

**2b. GPU: uninterrupted 1940-2064 runs (R2) with 3-D ocean**
- Per system: `make_long.py <SYS> --kind roll`, 8 members x 124 yr = 992 yr, which is 74 GPU-h, or about
  **19 node-h**.
- Task shape: `57-diag-roll-a-<SYS>` (2 nodes, 8 runs, about 4 h) and then `57-diag-roll-b-<SYS>` (2 nodes, about
  6 h; needs a pool with at least 8 h left).
- Then run CPU*: C3, C5 (full windows), C9 AMOC/Drake (port `amoc_release/reduce*` + `e3smv3_gap/a1_amoc.py`),
  C10 (1979-2064 trends, crossing years, `a3b` spurious maps), B3, B6 (kappa, dP/dT), E1 (30-yr windows to 2064),
  D8, and the C21 Tier II/III parts.
- Outputs: W' `climate.html` (trends and patterns, drift, AMOC, ice, Pinatubo, AA, hydrological sensitivity) and
  `s2d_paper.html` (C16-C18, E11-E13).

**2c. GPU: optional, only for the final candidate**
- C14 coupled CO2 step (6 pairs x 50 yr = 600 yr, about 11 node-h). Port the generator from `idealized_co2/`.
- AM2: ACE on E3SM AMIP SST 1940-2014 (under 1 node-h).
- E14: variant-P start-month sets (about 12 x 23 node-h). Only if a start-month figure is wanted; otherwise use the
  W1 oos sets that already exist.

### Phase 3: everything else (priority 3, final candidate plus rc3 only)

| item | GPU runs | node-h per system | CPU after |
|---|---|---|---|
| C4, C20, E2, D7 large ensemble | R1: 25 x 1950-01-06 -> 2064-01-06 (114 yr, 8.4 h per run), paper set, seeds 701-725. Task `58-diag-le-<SYS>`: 7 nodes, 1 round, about 9 h; needs a pool with at least 10 h left, else split at 2000 like the R2 halves | about 54 | `le_compare*.py`, `refhier/*` re-tiered, `fable_diag/*`, `var_timescale/*`, `spread/machine_effect_check.py` |
| D1 daily, MJO, WK, TCs | already in 1b (`--daily`). Add `--tc` on 1990 m1-4 | 0 extra | `v2/daily/analyze.py`, `wh_diags/*` |
| D2 extremes x1980 | 22 runs 1980-2010 from 0101 (6), 0201 (5), 0301 (5); 6-h T2m, daily precip and wind (port `ens_extremes/make_*`) | about 13 | `ens_extremes/*`, `lit1206/{gev_matched,landmem,hwpersist}` |
| D3 S2S W9 | S2S sets with daily output (port `deep_w9` generators) | about 20 | `deep_w9/*` |
| D5 packages | none (CPU* on the 1990 `-po` m1-4) | 0 | e3sm_diags (32 cores, 4 h), MPAS-Analysis, Explorer, compare. **Fix WEB/WWW paths first** |
| D6 P3, gallery | none (S2D sets) | 0 | `lit1205/p3_*`, `s2d_gallery/*` (deploy to a new gallery dir) |
| C23 cost | 1 benchmark node | 1 | `cost_table.py` |
| D4 decadal / N / CO2-S2D | only on request | 21-190 | - |

W' pages: `bench.html` (CB2, refhier, litcompare), `extremes.html`, `process.html`, `le.html`, plus links to
e3sm_diags, mpas_analysis and explorer subdirectories of W'.

### GPU budget summary (per system)

| phase | runs | node-h | wall on 4-7 idle nodes |
|---|---|---|---|
| 1b | 16 x 40 yr paper + daily; 6 piControl paper3d | 18 | about 4 h (2 tasks in parallel) + 6 h pi |
| 2b | 8 x 124 yr paper3d (2 halves) | 19 | about 10 h (2 chained tasks) |
| 3 | R1 25 x 114 yr + extremes + S2S | about 87 | about 1-1.5 days |

Phases 1b and 2b for four systems come to about 150 node-h, which is 1-2 days of idle nodes.

---

## 4. Systems to run

| slot | system | why | phases |
|---|---|---|---|
| 1 | **rc3** (`torchcmp/rc3/checkpoints`, shipped settings) | Reference. Every old number is pre-rc3 or uses a different code, scorer and tier (ANALYSIS-CATALOG 2(c)), so re-measure rc3 rather than quote it. | 1, 2, 3 |
| 2 | **a3e6-orc3** | Current best new atmosphere with the release ocean. Has tier-2 + S2D. ENSO SD ratio 0.61-0.84 vs rc3 0.76-0.98 (LOG 12-13 20:15), so it is the ENSO test case. | 1, 2 |
| 3 | a3e6-o1e50 | All-new pair. Has tier-2, `-vfx`, S2D. Isolates the ocean swap; the OHU review used it. | 1 (1b paper ens only, no pi unless needed) |
| 4 | *slot*: best e75 ocean pair (`arc3-o2e75` or `a3e6-o2e75`, pending the `55-ens-arc3-o*e75` tier-2) | EVAL-PLAN amendment: e75 replaces e50 only if better | 1 |
| 5 | *slot*: CFT arm B or C winner (`cft/make_cft_configs.py`, in preparation) | ENSO amplitude came from the CFT in rc3. Needs E1-E9 most | 1, then 2 if it becomes the candidate |
| 6 | *slot*: `ocn-2m-s*` (true Se50-recipe rerun) at e50 | Reproduction of Se50 | 1 (paper ens only) |
| F | final candidate | | 3 (with rc3) |

**Order of submission**
1. rc3 and a3e6-orc3, phase 1b.
2. Slots 3-6 phase 1b as their checkpoints are chosen.
3. Phase 2b for rc3 and the leading candidate only.
4. Phase 3 after the release decision.

Add a `-vfx<start>` variant to the 1b runs only if the OHU fix (ohu SYNTHESIS step 3) is adopted. Otherwise use the
default settings, as in the criteria runs.

---

## 5. Open points to settle before queueing
1. **Bit-identity of the `-po` reruns.** Confirm it in the Phase 0 smoke. If it does not hold (for example, extra
   writer I/O changes the RNG state), the `-po` runs are a fresh sample and must be reported as such.
2. **Name parsing.** `score.py` and `dashboard.py` must accept `-po`, `roll-*` and `pi-*` names, or ignore them.
3. **piControl data.** Read it straight from CFS (`make_co2.py` does this for ERF and pays about 10 min of loader
   start-up) or stage it to scratch. Staging is about 130 yr of 5-day MPAS + eam.h0; check the size first.
4. **References.** Recompute every E3SM/LE reference with the same estimator (ANALYSIS-CATALOG section 2, R1-R25),
   especially the LE September trend, 0101 net TOA, and AMOC on the coarse vs native definition.
5. **ENSO coordination.** When 1b lands, hand the `-po` run list to the ENSO agent (`notes/review/2026-12-13-enso/
   runlist.txt` format) instead of writing a second feedback code.
