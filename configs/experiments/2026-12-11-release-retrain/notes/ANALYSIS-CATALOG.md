
# ANALYSIS-CATALOG: old-campaign analyses to redo on the retrained ACE+Samudra (rc3 as reference)

Written 2026-12-12 as a read-only survey; nothing in the old campaign was changed. Sources: the old LOG.md, notes/, scripts/, sbatch/dashboard.py, the published site, and four survey passes over the script directories.

**Abbreviations**
- **O** = `/pscratch/sd/m/mahf708/ace/configs/experiments/2026-10-30-e3sm-hist-v2026.10.0` (the old campaign).
- **N** = this campaign, `/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain`.
- **W** = `/global/cfs/cdirs/m5451/www/mahf708/hist-v2026.10`, the published old dashboard (https://portal.nersc.gov/cfs/m5451/mahf708/hist-v2026.10/).
- LOG dates are `MM-DD HH:MM` lines in `O/LOG.md` (2026).

## 0. Read this first

### 0.1 Old outputs are gone from scratch
- On 12-11 the old `O/runs/*` data were deleted from scratch: 3.1 M entries, 74.6 TiB (LOG 12-11 15:13).
  - They are archived on HPSS under `/home/m/mahf708/hist-v2026.10/r3-*` and `/home/m/mahf708/scratch-old-20261209/s4-*`.
  - The manifests are in `O/notes/archive-survey/hpss-manifests/`.
- `O/runs/` now holds only empty directories. That includes `runs/.pool`, `runs/.gate-stage`, every cache and every summary.txt or score.json.
- **What survives:**
  - Numbers in `O/LOG.md` and `O/notes/*`, notably:
    - `notes/ENS25.md`
    - `notes/e3smv3-papers-gap/RESULTS.md`
    - `notes/refhier/RELEASE-HIERARCHY{,.tables}.md`
    - `notes/lit-1205/RESULTS-*.md` and `notes/lit-1206/RESULTS.md`
    - `notes/enso-paper-2612.02784/REPORT.md`
    - `notes/evalguide-2610.04558/REPORT.md`
    - `notes/spread/MACHINE-EFFECT-CHECK.md`
  - The manuscript figures in `O/notes/manuscript-part4/figures/`.
  - The published PNG and JSON under W (built 12-09).
  - The standalone S2D gallery at `/global/cfs/cdirs/m5451/www/mahf708/s2d-gallery/`.
  - The release checkpoints and configs in `O/release-staging/public-rc3/`.
- **Two ways to get rc3 comparisons:**
  - (a) **Recommended:** rerun rc3 inference from `release-staging/public-rc3`, so code, scorer and samples are the same.
  - (b) Quote the old number from the LOG or notes. The tables give each old number with its date so that (b) is possible.

### 0.2 What "rc3" means
- **Definition** (LOG 12-01 20:53/21:45; `notes/ENS25.md`): rc3 = B4e3 + Se50.
  - B4e3 = `atm-S-cft-B4` EMA e3; Se50 = `ocn-prod-stoch-2m-s1` EMA e50.
  - It uses the R28 ocean `freezing_excess_ramp: [2.0, 8.0]` K, fme `190f4ab3f`, the 250 m OHC corrector and noise_scale 1.0.
  - It has **no 277 K SST guard**. "g277" (the 277 K guard) was the rc2 default.
- **The brief's "rc3 = g277 + R28" conflicts with this.** Settle it before rerunning rc3.
- Many "B4e3+Se50" numbers dated 11-29 or earlier are rc1/rc2 form: no ramp, and unguarded unless "+g277" is written. These are marked *pre-rc3*.
- **True rc3 sets in the old campaign:**
  - ENS25: 25 members, 1950–2063.
  - R28 / `fx4R28` rolls: 8 members, 1940–2064.
  - amoc-release: 4 runs 1940–2064 plus 4 piControl runs of 40 yr.
  - ens-extremes x1980: 22 runs, 1980–2010, with daily and 6-hourly output.
  - A-B4e3-S-r28det: S2D, deterministic.
  - P6/P8: stage `20261204-slowvar-190f4ab3f-r28`.

### 0.3 The E3SM member tiers change in N
- **Old tiers:**
  - T1 (trained): 0101, 0201, and pscratch-0301 (sshic).
  - T2 (never trained): 0051, 0151, 0251, and CFS-0301 ("0301c").
  - T3: the 25-member LE, `/global/cfs/cdirs/e3smdata/simulations/v3.XLE`.
- **N trains on 0101, 0201 and CFS-0301** (NEW-CAMPAIGN.md). So:
  - CFS-0301 moves from T2 to T1.
  - Old pscratch-0301 is no longer a training member.
  - The new out-of-sample tier is 0051, 0151 and 0251, staged in `/pscratch/sd/m/mahf708/e3sm-members/`.
- Every refhier, ENS25 or perfect-model analysis that quotes T1/T2 must be re-tiered. Old rc3-vs-T2 numbers included 0301c.

### 0.4 What "CHEAP" and "GPU" mean
- **CHEAP:** a CPU reduction of the standard release runs, reusable as soon as those runs exist.
- **GPU:** needs dedicated GPU runs, for one of these reasons:
  - special output (daily, 6-hourly, 3-D ocean);
  - perturbed forcing or initial conditions;
  - ACE-alone or ocean-alone probes;
  - extra hindcast sets.
- **The standard release run set** (old rc3 analogue in brackets):
  - **R1:** 25 members × 1950-01-06 → 2064-01-06 from 0101, differing only in seed; monthly 2-D atmosphere plus ocean/ice including T0–T18 (ENS25; about 210 node-h).
  - **R2:** uninterrupted 1940 → 2064 members, at least 8, ideally 50 (R28/LE50).
  - **R3:** initialized 40-yr ensembles from 1950, 1990 and 2040, plus the 0201 1950 start; 8–16 fresh members (`ens-*`).
  - **R4:** piControl, 4 × 40 yr and 2 × 70 yr.
  - **R5:** S2D variant A: May and Nov starts 1980–2018 (78 starts) × 10 members × 24 months (1,560 simulated years, about 21 node-h).
- CHEAP rows still need the right output streams in R1–R5: monthly 3-D ocean u/v/T (for AMOC, OHC by layer and the ENSO heat budget), `enso_index_diagnostics`, and monthly maps.
- **Put these streams in the standard configs now.** The old LE members m1–8 lacked 3-D currents, which forced AMOC reruns.

### 0.5 Hard-coded paths (applies to almost every script)
- Scripts either hard-code `EXP=O` or derive it as `dirname(dirname(dirname(__file__)))`. Either way they read and write `O/runs/...`, which is now empty.
- Run wrappers source `runs/.gate-stage/<stamp>/env.sh` (deleted) and `/pscratch/sd/m/mahf708/ace/.venv/bin/python` (the old venv).
- **Recurring data paths:**
  - `/pscratch/sd/m/mahf708/v3.LR.historical_0101.aigo/run`: the old target. N uses `e3sm-members/<case>/run` instead.
  - `/pscratch/sd/m/mahf708/v3.LR.historical_0201.aigo_cpl/run-links`.
  - `.../0301.aigo_cpl/run`: this is the old pscratch 0301, not the new CFS 0301.
  - `/pscratch/sd/m/mahf708/e3sm-hist-inputs/{landfrac5d,aerosol-forcing,swgap-members,...}`: exists.
  - `/pscratch/sd/m/mahf708/E3SMv3/v3.LR.piControl.aigo`: **verify it still exists.** LOG 12-11 says E3SMv3/ is now 0.9 GiB; the piControl aigo data is on HPSS as `aig-picontrol-pm-trintbilin`.
  - `/global/cfs/cdirs/e3smdata/simulations/{v3.XLE, v3.LR.historical_00{51..251}/post, S2S2D}`.
  - `/global/cfs/cdirs/e3sm/diagnostics/observations/Atm/time-series`.
  - `/global/cfs/cdirs/e3sm/inputdata/fme/map_ne30pg2_to_gaussian_180by360_shifted_trintbilin.nc`.
- **Porting recipe:**
  1. Copy the script directory into `N/scripts/`.
  2. Replace EXP, the run names (`roll-Scft-B4-e3-...`, `ens25/mNN`, `s2d/hc/A-B4e3-S`), the member paths and the venv.
  3. Build the old-to-new run-name mapping once, e.g. a small `runs.yaml`.

---

## 1. Catalog

**How to read the tables**
- **Inputs** use the R1–R5 codes from section 0.4. The ocean is S (stochastic Se50) unless noted.
- **rc3 result** is the old number. *pre-rc3* means rc1/rc2 form. "W:" points to the surviving web figure.
- **Cost** is CPU node-h, or GPU node-h for dedicated runs.
- **Old paths:** every row hard-codes old paths or run names unless stated otherwise.

### 1.1 Forced trends
| # | Analysis | Paper / note | Question | Scripts | Inputs | Output / where rc3 lives | Headline rc3 (LOG) | Cost | Class |
|---|---|---|---|---|---|---|---|---|---|
| FT1 | Release forced response vs E3SM tiers (ENS25) | Lin 2026 LE (`O/notes/papers/lin2026-e3smv3-3-LE.md`); prereg `PREREG-RELEASE-ENS25-20261206.txt` | T2m/SST trends, September ice trend, Niño3.4 s.d. and emergence, vs T1/T2/T3 | `scripts/ens25/{make_configs,run_member.sh,score.py --reduce 16; --stats,reconcile_ice.py}` | R1 (25 × 1950–2063); references T1/T2/T3 | `O/notes/ENS25.md` (tables survive); W/ensemble.html; `runs/ens25/score` deleted | **rc3:** T2m trend 1950–2014 0.122 (s.d. 0.010) vs T1 0.145 / T2 0.151 / LE 0.155. SST 0.067 vs 0.099 / 0.089 / 0.094. T2m 1979–2014 0.163 vs LE 0.257. September ice 1979–2014 −0.24 vs LE −0.96 (ratio 0.25). Niño3.4 s.d. 1.30 vs 1.29. Land area emerged by 2024 0.88 vs 0.79 (12-06 17:29) | GPU ~210 node-h for R1 itself; scoring on 1 CPU debug node | CHEAP once R1 exists |
| FT2 | 20-yr SST trend windows vs LE (refs_1); fresh-member scoring | Lin §4.1, Golaz §4.1; release criterion (i): ±0.086 | Are the 1950–69, 1970–89, 1990–09 and 2040–59 trends inside 2 × the E3SM member s.d.? | `scripts/paper_compare/{le_collect,emu_collect,refs_1_trends}.py`; v2 `scripts/paper_analyses/v2/mcgibbon/{refs_1_trends,a8_fresh_trends}.py`; `scripts/prereg/score_fresh.py` | R3 (8–16 members, 1950/1990/2040, 40 yr); 0101/0201 targets; LE | W/refs/refs_1_trend_vs_le.png (E66 era); W/candidates_s2d/papers/mcgibbon/refs1_* | *pre-rc3*, fresh members, n=16: 1990–2009 −0.099 [−0.114, −0.085]; 2040–59 −0.094 (11-29 01:36). No rc3 row | CPU, minutes | CHEAP (R3) |
| FT3 | Emulator LE vs the 25-member LE: forced and internal parts, SNR, time of emergence, convergence vs N, trend PDFs | Lin 2026, Figs 9–12 | How much does a large emulator ensemble capture? | `scripts/manuscript_part4/{le_compare,le_compare_release,le_compare_25,le_draws25,le_toe_draws}.py` (via `run_cpu.sbatch`) | R2 (50 × 1940–2064, rc2); LE; 0101/0201/0301 | `runs/paper-analyses/emulator-le` deleted; not on W | *pre-rc3*: warming to 2005–24 T2m 0.78 vs 0.98, SST 0.46 vs 0.62; SNR 4.05 vs 4.00; land emerged by 2024 0.88 vs 0.79; 1979–2014 trend 0.178 ± 0.034 (11-29 23:49) | CPU ~0.5 node-h (R2 itself took ~44 nodes × 10 h) | CHEAP (R2). `le_draws25.py` and `le_toe_draws.py` hard-code O |
| FT4 | Attribution of the 1990–2020 warming lag to volcanic and aerosol forcing (gap #4) | Golaz Figs 12–13; `notes/e3smv3-papers-gap/GAP.md` | How much of the 1990–09 deficit is the missing volcanic forcing? | `scripts/e3smv3_gap/{aod.py,a4_attrib.py}` | R2/LE m1–25 annual T2m; LE-25 mean; AOD of the 5 original members (CFS post) | W/e3smv3_checks_attrib.png; RESULTS §4 | *pre-rc3*: 1990–2009 deficit −0.125 K/dec; volcanic term +0.080 [0.066, 0.092] = 64%; level gap of ~0.19 K after 2000 (12-05 07:58) | CPU | CHEAP |
| FT5 | Arctic amplification by month, plus the 30-yr running trend (gap #6) | Lin Figs 10–12 | AA over 1979–2014; share of members with AA ≥ 2 | `scripts/e3smv3_gap/a6_aa.py` | R2 m1–25/50; ramp-8 (R28); 0101; LE25; ERA5 1979–2025 | W/e3smv3_checks_aa.png | AA 1979–2014 2.62 (**rc3 ramp-8: 2.82**) vs LE 3.26. September AA ≥ 2 in 32% of members vs 76%. 30-yr trend ending 2014: 0.19 vs 0.27 (12-05 07:55) | CPU | CHEAP |
| FT6 | Deficit vs the E3SM member mean (SWGAP addendum B) | `notes/co2-reroute/DEFICIT-VS-MEMBER-MEAN.md` | Is 0101 an unusually warm target? | `scripts/swgap/deficit_vs_members.py` | R2; 7 E3SM members | LOG | Release GMST deficit 1990–2024: −0.034 vs the member pool, −0.051 vs the LE. 0101 is the warmest member in 1990–2009 (12-07 09:40) | CPU | CHEAP. In N, score against the member mean, not 0101 alone |
| FT7 | Forcing-fingerprint regression of the ensemble-mean error (Fable #6) | `notes/ideas-1206/RESULTS-CPU.md` | Which forcing explains the error? | `scripts/fable_diag/d6_fingerprint.py` (+ `fdcommon.py`) | R1 + LE50 vs the T3 mean; AOD and volcanic proxies (`runs/underwarm/aod.npz` is deleted; `e3sm-hist-inputs/aerosol-forcing/volc_cmip6/diag_common.npz` exists) | LOG | **rc3 ENS25** GMST regression ratios: GHG −0.26 to −0.30, aerosol −0.58 to −0.63, volcanic −0.80 to −0.91; R² 0.76–0.88 (12-06 22:00) | CPU | CHEAP (rebuild the AOD and CO2 caches) |
| FT8 | Under-warming diagnosis across configurations | internal | Window trend errors across 64 configs | `scripts/underwarm/*` | 3,059 old `ens-*` runs | deleted | 1990–09 −0.061, 2040–59 −0.086 (11-25 08:45, corrected 10:45). Not rc3 | CPU | CHEAP; low priority |
| FT9 | Trend maps and zonal evolution | Lin; manuscript T03 | Pattern correlation of 1950–99 and 2000–49 trends | `scripts/rollouts_deep/a1_trajectory.py` | R2 (8 × 1940–2064) | W/rollouts_cand/s1_* | *pre-rc3*: T2m pattern r vs LE 0.85–0.94 (11-29 12:39) | CPU | CHEAP |
| FT10 | ClimateBench v2 Tier II: post-2015 observations, fair CRPS, warming level, NH−SH fingerprint | arXiv 2610.04558; `notes/evalguide-2610.04558/REPORT.md` | Skill of annual global anomalies against observations | `scripts/evalguide/tier2_scorecard.py` | R2 (EMU50 rc2, EMU25, **R28 rc3, 8 runs**); LE25; HadCRUT5, GISTEMP, Berkeley, ERA5, GPCP 3.2, CERES 4.1, NSIDC | W/evalguide.html, evalguide_tier2.png | **rc3 (R28)** fair-CRPS skill vs LE: T2m +0.22, P +0.13, net TOA +0.29, ASR −0.53, OLR −0.30, Arctic ice +0.47, Antarctic −0.38. GMST trend 0.154 (1950–2024) and 0.195 (1979–2014) (12-05 12:54) | CPU ~1 h | CHEAP |
| FT11 | ClimateBench Tier III: perfect-model test and EOF pattern scores | arXiv 2610.04558; `EOF-PARAGRAPH.tex` | Forced response vs never-trained members; EOF pattern skill | `scripts/evalguide/{tier3,e3sm_members,le_maps,eof_obs_maps,eof_scores}.py` | R2; 4 never-trained members (CFS); leave-one-out E3SM reference; ERA5; GPCP | W/evalguide_{perfect,spread,eof_scores,eof_tier2}.png | *pre-rc3*: T2m skill −0.47 (2015–39) and −0.13 (2040–63); precipitation −1.16 after 2039; EOF Tier III T2m −1.25 / −1.79 (12-05 12:54, 19:41) | CPU 2–3 h | CHEAP. **Re-tier: CFS-0301 is now a training member** |

### 1.2 Energy budget and TOA
| # | Analysis | Paper / note | Question | Scripts | Inputs | Output | Headline (LOG) | Cost | Class |
|---|---|---|---|---|---|---|---|---|---|
| EB1 | TOA imbalance vs the target and the LE (refs_4) | Xie / Lin Fig 1 | Is net TOA inside the LE envelope? | `scripts/paper_compare/refs_4_toa.py` | R3/R2; LE glb FSNTOA−FLUT | W/refs/refs_4_toa.png (E66 era) | E66 era: 0.10–0.24 vs LE 0.32. No rc3 row | CPU | CHEAP |
| EB2 | OHC uptake by layer, and TOA vs LE (gap #3) | Golaz Fig 14; Lin Figs 1 and 3 | Is the excess uptake real, and at what depth? | `scripts/e3smv3_gap/{emu_series,e3sm_refs,a3_ohc_toa}.py` (+ `reduce_ramp.py`) | R2 m1–50; ramp-8; 0101 coarsened; native `mpaso.glb ohc` of 5 members; LE25 glb | W/e3smv3_checks_ohc_toa.png; RESULTS §3 | Uptake 1970–2014 for 0–700 m / 0–2000 m / full depth: 0.286 / 0.367 / 0.427 W m⁻², i.e. 0.96 / 1.00 / 1.19 × 0101. **rc3 full depth 0.411.** TOA 1985–2014: 0.41 (rc3 0.38) vs 0101 0.35 and LE 0.32 [0.26, 0.40] (12-05 07:40) | CPU | CHEAP (needs monthly T0–T18) |
| EB3 | Mean-state budget table and mean state vs obs, including e3sm_diags on release runs (gap #2) | Xie Table 3 and Figs 5–7; Golaz Figs 19–21 and 25 | Are rc3's errors against obs the same as E3SM's? | `scripts/e3smv3_gap/{a2_meanstate,diags_release,a2_diags_summary}.py`, which import `scripts/e3sm_diags/*`; e3sm_diags 3.2 with `model_vs_obs-rich.cfg` | `ens-Scft-B4-e3-1990-S-m1..4-po` (atmosphere-rich, 1990–2014); 0101; HadISST, GPCP, ERA5, CERES | W/e3smv3_checks_diags_vs_obs.png. The release e3sm_diags pages were never published | SST RMSE vs HadISST 1.17 vs E3SM 1.14 K; precipitation vs GPCP 1.04 vs 1.00 mm/d; median RMSE ratio over 66 metrics 1.01 (range 0.94–1.06); net TOA 0.41 (rc3 0.38) vs 0.35 (12-05 08:00) | CPU, a few hours | CHEAP if R3 has an atmosphere-rich `-po` stream |
| EB4 | Energy residual, stratosphere, land/ocean ratio (Clark set) | Clark 2026, arXiv 2606.07928; Clark 2024, arXiv 2412.04418 | | `scripts/paper_analyses/{clark.py,v2/clark.py}` | R3/R2/R4 | W/candidates_s2d/papers/clark/* | *pre-rc3*: residual 0.090 ± 0.009 W m⁻²; land/ocean ratio 1.13–1.17 (11-28 05:45) | CPU | CHEAP |
| EB5 | ClimateBench Tier I: budgets, meridional heat transport, ITCZ–EFE, ENSO, MJO, 4×CO2 ERF | arXiv 2610.04558 | Entry tests | `scripts/evalguide/{zonal_reduce,tier1}.py` | R4 piControls of 61–70 yr; ENSO cache; 1985–2014; idealized-CO2 summaries | W/evalguide_tier1.png | *pre-rc3*: N −0.15 / −0.13 W m⁻²; Niño3.4 s.d. 1.21; ocean MHT 1.57 PW at 18.6N; atmosphere MHT 5.18 vs 5.20 PW. **Fails** the 4×CO2 ERF test at 13.45 (12-05 12:54) | CPU | CHEAP, except the ERF test (needs the CS3 runs) |
| EB6 | SWGAP: AMIP shortwave trend gap, 1994–2009 | prereg `PREREG-SWGAP-20261207` with addenda A, A-dev and B; `notes/co2-reroute/SWGAP-1994-2009.md` | Is the gap an ACE defect or a member artefact? | `scripts/swgap/*` | 24 ACE AMIP runs (B4e3 and RR1e2, 2 seeds each) on the SST/ice of 6 other members | W/co2_reroute.html | SW gap is negative in all 7 members; mean over the 6 others −0.159 W m⁻²/dec (t = −5.5), so it is an ACE defect (12-07 07:55, 10:10) | GPU, a few node-h | GPU |
| EB7 | hfds heat-budget closure | internal | Is the uptake excess an artefact of how hfds is defined? | `scripts/budget/hfds_closure.py` | 0101 MPAS 5-day and EAM h0 | LOG 11-27 15:35 | hfds 0.578 vs dOHC/dt 0.395 W m⁻² (×1.46); the missing freshwater-flux heat is about −0.21 | CPU | CHEAP |
| EB8 | Release piControl drift | Golaz Fig 7 (TOA −0.05 W m⁻²) | Drift of SST, OHC and TOA | `scripts/picontrol/analyze.py`; `scripts/rollouts_deep/a7_stability.py`; duncan v2 `pi_drift` | R4; E3SM piControl aigo | W/candidates_s2d/papers/duncan/pi_drift.png | *pre-rc3*: +0.007 K/dec SST over 70 yr; OHC +0.04 W m⁻² (11-29 10:10) | CPU | CHEAP (check the E3SM piControl data, section 0.5) |

### 1.3 ENSO and modes
| # | Analysis | Paper / note | Question | Scripts | Inputs | Output | Headline (LOG) | Cost | Class |
|---|---|---|---|---|---|---|---|---|---|
| EN1 | ENSO paper reproduction: 11 figure groups (mean state, CLIVAR statistics, spectra, persistence, Wyman, RONI, E/C indices, coastal Niño, LIM recharge oscillator, heat budget, teleconnections, TNA, du/dx) | arXiv 2612.02784; `notes/enso-paper-2612.02784/REPORT.md` | Does the release share the paper's ENSO deficits? | `scripts/enso_paper/{extract,prep,diag,budget,show,common}.py`; `run_extract.sh` | R2 25 × 1940–2064 (rc2); **R28 (8 runs, rc3)**; R4 (264 yr); 4 W9 runs; 0101 raw MPAS; LE25; E3SM piControl yr 425–570; HadISST, GPCP, ERA5 | W/enso_paper.html and figures | *pre-rc3*: amplitude 1.30 vs LE 1.29 K; 4–8 yr share 0.12 vs 0.22; lag-12 −0.54 vs −0.32; recharge-oscillator period 2.6 vs 2.9 yr. **rc3** Wyman correlation −0.31 vs 0101 −0.88; rc3 ≈ rc2 (12-04 22:39) | CPU, one allocation | CHEAP (needs monthly D20 and currents) |
| EN2 | Niño3.4 amplitude and biennial share (refs_3) | Lin §5.1 | | `scripts/paper_compare/refs_3_enso.py` | R3; LE | W/refs/refs_3_enso.png | *pre-rc3*: s.d. / LE 1.04 (1950–89), 0.93–0.95 (1990) (11-29 01:20) | CPU | CHEAP |
| EN3 | ENSO regime statistics, P1 (kurtosis, transitions, Q) | arXiv 2506.11206 (+ 2606.19778, 2504.05513); `notes/lit-1205/RESULTS-P1-P3.md` | Is ENSO too regular? | `scripts/lit1205/{p1_extract,p1_stats}.py` | ENSO-paper cache; LE25; 0101; E3SM piControl; R4; HadISST | W/litcompare.html §4 | *pre-rc3*: Q 2.11 [2.01, 2.32] vs LE 1.41; kurtosis 2.71 vs 2.97; El Niño → La Niña 0.81 vs 0.64 (12-05 22:07) | CPU ~2 node-h | CHEAP |
| EN4 | Recharge-oscillator bootstrap (LIT-1206 #8) | arXiv 2608.26767; `sec-ro.md` | | `scripts/lit1206/{ro_bootstrap,ro_extract0201}.py` | R2 (25 runs × 3 windows); 0101, 0201, piControl | LOG | F1 ratio 1.19 [1.09, 1.30], which corrects the earlier "+25%"; BJ 0.70 [0.59, 0.83]; ξT 0.86 (12-06 23:xx) | CPU 2–5 h | CHEAP |
| EN5 | LIM diagnostics | `notes/slowvar/DIAG3.md` | Is the variance deficit in the noise or in the dynamical operator? | `scripts/slowvar/diag3/` | R2/R4 | W/slowvar.html | Noise excitation 0.75–0.90 of E3SM; ENSO e-folding 18–20 vs 12–15 months; heat-flux feedback 16.3 vs 16.5 (12-05 06:20; approximate, the LIM fails its τ test) | CPU | CHEAP |
| EN6 | Wu et al. suite | arXiv 2608.10277; `notes/wu2/` | Wu metrics for the release | `O/notes/wu2/wu2.py` (`run.sh compute plot`); v2 `scripts/paper_analyses/v2/wu/` | R4 4 × 40 yr; 1990–2029 runs; 0101; 0201 floor | W/candidates_s2d/papers/wu/* | *pre-rc3*: piControl TS RMSB 0.42; Niño3.4 / E3SM 0.97 (11-29 01:35) | CPU, ~3 min per run | CHEAP (needs `save_monthly_files`) |
| EN7 | Wu revision: NAM, SAM, NAO, PDO and AMO patterns, persistence, strong-event rates (refs_12–14) | Zenodo 10.5281/zenodo.24544825 | | `O/notes/wu2/revision/{rev_reduce,rev_analyze}.py` | 40-yr runs vs 0101 1990–2029 | W/refs/refs_12..14 | E66 era only: PDO persistence 6.8–7.4 vs 13.2 months (11-25) | CPU | CHEAP |
| EN8 | PDO/IPO, SAM, NAM; SAM DJF trend | Lin; manuscript V03 | | `scripts/rollouts_deep/a4_variability.py` | R2 | W/rollouts_cand/s4_* | *pre-rc3*: SAM trend +0.32 vs +1.58 hPa/dec (no ozone forcing); PDO 0.81 (11-29 12:39) | CPU | CHEAP |
| EN9 | Duncan ENSO teleconnections, IPO and autocorrelation | arXiv 2509.12490 | | `scripts/paper_analyses/{duncan.py,v2/duncan.py}`; `v2/run_pool_v2.sh` | R3; R4; LE; 0101 | W/candidates_s2d/papers/duncan/* | *pre-rc3*: La Niña skew −0.15 to −0.25 vs LE −0.04; land T2m teleconnection r 0.91 | CPU, 8 min | CHEAP |

### 1.4 Sea ice
| # | Analysis | Paper / note | Question | Scripts | Inputs | Output | Headline (LOG) | Cost | Class |
|---|---|---|---|---|---|---|---|---|---|
| SI1 | Sea ice in the papers' conventions: NH/SH maximum and minimum trends in %/dec, volume, crossing years (gap #5) | Golaz Fig 15; Lin Figs 6–7 | | `scripts/e3smv3_gap/a5_seaice.py` | R2; ramp-8; 0101; LE25 (ice = 1−LANDFRAC−OCNFRAC); NSIDC v4 monthly | W/e3smv3_checks_seaice.png; RESULTS §5 | NH minimum 1979–2024: m1–25 −8.6, **rc3 −11.3** [−19.9, −3.6] %/dec vs 0101 −23.2, LE −22.9, NSIDC −13.2. Crossing below 10⁶ km²: 48/50 members in 2031–63; rc3 7/8 in 2037–50 (12-05 07:50). **See reference issues R1 and R2** | CPU | CHEAP |
| SI2 | Arctic September trends (refs_5) | Lin | | `scripts/paper_compare/refs_5_seaice.py` | R3; LE | W/refs/refs_5_* | *pre-rc3*: 1990–09 −0.10 to −0.47 vs LE −1.35 | CPU | CHEAP |
| SI3 | September trend, spurious open-ocean ice, stability audit C1–C6 | manuscript T05/L07/G13 | | `scripts/rollouts_deep/{a3_seaice,a3b_spurious_maps,a7_stability}.py` | R2 | W/rollouts_cand/s3_* | *pre-rc3*, unguarded: 7/8 runs grow spurious ice from 2038–62; 1979–2014 trend −0.53 vs LE −1.07 (11-29 12:39). rc3 ENS25: −0.24 vs −0.96 | CPU | CHEAP, and **mandatory in N** |
| SI4 | Arctic flux attribution (arcflux1206) | prereg `PREREG-ARCTIC-FLUX-ATTRIB-20261206.txt` | Is ACE's Arctic flux response too weak? | `scripts/arcflux1206/*` | ACE-alone AMIP 1990–2029 (2 seeds); 16 Se50 ocean-alone runs; 12 coupled runs | W/e3smv3_checks_arcflux.png | September trend with ACE fluxes −0.79 vs E3SM fluxes −0.79; coupled −0.62. The hypothesis is contradicted (12-06 08:50) | GPU ~3.5 node-h | GPU |
| SI5 | Earlier ocean epochs in coupled runs (OCN-EPOCH) | prereg `PREREG-OCN-EPOCH-COUPLED-20261206.txt` | Does an earlier ocean epoch lose ice faster? | not located under scripts/ | 12 coupled members per epoch | W/e3smv3_checks_ocnepoch{,12}.png | Release −0.62 Mkm²/dec (0.63 of E3SM); Se30 +0.08, Se40 −0.16 (12-06 08:20) | GPU | GPU; relevant to N's ocean-epoch choice |

### 1.5 AMOC and ocean heat
| # | Analysis | Paper / note | Question | Scripts | Inputs | Output | Headline (LOG) | Cost | Class |
|---|---|---|---|---|---|---|---|---|---|
| OC1 | AMOC release runs (piControl and historical) | Golaz Figs 4–5b; Lin Figs 4–5 | rc3 AMOC mean, variability and drift | `scripts/amoc_release/{make.py,driver*.sh,node.sh,reduce*.py,summarize*.py}` | **rc3**: 4 piControl × 40 yr (starts 0500–0530) and 4 × 1940–2064 runs, with monthly 19-level u/v/T | LOG only | piControl 21.7–22.7 vs E3SM 22.3–22.7 Sv on the coarse definition, s.d. ≈ 0.78 × E3SM (12-04 22:00); historical 0.7–1.0 Sv too strong (12-05 05:10) | GPU ≤ 24 node-h | GPU now; CHEAP if R2/R4 save 3-D u/v |
| OC2 | AMOC at 26.5N, coarse vs native definition (gap #1) | Golaz/Lin (native ~9–10 Sv) | Is the coarse value comparable to MPAS `mocAtlantic26`? | `scripts/e3smv3_gap/{amoc_coarse,a1_amoc}.py` | OC1 runs; 6 aigo members coarsened; native `mocTimeSeries` of 5 members | W/e3smv3_checks_amoc.png; RESULTS §1 | 1950–2014: **rc3** 23.3 [23.0, 23.5] vs E3SM 22.6 Sv (coarse); native 9.7 (ratio 2.34). Trend +0.21 vs 0.00 Sv/dec; 2015–63 −0.70 vs −0.62; high-pass s.d. 0.83 vs 1.11; coarse–native correlation r = 0.05 (12-05 07:25) | CPU | CHEAP given 3-D output |
| OC3 | Ocean heat uptake, κ, layer budget | Golaz Fig 14; Clark | | `scripts/rollouts_deep/{a2_ocean,a5_energy}.py` | R2; 0101 | W/rollouts_cand/s2_* | *pre-rc3*: uptake 1.26 × E3SM; κ 0.55 vs 0.54 (11-29 12:39). Later restated per layer as 0.96 / 1.00 / 1.19 (EB2) | CPU | CHEAP |
| OC4 | P6: ocean forced-response skill vs epoch, and split-forcing additivity | Subel & Zanna, arXiv 2608.13494; `RESULTS-P6.md`; `PREREG-OCN-RESPONSE-EPOCH-20261205` | Does forced-response skill depend on the ocean epoch? | `scripts/p6/*` (`run_p6.sh`) | 96 ocean-alone 20-yr runs from 0101 in 1990: Se e5–e50 × 6 forcing arms, seeds 101–106 | W/litcompare.html §5 | At e50: SST pattern r 0.90; amplitude 0.38–0.41 of E3SM at every epoch; September ice ratio 0.30 (0.55 at e20); additivity r 0.89–0.96 (12-06 00:30). The night review says the 0.4 amplitude is probably an artefact of the step test | GPU ~4 node-h + CPU 2 node-h | GPU; useful for choosing between 50 and 100 ocean epochs in N |

### 1.6 S2D skill

**Shared design.**
- **Hindcast variant A:**
  - Starts: 1 May and 1 Nov, 1980–2018 (78 starts), 10 members, 24 months (146 coupled steps).
  - ICs come from E3SM's S2D initial states (FOSIRL ocean and eam.i), with STW from 0101. They are built by `scripts/s2d_ic/run_all_starts.sh` and `s2d_hc/make_variant_a.py`.
  - Configs: `scripts/s2d_hc/make_configs.py A <SYSTEM>`; runner: `scripts/s2d_hc/run_hindcasts.sh`.
  - Nov starts read `runs/s2d/ic/forcing/landfrac5d-minus1d`.
  - **The ICs and forcing under runs/s2d/ic were deleted and must be rebuilt.**
- **E3SM reference:**
  - Hindcasts: `/global/cfs/cdirs/e3smdata/simulations/S2S2D/WCYCL20TR_ne30pg2_r05_IcoswISC30E3r5_JRA55_FOSIRL_<YYYYMM>0100`.
  - Post-processed copy: `/global/cfs/cdirs/e3sm/S2S2D/post_process/`.
  - Uninitialized baseline: 0051, 0101, 0151, 0201, 0251.
- **Observations:** HadISST, ERA5, GPCP 3.2, and JRA55-FOSIRL for T300.
- **Cost:** about 83 GPU-h (≈21 node-h) per 10-member set, measured at 64 min per start per A100. The 20-member set needs the 80 GB GPUs.

| # | Analysis | Paper / note | Question | Scripts | Inputs | Output | Headline (LOG) | Cost | Class |
|---|---|---|---|---|---|---|---|---|---|
| S1 | S2D baseline and scorer: ACC vs lead, CRPSS, spread/skill, maps | E3SM S2D protocol (Confluence p3S2D) | | `scripts/s2d_skill/{extract_hindcast,extract_obs,extract_uninit,compute_skill,compute_skill_extra,metrics,plots}.py` | R5; E3SM S2S2D; obs | W/s2d.html, W/s2d/* | E3SM May Niño3.4 ACC: L6 0.81, L12 0.61, L24 0.36 (11-23 05:45) | CPU | CHEAP. The E3SM baseline must be re-extracted |
| S2 | Release S2D sets: A-B4e3-S, the -g277 set, and **rc3 = A-B4e3-S-r28det**; gates G1–G4 | `PREREG-S2D-SHORTLIST-20261128.md` | G1: May ACC at leads 4–9; G2: spread/RMSE 0.7–1.3; G3: ENSO 0.85–1.15; G4: no collapse | `scripts/s2d_cand/*`; `scripts/fixes_r28/{score,postprocess}.py`; `s2d_paper/guard_bootstrap.py` | R5 | W/candidates_s2d.html and scorecard.json (exist); r28 scorecard deleted | **rc3** May ACC leads 4–9 **0.739**, Nov 0.776 (12-01; the control value in PREREG-S2D-CORRSHOCK). Unguarded set 0.749, spread/skill 0.95, CRPSS 0.28 / 0.00 (11-28 22:09). g277 set 0.745 / 0.758 (11-29 18:29). E3SM 0.82 | GPU 21 node-h per set | CHEAP once R5 exists |
| S3 | S2D paper analyses A1–A8 | `notes/review-20261203-s2d-paper/BRIEF.md` | Where is the release significantly below E3SM? | `scripts/s2d_paper/*` | R5 (and the 20-member set for A3) | W/s2d_e3sm.html | *pre-rc3*: 24 of 88 cells significantly below E3SM; May 0.749 vs 0.820, d = −0.07 [−0.17, 0.00]; without the 1982–83 and 1991–93 starts 0.82 vs 0.84; Nov 0.77 vs 0.73 (11-29 14:28) | CPU | CHEAP |
| S4 | P3: SMYLE-style reliability, ACC vs ensemble size, perfect model | Mao et al., arXiv 2609.25706 | | `scripts/lit1205/{p3_extract,p3_score}.py` | R5 (10 members) and the 20-member set; r28 rerun | W/litcompare.html §1–3 | 20 members: strong-event share 30.6% vs null 32.0% (SMYLE 46.5 / 41.9%); weak-event excess 1.21. **rc3 r28:** strong 45.2%, weak 1.25 (12-05 22:07) | CPU 6–8 node-h; the 20-member set is GPU (3,120 simulated years) | CHEAP, plus GPU |
| S5 | Decadal hindcasts: Nov 1980–2014 × 10 members × 10 yr | manuscript G02 | Skill beyond 24 months | `scripts/s2d_decadal/*` | 3,500 simulated years per set | deleted | *pre-rc3*: Niño ACC in years 1–2 0.60 / 0.51; nothing after year 2 (11-29 20:30) | GPU ~190 GPU-h per set (estimated) | GPU |
| S6 | Anomaly-initialized variant N, leak ablation Aq, initialization shock | manuscript S04 | | `scripts/s2d_hc/{*variant_n*,*aq*}` | R5-sized sets | deleted | Shock +0.12 / +0.05 K vs +0.94 / +1.21 K with full-field ICs; May 0.783 vs 0.745, not significant (11-29 19:19) | GPU 21 node-h each | GPU |
| S7 | Perfect-model and start-month sets (variant P, P0201, P0301) | manuscript G07 | | `scripts/s2d_hc/*_p*`, `*_pm*` | 0101-tape ICs; other members as truth | no single number found | | GPU, about 12 sets | GPU. **The 0301 truth must be re-chosen** |
| S8 | ESP-Lab gallery | ESP-Lab @41211bc | | `scripts/s2d_gallery/*` | R5; E3SM S2S2D diag | `/global/cfs/cdirs/m5451/www/mahf708/s2d-gallery/` (exists) | 292 figures; Niño crosscheck agrees to 0.001 (12-03 00:26) | CPU ~2.9 h | CHEAP |
| S9 | Beyond ENSO (W8) | PREREG-DEEP W8 | | `scripts/deep_w8/*` | R5; E3SM | W/deep/deep_w8-* | NAO/AO DJF ACC 0.16 / 0.23 vs E3SM −0.02 / 0.08, a tie (11-30 18:57) | CPU | CHEAP |
| S10 | W2: emulation fidelity vs 780 E3SM members | PREREG-DEEP W2 | | `scripts/deep_w2/*` | R5; S2S2D | deleted | Rank test fails; drift −2.50 vs +0.94 (11-30 09:57) | CPU | CHEAP |
| S11 | Variogram score (LIT-1206 #4) | arXiv 2608.08954 | | `scripts/lit1206/vs_score.py` | 66 starts, 10 indices | deleted | Release / E3SM 1.00 [0.93, 1.07] (12-06 23:xx) | CPU ~1 h | CHEAP |
| S12 | Equatorial T300 retention (Fable #4) | ideas-1206 | | `scripts/fable_diag/d4_t300.py` | R5-type sets; JRA55-FOSIRL | deleted | ACC 0.76–0.84; r with Niño ACC 0.98 (12-06 22:00) | CPU | CHEAP |
| S13 | CO2-counterfactual S2D (LIT-1206 #7) | arXiv 2608.18712, 2605.16929 | | `scripts/lit1206/{make_s2d_co2,s2d_co2_score}.py` | 19 starts × 10 members × 12 months × 3 arms | deleted | Frozen CO2 removes 80% of the land trend; ×2 CO2 gives +2.42 K; Niño ACC unchanged (12-07 00:52) | GPU ~9 node-h | GPU |
| S14 | Persistent ocean noise, tendency oceans, corrector shock, handoff | `notes/slowvar`; PREREG-S2D-* and TEND-S2D | Method development, not evaluation | `scripts/{slowvar*,tn,corrshock,s2d_handoff}` | many sets | W/slowvar.html, W/tendency_oceans.html | Stochastic resA ocean 0.813 vs 0.749 (+0.064); out of sample +0.051 (12-07 23:30) | GPU, many sets | GPU; out of scope |

### 1.7 Variability and spread
| # | Analysis | Paper / note | Scripts | Inputs | Output | Headline (LOG) | Cost | Class |
|---|---|---|---|---|---|---|---|---|
| V1 | Interannual calibration (refs_6, and refs_11 using the ACE2.5 paper's own code) | McGibbon 2026, arXiv 2611.28315, Fig 7; Zenodo 10.5281/zenodo.24406261; `notes/ace25_paper_code` | `scripts/paper_compare/{refs_6_interannual,refs_11_ace25_calibration}.py` | R3; LE | W/refs/refs_6, refs_11; mcgibbon v2 figures | *pre-rc3*: spread 0.81–0.98 × LE (11-29 01:20) | CPU | CHEAP |
| V2 | Reference hierarchy (in-sample, out-of-sample, other machine) | `notes/refhier/` | `scripts/refhier/*` (`release_report.py`) | T1/T2/T3; LE50, R28, x1980, amoc-rc3 | `O/notes/refhier/RELEASE-HIERARCHY*.md`; W/refhier.html | 1 of 139 T1–T2 differences has p < 0.05 (12-06 08:00) | CPU | CHEAP; **re-tier**. `reduce_e3sm.py` uses absolute paths |
| V3 | Machine-effect check | `notes/spread/MACHINE-EFFECT-CHECK.md` | `scripts/spread/machine_effect_check.py` | R1; T2/T3 | note | **rc3 ENS25** 1970–2014 vs T3/T2: GMST 0.78 / 0.85, ocean TS 0.72 / 0.78, land 0.91 / 0.95, Niño3.4 0.90 / 1.00 (12-06 21:10). This corrects the earlier "0.62" | CPU | CHEAP |
| V4 | Forced vs internal variance by frequency band (Fable #5) | ideas-1206 | `scripts/fable_diag/d5_variance.py` | R1; LE50; T1–T3 | LOG | **rc3** vs T3: GMST 0.76, land 0.89, ocean 0.72, Niño 0.90, Arctic 0.75 (12-06 22:00) | CPU | CHEAP |
| V5 | Variance by timescale | internal | `scripts/var_timescale/{reduce,plot}.py` (absolute O) | R2 m1–25 vs LE25 | deleted | *pre-rc3*: 0.90 at 2–6 months down to 0.60 at 10–30 yr (12-04 19:18) | CPU | CHEAP |
| V6 | refs_7–10: variability levers and mechanisms | McGibbon follow-ons | `scripts/paper_compare/refs_{7..10}*` | E66-era sets | W/refs/refs_7..10 | E66 era only | CPU | Low priority |
| V7 | Calendar memorisation (Fable #1) | PREREG-FABLE-DIAG | `scripts/fable_diag/d1_memorise.py` | LE50; R1; R28; T1–T3 | LOG | Not supported (the earlier affinity signal was an artefact); 0201 r −0.22 (12-06 22:00) | CPU | CHEAP; **important in N, now that CFS-0301 is a training member** |
| V8 | P8: frozen weight-noise ensembles | Adamov et al., arXiv 2609.08412 | `scripts/p8/*` | 24 starts × 10 members × 3 arms; piControl | W/litcompare.html §6 | Spread ×1.20, but drift problems: not useful (12-06 04:40) | GPU ~36 node-h | GPU; skip |
| V9 | Spread programme D1–D3; land state; land memory | `notes/spread/PROGRAM.md` etc. | `scripts/spread/*`, `scripts/landstate/*` | GPU training | | LANDSTATE persistence d5 +0.119 (12-07 19:12) | GPU | out of scope |

### 1.8 Extremes
| # | Analysis | Paper / note | Scripts | Inputs | Output | Headline (LOG) | Cost | Class |
|---|---|---|---|---|---|---|---|---|
| X1 | Ensemble extremes: x1980 runs vs 7 E3SM members and the LE (TXx, TNn, Rx1day, heat-wave days, GEV 20-yr return, day-to-day and interannual s.d., TCs) | prereg `PREREG-ENS-EXTREMES-20261204.txt` | `scripts/ens_extremes/*`; DJF fix `scripts/spread/djf_fix_*` | **rc3**: 22 coupled runs 1980-01 → 2010-12 from 0101 (6), 0201 (5) and 0301 (5), with 6-hourly T2m, daily precipitation and 10 m wind, and a TC block for 1995–2004; references T1/T2 and the LE25 h1 daily output | W/ensemble.html | **rc3** vs LE, 1985–2006: Rx1day 0.91 / 0.90, heat-wave days 0.83, interannual s.d. 0.82–0.85; TCs 28.4 vs 22.7 per yr (12-04 08:25, 11:40); DJF land 0.847 → 0.819 after the fix (12-06 22:40) | GPU 10–15 node-h + CPU | GPU (daily output; could be an extra stream on R3) |
| X2 | Matched-sample GEV, intensity ratio, spectra (LIT-1206 #5) | arXiv 2604.09754, 2609.03210 | `scripts/lit1206/{gev_matched,spec_reduce,spec_score}.py` | X1 | deleted | **rc3**: Rx1day tail width 0.866 / 0.852; TXx −7.7%; >100 mm/d intensity 0.41 (12-06 23:xx) | CPU 5–8 h | CHEAP given X1 |
| X3 | Land daily memory and heat-wave persistence (LIT-1206 #1) | arXiv 2611.40084 | `scripts/lit1206/{landmem_*,hwpersist*}` | X1; T1/T2; LE h1 | deleted | **rc3** JJA land lag-5 autocorrelation 0.64 / 0.70 / 0.62 of T1/T2/T3 (12-06 23:xx) | CPU 10–30 h | CHEAP given X1 |
| X4 | Daily precipitation PDF, MJO, Wheeler–Kiladis spectra, TCs (v2 daily) | Xie §2.6 | `scripts/paper_analyses/v2/daily/*` | R3 1990 m1–4 `-po` (daily output) | W/candidates_s2d/papers/daily/* | *pre-rc3*: p99.99 0.92; MJO 0.76; TCs 1.40 × E3SM (11-29 01:35) | CPU < 1 h, but needs daily-output GPU runs | GPU (daily output) |
| X5 | Regional heat-wave return period | Lin Fig 16 | proposed, not run | R1/R2; LE | | | CPU ~2 h | CHEAP (new) |

### 1.9 Climate-sensitivity probes
| # | Analysis | Paper / note | Scripts | Inputs | Output | Headline (LOG) | Cost | Class |
|---|---|---|---|---|---|---|---|---|
| CS1 | Fixed-SST surface damping (criterion iii) | release criteria; E3SM +4K reference | `scripts/gates_to_wandb.py:_sstprobe`; `scripts/damping/replicates.py`; `scripts/drift/gpu3/score_sstprobe.py`; configs `sstprobe5-<tag>-{p1,m1,p0,p2,m2,p4}-s<k>` | ACE alone, ±1 / ±2 / +4 K, 2–5 yr × 4 seeds | (run dirs empty) | B4e3: gate 2.09; replicated 2.00 / 1.92; at +4 K 1.64 vs E3SM 1.934 (11-28 02:18, 05:45) | GPU < 1 node-h | GPU; **must be rerun on N's ACE** |
| CS2 | L6: land response to CO2 ×1.2 on day 1 | criterion (iii) | `scripts/l6_co2_probe.py` | 10-day runs | | B4e3 +0.075 K (11-28 03:44) | GPU, tiny | GPU |
| CS3 | CO2 clock and idealized CO2 (1pct, abrupt ladder, fixed-SST ERF, Jacobian, step, W6 factorial) | Clark 2024 (2412.04418), Clark 2026 (2606.07928); Golaz §2.1 | `scripts/{co2_clock,idealized_co2,interp_co2,deep_w6}/*` | ACE-alone 1940–2064 with CO2 held vs transient; coupled runs; 1pct and abrupt runs | W/co2.html | CO2 input carries 25% of the 1990–2009 trend; TOA +7–8 per ln CO2 vs 4.5 (11-29 23:29); TCR 2.34 vs 2.33; F4x 30.3; λ −3.49 (11-29 22:29, 11-30 04:08) | GPU, tens of node-h | GPU |
| CS4 | +4K scorecard vs E3SM +4K, regional p4k, finite-difference feedback | arXiv 2510.02415, 2602.11313; `sec-plus4k.md`; plan-1207 | `scripts/lit1206/plus4k_score.py`; `x1207b/p4k_regions.py`; `x1207c/*` | CS1 runs | deleted | Land 0.87 vs 1.38 K/K; precipitation 2.46 vs 3.69 %/K; FLUT 2.16 vs 2.46 (12-06 23:xx); J_FLDS 0.35 × E3SM (12-07 13:53) | CPU | CHEAP given CS1 |
| CS5 | Gradient of land T2m with respect to CO2 and SST (LIT-1206 #6) | arXiv 2609.12528 | `scripts/lit1206/grad_co2_sst.py` | 72 runs of 14 days | deleted | +0.405 K per 100 ppm at days 8–14; 0.295 K per K of SST (12-06 21:45) | GPU ~0.5 node-h | GPU |
| CS6 | Volcanic response: refs_2, H4-SWPATH (AMIP), H4-VOLC-COUPLED | Golaz §4; Lin §4.6; PREREG-H4-* | `scripts/paper_compare/refs_2_volcanic.py`; `scripts/h4/*`; `scripts/fixes/volc/*` | R3; AMIP; coupled | W/refs/refs_2 | AMIP Pinatubo SW +0.92 to +1.10 vs +1.05; coupled SST +0.011, closing 8% of the deficit (12-07 04:00, 13:51) | refs_2 CPU; H4 GPU | refs_2 CHEAP; H4 GPU |
| CS7 | Hydrological sensitivity dP/dT | Lin; Clark | `scripts/rollouts_deep/a5_energy.py` | R2 | W/rollouts_cand/s5_* | *pre-rc3*: 1.33 vs 1.66 %/K (11-29 12:39) | CPU | CHEAP |
| CS8 | SSP3-7.0 CO2 and fixed-1990 CO2 counterfactuals | manuscript G03/G04 | proposed, not run | | | | GPU 2–15 node-h | GPU, optional |

### 1.10 AIMIP / AMIP-style
| # | Analysis | Paper / note | Scripts | Inputs | Output | Headline (LOG) | Cost | Class |
|---|---|---|---|---|---|---|---|---|
| AM1 | AIMIP consistency | arXiv 2611.38495; `notes/aimip-consistency/*` (prereg sha d7ff835d) | `scripts/aimip/{reduce,reduce2,analyze,calib_d8}.py` | AMIP-style ACE runs (`clk-alone-B4e3-1940-{tr,co2f}`, reroute AMIP, h4 swgap); E3SM amip_0101; piClim-histGHG | manuscript v36 `sec:aimip` | T2/T6 trend ratio 1.02 [0.99, 1.06]; R_fast 3.1; with CO2 held, 0.60 of the land trend remains (12-08 07:14–07:30) | CPU 0.25 node-h, plus GPU for the AMIP runs | GPU first, then CHEAP |
| AM2 | ACE forced with E3SM AMIP boundary conditions, 1940–2014 | Xie Table 3, Figs 5–7; manuscript G10 | proposed; `notes/manuscript-part4/figures/aimip_*.png` (origin not traced) | v3.LR.amip_0101 SST and ice | | | GPU < 1 node-h | GPU; recommended for N |
| AM3 | Walter Hannah-style diagnostics: Wheeler–Kiladis, MJO, gross moist stability, QBO | Xie Figs 11–15 | `scripts/wh_diags/*` | W9 runs with daily output; E3SM; IMERG, GPCP | W/process.html | MJO power 71–83% of E3SM; no QBO (12-04 14:44) | CPU, but needs daily GPU runs | GPU |
| AM4 | W9: MJO, atmospheric rivers, BSISO | PREREG-DEEP W9 | `scripts/deep_w9/*` | S2S runs | W/deep/deep_w9-* | RMM skill 26 days, equal to E3SM; MJO 0.77 × E3SM (12-01 01:45) | GPU | GPU |

### 1.11 E3SM-diags-style climatology
| # | Analysis | Scripts | Inputs | Output | Cost | Class |
|---|---|---|---|---|---|---|
| ED1 | e3sm_diags pipeline (paper: Xie/Golaz package) | `scripts/e3sm_diags/{make_climo,make_ts,run_diags,run.sbatch}` (`--www`) | rollouts; 0101; obs | W/e3sm_diags/ has no release run | CPU, 32 cores, ≤4 h | CHEAP |
| ED2 | MPAS-Analysis-style ocean pages (Golaz Fig 24) | `scripts/mpas_analysis/*` | rollouts; 0101 zppy; WOA18, AVISO, SSM/I | W/mpas_analysis/ has no release run | CPU | CHEAP |
| ED3 | Bias maps, Taylor/portrait plots against the LE noise floor, sea-ice seasonal cycle (Duncan; manuscript M01/M05/M06) | duncan v2; wu2 fig02; clark s2 | R3 | W/candidates_s2d/papers/duncan/* | CPU | CHEAP. *pre-rc3*: SST RMSE vs E3SM 0.23 K; precipitation 0.21 (11-29 01:36) |
| ED4 | Explorer | `scripts/explorer/build_explorer.py` | monthly rollouts | W/explorer/ | CPU, 8 cores | CHEAP |

### 1.12 Other
| # | Analysis | Notes |
|---|---|---|
| O1 | Cost and throughput benchmark: `scripts/manuscript_part4/{bench_*,cost_table}.py` | *pre-rc3*: 421–476 SYPD per GPU; 0.016 kWh per simulated year (11-29 14:59). The earlier 4150 was a bug. Redo on N (torch 2.14), ~1 GPU node-h |
| O2 | Stability audit C1–C6: `rollouts_deep/a7_stability.py` | CHEAP and mandatory |
| O3 | Rollout drift and jumps: `scripts/rollouts/{drift,monthly}.py`, `scripts/rollout_jumps` | CHEAP |
| O4 | Notes with no analysis of their own | lit-1205 (42 papers; P2, P4, P5, P7 not run or not found); LIT-1206 (60 papers; idea 2 skipped); Fable GPU G1–G5 (results not found); Shi 2026 (arXiv 2612.09865; the 2×2 matrix was not run); `notes/manuscript-part4/analysis_plan.tsv` (56 rows, the closest existing catalog) |

---

## 2. Reference values: source, verification, inconsistencies

The coordinator asked that reference values be double-checked rather than reused.
- I checked them against `O/notes/papers/*.md` and the LOG, not against the PDFs.
- The paper notes tag each number as `[paper]`, `[fig≈]` (read off a figure) or `[ours]` (computed by the campaign).

| ID | Reference value used | Source | Verified in the old campaign? | Later correction or inconsistency |
|---|---|---|---|---|
| R1 | NH annual-minimum extent trend 1979–2024: E3SM 0101 −23.2 and LE −22.9 %/dec | ours: `a5_seaice.py`, trends of monthly extremes, LE ice = 1−LANDFRAC−OCNFRAC | RESULTS §5 lists the Golaz values alongside, without comment | **Inconsistent with Golaz Fig 15 / p. 23:** E3SMv3 5-member mean −15.2, obs −11.0 (daily extremes, CDR v5). Our NSIDC monthly value is −13.2. Use one estimator for everything. Golaz's text and figure colours also disagree for NH max (−2.7 vs −2.9) |
| R2 | LE September trend 1979–2014 | ENS25 T3: −0.96; manuscript plan T05: −1.07 (also refs_5 −1.35 for 1990–09; gap analysis −1.08 for 1979–2024) | No | Two LE values for the same window (−0.96 vs −1.07). Fix the mask and estimator |
| R3 | E3SM 0101 net TOA, 1985–2014 | refs_4: 0.29 and "paper +0.38"; gap analysis: 0.35 | No | **Inconsistent:** 0.29 vs 0.35. "+0.38" cannot be traced to the Xie note, and Xie is AMIP. Golaz has only a derived +0.37 for 2001–2014 (Figs 19–20). The LE value 0.32 [0.26, 0.40] is ours. Recompute both from the same FSNTOA−FLUT |
| R4 | AMOC: coarse 22.6 Sv; native 9.7 Sv | native `mocTimeSeries` | **Yes:** 9.7 matches Golaz Fig 5b and Lin Fig 4 (~9–10 Sv; RAPID 17) | Coarse vs native anomaly correlation is only 0.05, so quote only same-definition ratios. Pscratch-0301 coarse was 36 Sv and excluded: check CFS 0301 |
| R5 | Niño3.4 s.d.: LE 1.29 (member range 1.09–1.47); 0101 1.30 | `[ours]` | Computed | Lin says only "overestimated" (Fig 22c shows ~1.3–1.7, a different metric). Golaz gives no number |
| R6 | E3SM strong El Niño events: 6.3 per century (threshold 2.60 K) | Wu method, one 40-yr member | Ported from the Zenodo code | Weak evidence: P(0 events) ≈ 0.08 |
| R7 | E3SM damping 1.934 per K of SST; band 1.8–2.2 | `runs/plus4k`, from the v3b02 F2010 dev run (LOG 11-25 09:30) | Recomputed | **Development run, not v3.LR.** Per K of surface temperature it is 1.76; other dev pairs give 1.89–2.07. Report both normalisations |
| R8 | +4K: land 1.38 K/K, precipitation 3.69 %/K, FLUT 2.46 | same dev runs (3 pairs give land 1.34–1.39) | Yes | Same caveat as R7 |
| R9 | GHG ERF 2.06–2.15 W m⁻², land +0.29–0.36 K | piClim-histGHG (LOG 11-25 10:00) | 1 member checked | There is no pure-CO2 E3SM run, so "E3SM ≈ 0 at day 1" for L6 is inferred. The "E3SM 4.5 W m⁻² per ln CO2" in CS3 has no traced source: verify |
| R10 | TCR 2.33, ECS 3.90, F2x 3.15 | Golaz p. 19, Fig 10 `[paper]` | From the paper | The emulator's F4x of 30.3 (Gregory) vs 13.45 (ClimateBench ERF) differ by 2× because of the estimators. Do not quote them together without saying so |
| R11 | OHC from Golaz Fig 14 `[fig≈]`; our same-definition ratios | | Same definition | The coarse definition exceeds native by 31%. The "1.26×" figure was later restated per layer as 0.96 / 1.00 / 1.19 |
| R12 | Arctic amplification: LE 3.26, ERA5 ≈ 4.7 | ours vs Lin Fig 12a (2.8–4.8) | Consistent | — |
| R13 | E3SM S2D May Niño ACC: 0.820 at leads 4–9; L6 0.81 / 0.804 | our scorer on S2S2D | Crosschecked with ESP-Lab to 0.001 | Several lead windows are quoted; use one. The gap depends on the 1982–83 and 1991–93 starts. The HadISST deviation (11-28 23:55) changed the obs source |
| R14 | SMYLE strong-event share 46.5 / 41.9% | Mao et al. `[paper]` | From the paper | Compare against the perfect-model null of 32%, not raw |
| R15 | E3SM SAM DJF trend +1.58 hPa/dec | ours | No | The emulator has no ozone forcing, so this is not a skill measure |
| R16 | E3SM TC count 22.7 per yr (1985–2006) | ours | No | An earlier ratio of 1.40× used a different window and member; X1 gives 1.25× |
| R17 | T1/T2 tiers | ENS25 | — | The tiers change in N (section 0.3) |
| R18 | LE TOA envelope ±1 W m⁻² | Lin p. 7 `[paper]` | — | Context only; not a pass/fail band |
| R19 | Variability "0.62 of LE" | ours | **Corrected 12-06 21:10:** ~60% of it was forced curvature; the corrected value is 0.78 | Use the corrected method |
| R20 | "+25%" recharge-oscillator noise | ours | **Corrected** by LIT-1206 #8: F1 1.19, BJ 0.70 | — |
| R21 | P6 response amplitude 0.4 | ours | Probably an artefact of the step test (night review) | Do not quote it as a deficit |
| R22 | refhier affinity +0.32 / +0.52 | ours | **Corrected** by Fable #1: artefact | — |
| R23 | 4150 SYPD per GPU | cost_table | **Corrected:** 10× too high | — |
| R24 | Uptake efficiency 1.47 | ours | **Corrected** in the 12-08 audit: that was RR1; the release is 1.07 | — |
| R25 | `e3sm_refs.npz` AOD keys | ours | Found to be wrong | Do not reuse them |

**Checks to run once in N:**
- (a) Recompute every E3SM and LE reference from the raw CFS files with the same scorer, mask, window, detrending and estimator as the emulator.
- (b) Keep a `refs.tsv` recording value, file, window, estimator and date.
- (c) Rerun rc3 through the N scorers rather than quoting old numbers. The old numbers mix rc2 and rc3 forms, ensemble sizes and windows.

---

## 3. Old dashboard: structure, build and deploy (for cloning)

### 3.1 Location and access
- URL: https://portal.nersc.gov/cfs/m5451/mahf708/hist-v2026.10/, served from W.
- W has 116 entries and 47 top-level PNGs.
- Basic auth existed briefly on 11-18 and was removed. The `.htaccess` was moved to `/global/cfs/cdirs/m5451/mahf708/htaccess-hist-v2026.10.disabled`. dashboard.py never writes `.htaccess`.
- **The page is public.**
  - No paths, user names, node names, tokens or email addresses may appear.
  - `_scrub`, `_scrub_published` and the scrubbing in `dash_deep/build.py` enforce this.

### 3.2 `O/sbatch/dashboard.py` (875 lines, standard library only)
1. `build()` writes `<out>/data.json` atomically (`.tmp` then `os.replace`; NaN becomes null).
   - **Inputs:**
     - `sbatch/run_ids.tsv` and `configs/<dir>.yaml`.
     - `runs/<dir>/{gates_by_epoch,ens_by_epoch}.tsv` (from `scripts/gates_to_wandb.py`).
     - `runs/<dir>/job/{steps.log,JOBID,DRIVERS}` and the EMA checkpoint names.
     - `squeue --me` and the gate-queue log.
     - `runs/dashboard/score.*` (from `scripts/campaign_score.py`).
     - `wu_ens.json` and `rollouts/{drift,monthly}.json`.
     - The posttrain table.
     - Caches `.val_cache.json` and `.probe_cache_bias.json`.
   - **Keys:** updated, reservation, jobs, backlog, decisions, runs, scores, score_diag, proposed, wu_ens, tag2handle, readable, rollouts, posttrain, trend_toa, probe_rule.
2. Hooks, each in its own try/except:
   - `scripts/candidate/build_candidate.py`.
   - `scripts/finetunes/build_finetunes.py`.
   - `scripts/s2d_cand/dash_hook.py`, which writes candidates_s2d/.
   - `scripts/dash_deep/build.py publish()`.
     - It writes deep, s2d_e3sm, co2, co2fix, fixes, co2fix_eval and status .json, plus the deep/, co2/ and fixes/ figures.
     - Hand-written summaries carry an "as of" time; a newer source file is flagged on the page.
3. Copies every file in `O/sbatch/dashboard/` verbatim: the HTML pages, common.js/css, status.js and the embedded PNGs. **Never keep backups in that directory; backups go to `O/.shots/`.**
4. Copies `runs/dashboard/{s2d,refs,rollouts_cand,s2d_gallery}/*` when the source is newer.
5. Writes `pages.json`, listing every `*.html` and `*roll*/index.html`, so the nav can show pages it does not know about.
6. Runs `_scrub_published()` and sets permissions: directories 2775, files 664.

### 3.3 Sub-sites written directly into W
- `explorer/`: `scripts/explorer/build_explorer.py --out W/explorer`, run as an 8-CPU shared job.
- `e3sm_diags/`: `scripts/e3sm_diags/run_diags.py --www W`. `publish()` copies the results without the prov/ directory and scrubs paths; it also writes the index.
- `mpas_analysis/`: `build_pages.py --web W`.
- `compare/`: `build_compare.py --web W`, which writes compare/index.json.
- `wu/` and `wu2/`: written from dashboard.py.
- The S2D gallery is a separate site, `/global/cfs/cdirs/m5451/www/mahf708/s2d-gallery`, deployed by `scripts/s2d_gallery/deploy.sh`.

### 3.4 Pages and front end
- **Navigation** (`common.js W.nav`):
  - **Row 1** links sections of index.html: Release, Corrections, Verdict, Leaks, Variability, Predictability, Forcing, By epoch, Wu et al. metrics, Run diagnostics, Queue.
  - **Row 2** lists the pages: release, deep, s2d_e3sm, s2d_gallery, co2, co2fix, co2fix_candidate, co2fix_array, co2fix_stage0, co2fix_retrain, fixes, tendency_oceans, slowvar, ensemble, process, enso_paper, candidate, candidates_s2d, rollouts_cand, finetunes, criteria, rollouts, s2d, references, explorer, e3sm_diags/index, mpas_analysis/index, compare, experiments, code, e3smv3_checks, refhier, evalguide, litcompare.
  - Row 2 also links W&B. N does not use W&B, so drop that link.
- **Data loading:** `W.load()` fetches data.json. `W.C` holds the criteria constants: l6 0.1, damping 1.8–2.2, trend 0.086, OHU 0.75–1.25, SST bias 1, T2m bias 2. Plotly 2.35.2 comes from jsdelivr.
- **Page JSON:**
  - candidates_s2d/*.json, s2d/{s2d,extra*}.json, compare/index.json.
  - refs/index.json (references.html: a list of `{png,title,caption}`).
  - deep, co2, co2fix, fixes, finetunes, candidate and s2d_e3sm .json.
  - co2fix_eval.js and status.json.
- **Static pages with embedded PNGs:** e3smv3_checks, enso_paper, evalguide, litcompare, ensemble (`scripts/ens_extremes/make_page.py`), refhier (`scripts/refhier/make_page.py`), process (`scripts/wh_diags/make_page.py`), slowvar, tendency_oceans, criteria, experiments, code, release.

### 3.5 Schedule and rules
- **Hourly monitor** (`O/sbatch/monitor.sh`, scrontab at :07, QOS cron, account e3sm). It ran these steps in order:
  1. gates_to_wandb.
  2. monitor_status.
  3. Dead-run guard.
  4. campaign_score.
  5. wu_ens (`--max-new 4`; it was prone to running out of memory).
  6. rollouts/drift.
  7. Explorer, e3sm_diags and mpas_analysis as CPU jobs, one at a time, tracked by `.build-job` markers.
  8. build_compare.
  9. `timeout 300 python3 sbatch/dashboard.py --out W`.
- The monitor was disabled on 12-09 06:07 with `scancel --cron`. The backup is `O/sbatch/scrontab-backup-20261209.txt`.
- **Rules:**
  - Deploy by hand with `timeout 300 python3 sbatch/dashboard.py --out <www>`.
  - **Never deploy between :08 and :25 past the hour**, while the monitor rebuilds.
  - Replace files atomically: copy, edit, `py_compile`, then `mv`.
  - Heavy builds run on CPU compute nodes.
  - Use neutral job names (`j$(openssl rand -hex 3)`).
  - Clear `SLURM_*` variables inside cron jobs.

### 3.6 Clone checklist
1. Create a new www directory, e.g. `/global/cfs/cdirs/m5451/www/mahf708/<new-name>`, with mode 2775.
2. Copy `dashboard.py` and `sbatch/dashboard/*` into N, then:
   - Change `EXP`/`R` and the `--out` default.
   - Remove the reservation block (`_CAP_histaigs`).
   - Point the run registry at N's `pool/` task and claim files instead of run_ids.tsv, bundles and the gate queue.
   - Drop the W&B link and the CO2-fix, finetunes and candidate hooks.
3. Keep `_finite`, `_scrub`, the atomic writes, `pages.json` and the try/except hooks.
4. Edit `W.nav` and `W.C` in common.js, and rename the titles and banners.
5. **Change the hard-coded `WEB=`/`WWW=` paths** in `scripts/{explorer,e3sm_diags,mpas_analysis,compare}` and in the s2d-gallery `deploy.sh`. Otherwise they overwrite the old site.
6. Decide on auth (the old `.htaccess` used an apr1 hash kept outside www).
7. Optionally add a new scrontab monitor. This needs the user's OK. Apply the same no-deploy window after its cron minute.

---

## 4. Suggested order for N
1. Define R1–R5 with these extra streams:
   - monthly 3-D ocean u/v/T, the ENSO index and maps;
   - an atmosphere-rich `-po` stream on 4 R3 members;
   - daily and 6-hourly output for the X1 window.
2. Run R1–R5 for the retrained pair and for rc3 from `release-staging/public-rc3`.
3. Run the CHEAP analyses in three passes:
   1. FT1, EB2, SI1/SI3, OC2, EN1, S2, S3.
   2. V2/V3 (re-tiered), FT10/FT11, X2/X3, EN3/EN4, FT5, FT4/FT7.
   3. ED1/ED3, S8.
4. Run the small GPU probes on the new ACE: CS1, CS2, CS5, and AM2.
5. Optional dedicated GPU work: OC1 (unless R2/R4 carry 3-D output), X1, the 20-member S4 set, S5, CS3, SI4, OC4, AM1, EB6.
