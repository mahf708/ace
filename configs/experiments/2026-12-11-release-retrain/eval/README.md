# eval/: release-criteria evaluation for the retrain campaign

Port of the old campaign's criteria pipeline (map: `notes/EVAL-INVENTORY.md` sections 1, 2, 4, 5). Generators write
configs, `make_task.py` wraps them into one pool task for review, the scorers read `eval/runs/` and write
`eval/results/`. Nothing here queues work: a task goes to the pools only when someone moves it into `pool/tasks/`.

Run everything with the campaign venv, isolated: `$REPO/.venv/bin/python -I eval/<script>.py ...`
(`check_configs.py` also needs `PYTHONPATH=$REPO`). REPO is three levels above this campaign dir.

## Names

| thing | name | example |
|---|---|---|
| SYSTEM (atm x ocean x inference settings) | `rc3`, `a<seed>e<epoch>-o<seed>e<epoch>`, `a<s>e<E>-onr<s>e<E>` (ramp-off control ocean), `arc3`/`orc3` for either half, optional `-v<variant>` | `a1e10-o2e50`, `a1e10-onr2e50`, `a3e8-orc3`, `rc3-vnoramp` |
| checkpoints | `runs/atm-s<s>/training_checkpoints/ema_ckpt_00EE.tar`, `runs/ocn-s<s>/...`, `runs/ocn-noramp-s<s>/...`; rc3 = `torchcmp/rc3/checkpoints/{atmosphere,ocean}.tar` | |
| inference settings | default = rc3 as shipped (`torchcmp/rc3/configs/evaluator.yaml`: ramp [2, 8] ON via ocean_stepper_override, no 277 K guard, noise_scale 1.0, OHC additive_profile e-fold 250 m, hfds offset 0). Variants in `common.VARIANTS`: `noramp`, `g277` | |
| criteria run | `ens-<SYSTEM>-<start>-m<k>` (start 1990, 1950, 2040, 0201) | `ens-rc3-1990-m3` |
| gate runs | `gate-a<tok>-alone-10y`, `sstprobe-a<tok>-{p0,p1,m1}`, `l6-a<tok>-co2x{1.0,1.2}`, `gate-o<tok>-alone-10y-r`, `cpl-<SYSTEM>-10y` | `sstprobe-a1e10-p1` |

Configs: `eval/configs/<name>.yaml`; runs: `eval/runs/<name>/`; results: `eval/results/`; tasks for review:
`eval/pending-tasks/`; frozen code: `eval/code/<commit>/`; task logs and lists: `eval/logs/tasks/`.

## 1. Criteria ensembles: `make_ens.py`

    python -I eval/make_ens.py rc3                      # tier 2: 1990 x8 (40 yr), 1950 x8 (40 yr), 2040 x8 (24 yr), 0201 x4 (40 yr)
    python -I eval/make_ens.py a1e10-o2e50 --tier 1     # 1990 x4
    python -I eval/make_ens.py a1e10-o2e50 --starts 2040 --members 8

Starts, member counts, seeds and periods come from `eval/selection.yaml` (a copy of the old `configs/selection.yaml`):
member k of a start runs with seed `seed0 + k - 1` (101, 201, 301, 401), one member per run, exactly as the old
`ens-<tag>-e<E>-<start>-<ocean>-m<k>` configs. A generated config differs from the old rc3 criteria config
(`O/configs/ens-Scft-B4-e3-1990-S-m1.yaml`) only in: checkpoint paths, the member data path
(`/pscratch/sd/m/mahf708/e3sm-members/<case>/run`), the ramp + `noise_scale` (rc3 as shipped; the old criteria runs
had no ramp), and monthly output (below). Entry point `fme.coupled.evaluator` (see "Differences").

## 2. Screening gates: `make_gates.py`

    python -I eval/make_gates.py atm 1e10 3e10          # per atm epoch: alone 10 yr, +-1 K probes (2 yr), CO2 L6 (10 d)
    python -I eval/make_gates.py atm rc3                # the same for the release atmosphere (reference)
    python -I eval/make_gates.py ocn 2e50 nr2e50 rc3    # per ocean epoch: ocean alone 10 yr
    python -I eval/make_gates.py cpl a1e10-o2e50        # coupled 10-yr screen with the candidate ocean

Gate designs are the old ones (`make_gates.py` docstring): alone = `fme.ace.evaluator` 14600 steps from 0101
1990-01-06 with E3SM SST/ice held; probes = same, 2920 steps, seed 950, SST +0/+1/-1 K; L6 = 40 steps from
1985-07-01, seed 1, CO2 x1.0/x1.2; ocean alone = 730 steps with E3SM 5-day fluxes; coupled = 730 steps, seed 101.
Ocean alone runs with `stepper_override` = the release ocean settings (`common.ocean_stepper_override`: ramp [2, 8]
ON, no guard, noise 1.0), as every coupled run; run name `gate-o<tok>-alone-10y-r`. The first ocean gates (12-12,
`gate-o<tok>-alone-10y`, `results/gates-o<tok>.json`, field `inference_settings`) had no override: each checkpoint ran
its training corrector, so orc3 (Se50) and ocn-noramp-s* ran WITHOUT the ramp. Re-run: `pending-tasks/57-ocn-gates-ramp-rerun.sh`.

## 3. Pool task: `make_task.py`

    python -I eval/make_task.py 30 rc3-tier2 eval/configs/ens-rc3-*.yaml --nodes 7
    # review eval/pending-tasks/30-rc3-tier2.sh, then:  mv eval/pending-tasks/30-rc3-tier2.sh pool/tasks/

One task = a list of configs; `#POOL nodes=N` (default ceil(n/4), at most 8) and `#POOL backfill=yes`. The task
freezes `git archive <commit> fme` once per commit into `eval/code/<commit>/`, then runs `node-eval.sh` on each node
(one `srun` task per node), which starts one worker per GPU; workers take configs in list order and claim each with
an atomic `mkdir <run>/.claim`. Per run: `DONE` (exit 0), `launch.log` ending in `REAL_EXIT=<rc>`, `job.yaml`,
`timing.txt`. Re-running a task skips runs with `DONE`, clears claims left by dead pool jobs, and restarts
unfinished runs from the beginning (fme inference does not resume mid-run): keep a task's longest run well inside a
pool's walltime (a 40-yr member is ~3 h). The task exits 1 if any config is unfinished (it stays in `pool/done/`
with rc=1; re-run with `rm pool/done/<task>; rm -r pool/claims/<task>` after fixing the cause).
The eval code and the configs must be committed (`--allow-dirty` to skip the check; tests only).

## 4. Scoring: `gates.py`, `score.py`

    python -I eval/gates.py atm 1e10          # -> eval/results/gates-a1e10.json
    python -I eval/gates.py ocn 2e50          # -> eval/results/gates-o2e50-r.json   (--legacy: the 12-12 runs, gates-o2e50.json)
    python -I eval/gates.py cpl a1e10-o2e50   # -> eval/results/gates-cpl-a1e10-o2e50.json
    python -I eval/score.py [SYSTEM ...]      # -> eval/results/<SYSTEM>.{json,md}, eval/results/score.{md,tsv}
    python -I eval/score.py --known-answer    # re-score the old rc3 criteria runs (CFS copy, read-only) with this port

Coupled screen `screen` = EVAL-PLAN stage C (`gates.stage_c`): complete (REAL_EXIT=0, all years, finite), (iv)
max |annual SST bias| <= 1 K and |T2m bias| <= 2 K, no collapse month, no spurious open-ocean ice (> 0.10 Mkm2), SST
RMSE <= rc3's + 0.05 K; missing data -> INCOMPLETE. Also reported: Nino3.4 SD ratio (detrended) and OHU by depth band
(10 yr: noisy, >2000 m ratio meaningless). The old tier-1 rule (|last-year SST bias| <= 0.5, |G3| <= 5) is `screen_old_tier1`.

Run the first `score.py` pass on a compute node (one netCDF pass per run, cached in `<run>/selection_reduce.npz`).
Criteria (i)-(iv), the score and the completeness rule are those of the old `scripts/campaign_score.py` docstring,
unchanged (`score.py` docstring). (iii) takes L6 and damping from the system's atmosphere gates
(`gates.atm(<atm token>)`). Extra columns, not criteria: OHU ratio by depth band (0-700 / 700-2000 / >2000 m,
straddling levels split by thickness), spurious open-ocean ice (members whose monthly area of ice >= 0.15 in cells
E3SM 0101 never ices exceeds 0.10 Mkm2, `ref/never_icy_0101.nc`), and the most collapse months in any member.
`tools/dashboard.py` shows every `eval/results/*.json`.

## 5. S2D hindcasts: `s2d/`

Port of the old campaign's seasonal-to-decadal hindcast evaluation (map: `notes/EVAL-INVENTORY.md` section 3).

    python -I eval/s2d/make_s2d.py rc3                                  # 78 variant-A starts -> s2d/configs/rc3/<YYYYMM>.yaml
    python -I eval/s2d/make_s2d.py a1e10-o2e50 --set oos0051,oos0151,oos0251   # W1 never-trained members (44-45 starts each)
    python -I eval/make_task.py 50 s2d-rc3 eval/s2d/configs/rc3/*.yaml           # 8 nodes, one start per GPU
    python -I eval/s2d/score_s2d.py rc3                                 # CPU node -> eval/results/s2d-rc3.{json,md}
    python -I eval/s2d/score_s2d.py --known-answer                      # re-score the surviving old rc3 sets

- **Design (old protocol, unchanged):** variant A = E3SM's FOSIRL S2D initial states (10 members as the 10 samples of
  one IC file; 201105 has 7), starts 1 May and 1 Nov 1980-2018, 24 months = 146 coupled steps, seed 101,
  `n_ensemble_per_ic: 1`, all members of a start in one `fme.coupled.inference` process (`node-eval.sh` picks that entry
  point for configs with `forcing_loader:`). Forcing: 0101 eam.h0 (`/pscratch/sd/m/mahf708/e3sm-members`) + landfrac5d;
  Nov starts use the -1 day shifted landfrac5d. Monthly-mean outputs = the old A-set list (Tat2m, TS, precipitation,
  TAUX/TAUY, ..., ocean sst, ice, temperatureCoarsened_0..18; ~3.4 GB per start). oos<m> = the old W1 variant P (the
  member's own tape state, its own eam.h0 as forcing).
- **Inference settings:** the system's (`common.coupled_checkpoint_block`): rc3 as shipped (ramp [2, 8] ON, no guard,
  noise 1.0, e-fold 250 m, `force_positive_names: [iceVolumeTotal]`). The old rc3 S2D set `A-B4e3-S` ran without the
  ramp and with salinity in `force_positive_names` (code 0ed963e9d); `A-B4e3-S-r28det` = ramp + deterministic kernels.
- **Inputs:** ICs/forcing restored from HPSS (`restore/old-runs/s2d/ic`, `restore/restore_s2d_ic.sbatch`); the A ocean
  ICs are symlinks to the old `runs/s2d/ic/full/<ym>/ocean_ic.nc`, restored 12-12 into `restore/old-runs/s2d/ic/full/`
  (`hsi get - : r3-033-s2d/data_001.tar | tar -x --wildcards 's2d/ic/full/*/ocean_ic.nc'`, md5 = manifest, 78/78);
  `make_s2d.remap` follows them. E3SM baseline (`hindcast_e3sm*.nc`, `obs*.nc`, `uninit_e3sm*.nc`), W4
  `obs_products.nc` (ERSST/OISST/EN4) and the 0101 Nino3.4 truth are copies in `ref/s2d-baseline/data/` (from CFS
  `hist-v2026.10/runs/s2d/e3sm_baseline/data`, `deep/w4-verification/data`, `O/scripts/s2d/out/truth_indices.npz`);
  the assembled old sets in `ref/s2d-baseline/old-sets/` (`A-B4e3-S` from CFS, `A-B4e3-S-r28det` from HPSS r3-025-s2d,
  md5 checked); the old tables in `ref/s2d-baseline/tables/` (committed).
- **Scoring (`score_s2d.py`):** `assemble.py` / `assemble_extra.py` (indices per start x lead x member, 2-degree maps)
  -> `compute_skill.py` / `compute_skill_extra.py` (lead-dependent drift removal, ACC/RMSE/spread by lead and window,
  HadISST/ERA5/GPCP/NSIDC/FOSIRL) -> `collapse_scan.py` (G4) -> `s2d_gates.py` (G1 vs the reference set, G2, G5; the
  old `s2d_extra.py`) -> `scorecard.py` (the r28 release scorecard: W4 CV drift-corrected ACC for Nino3.4 / PDO / IOD /
  GMT / LMT / sea-ice extent / SPG SST / T300, paired block bootstrap, spread, shock). G1 reference: `rc3` once its set
  is scored, else `old:A-B4e3-S`. G3 (free-run ENSO) is not a hindcast quantity: reported from `results/<system>.json`.
  Intermediate files in `s2d/skill/<set>/`. `--partial` scores an incomplete set (smoke tests).
- **Known answer (12-12):** `results/s2d-known-answer.txt`, `results/s2d-old-*.{json,md}`. The port reproduces the old
  tables exactly (`skill_indices` / `skill_extra` of A-B4e3-S: same rows, max |diff| 0) and the headline numbers: May
  Nino3.4 ACC L4-9 0.749 (rc3 no ramp; in-sample and W4 CV), 0.739 (rc3 + ramp, W4 CV), E3SM 0.820 (in-sample) / 0.818
  (W4 CV); G2 0.973 (May 0.857, Nov 1.089; per-member 0.690); the r28 scorecard rows and paired CIs (e.g. Rd-R
  -0.009 [-0.063, +0.020]). `assemble*.py` on the surviving raw CFS outputs of starts 199005 and 198011 gives the old
  `hindcast_emu*.nc` indices bit for bit (2-degree maps to float32 storage precision). The G1 reference of the old
  campaign (E66S06e9-S) does not survive, so G1 differences against it cannot be re-derived.
- **Smoke (12-12, gpu_debug job 63088285, e3sm_g):** rc3, starts 199005 + 198011, 20 coupled steps (3 months), through
  `make_task.py` + `smoketest/pool-emulator.sbatch` (`s2d/smoke/`), both rc=0 in 662 s; then
  `score_s2d.py smoke-rc3 --runs-dir eval/s2d/smoke/runs/rc3 --partial` (`s2d/smoke/results/`): lead 1-3 Nino3.4
  ensemble means within 0.04 K of the old rc3 set for the same starts.
- **Cost (measured in the smoke):** 27.6 s per coupled step-window (10 members, 2 runs on one node), ~110 s start-up:
  ~70 GPU-min per 24-month start (old campaign: 69), ~90 GPU-h = ~23 node-h per 78-start set (3 rounds on 8 nodes,
  ~3.5 h wall); W1 oos (134 starts) ~155 GPU-h. Output ~3.4 GB per start (~270 GB per set). Scoring: one CPU node
  (assemble reads every start's monthly files), then ~5 min.

### 5b. Held-out members (W1 / OOS): `s2d/score_oos.py`

    python -I eval/s2d/score_s2d.py rc3-oos            # = score_oos.py rc3: assemble rc3-oos{0051,0151,0251}, score
    python -I eval/s2d/score_oos.py rc3 [--ref old:B4e3-S] [--skip-assemble]   # -> results/s2d-rc3-oos.{json,md}
    python -I eval/s2d/score_oos.py --known-answer     # old W1 sets re-scored -> results/s2d-oos-known-answer.txt

- **Design (port of `O/scripts/deep_w1/score.py`, W1 11-30, prereg `O/notes/PREREG-DEEP-20261130.md` W1):** the oos
  sets start variant-P hindcasts from the never-trained members 0051/0151/0251, so truth is each member's OWN E3SM
  trajectory (`O/scripts/deep_w1/prep.py truth`), not HadISST / the FOSIRL baseline; `score_s2d.py`'s variant-A path
  (78 E3SM inits) does not apply and `score_s2d.py <sys>-oos` dispatches here. Assembly per start (leads from
  `valid_time`, count checks of `assemble_seasons.py`): nino34, sst6060, spg, gmt, lmt, sia_nh, t300. Scores per index
  and start month (May/Nov): ensemble-mean ACC_cv (leave-one-start-out climatology), bias, RMSE_cv, SSR_cv, fair CRPSS_cv,
  persistence ACC_cv per lead; window ACC_cv L1-3 / 4-9 / 13-24 with start-resampling bootstrap CIs (5000, seed
  20261130); POOLED = members' cv anomalies concatenated, stratified bootstrap; paired diff vs the matched in-sample
  (0101) variant-P set on the same start years; W1 criterion: pooled May Nino3.4 L4-9 >= 0.94 - 0.10 and CI not
  entirely below 0.80. Bootstrap vectorised (same RNG draws in the same order as the old loop).
- **Port additions:** paired diff vs a reference held-out system on identical starts (`--ref`, default `old:B4e3-S` =
  the old W1 sets P<m>-B4e3-S, rc3 networks without the ramp; separate RNG so the old block is unaffected); the matched
  in-sample set for a new system is the OLD `P-B4e3-S` (no 0101 variant-P set of the new system exists).
- **Inputs:** `ref/s2d-baseline/w1/{truth,assembled,scores}` = copies of CFS `hist-v2026.10/runs/deep/w1-generalisation`
  (md5 `w1/MD5SUMS`; gitignored); old summary committed as `ref/s2d-baseline/tables/w1-summary.txt`. The old raw W1
  ocean outputs are gone (only atmosphere files survive on CFS), so assembly is checked against the old sets by values
  only (lead 1-3 means of 198005/198111 of rc3-oos0051 within ~0.1 K of old B4e3-S). Not ported: the 12-07 OOS-S2D
  tendency-ocean design (`O/scripts/p1207/oos*`, one member per start year, moving-block bootstrap): its runs and
  scores do not survive.
- **Known answer (12-12):** the old W1 `summary.txt` reproduced line for line (30/30), max |diff| over every window
  ACC_cv / CI bound / paired diff in the old `score.json` 1e-15: B4e3-S pooled May Nino3.4 L4-9 0.853 [0.795, 0.896],
  per member 0.81 / 0.87 / 0.88, in-sample 0.94 (HELD); J 0.804 [0.739, 0.857] (FALSIFIED).
- **rc3 (12-12, `results/s2d-rc3-oos.md`):** starts 45/45/44 (May 36/36/35, Nov 9 each; scored May n 36/33/29 = old).
  Pooled May Nino3.4 L4-9 0.865 [0.816, 0.903] (W1 criterion passes), per member 0.83 / 0.88 / 0.89; vs old B4e3-S
  on the same starts +0.013 [+0.00, +0.03]; vs matched old in-sample -0.07 [-0.12, -0.02]; L13-24 0.45 [0.31, 0.56].
  Nov pooled (n=24) 0.82 [0.71, 0.89], d vs old B4e3-S -0.003. Cost: assembly ~110 s per member set on a login node
  (16 processes), scoring ~1 min.

### 5c. Mini-S2D (per-epoch tracking): `s2d/make_mini.py`, `s2d/score_mini.py`

    python -I eval/s2d/make_mini.py --make-ic                     # once: 3-sample ICs -> restore/old-runs/s2d/ic/A3 (548 MB)
    python -I eval/s2d/make_mini.py rc3 --task 59                  # 12 configs + pending-tasks/59-mini-s2d-rc3.sh (3 nodes, 1 round)
    E=3; python -I eval/s2d/make_mini.py a1e$E-orc3,a2e$E-orc3,a3e$E-orc3,a4e$E-orc3,a5e$E-orc3 --task 59 --task-name mini-s2d-e$E
    python -I eval/s2d/score_mini.py <system> [--ref rc3] [--keep-raw]   # -> s2d/mini/<system>/nino34.nc, results/mini-s2d-<system>.{json,md}

- **Design (EVAL-PLAN amendment 12-12 21:30; a tracking metric, not a gate):** 12 May starts every 3 years 1982-2015
  (inside the full set's scored May window 1980-2015; includes the 1982/1997/2015 El Ninos and the 1988 La Nina),
  3 members = samples 0-2 of the variant-A IC, 12 months (74 coupled steps); everything else = `make_s2d.s2d_config`
  (system's inference settings, 0101 forcing, seed 101). Outputs: ocean monthly-mean `sst` only, no atmosphere files,
  no global-mean series. fme still writes initial_condition.nc / restart.nc / diagnostics (~220 MB per start): the
  task's janitor (added around make_task.py's srun) deletes them as soon as a run has DONE.
- **Score:** Nino3.4 as `assemble.py`; ACC of the ensemble mean vs HadISST (`ref/s2d-baseline/data/obs.nc`) per lead
  as `s2d_gates.obs_scores` (in-sample; `_cv` leave-one-start-out), windows L1-3 and L4-9 = mean of per-lead ACCs;
  spread/skill x sqrt((m+1)/m) (median L3-12, mean L4-9); paired difference vs rc3's mini set (bootstrap over the 12
  starts, 1000 draws, seed 20261212 as bar3): diff, 95 % interval, lower90, P(d >= -0.02). With a complete full set of
  the same system it also reports the full set on the same 12 starts (members 0-2 and 10). Check: `scores()` on the
  full rc3 set (36 May starts, 24 leads) gives 0.7291 / G2 May 0.8088 = `results/s2d-rc3.json`.
  Deviations: 12 starts, 3 members, 12 leads (valid-start check over 12 months), no W4 CV; the 3 members' noise draws
  differ from the full set's members 0-2 (batch 3 vs 10). The subset is ENSO-event rich, so its ACC is higher than
  the 36-start value: compare systems only through the paired difference vs rc3.
- **Reduce:** `score_mini.py` keeps `s2d/mini/<system>/nino34.nc` (~3 KB: start x lead x member, GPU s, bytes) and
  the result JSON, then deletes everything in `s2d/mini/runs/<system>/<start>/` except DONE and timing.txt (so a
  re-queued task does not re-run; refuses any path outside `s2d/mini/runs/`); `--keep-raw` skips this.
- **Validation (12-12, rc3, debug jobs 63100550/63100551, e3sm_g; `results/mini-s2d-rc3.md`):** mini May Nino3.4 ACC
  L4-9 0.887 (L1-3 0.947) vs the full rc3 set on the same 12 starts 0.879 (members 0-2) / 0.899 (all 10): mini - full
  (members 0-2) +0.009 [-0.026, +0.053], mini - full (10) -0.012 [-0.089, +0.039]; the full 36-start value is 0.729
  (the subset is event-rich). A 10-member run with the same code reproduces the full set's lead 1 bit for bit, and the
  3-sample IC copies give bit-identical values, so the mini - full differences are noise draws (batch 3 vs 10).
  Spread/skill: 1.62 (median L3-12) vs 1.07 for the full set's members 0-2. The reason: with seed 101 at every start,
  member k gets the same noise sequence at every start, so each member has a persistent offset (mini L4-9 -0.46 /
  +0.78 / -0.32 K; full set up to +-0.6 K). The pipeline's spread counts these offsets. About each member's own
  climatology the spread/skill is 1.07 (full: 0.92 for members 0-2, 0.80 for all 10). Read the mini spread/skill as
  indicative only. ACC is unaffected, because constant offsets cancel in the anomalies.
- **Cost / footprint (measured):** 697 s per start on one GPU (74 steps ~8 s each + ~105 s start-up) = 2.3 GPU-h per
  system (full set ~90 GPU-h); 12 starts = one round on 3 nodes (~12 min wall). A run peaks at 231 MB; after the
  janitor 10.2 MB per start (ocean sst monthly file); after `score_mini.py` an 18 KB `nino34.nc` + 2 x 12 tiny stubs.
  A 10-member batch costs 26.5 s per step (3.3x).

## 6. CO2-response battery: `make_co2.py`, `co2.py`

    python -I eval/make_co2.py 1e3 rc3 E66S06e9          # 64 configs per atmosphere: aimip 4, erf 12, p4k 8, step 40
    python -I eval/make_task.py 59 co2-a1e3-a2e3 <aimip, erf, p4k, step configs, longest first> --nodes 4
    python -I eval/co2.py 1e3 [--short]                  # -> eval/results/co2-a1e3.{json,md} (vs old ACE and E3SM)
    python -I eval/co2.py --known-answer [--make-ref]    # old runs on CFS re-scored; ref/co2/piclim_land.npz

All four tests are atmosphere-alone `fme.ace.evaluator` runs; designs, seeds and formulas are the old ones (sources
in the `make_co2.py` and `co2.py` docstrings; reference values with sources in `ref/co2-reference.md`):
(1) **aimip**: 0101 SST/ice, 40 yr from 1990-01-06, seeds 101/102, `hist` (E3SM CO2) vs `held` (CO2 input constant
at its 1990-01 value): land/global T2m trends W40/W35/W20 vs E3SM, CO2-input share, radiative vs shortcut split, K2
stratospheric-T marker, R_fast vs E3SM piClim-histGHG, tropical UT amplification A2, QBO, DJF jet;
(2) **step**: fixed-SST CO2 x1.2 (and x2, x4, SST +1 K) from 8 ICs, land T2m per +100 ppm at day 1, days 1-3,
8-14, 46-60, linearity x2/x4 vs x1.2; (3) **erf**: piControl SST/ice, 10 yr, x0.5-x4, two seeds, ERF355 (x1.25)
gate, 4xCO2 ERF, fast land warming; (4) **p4k**: SST +4 K at fixed CO2, 5 yr, 4 seeds: land K/K, precip %/K, UT
amplification, T_0 sign, damping.

- **Deviations from the old battery:** the radiative-only arm RR1e2 cannot be re-run (checkpoint and reroute code are
  not in this repo): its measured W40 land [hist-held] enters as the constant 0.087 K/dec; not ported: the 7-member
  W20' check, memorisation / X1 / Gill tests; added: step arms x2 / x4 and days 46-60 (60-day runs instead of 14);
  piControl SST/ice and CO2 are read from CFS (`e3smdata/.../v3.LR.piControl.aigo`; the old scratch copy is gone),
  which adds ~8 min of data-loader start-up per ERF run; the AIMIP span stays the old 1990-2029, CO2 held at 1990.
- **Known answer (12-12, `results/co2-known-answer.txt`):** the old +4K pairs (B4e3, 4 seeds) re-scored give every
  old number to the quoted precision (land 0.866 vs 0.87, precip 2.455 vs 2.46 %/K, UT trop 1.908 vs 1.91, dT_0
  +0.291 vs +0.29, damping 1.561 vs 1.56); the co2-clock 1990-2009 arms give E3SM/transient/held land +0.452 / +0.365
  / +0.262 and global +0.340 / +0.281 / +0.212 (old identical), T_0 -0.473 / -0.275 / +0.050 (old -0.474 / -0.276 /
  +0.049). No old ERF or AIMIP-W40 runs survive on CFS.
- **Smoke (12-12, gpu debug job 63091604, e3sm_g, 1 node, 23 min):** rc3, `smoketest/co2/` (26 runs through
  `make_task.py` + `pool-emulator.sbatch`, all rc=0), scored with `--short` (`smoketest/co2/results/co2-arc3.md`).
  The step test reproduces the old B4e3 values exactly: x1.2 land days 1-3 +0.110 +- 0.005, days 8-14 +0.405 +-
  0.044 K/100 ppm, growth 3.69 (old 3.7). Year-1 ERF x1.25 +1.36 W m-2 (old years 2-10: +1.33); 1-seed 1-yr +4K land
  0.81 K/K (old 4 seeds x 5 yr 0.87).
- **Cost (measured):** ~200 s per simulated year on one GPU plus ~2-3 min start-up (0101 forcing) or ~10 min (CFS
  piControl); 60-day step run ~2 min. Per atmosphere: aimip 4 x 40 yr ~9 GPU-h, erf 12 x 10 yr ~9, p4k 8 x 5 yr ~2.5,
  step 40 runs ~1.5: ~22 GPU-h = 5.5 node-h; longest run (40 yr) ~2.3 h. Pending tasks (`pending-tasks/59-co2-*`):
  {1e3, 2e3} and {3e3, 4e3} on 4 nodes, {rc3, E66S06e9, 5e3} on 6 nodes, ~3 h wall each. Output ~40 GB per atmosphere (monthly maps of aimip/erf, 6-hourly step files), ~280 GB for the seven.
  Scoring: `co2.py` on a CPU/compute node, one netCDF pass per run (cached), then seconds.

## Reference data (`eval/ref/`, made once on a CPU node)

- `make_never_icy.py` -> `never_icy_0101.nc`: monthly-mean 0101 ice < 0.01 in every month 1940-2063 (50,405 cells).
  The old campaign's mask (`E3SM-0101.npz`, CFS) has 50,289; the two agree on 99.82 % of cells (116 differ).
- `make_landfrac_0201.py` -> `landfrac5d-0201/`: landfrac5d on 0201's MPAS time axis (to 2056-03-27). fme's merge needs
  identical sample times and no longer honours a `subset` on the landfrac member (the old 0201 configs relied on it).

## Checks

- `check_configs.py CONFIG...`: strict parse with fme's own config classes; `--build` also builds the stepper config,
  data loader and initial condition on CPU (CPU node) and prints the first window and IC time.
- `smoketest/`: 1-node end-to-end test through the real task wrapper (`smoketest/pool-emulator.sbatch` sets the
  `POOL_*` variables a pool would): rc3 1990 m1 for 1 and 3 years, coupled gate 1 yr, ocean alone 1 yr, L6 and +-1 K
  probes for 2 days and atm alone 3 months with atm-s1 epoch 1. Results in `smoketest/*/runs/`, log in `logs/`.

## Differences from the old pipeline, and why

1. Entry point `fme.coupled.evaluator`, not `fme.coupled.inference`: same free-running coupled model, but the run
   also carries E3SM's series for the same dates, which is the scorer's reference (`target` in
   `ocean/annual_diagnostics.nc`), as in the old campaign. The `inference` entry would need the reference recomputed
   separately and the criteria would no longer be computed identically.
2. Inference settings = rc3 as shipped (ramp ON, noise_scale 1.0) for every system; the old criteria ensembles ran
   rc3 without the ramp. Use `-vnoramp` to reproduce the old form.
3. Monthly output on for every member (ocean sst, ice; atmosphere Tat2m, FSUTOA, TS, TAUX, TAUY, LHFLX; ~2 GB per
   40-yr member) for the spurious-ice and collapse extras; the old tier-1 runs kept none.
4. The coupled 10-yr gate pairs the atmosphere with the candidate ocean and the system's own settings; the old gate used
   a fixed reference ocean (`ohcprof-20261101/...exp500.tar`, hfds offset -0.57, unaccounted heating -0.25).
5. No `runs/gates-summary.txt`: gates are scored straight from the run dirs into `results/gates-<tag>.json`.
6. Ocean masks: per-level areas from `ocean/initial_condition.nc` if a run wrote one, else from the 0101 MPAS file
   (static mask); the alone-gate regime monitor uses 0101 MPAS sst (the old one read a deleted run).
7. `metrics.CACHE_VERSION` 3 (old 2): adds per-level OHC, spurious-ice and collapse series; runs of <= 2 yr (smoke tests)
   have no annual diagnostics (fme's annual aggregator needs > 730 days) and are reported as such.
8. The 0101 reference is the re-staged 0101 (same member); 0201's span ends 2056-03 instead of 2055-12. 0301 (CFS
   realization) is declared in `common.MEMBERS` but needs its own cut landfrac before use.
