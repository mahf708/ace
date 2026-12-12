# New campaign: release retrain from scratch — readiness checklist

Started 2026-12-11. User 12-11 19:00: go (plan below, stage by stage). Status 12-11 20:25: stage 1+2 tasks QUEUED in pool/tasks; see LOG.md.
Release being reproduced: B4e3+Se50 as shipped in public rc3: R28 freezing ramp [2.0, 8.0] ON, 277 K guard OFF (corrected 12-12: an earlier line said +g277; see ../2026-10-30-e3sm-hist-v2026.10.0/release-staging/public-rc3-verify_configs.txt). Provenance of the original:
`../2026-10-30-e3sm-hist-v2026.10.0/notes/provenance/B4e3+Se50.yaml`.

## Plan (user)
- Atmosphere from scratch ~10 epochs; ocean 50-100 epochs; a few seeds; minor fine-tuning (coupled, like B4); lots of inference.
- Train on the exact target configuration.
- Members: 0101, 0201, 0301 first, then 0051, 0151, 0251.
  0301 = the CFS run (to 2065), NOT the old scratch 0301 (sshic) the release trained on. These are different runs.

## Ready
- [x] Code: branch `e3sm/exps/hist-v2026.10.0` @ `190f4ab3f` is pushed and identical on origin (E3SM-Project/ace).
      It contains every commit the release used:
      - atm pretrain + CFT: `0ed963e9d`
      - oceans: `e303746b3` (the checkpoints record `02defb62b`)
      - released code: `5d88cc496`
      - freezing ramp: `190f4ab3f`
- [x] Normalization stats + inputs: `/pscratch/sd/m/mahf708/e3sm-hist-inputs` (CFS copy verified, VERIFY=PASS).
- [x] Pool tooling: `pool/` (OPERATING.md, status.sh, submit.sh), tested on CPU debug 12-11.
- [~] Member staging (stage/, xfer jobs 63017401: 0101→0051, 63017402: 0201→0151, 63017404: 0301→0251).
      - Filtered to the four streams training reads; ~3.6 TiB per member, ~21 TiB for all six.
      - Check `/pscratch/sd/m/mahf708/e3sm-members/<case>/STAGE-VERIFY.txt` for VERIFY=PASS.

## Not ready (to do before the first training run)
1. [x] Revert the stray local edit in `pyproject.toml`.
       It is an uncommitted `[tool.uv.workspace]` entry pointing at the old campaign's `release-staging/uvtest/samudrace`,
       and would break `uv sync` once that directory is deleted.
2. [x] (make_configs.py) Regenerate the configs on the new data paths `/pscratch/sd/m/mahf708/e3sm-members/<case>/run` and new experiment_dirs.
       The old configs point at deleted paths (`/pscratch/.../v3.LR.historical_*/run`, 0201 `run-links`).
       Stages:
       - atm from scratch (recipe of `configs/atm-S-prod-p2-3m-resA-s6.yaml`, E66S06);
       - deterministic ocean De50 (the frozen partner in the CFT) + stochastic ocean Se50 (`ocn-prod-{det,stoch}-2m-s1`);
       - coupled fine-tune like B4 (`runs/cpl-cft-B4/job/train.yaml` is the true config);
       - inference settings (public rc3): freezing ramp [2.0, 8.0] via the ocean stepper override, NO 277 K guard, 250 m heat corrector.
       Watch out for copied configs keeping the old experiment_dir.
3. [x] (tools/make_task.sh, node-train.sh, env.sh) Port the launch scripts into `pool/tasks/*.sh`.
       - aws-ofi-nccl on LD_LIBRARY_PATH; without it multi-node steps are ~12% slower.
       - Tasks must resume from checkpoint, since pools end at 48 h walltime.
4. [x] (tools/data_check.py; 0201 stubs moved aside; 0301 split at the 2029-11-02 gap) Data checks (CPU data-loading test per member once staged):
       - 0201: the old setup read through `run-links` to skip 2056-04 stub files that crashed the loader.
         The CFS copy may contain them; end the time range before them or exclude them.
       - CFS 0301 is a newer, different run. Check its variables and metadata load cleanly;
         0201's newer EAM long_names once failed fme concat's strict metadata check.
5. [ ] Environment: the venv Python lives in `~/.local/share/uv/python`. The home-quota cleanup must not delete it (or `~/.netrc`).
6. [x] (smoke/, ocean pass, atm pass incl. resume) GPU smoke test of each stage: 1 node, debug QOS, ~2-3 node-h total. Needs the user's OK.
7. [x] Queue tasks in `pool/tasks/` before the pools start; an idle pool bills.

## Pools (submitted 12-11 06:05, waiting on priority)
- 63017274: 24 nodes; 63017278: 12 nodes. Both e3sm_g, gpu regular, 48 h, neutral names.
- **Together they bill ~1,700 node-h per 48 h whether or not tasks are queued.**
- If the campaign is not ready when they get close to starting, hold or cancel them (`scontrol hold <id>` / `scancel <id>`).
  This is the user's call. User 12-11: keep them queued, no hold; ready in ~10 h.

## Cost estimate (12-11; e3sm_g has ~16,900 node-h left project-wide)
Rates are measured from the release lineage's checkpoint mtimes and include validation + inline inference.

| Stage | Rate | Per seed |
|---|---|---|
| Atm from scratch, 10 epochs (4 x 80 GB nodes) | 17.1 node-h/epoch (~4.3 h wall) | ~170 node-h |
| Ocean stochastic, 50-100 epochs (1 node) | 0.57 node-h/epoch | 30-60 |
| Ocean deterministic (CFT partner) | 0.33 node-h/epoch | 15-35 |
| Coupled fine-tune (B4-like, 3 epochs, 4 nodes) | 5.0 node-h/epoch | ~15 |

- One seed at release-sized data: ~230-280 node-h. Three seeds: ~700-850.
- Training on all six members: atm epoch ~2x, ocean ~3x, so ~1.4-1.7k node-h for three seeds.
- Inference: ~0.02 node-h per member-year (335 SYPD per A100).
  ~8,000 simulated years (S2D hindcasts, 40-yr rollouts, 50-member ensemble) plus startup/output overhead comes to ~200-400 node-h.
- Total: ~1-2k node-h.
