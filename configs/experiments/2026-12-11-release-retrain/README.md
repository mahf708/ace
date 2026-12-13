# Release retrain from scratch (2026-12-11)

**Goal:** retrain the E3SM historical emulator release (rc3 = ACE atmosphere + Samudra ocean) from scratch, as a clean,
easy-to-follow and easy-to-reproduce run. Everything here comes from committed generators, with no hand-edited configs.
Every deviation from the release recipe is written in `LOG.md`.

Branch `e3sm/exps/final-hist-v2026.10.0` (on mahf708/ace). Previous campaign, for the release history:
`../2026-10-30-e3sm-hist-v2026.10.0` (its runs/ are archived to HPSS). Live page:
https://portal.nersc.gov/cfs/m5451/mahf708/hist-v2026.10-retrain/

## What is trained

| run | what | config source | epochs |
|---|---|---|---|
| `atm-s1` .. `atm-s5` | stochastic ACE (release recipe), seeds 1-5 | release `atm-S-prod-p2-3m-resA-s6` | 10 |
| `ocn-s1` .. `ocn-s3` | stochastic Samudra (release recipe) + freezing ramp in training, seeds 1-3 | release `ocn-prod-stoch-2m-s1` | 100 (EMA checkpoint every epoch; Se50 = epoch 50) |
| `ocn-noramp-s1` .. `s3` | control: the same ocean without the ramp in training (exactly Se50's recipe) | same | 100 |

- **Training data:** E3SM members 0101, 0201, 0301.
  - 0301 is the CFS realization, NOT the old scratch 0301 the release was trained on.
  - It is split into two segments around a missing 2029-11 record.
- **Held out from training:** 0051, 0151, 0251, used only for final confirmation.
- **Not used:** anything deterministic.

## How to reproduce

1. **Environment:** `uv venv --python 3.13 .venv`, then
   `uv pip install --torch-backend cu132 "torch==2.14.1" -r env-pins-from-old-venv.txt` and `uv pip install --no-deps -e .`
   (repo root). Use NERSC's aws-ofi-nccl plugin for multi-node runs (`tools/env.sh`).
2. **Data:** `stage/stage_members.sh <case>` copies each member from CFS to `$PSCRATCH/e3sm-members/<case>/run` and
   verifies it (`STAGE-VERIFY.txt`). `tools/data_check.py <config>` builds every member exactly as training does.
3. **Configs:** `python make_configs.py [--check]` writes `configs/*.yaml` from the release configs. `--check` prints every
   difference from the release configs.
4. **Train:** `tools/make_task.sh <priority> <config name> <nodes>` writes a pool task. It freezes the code commit, config
   and launch scripts into `runs/<name>/` and resumes from `ckpt.tar` after a walltime stop. The pools are `pool/` (see
   `pool/OPERATING.md`); a single sbatch running the same task script works too.
5. **Evaluate:** `eval/` (in progress) holds the generators for the release-criteria runs, gates and S2D hindcasts, plus
   the scorers. `notes/EVAL-PLAN.md` defines the pre-registered selection and success rules. rc3 is re-run under this
   code as the reference.

## Files

- `LOG.md`: append-only record, dated.
- `NEW-CAMPAIGN.md`: the readiness checklist used before training.
- `notes/`: evaluation inventory, analysis catalog, reviews (`notes/review/`).
- `tools/`: launch, checks, dashboard builder.
- `torchcmp/`: torch 2.10 vs 2.14 check on rc3 (not bitwise equal; differences are within seed spread).
