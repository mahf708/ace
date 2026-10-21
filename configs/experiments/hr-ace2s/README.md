# ACE2S at 0.25 deg on E3SMv3 HR F2010

Trains the ACE2S atmosphere emulator (stochastic `NoiseConditionedSFNO`,
`EnsembleLoss`) on `v3.HR.F2010.aigo.PD.y1`: E3SMv3 at ne120 with EAM output
on a 720x1440 Gaussian grid, perpetual-2010 forcing, prescribed SST. With full
harmonics the network has 2.1 B parameters and does not fit on one GPU, so it
is trained with spatial parallelism.

## Data

- Source: `/global/cfs/cdirs/e3smdata/simulations/v3.HR.F2010.aigo.PD.y1/run/*.eam.h0.*.nc`,
  one netCDF CDF-5 file per month, 124 6-hourly records each, read with
  `engine: cdf5`. Training reads a copy on `$PSCRATCH` (the `data_path` in the
  config); copy the files back from CFS if scratch was purged, leaving out
  `eam.h0.0017-01.nc`, whose header is corrupt.
- Splits: train 0001-02 .. 0013-12, validation 0014, test 0015-01 .. 0016-12.
- Normalization stats: every 4th training month, at the `global_*_path`
  entries of the config.

## Layout

Each node runs one 4x1 spatial group (one sample split by latitude band over
its 4 GPUs) and nodes are data-parallel replicas (`FME_DISTRIBUTED_BACKEND=model`,
`H=4`, `W=1`, set by `scripts/train.sh`). Parameters are sharded over the tiles
(`shard_spatial_parameters: true`); checkpoints keep the unsharded format and
load in serial and unsharded runs.

- Global batch = number of replicas (one sample per replica). `BATCH` must be
  a multiple of the node count. It sets the optimization, so keep the node
  count fixed for a whole run.
- The inline-inference initial conditions are split over the replicas: their
  number must be divisible by the replica count, at most 2 per replica on
  40 GB cards. The config's 8 ICs allow 4 or 8 nodes; 16 nodes need 16 ICs.
- One run cannot span two Slurm jobs, so all nodes come from one allocation.

## Requirements

- A venv with fme's dependencies: `<repo>/.venv`, or set `FME_VENV`.
- NERSC's aws-ofi-nccl plugin (`scripts/nccl-ofi.sh`, sourced by `train.sh`).
  Without it inter-node NCCL falls back to TCP sockets and is ~30x slower.
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` on 40 GB cards (the sbatch
  script sets it). Without it the first steps run out of memory.
- `FME_DIST_TIMEOUT_MINUTES=120` (set by `train.sh`) so collectives survive the
  rank skew of inline inference and checkpointing.
- 40 GB A100s: training peaks at ~35.6 GiB allocated per GPU, so the margin
  is ~1.4 GiB. 80 GB A100s run the same config with ample headroom.

## Submit

```bash
cd configs/experiments/hr-ace2s
RUN=hr-e01 sbatch -N 8 -C "gpu&hbm40g" scripts/sbatch-train-hr.sh   # or gpu&hbm80g
```

Knobs: `RUN` (required), `EXPDIR` (default `$PSCRATCH/hr-runs/$RUN`), `BATCH`
(default N), `CKPT_EVERY` (`checkpoint_every_n_batches`, default 400),
`CONFIG`, and `EXTRA` (space-separated `k=v` overrides). The first launch
copies `fme/` and the config to `$EXPDIR/src`, and every requeue runs that
copy. The job requeues itself 5 min before its walltime and resumes from the
last periodic checkpoint. Slurm logs go to `logs/`.

## Measured throughput (full harmonics, one sample per replica)

| GPUs per replica | s/step |
|---|---|
| 4x A100-40GB | 5.00 |
| 4x A100-80GB | 4.00 |

Data-parallel scaling is flat: 5.00 s/step on 1, 2 and 4 nodes of 40 GB
cards, so samples/s grows linearly with nodes. Per epoch, add validation,
inline inference every second epoch (8-14 min) and ~1 min per checkpoint.

## Limitations

- Under spatial parallelism no restart checkpoint is written on SIGTERM, so
  a requeue loses up to `CKPT_EVERY` steps (~33 min at 400 steps).
- Gradient accumulation over forward steps is not supported under spatial
  parallelism; keep `n_forward_steps: 1` with `optimize_last_step_only`.
- `hard_thresholding_fraction: 0.5` is faster and smaller but truncates the
  spectral filters to l <= 360; 1.0 is the validated setting.
