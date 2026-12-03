# HR Samudra ocean (0.25 deg, 5-day steps)

Trains the Samudra ocean and sea-ice emulator on the MPAS FME output of an
E3SMv3 HR coupled run. Variables, masking and corrector are those of the LR
historical ocean baseline. The network (82.8 M parameters) has the widths and
expansion factor of Samudra 2.

1. `scripts/prepare_ocean.py` reads the time axes of the three streams, splits
   them at gaps into segments with a uniform 5-day axis, links the files and
   writes LANDFRAC and sea_surface_fraction on the same axis.
2. `scripts/prepare_fluxes.py PREPARED --eam DIR --case CASE` adds the forcing: the
   5-day means of EAM's own fluxes, which is what the coupler gives the ocean.
   Without it the config uses the fluxes MPAS received. Do not couple an ocean
   trained on those: they differ under sea ice and at coasts, and this branch's
   coupler has no correction for it.
3. `scripts/make_ocean_config.py PREPARED STATS OUT.yaml` writes the config. It
   holds out the last three complete years: one validation, two test. It
   uses the recipe of Samudra 2 (arXiv:2606.02610): dynamic channel weights, bfloat16,
   seam-free upsampling, Adam at 6e-4 with a cosine decay and clipping. `--lr-recipe`
   keeps the LR baseline's loss and optimizer.
4. `scripts/ocean_stats.py OUT.yaml STATS` computes the normalization through
   the training loader. Training years only.
5. `torchrun --nproc-per-node 4 -m fme.ace.train OUT.yaml --override experiment_dir=DIR`

Memory on A100-40GB: one sample per GPU with `use_gradient_accumulation`, and one
inline-inference start per GPU (two ran out of memory). A sample is about 2 GB,
so more loader workers can exhaust `/dev/shm`.

`swing/test.pbs` is the pipeline test on LCRC Swing (2026-12-02): 3 epochs on
1953-07 to 1956, with one month left out to exercise the gap handling. It is not
a trained emulator, and it used the MPAS fluxes.

Loading: one field at a time, a sample takes about 12 s on LCRC scratch, so the config
reads 8 fields at once (`read_threads`).

Comparison on LCRC Swing (2026-12-03): 10 epochs on 1953-07 to 1956, one seed, forecasts
from within the training years.

| | LR recipe | Samudra 2 recipe |
|---|---|---|
| validation loss (1957, unweighted) | 1.51 | 0.61 |
| one-year forecast error | 0.56 | 0.26 |
| minutes per epoch, 4 A100-40GB | 17 | 11.5 |
| peak GPU memory | 40.4 GB | 29.2 GB |
