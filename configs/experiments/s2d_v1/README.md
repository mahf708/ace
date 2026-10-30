# S2D-v1 recipe (SamudrACE, E3SMv3 LR historical)

This is the fixed training recipe for reviving SamudrACE for S2D
predictability (weeks to 10 years). It follows `s2d-revive/audit/SYNTHESIS.md`
§3, with the corrections from `CRITIQUE.md`. Where the two disagree, the
critique wins.

- `make_configs.py` generates every stage. Do not edit `generated/*.yaml`;
  change the constants in the generator and regenerate.
- `check_config.py` checks any training yaml (atm, ocn or coupled) against
  the recipe rules. The generator refuses to write a config that fails it.
- `test_check_config.py` holds the checker tests. Run them with
  `python -m pytest configs/experiments/s2d_v1` and env.sh sourced.

```
source /pscratch/sd/m/mahf708/s2d-revive/ops/env.sh
python configs/experiments/s2d_v1/make_configs.py          # -> generated/
python configs/experiments/s2d_v1/check_config.py generated/*.yaml
python -m fme.ace.validate_config --config_type train generated/atm-s1.yaml
python -m fme.coupled.validate_config --config_type train generated/cpl-c1.yaml
```

## Stages

| file | what | parent |
|---|---|---|
| `atm-s1` | atm stage 1, from scratch, 1 step, 60 epochs | none |
| `atm-s2` | atm stage 2, TimeLengthSchedule 1→2→4→12→20, peak lr 2e-5, 20 epochs | `atm-s1` final per-epoch EMA |
| `ocn-s1` | ocean stage 1, from scratch, 4 steps, 150 epochs | none |
| `ocn-s2` | ocean stage 2, TimeLengthSchedule 4→8→12→20 (100 d), peak lr 2e-5, 40 epochs | `ocn-s1` final per-epoch EMA |
| `cpl-c1` | coupled phase C1: atm frozen, ocean lr 1e-5, n_coupled 8, ocean mix {2: .3, 4: .3, 8: .4}, EMA 0.9995 | `atm-s2`, `ocn-s2` final EMA |
| `atm-smoke` | atm-s1 with a small SFNO (embed 128, 2 layers), trains on 1940-01..1941-12, 2 epochs | none |
| `ocn-smoke` | ocn-s1 with a small Samudra (ch 64-160), trains on 1940-01..1943-12, 2 steps, 2 epochs | none |
| `cpl-smoke` | cpl-c1 with smoke components, 1940, 1 epoch, n_coupled 2 | `atm-smoke`, `ocn-smoke` `ema_ckpt_0002.tar` |

Phase C2 (joint, lr 5e-6 to 1e-5) is not generated yet.

## Decisions (defaults) and the problem each fixes

Problem ids refer to the register in `SYNTHESIS.md` §1. "crit." means
`CRITIQUE.md`.

| decision | default in this recipe | fixes |
|---|---|---|
| ocean has no FLUS input (σ·SST⁴ of the target window) | banned. Emission is computed in-model from the start-of-step SST via `model_state_fluxes` (`sst_emission_coefficient: -5.67e-8`) | P01, P24 |
| ocean has no FSUS input (albedo reads target ice) | banned | crit. §0.2 |
| ocean has no MPAS `*HeatFlux*`, MPAS rain/snow or EAM FSNS input | banned. SW is `0.9458·FSDS` (EAM 5-day mean), never FSNS | P02 |
| ocean flux terms are not network channels | `hfds` and `wfo` are `model_state_fluxes` combined fluxes. Their terms are data-only. No FLDS/LHFLX/SHFLX channels, rather than zeroed channels | P01, P02, P14, synthesis §0 row "E4x v2 pilots" |
| heat flux | `hfds = o(t)·afx·(0.9458·FSDS + FLDS − LHFLX − SHFLX − 5.67e-8·SST(t)⁴)`, with o(t) from the model's own SST and ice (275.15 K guard) | P01, P02, P14, P15 |
| freshwater flux | `wfo = o(t)·afx·(PRECT − LHFLX/Lv)`, Lv = 2.501e6. **Evaporation is included.** Caveat: LHFLX is same-window, so the P03 bulk-SST partial leak now enters freshwater as well. The D-c gate must cover `wfo` | crit. §0.4, P12 (partly) |
| train as you couple | the ocean's `model_state_fluxes` terms, under `coupled_term_names`, equal the coupler's `combined_fluxes`, and both are open-water scaled with `afx`. The checker enforces this | P14 |
| LH/SH timing | same-window, pending the D-c gate | P03 (open) |
| wind stress | MPAS ocean-side `windStress*` (×−1) as ocean input; `static_flux_scaling` by `momentum_flux_fraction` when coupled. **Not** the EAM 5-day TAU of §3.3: no EAM TAU ingredient has been built | open, see below |
| A0 atmosphere | `aerindexall` and `colccn.3` banned everywhere | P04 |
| CO2 input | `global_mean_co2` kept (C1). **v1 does not fix the CO2 clock (P05).** It is gated and evaluated on member 0201 | P05 → D1 |
| atm outputs | FSDS and FSUS added (stats exist), and force_positive | P07 |
| atm energy closure | `total_energy_budget_correction` (constant_temperature) during training, `corrector_disabled_epochs: 1`. The unaccounted heating is E40's −0.14 W/m² placeholder and must be recalibrated on 0101 training years | P07 |
| ocean prescriber | `interpolate_weight_power: 8` in atm training too | P16 (mitigation, v1) |
| noise embedding | `noise_embed_dim: 64` (Ai2 value) | P23 |
| Samudra seam | `zonally_periodic_upsample: true` | P23 |
| OHC corrector | `additive_profile`, exponential with e-fold 50 m (A1 test: 89.5% of a uniform gain in the top 110 m), `wet_volume: file` (`wet_geometry_v2.nc`), MPAS ρ = 1026 and cp = 3996. Constant −1.804 W/m² is the pilot-v2 placeholder; recalibrate on training years | P08, P09 |
| ocean loss | MSE with W1 weights (×2 on sst, ssh, ice fraction, ice volume) in every stage, CFT included | P39 |
| seed | explicit `seed: 1`; replicates use seed+k (≥ 3 per production arm) | P39, P45 |
| LR | AdamW (fused), LinearLR warm-up (atm 2000 it, ocn 500, cpl 3000), then per-iteration CosineAnnealingLR to 1e-6. Stage 2 peak 2e-5; CFT 1e-5 | P38 |
| stage-2 init | from the parent's **final per-epoch EMA** checkpoint (`ema_ckpt_XXXX.tar`), not raw weights | P38 |
| EMA checkpoints | `ema_checkpoint_save_epochs {step: 1}`, `checkpoint_save_epochs {step: 5}`; pick the epoch offline on the selection gates | P39, P46 |
| validation | `evaluate_all_steps: true` (fixed length) on held-out member 0201 1965-01..1969-12 | P46 |
| explicit eval flags | `validate_using_ema: true`, `evaluate_before_training: false` | P41 |
| metrics on disk | `logging.metrics_log_dir: metrics` (inside the experiment dir), wandb off | ops |
| AMP | off | P31 |
| coupled gradients | detached (`use_gradient_accumulation: true`), as a documented choice | P13 → D3 |
| phase C1 freeze | atmosphere `parameter_init.parameters: [{frozen: {include: ["*"]}}]` | §3.5 |
| inline inference | none in training (offline selection on gates), so the inline schedule problem (P39) cannot occur | P39 |

## Splits (§3.6)

| use | member, years | in yamls |
|---|---|---|
| train (all stages) | 0101, 1940-01-06 .. 2050-01-01 | yes |
| validation (loss, best ckpt) | 0201 (`v3.LR.historical_0201.aigo_cpl`, CFS), 1965-01-06 .. 1970-01-01 | yes |
| selection | 0201 starts 1955-1964, 5-yr leads | no (offline gates) |
| test hindcasts | 0201 May/Nov starts 1975-2039, 10-yr leads | no (never used for selection) |
| smoke validation | **0101** 1944-01-06 .. 1944-07-05 | smokes only |

Data checks, 2026-10-30:
- 0201 eam.h0, fmeDepthCoarsening5D and fmeSeaiceDerivedFields5D exist on
  CFS for 1965-69 (60 files each).
- The **0201 eam5d ingredients do not exist**. `EAM5D["0201"]` points at a
  path that is not built yet. Until it is built,
  `w7/build_ingredients.py`, `ocn-s1`, `ocn-s2` and `cpl-c1` cannot run
  their 0201 validation. This blocks the ocean and coupled stages, not the
  atmosphere.
- 0201 is on CFS and not staged to scratch; stage a variable subset first.
- For these reasons the smokes validate on 0101 1944, which is held out
  from the smoke's own training window but is a production training year.
  Smoke validation numbers are not held-out skill.

## Checker rules (`check_config.py`)

1. No banned leak names among any component's `in_names`:
   - everywhere: `aerindexall`, `colccn.3`;
   - ocean: `FLUS`, `FSUS`, `FSNS`, rain and snow (`rainFlux`, `snowFlux`,
     `surface_precipitation_rate`, `frozen_precipitation_rate`), and any
     `*HeatFlux*`;
   - ocean: any input renamed in the data from a banned MPAS field (for
     example `longWaveHeatFluxUp → hfds`).
2. A top-level `seed`.
3. An LR scheduler.
4. `ema_checkpoint_save_epochs`, and no validation with
   `evaluate_all_steps: false`.
5. Validation and training are disjoint in member × time. A leaf without a
   `subset` spans all time.
6. Coupled configs: the ocean has `model_state_fluxes`. Its flux names,
   terms (mapped through `coupled_term_names`) and emission coefficients
   equal the coupler's `combined_fluxes`, and every combined flux is
   open-water scaled.

The tests include rejecting the E38S03 CFT yaml for the right reasons: no
seed, FLUS (and FSNS, MPAS rain/snow) into the ocean, `aerindexall` and
`colccn.3`, no scheduler, no per-epoch EMA checkpoints, and no
model_state_fluxes.

## Not yet in the recipe (open items)

- Upstream `corrector_loss` (raw-drift regularization, P11) is not wired.
- No sea-ice heat or snow-melt budget terms (P10). The constant offset
  stays.
- No AreaWeightedMSE A/B (P22), no residual-scale normalization A/B for the
  ocean (crit. §2), and no salt or zos correctors (P12).
- EAM 5-day TAUX/TAUY ingredient (§3.3) is not built. The ocean uses MPAS
  ocean-side wind stress, whose leak status has not been gated.
- The `wfo` normalization (mean −1.78e-6, std 5.62e-5 kg m⁻² s⁻¹) is
  approximate. It comes from Jan+Jul of every 5th year, 1940-2045, of 0101,
  on sea cells, before o(t) scaling. The other ocean stats are the pilot-v2
  "replacement" set, and the years they were computed on are not recorded
  here.
- Unaccounted-heating constants (atm −0.14, ocean −1.804) are placeholders.
- The n_steps samplers share an RNG stream across components (P28, C16 not
  ported). This affects the coupled stage.
- Coupled-form SST for the atmosphere (P16/P17, D5) is not done.
- Phase C2 (joint fine-tune) is not generated.
- Demonstrations required before production (crit. §5): a leak-free ocean
  must be shown to learn (≥ 24 h pilot), and the atmosphere must be shown
  to need training from scratch.

## Open decisions for the user (SYNTHESIS §6)

- **D1, CO2 input.** Default here: C1, gated, with held-out member 0201.
  Alternatives: C0 plus the energy corrector, or pooling piControl / an
  F2010 CO2 pair.
- **D2, member 0201.** Default here: purely held out. Alternative: train on
  part of it.
- **D3, coupling gradients.** Default here: detached CFT. Alternative: a
  joint-gradient stage, which needs a memory test on 80 GB.
- **D4, ocean stochasticity.** Default here: deterministic Samudra.
  Alternative: noise-conditioned Samudra with CRPS.
- **D5, coupled-form SST for the atmosphere.** Default here: power 8 with
  EAM TS.
- **D6, custody.** Copy the olawale parents, momfrac5d, landfrac5d-afx,
  eam5d, wet_geometry_v2.nc and the elynnwu piControl zarrs to CFS? Back up
  or push the local-only branches?
- **D7, external asks.**
  - Ai2: identity of the public checkpoints, and tell them about the
    FLUS/FSUS oracle in the public model.
  - E3SM: an F2010 CO2 pair, and more aigo members.
- **D8, upstreaming.** When to propose the EMA-leak (P26) and aggregator
  (P25) fixes upstream.
