# Upstream ACE / SamudrACE: energy and OHC constraints compared with our fork (2026-12-13)

Scope: a read-only survey of ai2cm/ace (main at `2a0d2a173`, 2026-12-09, and tags up to `v2026.10.0`), the
SamudrACE, Samudra, ACE2-SOM, SamudrACE-E3SMv3 and Clark-2026 papers, and upstream issues and PRs.
Local fork: `/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo` (branch `e3sm/exps/final-hist-v2026.10.0`,
merge-base with upstream = `8935f50b6`, the v2026.10.0 release). Upstream clone used for line refs:
`/tmp/claude-100358/-global-u1-m-mahf708/4aaa4f1d-ce61-5aec-8f51-2ed3616ed520/scratchpad/upstream-ace` (`U/`); local paths are `L/`.

Each item is tagged **[V]** (verified in code, paper text or PR text) or **[I]** (my inference).

---

## 0. Bottom line

1. **[V] Ai2's own coupled releases do not hard-constrain OHC.** In the SamudrACE-CM4 baseline
   (`U/configs/baselines/cm4-piControl/train-config.yaml:201-228`) and in the released SamudrACE-E3SMv3 ocean
   checkpoint (the corrector pickled in `allenai/SamudrACE-E3SMv3/SamudrACE-E3SMv3-ocean.tar`, which I inspected),
   the ocean corrector is only `force_positive_names` plus `sea_ice_fraction_correction`. It has no
   `ocean_heat_content_correction` and no `surface_energy_flux_correction`. Their Samudra takes the *individual*
   atmosphere fluxes as inputs (E3SMv3: TAUX, TAUY, surface_precipitation_rate, frozen_precipitation_rate, FLUS,
   FSUS, FLDS, FSDS, LHFLX, SHFLX; CM4: DLWRFsfc ... PRATEsfc plus wind stress). It takes no `hfds`, so the network
   learns the mapping from the atmosphere's cell-mean flux to the ocean's flux, including under sea ice.
2. **[V] Our design differs.** Our ocean takes `hfds` as a forcing. In coupled mode `hfds` is a linear combination
   of atmosphere outputs, and the additive-profile OHC corrector forces global ΔOHC = ∫hfds. So any definitional
   bias in that combination becomes OHU one-for-one. Ai2 has no coupled configuration like this in main.
3. **[V] Ai2 has measured the same failure mode.** Open PR ai2cm/ace#1559 (elynnwu) says: "Coupled SamudrACE
   piControl runs book about 1 W/m2 of ocean heat that the atmosphere never delivered (ai2cm/reports#135)". The
   gap sits in coastal and sea-ice cells, and about 0.4 W/m2 (ocean mean) comes from the network's under-ice
   prediction (#1556, reports#136). The reports repo is private; I got 404s and could not read it. Their fix is
   still unmerged:
   - a `prescribed_cell_mean` hfds mode;
   - a static runoff heat map;
   - an energy-conserving under-ice term `rho_i * L_f * dV_ice / (A * dt)`, which an offline CM4 audit (reports#137)
     found reproduces CM4's under-ice flux "within CM4's own residual".
4. **[V] Our own code documents a +0.5 W/m2 gap and leaves it uncorrected.** The docstring at
   `L/fme/coupled/stepper.py:322-336` says the atmosphere combination FSNS+FLDS−FLUS−LHFLX−SHFLX "on E3SM truth ...
   exceeds the MPAS net flux into the ocean by about 0.5 W/m2". The eval configs set
   `ocean_forcings_from_atmosphere_offsets: hfds: 0.0` (e.g. `eval/configs/ens-arc3-onr2e50-2040-m8.yaml:27-28`).
   - **[I]** A constant +0.5 W/m2 (per unit ocean area) excess flux gives a linear OHC excess. Under the corrector
     it becomes a spurious OHU trend of roughly 0.3–0.35 W/m2 per unit global area. That is the same order as the
     observed excess (emulator minus E3SM, per start: 0.14, 0.10, 0.25, 0.31 W/m2).
   - **[I]** This is the single most actionable upstream-informed finding. Check first that the 0.5 figure was
     computed with the same frozen-precipitation term and sea-surface-fraction weighting as the eval configs.

---

## 1. Correctors and constraints: upstream vs local

### 1a. Ocean corrector (`fme/core/corrector/ocean.py`)

| Feature | Upstream main | Local fork |
|---|---|---|
| OHC method | `scaled_temperature` only, plus `constant_unaccounted_heating` (`U/...ocean.py:127-144`, impl. `:667-750`) | `scaled_temperature` **and** `additive_profile` (exponential / uniform / tabulated), configurable ρ and c_p, `wet_volume`, `temperature_prefix` (`L/...ocean.py:194-328`, impl. `:1203-1279`) [V] |
| Sea-surface-fraction weighting of OHC (#1571, closes #1567/#1557) | yes | yes (in v2026.10.0; `L/...ocean.py:1005-1026`, `:1233-1240`) [V] |
| hfds modes `residual_prediction` / `prescribed` / `prescribed_open_ocean` | yes (`U/...ocean.py:220-245`, `_correct_hfds :615-660`) | yes (`L/...ocean.py:403-428`, `:820-859`); **unused in our runs** because hfds is a forcing, not an output [V] |
| `_correct_hfds` falls back to generated SST when SST is output-only (#1614) | yes (post-v2026.10.0, `U/...ocean.py:640-646`) | no [V] |
| Net flux used by the hfds modes | `AtmosphereData.net_surface_energy_flux` (radiation − LH − SH − L_f·P_frozen) **plus** mass-flux enthalpy `c_p (P − LH/L_v)(SST − 273.15)` (`U/...ocean.py:590-612`) | same function exists (`L/...ocean.py:795-817`), but our coupled `hfds` goes through `ocean_forcings_from_atmosphere` and **has no mass-flux enthalpy term** [V] |
| Salt-content corrector, zos global-mean corrector | yes | yes [V] |
| Sea-ice fraction: clamp, rebalance, zero-where-ice-free | yes | yes, plus `max_sst_for_sea_ice` and `freezing_excess_ramp` (`L/...ocean.py:91-123`, `:170-188`) [V] |
| Open PRs (unmerged) | #1559 `prescribed_cell_mean` + runoff map + `under_ice` storage release; #1645 add `hfrunoffds − calving_residue` to `prescribed_open_ocean`; #1479 `uniform_temperature` OHC (additive, like our `uniform` profile); #1655 `origin_deg_C` for `scaled_temperature`; #1656 fixed or **learned** per-level OHC weights (softmax logits trained with the network); #1229 precomputed `net_surface_energy_flux` forcing | none of these [V] |

### 1b. Coupler (`fme/coupled/stepper.py`)

- **[V] Upstream `_get_ocean_forcings`** (`U/...stepper.py:1142-1188`) passes the window means of atmosphere
  outputs to the ocean. It has no linear-combination builder and no offsets.
- **[V] Local only:**
  - `ocean_forcings_from_atmosphere` and `..._offsets`, documented at `L/...stepper.py:313-344`, fields at
    `:349-354`, and the combination plus offset at `:1399-1407`;
  - a validator that requires the ocean's corrector forcings to come from the atmosphere (`:509-525`).
- **[V] Upstream post-v2026.10.0, not in the fork:**
  - corrector step diagnostics carried through coupled inference (#1404);
  - `ocean_state_names`, so SST can be a diagnostic (#1614);
  - `enable_time_series=False` for inline coupled inference.

  None of these changes the physics.

### 1c. Atmosphere corrector (`fme/core/corrector/atmosphere.py`)

- **[V] Upstream:**
  - `conserve_dry_air` (pinned to the initial condition via `CorrectorState`, #1225);
  - `zero_global_mean_moisture_advection`;
  - `moisture_budget_correction` (four modes);
  - `clip_frozen_precipitation`;
  - `total_energy_budget_correction` (`constant_temperature` + `constant_unaccounted_heating`;
    `U/...atmosphere.py:35-49`, `:182-220`, `:614-667`). Its flux is `net_energy_flux_into_atmosphere` = TOA net −
    `net_surface_energy_flux`, where the surface term includes L_f·P_frozen (`U/fme/core/atmosphere_data.py:234-255`).
- **[V] PR #1320 (closed, not merged)** proposed `exclude_top_levels`.
- **[V] Local adds:**
  - `surface_upward_sw_from_net` (`L/...atmosphere.py:242-253`);
  - CO2-dependent heating with an optional learned profile (`:38-165`);
  - learned local flux forcings (`:258-380`);
  - aerosol radiative terms (`:383-645`).
- **[V] Our ACE configs use** `total_energy_budget_correction: constant_temperature, surface_upward_sw_from_net,
  constant_unaccounted_heating: 0.09` (`runs/atm-s*/job/train.yaml:335-338`). This matches the SamudrACE-E3SMv3
  paper (0.09 W/m2; arXiv 2608.10277 §2.2.2).
- **[V] What the atmosphere energy constraint does and does not do:** it closes the atmosphere column budget
  globally. It does **not** constrain the partition between TOA and surface fluxes, so it cannot stop a biased
  surface flux from being booked into the ocean.

### 1d. Ice corrector

- **[V]** `fme/core/corrector/ice.py` is identical in both trees. It holds `IceBudgetCorrectionConfig`, a
  source/sink/transport mass budget for a separate ice emulator, and is unused in SamudrACE.
- **[V]** The sea-ice energy term (latent heat of ice growth and melt) exists only in open PR #1559's `under_ice`
  option.

### 1e. Summary of differences

- **Upstream has, we lack:**
  - (open PRs) a cell-mean hfds mode with runoff heat and an energy-conserving under-ice term;
  - `origin_deg_C` and learned per-level OHC weights;
  - runoff/calving terms;
  - (merged) diagnostic-SST support and coupled corrector diagnostics;
  - the mass-flux enthalpy term, but only through the hfds modes, which we do not use.
- **We have, upstream lacks:**
  - the `additive_profile` OHC (exponential, tabulated);
  - coupler-side hfds construction with constant offsets;
  - the corrector-forcing provenance check;
  - the sea-ice SST guard and freezing ramp;
  - CO2, aerosol and learned-flux terms in the atmosphere energy corrector.

---

## 2. Papers

### SamudrACE (Duncan et al., arXiv 2509.12490 v2; GRL 2026, doi 10.1029/2025GL119340)

- **[V] Coupling setup.** CM4 piControl, 1°, 6 h atmosphere / 5 d ocean. The coupler averages ACE's 6-hourly
  fluxes into 5-day means, which force Samudra (§2.2, Fig. 1c). SamudraI is "forced by ACE surface conditions
  (wind stress, heat, and water fluxes) above the sea ice", whereas original Samudra was forced by below-ice
  `hfds` (§2.4 item 2).
- **[V] Training stages.** Two coupled stages:
  - ocean-only fine-tuning for 20 epochs, with the best checkpoint at epoch 2;
  - joint fine-tuning for 20 epochs, with the best at epoch 9 (§2.5, Text S4, Fig. S1).

  Data alignment mattered: "misaligned" vs "aligned" setups (Text S1); E3SMv3 later used "aligned".
- **[V] Energy conservation.** "neither of SamudrACE's components guarantee exact closure of global energy budgets".
  OHC "is stable over time and does not drift in a way that is inconsistent with CM4" (§3.1, Fig. S4). The
  atmosphere budget residual tracks CM4, which itself has about 0.9 W/m2 non-closure from omitting frozen
  precipitation (Fig. S14). They note the system "may be amenable to additional physical constraints such as
  energy budget corrections".
- **[V] Scope limits.** No OHC constraint and no forced (historical) runs. The paper says it is not expected to
  generalize to CO2 changes (§4).

### Samudra (Dheeshjith et al., arXiv 2412.03795; GRL 52, e2024GL114318, 2025)

- **[V] Forcing.** OM4 forced by `hfds` (below ice, including mass-transfer heat and frazil), its anomaly, and
  wind stress (§2.2).
- **[V] Conservation and drift.** No conservation is imposed. Control runs under repeating near-zero-flux forcing
  stay stable for 100 and 400 years (§3.2, Fig. S15).
- **[V] Forced response is too weak.** Trends are underestimated by 20–50% (§3.1). Linear +0.25 to +1 W/m2/yr flux
  ramps give OHC trends that are "too weak" (§4, Fig. S16). Adding a cumulative-heat-forcing input, or predicting
  tendencies, fixed the trend but went unstable after about 50–80 years (Figs. S23, S24, S27).
- **[I] Relevance.** This is the opposite of our problem. An unconstrained Samudra under-takes heat; our
  hard-constrained one takes exactly ∫hfds, so OHU error moves entirely into the flux.

### Samudra 2 (Yuan et al., arXiv 2606.02610)

- **[V]** Wider U-Net and a dynamic inverse-error loss. No conservation constraint. Below 700 m, R² of detrended
  global-mean T stays negative (§4.5, §5).
- **[I]** Deep-ocean heat distribution is weakly learned even upstream. That bears on our 700–2000 m excess, since
  under our additive profile the network's own redistribution plus the e-fold-250 m residual set the depth split.

### ACE2-SOM (Clark et al., arXiv 2412.04418; JGR-MLC 2025)

- **[V] Constraints and coupling.** Constraints are dry air plus moisture only; there is no energy constraint. The
  slab uses F_net from the predicted fluxes plus a Q-flux (Eq. 1–3).
- **[V] Failure mode.** Abrupt 4xCO2 violates the global energy budget, so the atmosphere warms too fast (Fig. 9).
  The "realistic rate of warming of the slab ocean ... is not occurring for the right reason ... largely
  compensating biases" in F_net components (§3, Fig. 8d).
- **[I] Lesson.** The right ocean warming rate can come from compensating flux errors. A per-term flux-bias
  diagnostic is therefore needed, not just net hfds.

### Clark et al. 2026 (arXiv 2606.07928, "Disentangling ... SST and CO2")

- **[V] Energy corrector definition (App. A).** A total-energy corrector with a uniform δT. Total energy is
  e = c_v T + L_v q + gz; F_net includes L_f·P_frozen; H_o = 1.13 W/m2 for SHiELD (the upstream SHiELD-SOM config
  uses 1.14: `U/configs/baselines/shield-som/ace-train-config.yaml:143-145`).
- **[V] Its effect.** Energy conservation helps somewhat, but training-data diversity (random-CO2 runs) "made the
  overwhelming difference". The corrector "does not guarantee accurate prediction of the boundary energy fluxes".
  The paper flags extension to coupled SamudrACE as open (§4).

### SamudrACE-E3SMv3 (Wu et al., arXiv 2608.10277; checkpoint `allenai/SamudrACE-E3SMv3`)

- **[V] Setup.** E3SMv3 piControl: 105 years for training, 400 years for evaluation. The stochastic ACE2S
  atmosphere uses an energy corrector with 0.09 W/m2 unaccounted heating (§2.2.2). The ocean is the wider Samudra.
  Coupled fine-tuning is a single joint stochastic stage (CRPS + energy score). The exchanged fields are listed in
  Table S2 (individual fluxes, no hfds).
- **[V] What it reports.** Mean-state, variability and extremes results. It does **not** report OHC, OHU or ocean
  energy-budget diagnostics. Historical forcing is "a follow-on paper" (§1, §4). Ai2 is "developing a mass and
  energy conserving sea ice emulator" (§4; FloeNet, arXiv 2603.12449).
- **[V] Ocean checkpoint corrector** (from the pickled config): `force_positive_names` (salinity, iceVolumeTotal)
  plus `sea_ice_fraction_correction` (ocean_sea_ice_fraction / LANDFRAC, `remove_negative_ocean_fraction: false`,
  zero ice volume where ice-free). No OHC or hfds correction.
  - **[I]** I read only the ocean-component tar, not the 2.2 GB coupled tar. The coupled checkpoint is very likely
    the same.
- **[V] Open issue ai2cm/ace#1673.** The released SamudrACE-E3SMv3 checkpoint drifts within the first month with
  the default configuration. No triage yet.

---

## 3. Upstream issues and PRs on heat uptake and energy closure

| # | State | Gist |
|---|---|---|
| 1559 | open | `prescribed_cell_mean` hfds plus runoff map plus `under_ice`. States about **1 W/m2 of spurious ocean heat** in coupled SamudrACE piControl, located in coastal and sea-ice cells. Notes that `prescribed` multiplies by the sea fraction twice when the ocean predicts `hfds_total_area` [V] |
| 1556 / 1550 | closed (superseded by 1559) | under-ice storage-release term; **about 0.4 W/m2** from the network's under-ice hfds; CM4 audit agrees within CM4's residual; Arctic has an early-summer excess from snow melt [V] |
| 1645 | open | add `hfrunoffds − calving_residue` to `prescribed_open_ocean`, because MOM6 hfds includes them [V] |
| 1479 / 1655 / 1656 | open | OHC distribution options. #1479 argues `scaled_temperature` makes the output invariant to a global rescale, so amplitude is unconstrained by the loss; the additive form fixes this. #1656 adds learned per-level weights [V] |
| 1567 / 1557 | closed (#1571) | OHC corrector mixed per-ocean-area H with per-total-area F; the fix changes the budget by about 0.7%. Already in our fork [V] |
| 1570 | merged | frozen precipitation was double-counted in the mass-flux enthalpy term [V] |
| 1568 | open | ocean correctors read NaN for forcings shared with the atmosphere in coupled runs (e.g. `land_fraction` → `sea_surface_fraction`). Safe when `sea_surface_fraction` is an ocean-only forcing [V] |
| 1673 | open | SamudrACE-E3SMv3 drifts within a month (external user) [V] |

I found no upstream issue or PR about OHU *trend* in historical or forced coupled runs. Upstream has no coupled
historical configuration [V; searches: "heat content", "hfds", "ocean heat", "drift", "OHC", "energy budget",
"heat flux"].

---

## 4. Implications for our OHU problem (all [I])

1. **The offset is the cheapest lever and is principled.** `ocean_forcings_from_atmosphere_offsets.hfds` set to
   −(mean of combination − MPAS hfds) is fit on the training years, not tuned to the historical OHU, so it is not
   circular.
   - The 0.5 W/m2 in our own docstring is about the right size to explain much of the excess.
   - Verify the fit includes `frozen_precipitation_rate · 334000` exactly as configured. Verify whether it is per
     unit ocean area or per unit cell area, because the corrector multiplies by `sea_surface_fraction`
     (`L/...ocean.py:944-946`).
   - A constant offset fixes a drift and therefore part of the trend ratio. It does not fix a bias that grows
     with the forced change.
2. **A spatially resolved version follows Ai2's direction.**
   - Ai2's diagnosis puts the gap in coastal and sea-ice cells. A latitude- or ice-dependent correction, or a
     #1559-style under-ice term using `iceVolumeTotal` tendency × ρ_i L_f, would address the physical cause.
   - A fixed spatial map is #1559's runoff-map approach.
   - Under a sea-ice trend, a cell-mean atmospheric flux over ice applied directly to the ocean mis-books the
     latent heat of ice-volume change. **[I, rough]** E3SM-like Arctic ice-volume loss of a few hundred km³/yr gives
     only about 0.01 W/m2 globally, so it is probably not the main trend term. The seasonal under-ice error is
     larger but cancels over the year if ice is steady.
   - Spurious Southern Ocean ice in the emulator changes which cells are under ice, so it couples to this error.
3. **The mass-flux enthalpy term is missing from our coupled hfds.** Upstream's hfds modes include
   c_p(P−E)(SST−0 °C); global ocean E−P ≈ runoff ≈ 3.5e-6 kg/m²/s could make it O(0.1–0.3) W/m2. **Check whether
   MPAS hfds includes it before adding it; I could not verify.**
4. **Depth partition.** Upstream has no evidence for exponential profiles. #1656's learned per-level weights is
   the upstream analogue of tuning `e_folding_depth` or tabulated weights. Learning them inside a fixed global
   budget is only legitimate if the weights are fit on training data, not on historical OHU.
5. **Fair comparison.** Ai2 never ran a forced or historical coupled emulator with an OHC hard constraint. The SOM
   and Samudra papers show that unconstrained ML components err in both directions (too-fast atmosphere,
   too-weak ocean trend). There is no upstream recipe to copy for (ii). The closest evidence is #1559/#1556 (a
   flux definition gap of about 1 W/m2) and our own +0.5 W/m2 docstring.
