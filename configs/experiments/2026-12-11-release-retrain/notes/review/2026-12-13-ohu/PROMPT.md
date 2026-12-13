# Review brief: excess ocean heat uptake (OHU) in the coupled ACE + Samudra emulator (2026-12-13)

You are a reviewer. Read-only. Write your answer as markdown to stdout (<= ~1500 words), with file:line citations for
every claim about code or results. Be concrete and skeptical; rank options by expected payoff / cost / risk.

## Context

- Repo (new campaign, N): /pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain
  (LOG.md, notes/EVAL-PLAN.md, notes/EVAL-INVENTORY.md, eval/score.py, eval/results/score.md, eval/results/*.json).
  Code: /pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/fme (fme/coupled/stepper.py, fme/core/corrector/ocean.py,
  fme/core/corrector/atmosphere.py).
- Old campaign (O): /pscratch/sd/m/mahf708/ace/configs/experiments/2026-10-30-e3sm-hist-v2026.10.0 (LOG.md, CAMPAIGN-HISTORY.txt,
  notes/, configs/). It produced the shipped release rc3 = atmosphere B4e3 (ACE, coupled-fine-tuned against a frozen
  deterministic ocean) + ocean Se50 (Samudra, stochastic, seed 1, last epoch of 50; no gate selected it).
- Coupling: 6 h atmosphere, 5-day ocean. The ocean's surface heat flux in coupled mode is built from atmosphere outputs:
  hfds = FSNS + FLDS - FLUS - LHFLX - SHFLX - 334000 * frozen_precip (eval/configs/ens-arc3-o1e50-1950-m1.yaml:17-27),
  with an optional constant offset `ocean_forcings_from_atmosphere_offsets` (fme/coupled/stepper.py:322-354, now 0.0).
  In ocean training, hfds is E3SM's own flux (a forcing).
- The ocean corrector (runs/ocn-s1/job/train.yaml:520-560) has `ocean_heat_content_correction: additive_profile,
  exponential, e_folding_depth 250 m, constant_unaccounted_heating 0.0`: the global OHC change per step is forced to equal
  the area integral of hfds; the residual is added as an exponential profile. So global OHU = integral of the coupled hfds.
  There is also a sea-ice fraction correction with a "freezing_excess_ramp [2, 8]" (inference AND, in N's ocn-s*, training).
  Also see the hfds corrector options (fme/core/corrector/ocean.py:405-500: residual_prediction / prescribed /
  prescribed_open_ocean) and any atmosphere-side energy/flux correctors.

## The problem

Release criteria (eval/score.py docstring): (ii) OHU ratio (emulator OHC trend / E3SM, tier-2 40-yr ensembles, 28 members,
starts 1950x8, 1990x8, 2040x8, 0201x4) must be in band; rc3 FAILS (ii): 1.21 in N (eval/results/score.md), 1.25 (n=24) and
1.40-1.70 by start in O (notes/EVAL-INVENTORY.md:108-120). The deterministic ocean D (O) had OHU 1.05 but spurious
open-ocean ice. The user wants OHU fixed "for once and for all".

New-campaign results (eval/results/score.md, a3e6-*.json, rc3.json):
| system | OHU ratio | 0-700 / 700-2000 / >2000 (W m-2, 1990 start, emu vs E3SM) | spurious ice members >0.1 Mkm2 | Nino3.4 std |
|---|---|---|---|---|
| rc3 (B4e3 + Se50) | 1.21 | 0.44/0.12/0.04 vs 0.39/0.10/0.00 | 1/28 | 0.76 |
| a3e6-orc3 (new atm seed 3 epoch 6, no CFT + Se50) | 1.10 | 0.41/0.11/0.02 | 0/28 | 0.61 |
| a3e6-o1e50 (same atm + new ocean seed 1 e50, trained WITH ramp) | 1.52 | 0.51/0.15/0.07 | 9/28 (max 0.71; 1950 start 5/8) | 0.59 |
OHU per start (emu vs E3SM, W m-2): a3e6-o1e50 0201 0.68/0.54, 1950 0.19/0.09, 1990 0.74/0.49, 2040 1.19/0.88.
Short tests did not see it: ocean-alone 10-yr gates with E3SM fluxes have SST bias ~0; 10-yr coupled screens tie rc3 on SST RMSE.
Queued now: tier-2 ensembles rc3-atm x {ocn-s1,s2,s3 e50 (ramp-trained), ocn-noramp-s1,s2,s3 e50 (recipe of Se50)}.

## Questions

1. Mechanism. Given the OHC correction ties global OHU to the integral of coupled hfds, where can the excess come from?
   (a) coupled hfds bias (atmosphere fluxes vs the E3SM hfds the ocean was trained on; definitional gaps, ice/snow terms,
   ocean fraction handling, 6h->5d averaging), (b) SST/ice too cold -> stronger downward flux (feedback), (c) the vertical
   partition (exponential 250 m profile, the network's own redistribution), (d) something else. What existing diagnostics
   in N or O would discriminate, and what new cheap diagnostic should we run (e.g. global-mean hfds in coupled vs E3SM vs
   atmosphere-alone; per-term flux bias; hfds bias by latitude)? Check O's notes/LOG for prior OHU investigations
   (grep OHU, hfds, offset, unaccounted, flux) and state what was tried and found.
2. Fixes via correctors / inference settings (no retraining): hfds offset (global constant, or latitude-dependent),
   constant_unaccounted_heating, hfds corrector modes, flux adjustment a la early GCMs (climatological flux correction),
   energy-budget constraints on the atmosphere, e_folding_depth, damping/restoring of global OHC toward a target. For each:
   physics legitimacy (does it hard-code the answer, e.g. tuning to the E3SM historical OHU itself = circular?), how it
   interacts with the forced response (ii is a trend ratio, not a mean bias), and risk to ENSO/S2D skill.
3. Fixes via training: ocean trained on coupled-like (emulator) fluxes, coupled fine-tune, loss on OHC tendency,
   multi-step rollouts, deterministic vs stochastic ocean, ramp in training. What does the evidence in O say?
4. What did upstream ACE / SamudrACE / Samudra do about OHU or energy conservation (if you know or can find it in the code)?
5. A concrete, pre-registerable plan: ordered experiments, each with its decision rule and cost, that would fix (ii) without
   breaking (i) trends, (iii) damping, (iv) stability, S2D skill, ENSO amplitude, or spurious ice.
