# Review — excess ocean heat uptake in ACE + Samudra

**Recommendation:** Prioritize flux-budget attribution, then select among the six ocean retrains, then test a physically derived correction. Keep Se50 as the control. I would reject a fitted historical OHU offset as a release solution.

Citations use `N/` and `O/` for the two experiment directories in the brief, and `F/` for the new repository’s `fme/` directory.

## 1. What actually fails

There is an important discrepancy in the brief. **rc3 passes (ii) in N**, with ratio 1.2126. The old result was 1.254, narrowly failing. Criterion (ii) uses only the 1990 start, whereas (i) and (iv) use all starts. OHU is the difference between last- and first-year mean OHC divided by elapsed time, rather than an OLS trend (`N/eval/score.py:20-26,113-130`; `N/eval/metrics.py:171-173`; `N/eval/results/rc3.json:390-400`; `N/notes/EVAL-INVENTORY.md:105-116`).

The underlying problem is real. Here are **absolute OHU errors**, in W m⁻² of Earth surface, calculated from the JSON results.

| System | 1950 | 1990 | 2040 | 0201 |
|---|---:|---:|---:|---:|
| rc3 | +0.058 | +0.104 | +0.302 | +0.176 |
| a3e6-orc3 | +0.011 | +0.050 | +0.137 | +0.085 |
| a3e6-o1e50 | +0.099 | +0.253 | +0.313 | +0.145 |

Sources: `N/eval/results/{rc3,a3e6-orc3,a3e6-o1e50}.json:51-52,154-155,259-260,349-350`.

The error varies substantially with climate state. The 1950 denominator is particularly small. A constant correction is unlikely to solve all four starts.

## 2. Mechanism and prior evidence

### A. The heat budget has a known forcing-definition error

The training recipe combines nine MPAS terms, including ice, iceberg, snowfall and ice runoff. Coupled inference instead averages six ACE output terms over 20 atmospheric steps. `hfds` is supplied **only to the corrector**. The network receives other fluxes separately (`N/runs/ocn-s1/job/train.yaml:43-53,562-574,654-661,742-743`; `F/core/step/single_module.py:101-107`; `F/coupled/stepper.py:1388-1417`; `N/eval/configs/ens-rc3-1990-m1.yaml:19-28`).

O already performed the essential offline calculation.

| E3SM 0101, Earth W m⁻² | 1990–2009 | 2040–59 |
|---|---:|---:|
| MPAS training hfds | 0.578 | 1.035 |
| E3SM OHC tendency | 0.395 | 0.868 |
| EAM coupled-formula hfds | 0.509 | 0.912 |
| Estimated freshwater heat contribution | −0.21 | −0.23 |

The omitted enthalpy of evaporation, rain and runoff approximately explains the **MPAS** discrepancy. The EAM discrepancy is smaller and changes with period. Applying the full MPAS adjustment to coupled ACE would therefore risk overcorrection (`O/LOG.md:2848-2849`).

Earlier fitted offsets were largely superseded by including snowfall latent heat. Ice-storage tendencies explained little of the long-term residual (`O/LOG.md:213-215`; `O/notes/CAMPAIGN-HISTORY.txt:4795`).

### B. Coupled feedback is independently important

With identical a3e6 atmosphere, changing oceans increases 1990 OHU by 0.203 W m⁻². Every o1e50 member exceeds the 0.613 W m⁻² upper limit, including the six without large spurious ice. In 2040, all eight avoid that ice threshold despite substantial excess uptake (`N/eval/results/a3e6-o1e50.json:196-211,259-269,303-318,349-359`; `N/eval/results/a3e6-orc3.json:259-269`).

Cold SST could increase downward net heat flux through reduced outgoing longwave and turbulent losses. The o1e50 second-decade SST bias is −0.129 K versus −0.073 K with Se50, consistent with this hypothesis. Causality remains unestablished (`N/eval/results/{a3e6-o1e50,a3e6-orc3}.json:288-293`).

### C. Vertical redistribution matters through feedback

The correction conserves global heat in its own sea-fraction-weighted metric and changes SST alongside the top layer. Its depth profile influences subsequent atmospheric fluxes. The scorer reconstructs OHC using finite-cell level areas and nominal thicknesses, so exact numerical equivalence deserves verification (`F/core/corrector/ocean.py:918-951,1213-1279`; `N/eval/metrics.py:68-85,137-151`).

O found nearly invariant prescribed-flux total uptake across profiles, but moving correction below 230 m worsened warming and deep uptake. Shortening the depth to 100 m produced B4e3 piControl OHU of 0.85 versus 0.08 at 250 m (`O/LOG.md:2838,4036-4039`).

## 3. Ranked interventions

| Rank | Intervention | Payoff / cost / risk | Assessment |
|---|---|---|---|
| 1 | Screen ocean seeds and ramp training | High / already queued / low | Best immediate opportunity. Hold inference ramp fixed to isolate training effects. |
| 2 | Physically consistent flux construction | High / medium / medium | Account for freshwater enthalpy, ice exchanges and fractional cells using independently measured budgets. Align training and inference. |
| 3 | Longer ocean rollouts with depth-resolved tendency losses | Medium-high / high / medium-high | Address heat redistribution and SST response. Require independent ENSO and S2D tests. |
| 4 | Atmosphere-only coupled fine-tuning | Medium / high / medium | Target diagnosed flux-response errors. Preserve damping. |
| 5 | Constant offset or climatological flux adjustment | Medium / low / high | Useful sensitivity experiments. Weak release justification without independent calibration. |
| 6 | Change correction depth, suppress correction, restore OHC | Low / low-medium / high | Reject as primary solutions. |

### Inference-only options

- **Scalar `hfds` offset versus `constant_unaccounted_heating`.** Both directly change integrated heating and hence OHC slope. The former enters before sea-fraction weighting, the latter after global averaging. Convert units explicitly (`F/coupled/stepper.py:1399-1407`; `F/core/corrector/ocean.py:943-951,1250-1258`). O’s coupled −0.12/−0.25 tests achieved OHU 0.99/0.96 but worsened 1990 SST trend errors to −0.106/−0.130. Ocean-alone −0.25 also degraded warming (`O/notes/MODEL-STRENGTHS.md:28`; `O/LOG.md:2856,2870`).
- **Latitude-dependent or seasonal adjustment.** Defensible as an explicitly documented flux-adjusted model if estimated from independent prescribed-SST simulations. Regional corrections can alter ENSO feedback, ice and heat transport. The existing offset interface accepts scalars (`F/coupled/stepper.py:349-354,496-506`).
- **Existing hfds modes.** `residual_prediction`, `prescribed` and `prescribed_open_ocean` require generated hfds. These checkpoints lack that output. The implementation includes precipitation/evaporation heat but explicitly omits runoff and calving. These are development options, not drop-in inference switches (`F/core/corrector/ocean.py:795-856`; `N/runs/ocn-s1/job/train.yaml:661-743`).
- **Atmospheric energy constraint.** Already active in a3e6, with +0.09 W m⁻² unaccounted heating. It corrects air temperature and permits biased surface fluxes (`N/runs/atm-s3/job/train.yaml:315-338`; `F/core/corrector/atmosphere.py:231-248`).
- **OHC restoring.** Restoring to historical E3SM trajectories hard-codes the evaluation target. Even control-climate restoring risks damping genuine forced uptake. Disabling the corrector previously reduced global T300 hindcast ACC by 0.17–0.51 (`O/notes/ocnres/CORRSHOCK.md:82-88`).

### Training evidence

O’s 80-day deterministic fine-tune J improved forced response but lost 15–30% ENSO amplitude. Its stochastic analogue O11 retained variability but failed trends. Ocean-only coupled fine-tuning produced OHU as low as 0.04 or as high as 1.54. Joint CFT also failed. A later raw-network heat penalty failed its screening gate (`O/notes/CAMPAIGN-HISTORY.txt:4806-4810,4851-4858`; `O/LOG.md:3714`).

I would test mixed E3SM/emulator flux training with matched SST histories and regional depth-band tendency losses. A post-correction global OHC loss under prescribed flux has essentially no independent learning signal given the enforced identity (`F/core/corrector/ocean.py:1213-1219`).

## 4. Upstream precedent

Original Samudra used below-ice ocean heat flux and stress. SamudraI moved to above-ice atmospheric forcing with explicit ice prediction. The published SamudrACE CM4 experiment demonstrated stable preindustrial budgets without exact conservation, which provides limited evidence for historical forced uptake (`O/notes/papers/duncan-samudrace.txt:253-262,308-316,396-404`).

Upstream FME already supported scaled-temperature OHC conservation. Corrector-only forcing and additive-profile conservation are campaign extensions (`O/notes/fork-vs-upstream/FORK.md:190-200`).

## 5. Proposed preregistration

1. **Close the budget first — CPU plus short instrumented runs.** Reuse `O/scripts/budget/hfds_closure.py:17-32,111-154`. Compare MPAS, EAM, ACE prescribed-SST/ice, and coupled ACE on identical windows. Save all six flux contributions, freshwater heat, raw and corrected OHC, SST and ice by latitude, season and surface class. Verify timing, masks, geothermal defaults, and scorer-versus-corrector closure. Require unexplained numerical residual below **0.01 W m⁻²**. Current monthly output lacks most flux maps (`N/eval/configs/ens-rc3-1990-m1.yaml:116-140`). O’s Arctic attribution provides a reusable experimental design (`O/notes/ocnres/ARCTIC-FLUX-ATTRIB.md:12-23,43-47`).

2. **Finish the six-ocean comparison — 168 scheduled-design members.** Compare paired ramp/no-ramp seeds. Attribute a training-ramp effect only if direction agrees in at least two of three seeds and pooled paired uncertainty excludes zero. Reject candidates exceeding rc3’s ice incidence. Cross the best two with a second atmosphere.

3. **Test one independently derived correction — 16 runs per arm.** Freeze the formula before evaluating 1990/2040, eight paired members each. Advance only if both absolute OHU errors decrease without worsening SST trend errors or deep storage. If the remaining discrepancy is feedback-dominated, skip the offset and proceed to training.

4. **Train only if necessary — three seeds per arm.** Compare corrected forcing alone against corrected forcing plus 16-step rollouts and depth-band losses. Retain the original stochastic objective as control.

5. **Confirm one winner.** Require strict (i)–(iv), a fresh 24-member 1990 OHU confirmation with 90% interval inside 0.75–1.25, no collapse, ice ≤1/28, piControl drift ≤0.025 K/decade, and Niño3.4 amplitude ≥rc3−0.03. Run full 78-start S2D and held-out confirmation with paired May ACC difference ≥−0.02 and lower 90% bound ≥−0.05 (`N/notes/EVAL-PLAN.md:20-23,34-38,46,63-69`).

These are deliberately stronger proposed release requirements. **No existing N candidate clears them.** a3e6-orc3 is the most informative control because it improves uptake and S2D while exposing the ENSO tradeoff (`N/LOG.md:372-375`).
