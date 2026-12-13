# Literature review: excess ocean heat uptake (OHU) in the coupled ACE+Samudra emulator

Date: 2026-12-13. Scope: physical GCM practice, ML emulators, and techniques that apply to our problem. Our problem: OHC trend ratio (emulator/E3SM) is 1.2-1.5 over 40-yr coupled historical runs, with the excess reaching 700-2000 m and occasional spurious Southern Ocean (SO) sea ice. Because the ocean step closes global OHC change against the integral of hfds, the excess OHU is excess coupled surface heat flux into the ocean.

Evidence labels:
- **[V]** I read the source in this session (full text or relevant pages via alphaXiv, or an abstract or record via web search).
- **[A]** Only an abstract or index snippet was seen.
- **[R]** From memory and not checked here. Verify before citing.

---

## 1. Physics-based GCM practice

### 1.1 Flux adjustment / flux correction
- **Sausen, Barthel & Hasselmann (1988)**, "Coupled ocean-atmosphere models with flux correction", *Clim. Dyn.* 2, 145-163, doi:10.1007/BF01053472. https://doi.org/10.1007/BF01053472 **[A]**
  - Uncoupled atmosphere and ocean models produce boundary fluxes that disagree. A constant, spatially varying correction is added to the coupling fluxes to cancel the drift that otherwise appears in coupled mode.
  - The authors argue that a constant correction leaves the anomaly dynamics, sensitivity and response unchanged, keeping the model at its tuned working point.
  - Egger (1997, *Clim. Dyn.* 13, 285-292) tested this in a box model: it works for small perturbations but is unreliable near a circulation-regime transition **[A]**. The analogue for us is SO convection and sea-ice regime shifts.
- **CMIP2/CMIP3 use and abandonment [R]:**
  - Flux adjustments, typically seasonally varying heat and freshwater, were common in the 1990s (HadCM2, ECHAM3/LSG, early CCCma, MRI).
  - In IPCC AR4 (CMIP3) only a minority of models still used them. Most modelling centres had dropped them by CMIP5/6 because of better ocean resolution and mixing, and because of the criticism that they hide errors and can distort feedbacks when the climate moves far from the reference state.
  - The usual practical point is that a constant correction fixes the mean state but not a wrong feedback or trend.

### 1.2 Tuning the energy balance of coupled models
- **Hourdin et al. (2017)**, "The art and science of climate model tuning", *BAMS* 98(3), 589-602, doi:10.1175/BAMS-D-15-00135.1. **[A]** for the bibliographic record and scope; **[R]** for the content below.
  - Nearly all centres tune the TOA net radiation of the atmosphere (with prescribed SST) to a small positive target. They then retune in coupled mode so that the pre-industrial control has near-zero drift and a reasonable global-mean temperature.
  - Tuning to observed 20th-century warming is done by some groups and is explicitly flagged as a circularity risk. The paper recommends documenting which targets were used.
  - The authors state that flux adjustments are no longer used by most CMIP5/6 models.
- **Mauritsen et al. (2012)**, "Tuning the climate of a global model", *JAMES* 4, M00A01, doi:10.1029/2012MS000154. https://ui.adsabs.harvard.edu/abs/2012JAMES...4.0A01M **[A]**
  - MPI-ESM was tuned to close the TOA radiation balance and to match global-mean temperature, sea ice, clouds and winds.
  - Coupled-model tuning targets the pre-industrial control, not the transient record.

### 1.3 Ocean heat uptake efficiency (OHUE) and its controls
- **Gregory (2000)**, "Vertical heat transports in the ocean and their effect on time-dependent climate change", *Clim. Dyn.* 16, 501-515, doi:10.1007/s003820000059. https://centaur.reading.ac.uk/19441/ **[A]**
  - In HadCM2 the Southern Ocean dominates the exchange of heat between the upper and deep ocean.
  - Under forcing, weaker high-latitude convection reduces the heat the deep ocean loses, which produces net uptake.
  - High-latitude processes therefore control the global uptake.
- **Kuhlbrodt & Gregory (2012)**, "Ocean heat uptake and its consequences for the magnitude of sea level rise and climate change", *GRL* 39, L18608. https://centaur.reading.ac.uk/28951/ **[A]**
  - OHUE (kappa = N/ΔT from regression) varies by about a factor of 2 across CMIP5 models and explains about 50% of the spread in OHU under 1%CO2.
  - kappa correlates with the ocean's vertical temperature profile (stratification) and with the eddy-induced (GM) thickness diffusivity, which matters most in the SO.
  - Compared with observations, models may overestimate OHU and underestimate surface warming. A secondary source attributes this to stratification that is too weak.
  - **This is the closest physical analogue to our symptom: too much heat goes down, SST lags, and the surface keeps taking heat in.**
- **Winton, Takahashi & Held (2010)**, "Importance of ocean heat uptake efficacy to transient climate change", *J. Clim.* 23, 2333-2344, doi:10.1175/2009JCLI3139.1. https://www.gfdl.noaa.gov/bibliography/related_files/mw1002.pdf **[A]**
  - Adds an efficacy factor (>1, up to about 1.75) to the OHU term of the forcing-feedback model. Transient climate response correlates more with OHU efficacy than with equilibrium climate sensitivity.
  - Relevance: where uptake happens (high latitudes, especially the SO) changes how much surface warming, and hence how much flux damping, you get per watt taken up.

### 1.4 Drift in coupled models
- **Sen Gupta, Jourdain, Brown & Monselesan (2013)**, "Climate drift in the CMIP5 models", *J. Clim.* 26, 8597-8615, doi:10.1175/JCLI-D-12-00521.1. **[A]**
  - Drift (spurious trends with fixed forcing) decreased from CMIP3 to CMIP5. It is systematically signed in some models and gives significant drift in global metrics.
  - The paper recommends accounting for drift by subtracting a control-run trend.
- **Hobbs et al. (2016)**, "An energy conservation analysis of ocean drift in the CMIP5 global coupled models", *J. Clim.* **[A]**, title and record only.
- **Irving, Hobbs, Church & Zika (2021)**, "A mass and energy conservation analysis of drift in the CMIP6 ensemble", *J. Clim.* 34, 3157-3170, doi:10.1175/JCLI-D-20-0281.1. **[A]**
  - In most models, drift in global ocean heat and mass is a small but non-negligible fraction of historical trends.
  - After de-drifting, most models approximately close the energy budget. Several do not close ocean mass, and none close the atmospheric moisture budget.
  - **[R]** The paper's method checks three things: OHC tendency vs. integrated hfds vs. TOA net flux N. Mismatches indicate spurious sources or sinks ("energy leakage").
  - **This three-way check is directly reusable for us.** Our ocean closes OHC versus hfds by construction, so the remaining question is whether hfds matches N minus the atmospheric storage tendency.

### 1.5 Causes of excess OHU in GCMs and how they are addressed (synthesis)
Sources: Kuhlbrodt & Gregory 2012 and Gregory 2000 **[A]**; the rest **[R]**.
- **Ocean-side causes:**
  - Weak stratification or too much vertical and isopycnal mixing (GM/Redi, background diffusivity).
  - SO ventilation and convection that is too strong (open-ocean polynyas, deep mixed layers), or an AMOC that is too strong.
  - These raise kappa, put the heat deep, and keep SST from warming.
- **Atmosphere and coupling causes:**
  - SST cold biases, especially in the SO. A cold surface strengthens downward turbulent and longwave flux into the ocean.
  - Surface flux feedbacks (dF/dSST) that are too weak.
  - Persistent TOA imbalance (a radiation tuning error), or inconsistent energy handling between components (leakage).
- **Remedies:**
  - Retune mixing and GM parameters.
  - Retune the TOA balance in AMIP mode, then retune in coupled pre-industrial control mode.
  - Historically, flux adjustment.
  - Diagnose with Gregory-plane regressions (N vs. ΔT and N vs. OHU) and zonal-band budgets.

---

## 2. ML emulators: energy conservation, heat uptake, drift, constraints

### 2.1 SamudrACE (CM4)
Duncan et al. (2025/2026), *GRL* (2026), doi:10.1029/2025GL119340; arXiv:2509.12490. https://arxiv.org/abs/2509.12490 **[V]**
- **Training:**
  - Trained on GFDL CM4 pre-industrial control only (155 yr train).
  - Coupler: ACE2 runs 20 six-hour steps, the 6-h surface fluxes are averaged to 5 days, and these force one 5-day Samudra step. SST and sea ice are passed back.
  - Coupled fine-tuning has two stages: (1) ocean-only, with ACE frozen, over 4 ocean steps (20 days); (2) joint training with a loss on 4 ocean steps plus the first 2 atmosphere steps.
  - Coupled-mode SST bias before fine-tuning was large: RMSE 2.27 K, falling to 0.36 K after ocean fine-tuning.
- **Energy:**
  - "Neither of SamudrACE's components guarantee exact closure of global energy budgets", but the budgets are consistent with CM4.
  - Global OHC is stable over the 40-yr test period (Fig. S4).
  - The authors say the model "may be amenable to additional physical constraints such as energy budget corrections".
  - The CM4 reference atmosphere has about 0.9 W/m² non-closure because frozen precipitation is missing from the budget.
- **Limits:** the authors do not expect generalization to forced conditions (pre-industrial control training only).
- Data-alignment detail: with a "misaligned" flux/SST time window, the coupled model showed ENSO-like dipole SST biases. The "aligned" setup is considered correct.

### 2.2 SamudrACE-E3SMv3 (stochastic)
Wu, Duncan, Arcomano, …, Mahfouz, Tebaldi, Van Roekel, …, Golaz, Caldwell (2026), arXiv:2608.10277. https://arxiv.org/abs/2608.10277 **[V]**
- **Setup:**
  - E3SMv3 pre-industrial control: 105 yr training, 400 yr evaluation.
  - Atmosphere is ACE2S, trained with CRPS plus energy score.
  - **During the multi-step stage, the ACE2S total energy budget correction is applied** (Clark et al. 2026): a uniform air-temperature adjustment each step, with E3SMv3's residual imbalance of **0.09 W/m²** imposed as constant unaccounted heating.
  - Samudra pretraining uses 4-step (20-day) rollouts, then 8-step (40-day) rollouts.
  - Coupled fine-tuning is joint over 4 coupled steps. Loss windows are sampled: ocean from {0,1,2,4} steps; atmosphere up to 41 six-hour steps, so the atmosphere "responds to updated ocean states".
  - Checkpoints are selected from eight inline 12-yr coupled runs.
  - Samudra sea ice: "strict mass conservation is not imposed".
- **Results:**
  - No precipitation-climate drift over 500 yr.
  - Persistent marginal-ice-zone SST and ice-edge bias in the Nordic Seas: RMSB 0.15 K uncoupled vs. 2.1 K coupled. The paper attributes this to (a) inconsistent sea-ice sources (atmosphere vs. ocean model sea-ice fraction) and (b) the nonlinear flux response to ice-edge errors.
  - Stochastic training gives better ENSO and MIZ variability than deterministic training. Mean-state metrics did not detect a collapsed deterministic ENSO.
- **The paper does not discuss forced response or historical OHU**, deferring it to a follow-on.

### 2.3 Samudra (ocean-only)
Dheeshjith et al. (2025), *GRL* 52(10), doi:10.1029/2024GL114318; arXiv:2412.03795. https://arxiv.org/abs/2412.03795 **[V]**
- 5-day step, 19 levels. Forced by hfds, its anomaly, and wind stress. MSE loss over 4 autoregressive steps.
- Stable for 400 yr under repeat forcing. "Strict conservation is not imposed" but global drift is tiny.
- **Under-estimates forced trends:** 20-50% too weak at most depths over 8 yr. With an idealized linear hfds ramp, the OHC response is too weak.
- Adding cumulative heat-flux forcing as an input, or predicting tendencies, fixed the trend but made the model unstable after 50-80 yr (Figs. S23, S24, S27).
- Note the sign: in ocean-only mode the failure is too little uptake in the interior state per unit flux. In our setup global OHC is forced to match hfds, so the open question is where the heat goes vertically, and whether that leaves SST too cold, which in turn lets the atmosphere keep pumping heat in.

### 2.4 Subel & Zanna (2026), paleoclimate out-of-sample test for ocean emulators
arXiv:2608.13494. https://arxiv.org/abs/2608.13494 **[V]**
- Samudra-type full-depth emulators reproduce the pattern of the forced response but only about 0.6-0.8 of its amplitude. They "fail to represent the slow, self-driven evolution of the ocean interior" and suppress deep heat accumulation.
- Responses to individual forcings (hfds, tau) add linearly. SO skill is the most seed- and epoch-dependent.
- **Test RMSE does not predict response skill across checkpoints.** Selecting by RMSE is unreliable for forced response.

### 2.5 ACE2
Watt-Meyer et al. (2024/2025), *npj Clim. Atmos. Sci.* 8, 205; arXiv:2411.11268. https://arxiv.org/abs/2411.11268 **[V]**
- **Hard correctors:** positivity; global dry-air mass (uniform p_s shift); global moisture (multiplicative scaling of precipitation); column moisture (advection taken as the residual).
- **Does not conserve atmospheric energy.** The paper says this is because the budget is complex and the reference models themselves do not close it.
- Response to separately changing SST and CO2 is not fully realistic.
- Checkpoints are selected by time-mean climate RMSE from inline inference. The loss covers only 2 steps.

### 2.6 ACE2-SOM
Clark et al. (2024/2025), *JGR:MLC*, doi:10.1029/2024JH000575; arXiv:2412.04418. https://arxiv.org/abs/2412.04418 **[V]**
- A differentiable slab ocean: ρc h dTs/dt = F_net + Q, with a prescribed Q-flux. The Q-flux is a classic flux-adjustment analogue, derived from a prescribed-SST run.
- Equilibrium climates are accurate.
- In abrupt 4xCO2 the atmosphere jumps to the new equilibrium too fast and **violates global energy conservation**: column MSE tendency does not match the net boundary flux.
- **Even the realistic slab warming rate "is not occurring for the right reason": F_net comes out right only through compensating biases in its components** (Fig. 8d). Lesson: decompose hfds.

### 2.7 Clark et al. (2026), "Disentangling the effects of SST and CO2 in global ML weather-climate emulators"
arXiv:2606.07928. https://arxiv.org/abs/2606.07928 **[V]**
- **Energy corrector (Appendix A):**
  - e = c_v T + L_v q + g z.
  - Enforces Δ⟨e⟩/Δt = F_net + H_o, where F_net = R_toa − R_sfc + LH + SH + L_f·P_frozen.
  - H_o is a constant "unaccounted heating" taken from the reference model (1.13 W/m² for SHiELD).
  - The correction is a globally uniform δT. It is applied only in the multi-step fine-tuning phase.
- **Main result:** the fix for wrong transient response was training data that decorrelates SST and CO2 ("random-CO2" runs), not the corrector.
  - With that data, the model conserved energy approximately even without the constraint.
  - The corrector helps somewhat without that data but is "too crude", because it "does not guarantee accurate prediction of the boundary energy fluxes".
- Implication for us: an atmospheric energy fixer alone will not fix a wrong surface-flux partition. The fluxes themselves must be right.

### 2.8 Chapman, Schreck & Sha (2026), "Hard conservation correctors can hide a degrading model when training autoregressive emulators"
arXiv:2607.18416. https://arxiv.org/abs/2607.18416 **[V]**
- In CAMulator/CREDIT, supervising the corrected output of a multiplicative water fixer created a scale degeneracy: the raw precipitation amplitude drifted (the needed correction grew from 2.4% to 24%) while the corrected output still looked perfect.
- **Fix:** supervise the pre-correction prediction and add a soft penalty on the raw imbalance, (r−1)², with weight 0.1. Keep the hard fix only for the delivered field.
- **Diagnostics:** track the size of the applied correction and the raw residual.
- Directly relevant to any hfds offset or OHC fixer we add. Also relevant to ACE's own precipitation and energy fixers, which shape LHF and hfds.
- Related: **Sha et al. (2025)**, *JAMES* 17, e2025MS005138, "Improving AI weather prediction models using global mass and energy conservation schemes" **[R]**, cited in Chapman 2026 and Clark 2026. It reports that energy and mass fixers slightly improve skill and stability.

### 2.9 ACE2-NEMO
Antonio, Strommen, Ortega & Christensen (2026), arXiv:2603.28704. https://arxiv.org/abs/2603.28704 **[V]**
- ACE2-ERA5 coupled to the dynamical NEMO ocean with no fine-tuning.
- **Needed:** bulk formulae over sea ice (ACE2 sensible heat flux over ice was inconsistent with the temperature gradient) and NEMO's global freshwater-balance fixer (nn_fwb). Without it, SSH drifted by about −1 m/yr.
- Control runs: stable, no obvious global drift; deep ocean cools slightly.
- Historical runs: SST falls after 1980, traced to ACE2 over-reducing downward shortwave over ocean, i.e. a wrong forced trend in one flux component.
- Weak ENSO, attributed to weak wind-SST and radiative feedbacks.
- Lesson: errors in the forced trend of individual ML flux components drive the coupled heat budget. The authors used a global flux fixer for water, not for heat.

### 2.10 DLESyM
Cresswell-Clay et al. (2024/2025), *AGU Advances*, doi:10.1029/2025AV001706; arXiv:2409.16247. https://arxiv.org/abs/2409.16247 **[V]**
- An SST-only ocean U-Net with a 4-day step, trained separately. 1000-yr runs with negligible T2m/SST drift and no physical constraints.
- ENSO amplitude is weak.
- No subsurface ocean and no forcing, so not informative about OHU.

### 2.11 Others (not read here)
- **Beucler et al. (2021)**, "Enforcing analytic constraints in neural networks emulating physical systems", *PRL* 126, 098302; arXiv:1909.00912 **[V]**
  - Hard constraint layers (some outputs computed as residuals) enforce energy and mass conservation to about 1e-9 at no more than 3% MSE cost. Soft loss constraints trade MSE against constraint violation.
  - Constraints reduce error in the variables that enter the constraint.
  - **Constraints do not guarantee generalization far outside the training data.**
  - Residual outputs carry systematic bias unless up-weighted in the loss.
- **NeuralGCM** (Kochkov et al. 2024, *Nature*): hybrid dynamical-core and ML atmosphere with prescribed SST. About one third of climate runs went unstable before 30 yr (per ACE2 paper **[V]**). No ocean.
- **LUCIE** (Guan et al. 2024), **Spherical DYffusion** (Rühling Cachay et al. 2024): atmosphere-only, prescribed SST **[R]**. Not informative about OHU.
- **Wang et al. (2024)**, arXiv:2406.08632: coupled atmosphere-upper-ocean (300 m) emulator stable for about 6 months, for seasonal prediction **[R]**, cited in SamudrACE.
- **OceanNet** (Gray et al. 2024): regional Gulf Stream neural-operator surrogate **[R]**.
- **ORCA** (Guo et al. 2024), **Ola** **[R]**: not checked.
- **FloeNet** (Gregory et al. 2026, arXiv:2603.12449): mass-conserving SIS2 sea-ice emulator that generalizes across climates when given correct fluxes **[A]** (title, abstract, and citations in Clark 2026). Possibly relevant to the spurious SO sea ice, since Samudra's sea ice is not mass-conserving.

### 2.12 What the ML literature says, in one paragraph
- No published coupled ML emulator has yet reported forced (historical or 1%CO2) OHU against its parent model. SamudrACE and SamudrACE-E3SMv3 are pre-industrial control only and explicitly defer forced response. Our problem is therefore at the frontier.
- Known failure modes that fit our symptoms:
  - Ocean emulators misplace forced heat vertically and damp the interior response (Dheeshjith 2025; Subel & Zanna 2026).
  - ML atmospheres get net surface flux right through compensating component errors, and have wrong forced trends in individual components, e.g. SW over ocean (Clark 2025; Antonio 2026).
  - Atmospheric energy correctors fix closure but not the boundary-flux partition (Clark 2026).
  - Correctors used inside training can hide drift (Chapman 2026).
  - RMSE-based checkpoint selection does not identify response skill (Subel & Zanna 2026; Wu 2026 for ENSO).

---

## 3. Techniques that apply to our case

### 3.1 Diagnostics to localize the source (do these first)
1. **Three-way global budget (Irving et al. 2021 style):**
   - Compare OHC tendency, integrated hfds, and N_TOA minus atmospheric total-energy tendency (using the Clark 2026 e_ACE definition, with E3SMv3's 0.09 W/m² residual).
   - If hfds is too high but N_TOA is right, the atmosphere is leaking energy into the ocean (atmosphere non-closure).
   - If N_TOA is also too high, the coupled climate has a TOA/feedback problem.
2. **Gregory-plane regressions (Gregory 2000; Kuhlbrodt & Gregory 2012; Winton 2010):**
   - Regress N and hfds on global-mean SST/T2m anomaly to get emulator vs. E3SM kappa (OHUE) and the effective feedback parameter λ.
   - kappa too high (heat too deep, surface too cold) points to the ocean emulator.
   - Effective λ too small (weak flux damping of SST warming) points to ACE.
3. **Decomposed flux bias by latitude band and component:**
   - Components: SW net, LW down, LW up, LH, SH; over open ocean vs. sea ice.
   - Show mean bias and trend bias, especially for SO bands 50-70S (Clark 2025 Fig. 8d approach; Antonio 2026 Fig. 8).
4. **Swap / one-way experiments (attribution):**
   - (a) ACE forced by E3SM historical SST and sea ice (AMIP-like) for 40 yr. Compare its hfds time series to E3SM's. If it already has excess hfds and trend, the atmosphere is the source.
   - (b) Samudra forced by ACE-AMIP fluxes from (a). If OHC is excess here but not with E3SM fluxes, the cause is ACE flux bias acting through Samudra.
   - (c) Samudra forced by E3SM fluxes plus a uniform +ΔQ. Measure the SST and the vertical distribution of the response (Dheeshjith S16 style). If SST response per W/m² is too small and the heat sits too deep, Samudra kappa is too high.
   - (d) Local flux-SST feedback: regress hfds anomalies on SST anomalies per grid cell in the coupled emulator vs. E3SM.
5. **Correction-size monitoring** for any fixer (Chapman 2026): log the raw residual and the applied correction, not only the corrected budget.

### 3.2 Inference-time correctors

| Option | Pros | Cons | Circularity |
|---|---|---|---|
| Global hfds offset or Sausen flux adjustment (constant, or seasonal climatology by zone) | Cheap; leaves anomalies (ENSO, seasonal skill) untouched; long CMIP2/3 history | Fixes the mean only, not a growing trend from a feedback error; hides the cause; may not help SO sea-ice regimes (Egger 1997) | Non-circular **only if** derived from the pre-industrial control or the training period (e.g. coupled-emulator pre-industrial control minus E3SM pre-industrial control hfds), not from the historical OHC target |
| OHC restoring or nudging toward a target | Guarantees the trend | Destroys the energy-budget meaning; circular | **Circular, avoid** |
| Atmospheric total-energy fixer (Clark 2026), with E3SM residual H_o | Physically motivated; already in ACE2S; makes the TOA, atmosphere and surface budget consistent | Does not fix the flux partition; can hide drift if trained on corrected output (Chapman) | Non-circular |
| Surface-flux damping term (add −γ(SST − SST_clim) to hfds, i.e. an extra feedback) | Adds restoring | Changes sensitivity and the forced trend; this is tuning | Circular-ish |
| Anomaly coupling (atmosphere sees E3SM SST climatology plus emulator anomalies, or the ocean gets E3SM hfds climatology plus ACE anomalies) **[R]**, a classic remedy for mean-state drift in seasonal prediction | Kills mean-bias feedback loops; keeps ENSO and variability | Trends then rely on correct anomaly-flux trends, so it does not fix a trend error; sea-ice edge handling is awkward | Non-circular if the climatology comes from training years |

### 3.3 Training-time options
- **Coupled fine-tuning with longer windows** (Wu 2026, atmosphere up to 41 steps). Lengthen ocean windows to many 5-day steps, e.g. with pushforward or truncated backpropagation through time.
- **Budget losses:** a soft loss on area-integrated hfds (global and zonal bands) and on cumulative heat over the coupled rollout, applied to training years only.
  - Supervise raw predictions and add an imbalance penalty (Chapman 2026).
  - This targets the exact quantity that is wrong without using the test-period OHC.
- **Train the ocean on coupled-emulator fluxes** (exposure-bias / DAgger-style): roll out ACE with ocean ground truth or emulator state and train Samudra on the fluxes ACE actually produces, including its biases. This is what SamudrACE coupled fine-tuning partly does, over 20-day windows only.
- **Data diversity for response** (Clark 2026 lesson): add ocean-only training samples with perturbed or decorrelated flux forcing (e.g. E3SM ocean runs with flux perturbations, or 1pctCO2/abrupt segments) so that Samudra learns the correct vertical distribution and SST response per W/m². Cumulative-flux inputs help trends but destabilize the model (Dheeshjith 2025).
- **Stochastic coupled training (CRPS/energy score):** improves variability and avoids collapsed regimes (Wu 2026). Effect on OHU is untested.
- **Checkpoint selection on physically meaningful long-run metrics** (pre-industrial control OHC and hfds drift, Gregory-plane kappa and λ on held-out training-era data) instead of RMSE (Subel & Zanna 2026; Wu 2026).

---

## 4. Ranked: five most promising non-circular fixes for our setting

The usual circularity trap is to tune any knob (offset, damping, checkpoint) against the 40-yr historical OHC trend we evaluate on. Every option below derives its correction or selection from the pre-industrial control or training-period data, or from physics closure.

### 1. Coupled fine-tuning with a budget-aware loss on longer coupled windows
- **What:** extend the joint fine-tuning ocean window (e.g. 8-24 ocean steps, using pushforward or detached early steps). Add soft losses on (i) global and zonal-band integrated hfds and (ii) cumulative heat input over the window, against E3SM training-period truth. Supervise raw (pre-correction) outputs and log correction sizes (Chapman 2026).
- **Pros:**
  - Targets the actual error, coupled flux, at its source.
  - Uses only training years.
  - Also constrains the flux-SST feedback that short windows cannot see.
  - Compatible with keeping ENSO and seasonal skill, since the loss stays multi-variable.
- **Cons:**
  - Expensive.
  - Excess OHU develops over decades, so even 4-month windows may not expose it.
  - Risk of over-weighting global means at the cost of patterns.

### 2. Pre-industrial-control-derived flux adjustment (Sausen 1988), seasonal and zonal, applied to hfds at the coupler
- **What:** run the coupled emulator for pre-industrial control conditions, or replay the coupled training period. Compute the climatological hfds bias vs. E3SM pre-industrial control (or training years) by month and latitude band, or a smoothed 2D map. Subtract it at inference. Freeze it before looking at the historical OHC.
- **Pros:**
  - Cheap and transparent.
  - Anomalies, ENSO and seasonal prediction are untouched.
  - Long GCM precedent.
  - Isolates whether the excess is a mean-state bias or a trend/feedback bias, because the residual after adjustment is the feedback part.
- **Cons:**
  - Cures symptoms; criticized for hiding errors.
  - Does nothing for a wrong sensitivity, i.e. a trend that grows under forcing.
  - Can misbehave near SO convection and sea-ice thresholds (Egger 1997).
  - Needs a pre-industrial control or control-like emulator run (the setup above exists for E3SMv3).

### 3. Localize first, then fix the guilty component (ocean kappa vs. atmosphere λ / flux partition)
- **What:** run the Section 3.1 diagnostics (Gregory-plane kappa and λ, swap experiments (a)-(c), component and zonal flux decomposition).
  - If Samudra kappa is too high (heat too deep, SST lagging, as in Kuhlbrodt & Gregory 2012): retrain or fine-tune the ocean with flux-perturbation data and deep-layer losses.
  - If ACE's surface-flux response to SST is too weak, or a component trend (e.g. SW down) is wrong: add perturbed-SST or decorrelated training data (Clark 2026) and component-wise flux weighting.
- **Pros:** fixes the cause, not the symptom; the most robust option for forced trends.
- **Cons:** more work; may need new E3SM data (perturbed-flux ocean runs, AMIP+ΔSST).

### 4. Atmospheric total-energy closure plus TOA-consistency, trained with raw supervision
- **What:** ensure the ACE2S energy corrector (Clark 2026), with E3SMv3 H_o = 0.09 W/m², is active in both training and coupled inference. Verify that the global hfds excess also appears in N_TOA. If it does not, atmospheric leakage is feeding the ocean, and closure alone fixes it. Follow Chapman 2026: supervise pre-correction outputs and penalize the raw residual.
- **Pros:** physically principled; non-circular; cheap if already implemented; removes one possible spurious source.
- **Cons:** cannot fix a wrong flux partition or a wrong TOA (Clark 2026 calls it "too crude"); a uniform δT may move SST-flux relations slightly.

### 5. Stochastic coupled fine-tuning with checkpoint selection on pre-industrial-control energy metrics (with anomaly coupling as a fallback)
- **What:** use CRPS/energy-score coupled training (Wu 2026). Select checkpoints by long inline coupled pre-industrial control or training-era runs, scored on OHC drift, kappa and λ, and SO sea-ice extent, not on RMSE. If a mean-state feedback loop is confirmed (e.g. SO cold SST leading to more heat flux and then spurious ice), test anomaly coupling with the training-period climatology.
- **Pros:**
  - Selection is non-circular and catches failure modes that RMSE misses (Subel & Zanna; Wu).
  - Stochasticity improves MIZ and ENSO variability.
  - Anomaly coupling is a standard way to break bias feedbacks while keeping ENSO.
- **Cons:**
  - Selection is a weak lever if all checkpoints share the bias.
  - Anomaly coupling complicates the sea-ice edge and can hide trend errors.

**Do not use** (circular): an hfds offset or OHC restoring tuned to the historical E3SM OHC trend; selecting checkpoints by historical OHC ratio; a SST-damping coefficient tuned to the historical trend.

---

## 5. Key URLs
- SamudrACE: https://arxiv.org/abs/2509.12490
- SamudrACE-E3SMv3: https://arxiv.org/abs/2608.10277
- Samudra: https://arxiv.org/abs/2412.03795
- Subel & Zanna 2026: https://arxiv.org/abs/2608.13494
- ACE2: https://arxiv.org/abs/2411.11268
- ACE2-SOM: https://arxiv.org/abs/2412.04418
- Clark et al. 2026 (energy corrector): https://arxiv.org/abs/2606.07928
- Chapman et al. 2026 (corrector pitfalls): https://arxiv.org/abs/2607.18416
- ACE2-NEMO: https://arxiv.org/abs/2603.28704
- DLESyM: https://arxiv.org/abs/2409.16247
- Beucler et al. 2021: https://arxiv.org/abs/1909.00912
- Sausen et al. 1988: https://doi.org/10.1007/BF01053472
- Irving et al. 2021: https://doi.org/10.1175/JCLI-D-20-0281.1
- Sen Gupta et al. 2013: https://doi.org/10.1175/JCLI-D-12-00521.1
- Hourdin et al. 2017: https://doi.org/10.1175/BAMS-D-15-00135.1
- Mauritsen et al. 2012: https://doi.org/10.1029/2012MS000154
- Kuhlbrodt & Gregory 2012: https://centaur.reading.ac.uk/28951/
- Gregory 2000: https://doi.org/10.1007/s003820000059
- Winton et al. 2010: https://doi.org/10.1175/2009JCLI3139.1
