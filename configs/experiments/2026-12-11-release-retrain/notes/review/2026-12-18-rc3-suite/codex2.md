**I would change my recommendation substantially.** Part 4 needs a convincing evaluation of the released emulator and a demonstration of what its speed makes scientifically possible. The mechanistic ENSO experiments, correction ablations and forcing interventions I suggested earlier are excellent material for the companion papers. I would still produce them, but they should not determine the overview's submission date.

## 1. The missing story is climate memory

The manuscript already contains the ingredients for a much stronger organizing argument:

**SamudrACE reproduces many instantaneous and seasonal properties of E3SM, but the persistence of anomalies across multiple timescales is a recurring weakness.**

| Timescale | Evidence already available |
|---|---|
| Days | Realistic hot-day intensity, insufficient clustering |
| Seasons | Useful ENSO predictions, substantially different forecast drift |
| Years | Correct ENSO amplitude, excessive biennial power |
| Decades | Deficient annual ocean variability and historical trend spread |
| Longer | Excess abyssal warming, poor subpolar subsurface prediction |

This connects all three applications and gives the full-depth ocean a scientific purpose beyond architectural novelty. It is a hypothesis worth testing across timescales. The evidence does not establish a common mechanism.

## 2. The run that would most change my mind

**A large, initialized ocean-memory experiment against withheld E3SM trajectories.**

Take perhaps 40 November starts spanning contrasting ENSO and North Atlantic states. Run ten-member, five-year ensembles with:

- The correct atmosphere and ocean.
- Identical atmosphere and SST, but subsurface temperature and salinity anomalies exchanged between seasonally matched starts.
- Correct ocean, randomized atmospheric initial conditions.

Use physically compatible anomaly substitutions and monitor initialization shocks. Evaluate Niño3.4, equatorial recharge, North Atlantic heat content and global heat uptake against the unmodified E3SM trajectories.

How much predictive information does the learned ocean actually retain, where, and for how long? Does destroying subsurface memory destroy forecast skill? The manuscript's discarded discussion already suggests the prescribed-flux version. I would do both.

That experiment is more distinctive than another equilibrium-sensitivity estimate.

## 3. What changes in the seven figures

| Figure | Recommendation |
|---|---|
| **3 — Transient climate** | Add historical-minus-held CO₂ and piControl drift. Repeat C37's beyond-2039 precipitation test using rc3 ENS25. The apparent recovery of temperature fidelity alongside deteriorating precipitation could be a headline. |
| **4 — Heat uptake** | Replace the predominantly no-ramp comparison with released rc3, multiple E3SM references, and drift-adjusted depth partition. New ramped results give 0.427 versus 0.360 W/m², strengthening C13. |
| **5 — Physical response** | Replace panel c's mismatched SST protocols with the existing piClim-style comparison. The excess survives, approximately 1.5×. Add the nonlinear SST damping curve as a compact second demonstration. |
| **6 — Ensembles** | Add variability ratios as a function of averaging duration using long controls. Updated historical trend spread is 0.48 of T3, strengthening C18. |
| **7 — Prediction** | Replace no-ramp throughout. May/November become 0.729/0.786. May year-two falls from 0.379 to 0.285, weakening C28. Include held-out E3SM verification separately. |

Keep extremes for C19 and S1. Reserve detailed MJO, tropical cyclones, feedback decompositions and the CO₂ ladder for companion papers or SI.

## 4. What a tough reviewer will ask

- **Can I reproduce every headline with the downloadable release?** Currently several central figures use earlier configurations.
- **Does the emulator generate the right low-frequency variability intrinsically?** Historical ensembles confound initialization, forcing and internal dynamics. Prioritize long piControls.
- **Is apparently accurate TCR a cancellation of excessive forcing, incorrect damping and excessive uptake?** The paired 1% and fixed-SST experiments can address this.
- **Does the emulator generalize to a different forcing history at concentrations it has seen?** Add a slow ramp, plateau and reversal entirely within 313–473 ppm. Independent E3SM verification remains the missing reference.

**Checked:** the overview, section sources, claims ledger, paper allocation, meeting outline, and `later_drafts/discussion_outlook.tex`, against the rc3 generator, ENS25 summaries, Figure 4 and 7 tables and response diagnostics. The proposed memory experiment is new. Both repositories and all jobs were left untouched.
