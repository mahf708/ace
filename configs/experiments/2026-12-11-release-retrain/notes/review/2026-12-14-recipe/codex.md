**I would stay on the two-member track, make the no-CFT system a serious release candidate, and change one aspect of how we fine-tune the atmosphere.** I would also give considerably more attention to the ocean's vertical redistribution of heat.

I read the campaign documents and recomputed several diagnostics directly from the runs that finished after the last log entry. There are some genuinely interesting new results.

## 1. The two-member ocean is already telling us something

The early coupled screens have now finished. These are ten-year runs with the rc3 atmosphere, six inference seeds each. I computed Niño3.4 SD using the manuscript E1 estimator.

| Ocean | Niño3.4 SD (K) | OHU 0–700 m | OHU >2000 m | Spurious ice |
|---|---:|---:|---:|---:|
| E3SM | — | 0.171 | −0.004 | — |
| Se50 | 1.05 | 0.291 | +0.090 | 0/6 |
| 2m s1 e15 | **1.12** | 0.394 | −0.229 | 4/6 |
| 2m s2 e15 | 0.84 | 0.336 | +0.084 | **0/6** |
| 2m s3 e15 | 1.09 | 0.088 | +0.024 | 5/6 |

OHU is in W m⁻² of Earth surface.

These are immature checkpoints, so I would keep all three training. But the enormous spread is important.

**The problem with the three-member oceans is unlikely to be entirely attributable to 0301c.** The same qualitative pathologies are present without it. Seed 3 at e10 produced up to 4.33 million km² of spurious ice. Seed 1 at e15 has reasonable-looking total uptake partly because excessive upper-ocean warming is offset by deep cooling.

I increasingly suspect that Se50 was a particularly fortunate realization of an ocean training recipe with substantial seed sensitivity.

I would add **three more two-member ocean seeds now**, spaced widely apart in seed space, say 101, 201 and 301. At the campaign's estimated 30 node-hours each, this is inexpensive insurance. The current adjacent seeds also share much of their sampling sequence because of the `seed + epoch` sampler.

## 2. The latest CFT results change my interpretation

I recomputed the following from the completed 1990-start, eight-member, 40-year ensembles.

| System | Niño SD | Lag-12 ACF | OHU ratio | 1990–2009 SST trend error |
|---|---:|---:|---:|---:|
| rc3 | 1.169 | −0.449 | 1.21 | −0.090 |
| a3e6 + Se50 | 0.945 | −0.343 | 1.10 | −0.069 |
| bS2e2 | 1.033 | −0.453 | 1.12 | −0.114 |
| bD2e2 | 1.118 | −0.455 | 0.99 | −0.116 |
| **bD2e4** | **1.183** | −0.478 | **1.07** | **−0.064** |

Trend errors are K/decade.

**bD2e4 is the most interesting new result.** The ENSO recovery survives to the final epoch, and the historical trend regression disappears. Its damping is 2.217, just outside the registered band, and it remains an inadmissible deterministic-partner experiment.

But it suggests that ENSO restoration and the warming regression are separable.

I would immediately run the matched **bS2e4 and bS1e4 40-year controls**, despite their unimpressive ten-year screens. We now have ample evidence that those screens are poor amplitude rankers.

There is also evidence that the deterministic partner matters. The direct paired bD2e2 minus bS2e2 amplitude difference is **+0.108 ± 0.037 K** across inference seeds. That deserves an explanation, although one training seed cannot establish a recipe-level effect.

## 3. What I think we're missing about ENSO

### The amplitude deficit persists without historical forcing

The piControl runs have finished. I extracted the Niño diagnostics from the two uninterrupted 70-year realizations.

| System | Run 1 SD | Run 2 SD |
|---|---:|---:|
| E3SM target | 1.20 | 1.20 |
| rc3 | 1.19 | 1.08 |
| a3e6 + Se50 | **0.82** | **0.91** |

That makes the weak ENSO of a3e6 considerably harder to dismiss as an unusual historical window, volcanic forcing issue, or choice of reference member.

### The missing ingredient may be coherent weather forcing

I extended the existing residual equatorial Pacific wind-stress diagnostic to look at persistence and variance after temporal averaging. These are 1990-start 40-year medians, with stress in 10⁻³ N m⁻².

| System | Monthly residual SD | Lag-1 correlation | 3-month mean SD | 6-month mean SD |
|---|---:|---:|---:|---:|
| E3SM 0101 | 5.34 | 0.32 | 3.81 | 2.91 |
| rc3 | 4.30 | 0.30 | 3.04 | 2.24 |
| a3e6 | 3.61 | **0.20** | 2.33 | 1.67 |
| bS2e2 | 3.86 | 0.23 | 2.68 | 1.96 |
| bD2e2 | 3.94 | 0.28 | 2.72 | 1.94 |

The deficit grows at longer averaging times. This is consistent with the recharge-oscillator diagnostics already in the notes.

I would investigate **how much wind forcing survives averaging over weeks to months**, including its spatial coherence, seasonality and dependence on the ENSO state. The current residual diagnostic also contains unresolved feedbacks, so I would treat this as a mechanism hypothesis.

Increasing global inference noise was a reasonable first experiment. Its failure doesn't settle the question of temporal coherence.

## 4. My favourite new experiment

### Change when the atmosphere is trained during CFT

There is a surprisingly consequential detail in [the CFT generator](configs/experiments/2026-12-11-release-retrain/cft/make_cft_configs.py#L86).

The atmosphere loss is evaluated at a single sampled forecast step.

| Atmospheric step | Probability | Position in the coupling cycle |
|---|---:|---|
| 1 | 25% | Initial state |
| 4 | 25% | Before the first ocean update |
| 21 | 30% | Immediately after the first ocean update |
| 41 | 20% | Immediately after the second ocean update |

The atmosphere takes 20 steps per ocean step. Half the batches therefore optimize before any predicted ocean update, and the other half optimize **exclusively at the first atmospheric step following an ocean update**.

The [training implementation](fme/coupled/stepper.py#L2464) also disables gradients through the intervening unoptimized steps.

This makes the current CFT a rather particular kind of adaptation to coupled states. It may be rewarding the atmosphere for handling the immediate SST update while giving little direct supervision to the subsequent evolution of weather and surface fluxes.

I would try a single modification:

**Keep everything in B unchanged, including the frozen stochastic ocean, and distribute the later atmospheric loss steps throughout the coupling cycle.**

For example, retain the first two outcomes and distribute their remaining 50% probability over steps 21–60.

This is simple to explain in the paper, needs little implementation work, and directly tests a plausible mechanism. Run it alongside ordinary B with identical initialization, training seeds and training data.

I would prioritize this over another joint fine-tune.

## 5. OHU is a bigger problem than the headline suggests

The newly completed bD2e2 tier-2 results illustrate this particularly well.

| Start | Total OHU ratio | >2000 m OHU | E3SM >2000 m |
|---|---:|---:|---:|
| 1950 | 0.82 | −0.002 | −0.018 |
| 1990 | 0.99 | +0.008 | 0.000 |
| 0201 | 1.22 | +0.118 | −0.027 |
| 2040 | 0.98 | **+0.147** | −0.018 |

For 2040, upper-ocean uptake is 0.532 versus E3SM's 0.701 W m⁻². The missing upper-ocean heat almost exactly compensates for excess deep uptake.

This problem occurs across atmospheric choices.

| 2040-start system | Excess OHU below 2000 m |
|---|---:|
| rc3 | +0.218 |
| a3e6 + Se50 | +0.187 |
| bD2e2 | +0.165 |

I also checked whether this was initial-condition adjustment. For a3e6, the excess is +0.084 W m⁻² over the first five annual intervals and **+0.215 thereafter**.

That is a substantial finding. I would make the 2040 depth profile a central diagnostic of every candidate ocean.

My next ocean investigation would be to measure, separately:

- The neural network's predicted heat tendency before correction.
- The heat tendency introduced by the OHC corrector.
- The resulting effective transport across 700 and 2000 m.
- How those quantities change between historical, piControl and warmer initial states.

This would distinguish a learned vertical redistribution problem from a correction-induced problem. I would leave the constant-flux offsets and alternative exponential depths alone given the existing evidence.

## 6. A few more unconventional ideas

In order of how much I would like to try them:

**Shared ocean noise during CFT.** Allow the two atmospheric ensemble members to have independent stochastic realizations, while sharing the ocean's random innovations within each training example. The ocean remains stochastic, frozen and identical to the shipped model. This tests whether independent ocean noise lets the atmosphere rely on its partner to provide ensemble spread. It is a particularly interesting way to investigate why De50 CFT works.

**Train on temporally aggregated fluxes.** Add a small ensemble loss on five-day-mean equatorial Pacific wind stress, the quantity the ocean actually experiences. Preserve the existing instantaneous objective. I would first measure the relevant five-day forecast errors to establish whether this is justified.

**A small ocean training experiment with a vertical heat redistribution loss.** Penalize errors in predicted heat-content increments in a few broad depth bands, evaluated on the existing training targets. This would preserve the global conservation corrector while providing supervision on where the heat goes.

**A factorial noise attribution experiment.** From identical initial conditions, independently vary atmosphere and ocean random streams. Estimate each component's contribution to Niño variance and their interaction. This would make the deterministic-partner result much more interpretable. It is a diagnostic experiment and requires no change to the release recipe.

## 7. Two things to fix before writing the paper

- **SST versus T2m.** [MANUSCRIPT-REPRO.md](configs/experiments/2026-12-11-release-retrain/notes/MANUSCRIPT-REPRO.md) labels the tier-2 historical trend numbers as T2m, whereas [metrics.py](configs/experiments/2026-12-11-release-retrain/eval/metrics.py#L245) computes SST trends. I recomputed T2m independently. The 1990–2009 errors are −0.141 for rc3 and −0.123 for a3e6, compared with the reported SST errors of −0.090 and −0.069. The qualitative improvement survives, but the absolute error is appreciably larger.
- **ENSO reference and estimation.** I would use the E3SM large-ensemble distribution of matched-length windows as the primary scientific amplitude reference, retaining the registered paired comparisons against rc3. A 40-year SD of 1.20 K is a defensible amplitude target. Chasing 0101's unusually strong 1.54 K risks overtuning. Also standardize the smoothing and detrending conventions across the manuscript and campaign tables.

## 8. What I would actually queue

| Priority | Experiment |
|---|---|
| 1 | Three additional widely spaced two-member ocean seeds |
| 2 | bS1e4 and bS2e4 paired 40-year controls |
| 3 | Both two-member atmospheres at e6 against Se50 |
| 4 | Two-member oceans at e30/e40/e50 against a fixed reference atmosphere, with long coupled checks |
| 5 | Best two-member atmosphere × best two-member oceans, without CFT |
| 6 | Ordinary B versus the revised loss-step schedule, frozen winning ocean, two CFT seeds each |
| 7 | Fresh-seed confirmation, held-out members, piControl, uninterrupted historical runs and S2D |

I would preserve the three-member runs already underway, but spend little additional training budget there until a convincing ocean emerges.

I would also formally amend the [evaluation plan](configs/experiments/2026-12-11-release-retrain/notes/EVAL-PLAN.md) to reflect the present ENSO-first priorities. Its original ranking emphasizes May S2D ACC, which could select a different model from the one best suited to the current scientific goals.

---

**My preferred outcome for the paper** is still a two-member stochastic atmosphere and ocean trained independently, followed, if demonstrably beneficial, by a short atmosphere-only fine-tune against the frozen stochastic ocean. Se50 itself is a legitimate two-member fallback if the newly trained oceans cannot reproduce it, provided its provenance is explicit.

The most important change I would make to the campaign is to spend more effort understanding **why physically similar training runs produce such different long-term climates**. The ocean seed sensitivity, the dependence of deep uptake on initial state, and the timing of atmospheric CFT supervision all look more promising than further inference-time tuning.

I performed the additional analysis read-only. No configurations, running jobs or campaign records were changed.
