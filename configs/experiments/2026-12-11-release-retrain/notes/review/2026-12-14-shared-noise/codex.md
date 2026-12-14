**Verdict: the implementation works for the intended frozen-ocean CFT experiment. I would run the experiment, with two changes to the random-number handling.** It is a useful mechanistic ablation, although it cannot by itself establish why deterministic-ocean CFT raised ENSO more.

I reviewed commit `47ca9e7e5`, the training and loss paths, the actual campaign configurations, and the available 40-year evaluation results.

## 1. Is the implementation correct?

For recipe B, yes.

- The grouping matches the interleaved ensemble layout used by `BatchData.broadcast_ensemble`.
- Both Gaussian and isotropic noise are handled correctly.
- The actual stochastic Samudra ocean uses `NoiseConditionedModel`, so the option reaches the intended network.
- Each ocean timestep gets fresh noise, shared within each ensemble pair. Atmospheric members retain independent draws.
- The default behavior, checkpoint state, validation and inference are preserved.

All **132 tests passed** in the two affected test files. I also exercised a small stochastic Samudra–SFNO coupled model with nonzero conditioning weights, a frozen ocean, real optimizer updates, and the campaign's 20:1 timestep ratio.

### Findings

| Severity | Finding |
|---|---|
| **Important for this experiment** | Changing the number of ocean draws shifts subsequent atmospheric random draws between experimental arms. |
| **Important, pre-existing** | Data-parallel ranks can receive identical noise fields despite processing different samples. |
| **Must fix for general use** | Activation checkpointing can silently produce incorrect gradients when the ocean is trainable. |
| Minor | The documentation overstates how much ocean-induced spread is removed. |

**Random-number alignment.** In `fme/ace/registry/stochastic_sfno.py:145–169`, sharing halves the number of ocean draws. Both components consume the same global RNG during training. In my CPU reproduction, the atmospheric draws matched between arms through step 20 and diverged at step 21, precisely when the intervention first matters.

I would generate the original full noise tensor in both arms, then select and repeat the first member's draw when sharing is enabled. I tested this in memory and recovered identical atmospheric draws throughout the rollout and identical first-member ocean draws across arms. This makes the paired comparison substantially cleaner. The current implementation still defines a valid randomized experiment.

**Distributed seeding.** `fme/core/rand.py:20–36` seeds every rank identically. I reproduced identical atmospheric and ocean draws across two CPU data-parallel ranks, with sharing both enabled and disabled. This deserves attention because recipe B uses local batch size one. With synchronized RNG consumption, the entire global batch could share one ocean noise realization in the treatment arm.

I would introduce separate component RNG streams keyed by data-parallel rank, preserving synchronization within spatial-parallel groups. Apply this consistently to both experimental arms.

**Activation checkpointing.** In `fme/coupled/stepper.py:2575–2589`, the noise context exits before `optimization.step_weights()`. When backward is deferred and activation checkpointing recomputes the ocean forward, it draws independent noise instead of shared noise. I reproduced incorrect gradients in all 58 ocean parameter tensors of a small joint-training model. Extending the context through `step_weights()` restored exact gradient agreement.

This does **not** affect your frozen, gradient-accumulating recipe B. I would nevertheless fix it or restrict the option to frozen-ocean training.

**Documentation.** The claim at `stepper.py:2092–2098` that the ocean contributes no between-member spread is too strong. Different atmospheric fluxes still produce different ocean states, and shared stochastic conditioning can modulate those differences. The intervention removes independent ocean innovations.

## 2. Is the original ENSO difference convincing?

I independently recomputed the paired Niño3.4 amplitude differences from the completed 1990-start, 40-year runs, using the E1 monthly SST estimator and matching inference seeds 101–108. All atmospheres were evaluated with Se50.

| Comparison | Mean paired change in Niño3.4 SD | SE |
|---|---:|---:|
| bD2e2 − a3e6 | +0.185 K | 0.065 |
| bS2e2 − a3e6 | +0.077 K | 0.058 |
| **bD2e2 − bS2e2** | **+0.108 K** | **0.037** |

The direct comparison is particularly interesting. **All eight paired members favor deterministic-ocean CFT**, with a nominal paired 95% interval of +0.022 to +0.195 K. Excluding the screened first decade gives +0.117 ± 0.043 K (SE).

That is meaningful evidence for these two checkpoints. It remains one CFT seed per arm, with some epoch-selection optimism. Eight inference seeds characterize uncertainty conditional on the trained models. They cannot establish reproducibility across training runs.

## 3. What does shared noise actually test?

The underlying hypothesis is sensible.

For two members, the fair CRPS implemented in `fme/core/ensemble.py` is

\[
L=\frac{|x_1-y|+|x_2-y|}{2}
-\frac{|x_1-x_2|}{2}.
\]

The second term rewards ensemble separation.

With independent stochastic ocean noise, some atmospheric prediction spread can arise from differences in the ocean boundary conditions. That potentially reduces the incentive for the atmosphere to generate its own stochastic variability.

Sharing ocean noise removes that independent source of separation while retaining the stochastic ocean's marginal behavior for each member. This is an attractive intervention because the ocean weights and architecture stay fixed.

There are three important qualifications.

- **The expected training objective changes.** The pairwise term now measures separation conditional on a common ocean noise history. The ordinary fair-CRPS interpretation for independent samples from the deployed coupled distribution no longer applies. The same issue affects the 10% spectral energy-score component.
- **Only half the sampled losses directly experience the intervention.** Recipe B samples atmospheric steps 1, 4, 21 and 41 with probabilities 0.25, 0.25, 0.30 and 0.20. Only steps 21 and 41 have received a predicted ocean update.
- **There is no gradient through the frozen ocean in this recipe.** Last-step-only optimization and detached rollout states mean the mechanism operates through the distribution of atmospheric inputs and the ensemble loss at the optimized step.

Consequently, the experiment tests whether **independent ocean-induced spread during fine-tuning changes what the atmosphere learns**. It leaves open explanations involving ocean mean-state errors, different deterministic responses to wind and heat flux, and learned ocean feedbacks.

## 4. What I would run

I would retain X10 for the release-relevant two-member track, and add a matched mechanistic comparison using the original a3e6 parent if resources permit.

| Arm | Frozen training ocean | Purpose |
|---|---|---|
| D | De50 | Original deterministic reference |
| S | Se50, independent noise | Original stochastic reference |
| S-shared | Se50, shared noise | Isolate independent ocean innovations |
| S-zero, optional | Se50, zero noise | Separate stochastic conditioning from learned ocean dynamics |

S-zero is a sensitivity experiment. Zero conditioning can be outside the training distribution and need not reproduce the stochastic ocean's conditional mean.

For the mechanistic comparison, hold the atmosphere checkpoint, training span, update count, sampler, learning rate, EMA and evaluation ocean fixed. X10 changes the parent and training span relative to X3/X4, so it answers a valuable additional question about whether the effect transfers.

I would use at least three paired CFT seeds if affordable, preselect the comparison epoch, and evaluate with independent ocean noise at inference.

### Measure the proposed mechanism directly

Before spending much more compute, I would instrument steps 21 and 41 on fixed batches and record:

- Between-member SST and sea-ice spread entering the atmosphere.
- Atmospheric CRPS target and pairwise terms separately, particularly for tropical Pacific wind stress.
- Atmospheric noise-conditioning gradient norms.
- After CFT, atmosphere-alone residual equatorial Pacific wind-stress variability under identical prescribed SST.

The existing [B-epoch diagnostics](configs/experiments/2026-12-11-release-retrain/notes/review/2026-12-13-cft-plan/B-epochs.md) already give reason for caution. At epoch 2, bD2 versus bS2 has atmosphere-alone residual wind noise of 4.17 versus 4.08, while coupled residual wind noise is 3.63 versus 3.71. The simple explanation that deterministic-ocean CFT forces substantially stronger atmospheric weather noise has yet to demonstrate its predicted signature.

I would also retain the ENSO spectrum, lag-12 autocorrelation, heat uptake and SST trend guards. Raising amplitude alone can conceal a worse oscillation period or climate response.

**Bottom line:** I like the intervention. I would fix RNG alignment, address data-parallel noise duplication, and run it. A replicated recovery of the D–S amplitude gap accompanied by increased atmosphere-alone stochastic wind forcing would be compelling mechanistic evidence. A recovery in ENSO amplitude alone would establish a useful training technique while leaving the physical explanation open.

All additional model checks were performed on CPU with small synthetic models. I did not modify repository files or launch training jobs.
