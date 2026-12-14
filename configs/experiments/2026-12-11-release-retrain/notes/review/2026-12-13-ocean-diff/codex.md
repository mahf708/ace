# Review — Se50 versus the retrained Samudra oceans

## Executive verdict

**Se50 trained with the fixed sampler. The central premise of the proposed experiment is wrong.** The sampler bug was real, but the old campaign already documented that Se50's checkpoint records the wrong training-code SHA.

I would retain Se50 for release, prioritize `ocn-2m`, and redirect most of the proposed sampler investigation toward training-seed variance, member composition and deep-ocean heat uptake.

Below, `N` and `O` denote your new and old campaign directories. Code paths are relative to the repository root.

## 1. Training provenance and sampler audit

### The decisive evidence

`O/notes/provenance/B4e3+Se50.yaml:71–93,128,136` explicitly records:

- Se50 trained November 15–16, job 61246369, with **`src/COMMIT = e303746b3`**, corroborated by `steps.log`.
- The checkpoint's `02defb62b` is a known metadata discrepancy.
- The released ocean has identical weights to that training checkpoint. I independently verified the local `ocean.tar` MD5 against the recorded `61c459bb49e1ad4208941717d42e6de0`.

The launch configuration independently corroborates this (`O/LOG.md:349`, `O/sbatch/bundles-20261102.sh:43–45`, `O/notes/CAMPAIGN-HISTORY.txt:1602–1606`).

The explanation is straightforward. The launcher imports an archived source tree through `PYTHONPATH`, whereas `TrainingJob.from_env()` obtains its SHA using `git rev-parse --short HEAD` in the working directory (`O/sbatch/submit.sh:171–177`, `O/sbatch/node-train.sh:27–29,46–49`, `fme/core/training_history.py:22–27,97–105`).

The same discrepancy occurs now. Noramp actually launched at `5b0e6cb87`, and 2m at `ce3ebad43`. Both have the identical `fme` Git tree `2ec990835` as `0e7c12fab` (`N/runs/ocn-{noramp,2m}-s1/job/starts.log:1`).

### What each sampler actually does

| Per epoch | Buggy `02defb62b` | Fixed `e303746b3`, including Se50 |
|---|---:|---:|
| Local batch | 2 | 2 |
| Draws per rank | 1,642 | 1,642 |
| Independent window draws globally | 1,642 | 6,568 |
| Effective window batch | 2 | 8 |
| Optimizer updates | 821 | 821 |
| Expected unique windows, two members | 1,553 | 5,289 |

The old sampler uses `RandomSampler` with common global RNG initialization. The fix draws one sequence and partitions it by rank stride. Integer division discards two requested draws. Both current experimental arms confirm 821 batches (`e303746b3`, `fme/core/generics/sampler.py:35–57`, `fme/core/rand.py:20–36`, `N/runs/ocn-{oldsamp,2m}-s1/out.log:239`).

“Four times the distinct data” overstates the difference. For replacement sampling, expected unique coverage is \(N[1-(1-1/N)^k]\). With 14,600 eligible windows, the ratio is **3.41×**. The three-member pool has 21,895 windows and approximately 5,675 unique draws per epoch (`N/runs/ocn-2m-s1/out.log:47,120`, `N/LOG.md:15`).

Under independent-window assumptions the bug quadruples the data-gradient variance and doubles its standard deviation. At unchanged LR, each independent window contributes roughly four times the nominal gradient weight. AdamW's adaptive normalization precludes interpreting this as exactly four times the parameter update. Gradient accumulation is over rollout steps, with one optimizer and EMA update per batch (`N/configs/ocn-2m-s1.yaml:334–349`, `fme/ace/stepper/single_module.py:1992–2005,2096–2109`, `fme/core/generics/trainer.py:582–590`).

**One remaining RNG concern:** CUDA seeding is shared across ranks. Samudra draws on-device noise, so synchronized ranks can also share noise realizations. The sampler fix separates windows without explicitly separating training noise streams. Verify with per-rank window and noise hashes before claiming eight independent stochastic contributions (`fme/core/rand.py:29–36,55–64`, `fme/ace/registry/m2lines.py:114–123`, `fme/ace/registry/stochastic_sfno.py:135–155`).

## 2. Other code differences

I audited the requested `02defb62b..0e7c12fab` diff and the more relevant `e303746b3..0e7c12fab` subset.

| Severity for this comparison | Change and assessment |
|---|---|
| **High, ramp arms only** | Freezing ramp caps ice using predicted SST and salinity and subsequently zeros ice volume. This changes training gradients and autoregressive states. SST guard is disabled (`190f4ab3f`, `ab273596c`, `fme/core/corrector/ocean.py:170–191`, `N/configs/ocn-s1.yaml:551–554`). |
| **High historically, eliminated here** | Replacement sampler and epoch forwarding were already fixed in Se50 (`e303746b3`). |
| **Medium potential, low actual** | Atmosphere energy correction gained derived shortwave, CO₂ profiles, learned heating/flux and aerosol terms. These are opt-in. The ordinary uniform temperature correction remains (`488a9841b`, `2d71a2ecc`, `2a587b9b9`, `74f2477c6`, `4ce6d1387`, `d6f587116`, `5d88cc496`, `fme/core/corrector/atmosphere.py:811–845,1418–1425`). |
| **Low** | Corrector-only forcing overrides, noise scaling and deterministic inference. Standard evaluation shares the release override, ramp `[2,8]`, noise 1, zero hfds offset and 250 m profile (`3219b3f2c`, `3f3cb1c2c`, `1070e2a6f`, `N/eval/common.py:133–150`, `N/torchcmp/rc3/configs/evaluator.yaml:35–83`). |
| **Low** | Training forcing jitter defaults empty, expanded warm-start initialization is optional, learned-corrector parameter registration defaults empty, and metric serialization changes logging (`8bd5f752d`, `75f08290d`, `fme/core/corrector/registry.py:147–159`, `234bb406e`, `2d091e194`). |
| **None identified** | No other implementation changes to Samudra, ensemble-loss mathematics, optimizer, EMA, normalization or time buffering in the requested diff. Ocean buffering defaults to zero (`02defb62b..0e7c12fab`, `fme/ace/data_loading/config.py:80–82`). |

Outside Git, Torch changed from 2.10 to 2.14.1. Your inference comparison supports small aggregate differences but cannot establish training equivalence (`N/LOG.md:10,16`). I rank this below member composition.

## 3. Ranked explanations

### 1. Training variability and deep-ocean redistribution — high priority

The strongest common signal is **excess heat storage below 2,000 m across all six retrains**.

| 1990 start, W/m² | rc3 | Ramp s1/s2/s3 | Noramp s1/s2/s3 |
|---|---:|---:|---:|
| Below 2,000 m | 0.042 | 0.080 / 0.216 / 0.142 | 0.143 / 0.140 / 0.164 |

E3SM is approximately zero. Particularly concerning, o2 matches rc3's total OHU while storing 0.255 versus 0.437 above 700 m. Its apparent success involves compensating errors (`N/eval/results/{rc3,arc3-o1e50,arc3-o2e50,arc3-o3e50,arc3-onr1e50,arc3-onr2e50,arc3-onr3e50}.json:271–286`).

Noramp-3's near-pass also conceals extreme ice. Its two largest 1990 ice excursions coincide with its two lowest member OHUs (`N/eval/results/arc3-onr3e50.json:196–211,259–270,395–396`).

I would investigate vertical redistribution before further tuning surface-flux offsets. The common hfds accounting bias explains some absolute excess, but cannot alone explain these differences under identical coupled settings (`N/LOG.md:399–409`).

### 2. Adding 0301c — plausible, presently unproven

The segments are concatenated by sample count, so together they contribute approximately one-third of draws. At fixed epoch size this reduces exposure to each original member by one-third (`N/make_configs.py:82–106`, `fme/core/dataset/concat.py:15–36`, `N/LOG.md:14–15`).

The old scratch 0301 had distinctive ice physics and anomalous circulation. **Those findings cannot be transferred to 0301c.** CFS 0301c has different code, ordinary-looking global TS and coarsened AMOC within the six-member range (`O/LOG.md:346,3628,3687`, `N/LOG.md:227`).

For atmosphere, the observed L6 shift warrants investigation, although the CO₂-clock explanation remains speculative. Removing 0301c tests omission, not substitution of the unavailable original realization (`N/LOG.md:225–235,455–462`).

### 3. Training ramp — credible ice aggravator

All three paired ice counts worsen with the ramp, but noramp still has serious failures. Three concordant pairs give a one-sided sign-test probability of 0.125 under independent symmetric signs. Suggestive, insufficient for attribution (`N/LOG.md:415–430`).

Also correct the validation comparison. Noramp-1 is **0.12253 at e50**. The quoted 0.1216 is e52 (`N/runs/ocn-noramp-s1/out.log:16268–16271,17342–17344`, `N/LOG.md:154`).

## 4. Recommended experiments, in order

1. **High payoff, negligible cost.** Correct provenance and extend evaluation checkpoint parsing. The present parser cannot resolve `ocn-2m`, `ocn-oldsamp` or `atm-2m` (`N/eval/common.py:66–100`).

2. **Highest experimental payoff, already funded.** Compare fixed/2m versus fixed/3m noramp at e50 with identical rc3 atmosphere, starts and noise seeds. Add e30/e40 paired evaluations to locate the onset of deep drift. Diagnose layerwise heat tendencies before and after correction under prescribed fluxes and coupled feedback.

3. **Moderate cost.** Expand promising arms to 6–10 training seeds. Space sampler seeds by more than the epoch count. The current additive `seed + epoch` scheme means adjacent training seeds reuse 49 of 50 epoch sequences on equal datasets (`fme/core/rand.py:35–36`, `fme/core/generics/sampler.py:45–54`, `fme/core/generics/trainer.py:550`).

4. **Low priority.** The proposed factorial has only three cells. Buggy/3m was cancelled (`N/LOG.md:458–463`). I would leave it missing and deprioritize oldsamp. Its result cannot explain Se50's provenance.

**Decision rule:** Treat three training seeds as exploratory. Require improvement in at least two paired seeds, no runaway, and better median absolute OHU and depth errors. Confirm on fresh training seeds before making a recipe claim. For release retain the registered ice, trend, ENSO and held-out S2D safeguards. The 28 realizations quantify conditional rollout uncertainty, not 28 independent training replicates (`N/notes/EVAL-PLAN.md:34–38,62–65`).

## 5. Principled small-batch alternative

If oldsamp unexpectedly wins, test fixed sampling with **one GPU, global batch 2, 1,642 draws, 821 updates, unchanged LR and EMA**, preserving two ensemble members and four rollout steps. Batch 2 is invalid on four data-parallel ranks (`fme/ace/data_loading/config.py:105–112`).

That would be a worthwhile new optimization experiment. The evidence already establishes that the release ocean succeeded with ordinary fixed sampling.
