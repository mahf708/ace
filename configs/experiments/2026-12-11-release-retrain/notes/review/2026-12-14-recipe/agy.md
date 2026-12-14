You have a remarkably disciplined campaign here, and the diagnostic work on ENSO feedbacks (`xiT` / `noise_eqp` vs. Bjerknes/damping) and OHU closure has already eliminated most false leads. Reading the actual configs, training code, and numbers together, however, exposes **six blind spots** that change both how to read your current results and what to run next.

---

### 1. What You Are Missing or Not Seeing

#### A. The 1990–2009 trend regression is a **CFT** artifact, not a `De50` artifact
In [EXPERIMENTS.md](file:///pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/notes/EXPERIMENTS.md#L34), the 1990–2009 trend regression is listed as a strike against `bD*`. Look at [score-cft40.md](file:///pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/results/score-cft40.md#L7-L8):
- `a3e6-orc3` (parent): 1990–2009 = `−0.069`, 2010–2029 = `+0.042`
- `abD2e2-orc3` (CFT vs De50): **`−0.116`**, `+0.052`
- `abS2e2-orc3` (CFT vs Se50): **`−0.114`**, `+0.054`
- `rc3` (B4e3, CFT vs De50): `−0.090`, `+0.069`

**Both** `bD2e2` and `bS2e2` regress the 1990–2009 trend by the exact same ~`−0.046 K/dec`, and **every single CFT arm** (`bD1`, `bS1`, `bD2`, `bS2`, `cS1`, `cS2`) suffers two immediate epoch-1 radiative distortions in [B-epochs.md](file:///pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/notes/review/2026-12-13-cft-plan/B-epochs.md#L11-L33):
1. Atmosphere-alone tropical SW cloud feedback `a_sw` collapses immediately at e1 from `1.95` → **`1.15–1.33`** (coupled `a_sw` collapses from `1.81` → `−0.52..+0.90`).
2. `L6 day1` creeps monotonically upward in every arm (`0.060` → `0.068–0.077`), and `damping` bounces across epochs (`2.05 → 2.09 → 1.85 → 2.01 → 2.22`).

Two concrete causes sit right in [cft/make_cft_configs.py](file:///pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/cft/make_cft_configs.py#L88):
- **CFT throws away half the training data**: `TRAIN` uses only `0101 (1940–1990)` + `0201 (1990–2040)` — omitting `0101 1990–2040` (including the 1990–2009 transition and the strongest ENSO in the ensemble) and `0201 1940–1990`. That is an unmotivated legacy split from the old campaign that also complicates the paper's "trained on the same 2 members" story.
- **Unanchored AdamW on 20-day windows forgets forced-response weights**: fresh AdamW at `lr = 1e-5` with no L2-SP anchor (`alpha` is ignored in coupled training, [cft/make_cft_configs.py](file:///pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/cft/make_cft_configs.py#L46-L47)) kicks radiative/cloud weights around on 20-day rollouts that contain almost zero signal about decadal warming or CO₂ forcing, while the atmosphere absorbs the frozen ocean's 5–10 day SST drift into its tropical cloud feedback (`a_sw`).

#### B. Why `De50` raises ENSO more than `Se50` — it's **CRPS spread cannibalization** in `CoupledTrainStepper`
Look at [fme/coupled/stepper.py](file:///pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/fme/coupled/stepper.py#L2431-L2495):
- `data_ensemble` broadcasts both atmosphere and ocean to `n_ensemble = 2`.
- At `steps = 21` (p=0.30) and `steps = 41` (p=0.20), the frozen ocean steps **independently** for ensemble member 1 and member 2.
- With **Se50**, Samudra's `NoiseConditionedModel` ([fme/ace/registry/m2lines.py](file:///pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/fme/ace/registry/m2lines.py#L116-L123)) draws **independent ocean noise** for member 1 and member 2. So by atmosphere step 21 and 41, the two ensemble members already have ocean-induced SST divergence. In `EnsembleLoss` (90% CRPS = $\text{MAE} - \frac{1}{2}|X_1 - X_2|$), that extra ocean-generated spread partially satisfies the $-\frac{1}{2}|X_1 - X_2|$ spread credit — **weakening the gradient pushing the atmosphere to inflate its own stochastic wind variance**.
- With **De50**, the ocean adds zero independent noise between members 1 and 2, while still introducing forecast SST error relative to truth — forcing the **atmosphere alone** to supply the spread.
- **Crucial consequence**: you do **not** need a deterministic ocean checkpoint to get the `De50` effect (see Unconventional Idea #1 below).

#### C. Nobody has decoupled **coupling** from the **5–10 day rollout schedule**
Compare standalone atmosphere training ([configs/atm-s3.yaml](file:///pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/configs/atm-s3.yaml#L260-L274)) with CFT B ([cft/make_cft_configs.py](file:///pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/cft/make_cft_configs.py#L86)):
- **Standalone `atm`**: `steps = 1 (.55), 2 (.20), 4 (.10), 12 (.05), 20 (.05), 40 (.05)` → **85% of updates are ≤1 day; only 10% are 5–10 days**.
- **CFT B**: `steps = 1 (.25), 4 (.25), 21 (.30), 41 (.20)` → **50% of updates are 5–10 days** (a **5× increase** in synoptic/intraseasonal CRPS supervision), at `lr = 1e-5`, with `optimize_last_step_only: true` (so steps `0..19` / `0..39` are inside `torch.no_grad()`, [fme/coupled/stepper.py](file:///pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/fme/coupled/stepper.py#L2466-L2486)).

Even more revealing — look at the atmosphere-alone table in [2026-12-13-enso/README.md](file:///pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/notes/review/2026-12-13-enso/README.md#L76-L79):
- E3SM: `noise_n4 = 7.33`, `noise_eqp = 4.63` → ratio `eqp / n4 = 0.632`
- `arc3 (B4e3)`: `noise_n4 = 6.71` (**lower** than `a3e6`!), `noise_eqp = 4.44` → ratio **`0.662`**
- `a3e6`: `noise_n4 = 7.10` (**97% of E3SM**!), `noise_eqp = 4.13` → ratio **`0.582`**
- `a3e8`: `noise_n4 = 7.28`, `noise_eqp = 3.74` → ratio **`0.514`**

**`a3e6` does not lack local wind noise — it lacks basin-scale spatial coherence of equatorial wind noise!** Gridpoint CRPS (`crps_weight: 0.9`, [fme/core/loss.py](file:///pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/fme/core/loss.py#L713-L758)) at 6–24 hr lead times trains pointwise local variance, which cancels as $1/\sqrt{N}$ across 120°–280°E. Only the 5–10 day CRPS windows (and `EnergyScoreLoss`, currently only `0.1` weight) reward coherent synoptic/MJO-scale wind envelopes. You have never tested whether the ENSO gain comes from **coupling** or simply from **5–10 day rollout supervision + lower LR** on prescribed SST (which would keep `a_sw` and 1990–2009 trends intact!).

#### D. `ocn-2m-s1..3` are still training with **adjacent seeds (1, 2, 3)** — and your ocean gate is blind to the actual failure mode
1. **Seed overlap**: In [make_configs.py](file:///pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/make_configs.py#L41,L206-L208), `ocn-2m-s1/s2/s3` use `OCN_SEEDS = [1, 2, 3]`. Because the replacement sampler uses `seed + epoch`, these three "independent" runs reuse **48–49 of 50 epoch data sequences** (the exact bug flagged in [LOG.md](file:///pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/LOG.md#L478), fixed for CFT but not for `ocn-2m`). And `ocn-2m` uses **constant `lr = 1e-4`** with zero decay ([configs/ocn-2m-s1.yaml](file:///pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/configs/ocn-2m-s1.yaml#L334-L341)), so EMA checkpoints at e40/e50/e60 are random walks around a constant-LR basin.
2. **Blind ocean gate**: Your `A2` ocean-alone gate ([eval/gates.py](file:///pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/gates.py#L27,L367)) checks SST bias/trend share (`+0.01..+0.04 K`, which every failed 3-member ocean passed!), **not** depth-band OHC (`0–700`, `700–2000`, `>2000 m`) or spurious ice. Yet deep `>2000 m` OHU is **not** touched by the 250 m e-folding OHC corrector ($e^{-2000/250} \approx 3\times 10^{-4}$): it is raw Samudra deep-layer drift because Samudra has **no `residual_prediction`** ([configs/ocn-2m-s1.yaml](file:///pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/configs/ocn-2m-s1.yaml#L363-L391)) and normalizes `temperatureCoarsened_13..18` by full-field spatial std (~1 K) while true 5-day deep tendencies are $\sim 10^{-4}$ K. A $10^{-3}$ normalized bias per step is invisible to CRPS but integrates to `0.15–0.22 W/m²` over 40 yr — and you can measure it in a **2-minute ocean-alone 10-yr gate** across every epoch (e30, e35, e40, e45, e50) instead of spending 28 × 40 yr coupled runs!

#### E. `X8 / X8b` (joint C-light) already gave a clean two-seed negative signal on its own ocean
Look at [B-epochs.md](file:///pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/notes/review/2026-12-13-cft-plan/B-epochs.md#L37-L42): in **both** independent seeds (`cS1` and `cS2`) at e1, unfreezing the ocean even lightly (`0:.8, 1:.1, 2:.1`, `lr ×0.2`) made the **trained ocean damp ENSO** (`SD 1.28 → 0.97`, `1.23 → 1.10`; `noise_cpl 3.78 → 3.38`, `3.88 → 3.37`). Meanwhile the `cS` atmospheres paired back with frozen `Se50` gave the **highest 10-yr ENSO SDs of the whole table** (`1.28` and `1.23`), confirming the two realms co-adapt in opposite directions under 20-day joint training. Don't spend more budget on joint CFT for this release — it also violates your simple-recipe constraint.

#### F. Your 10-yr screen is actively creating selection bias, and your compute budget is tightening
With ~11.2k node-h left on `e3sm_g` ([LOG.md](file:///pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/LOG.md#L684)), the 6-seed 10-yr Niño3.4 SD screen has ~`±0.08 K` median noise (codex's permutation test showed `0.095 K` expected selection optimism). You're burning nodes evaluating e1–e4 × 6 seeds × 10 yr only to learn you still need 40-yr runs to tell arms apart. Meanwhile, **atmosphere-alone `noise_eqp` and `noise_eqp / noise_n4`** (10 yr, 1 GPU, 3 seeds, no ocean) plus a **single 40-yr × 4-seed coupled check** has far higher signal-to-noise per GPU-hour.

---

### 2. What I Would Do Next (Ordered by Signal / Node-Hour)

1. **Zero-GPU diagnostics today (next 1–2 hours, CPU only):**
   - **Upgrade `eval/gates.py ocn`** to compute depth-band OHC drift (`0–700`, `700–2000`, `>2000 m`, both raw and post-corrector) and spurious ice on the **ocean-alone 10-yr gates** you already have on disk (`Se50`, `ocn-s1..3`, `ocn-noramp-s1..3`, `ocn-2m-s1..3` e10/e15). Check immediately whether ocean-alone `>2000 m` drift correlates with tier-2 deep OHU across those 7 oceans. If it does ($r > 0.8$), you instantly have a 2-minute ocean checkpoint selector across e30–e50 for `ocn-2m` (no need to guess e50 blindly!).
   - **Check `atm-2m` vs `a3e6` and `bD2e2` full tier-2**: wait for `abD2e2` tier-2 and `57-ocn2m-early` to finish rather than launching new 3-member experiments. Do **not** launch `C-light` on `ocn-2m e50` (drop it from the queue; it violates the release recipe and `cS1/cS2` already showed own-ocean ENSO damping).
   - **Pause `ocn-s1..3` / `ocn-noramp-s1..3`** if they are still running past e90–e100 on live pools — e75 already proved more epochs don't fix 3-member oceans, and those nodes are better spent on the 2-member track and targeted ENSO fixes.

2. **When `ocn-2m` reaches e40–e50 and `atm-2m` reaches e6 (the canonical 2-member track):**
   - Screen **multiple ocean epochs** (`e35, e40, e45, e50`) of `ocn-2m-s1..3` with the upgraded ocean-alone gate (`>2000 m` OHU + ice + SST bias). If `ocn-2m-s1..3` show any deep-OHU spread or all drift, launch **one fresh widely-spaced seed (`seed = 200`)** of `ocn-2m` with **cosine LR decay to `1e-5` over epochs 35–50** (tiny, clean recipe tweak that damps constant-LR random walk in deep layers without changing architecture or data).
   - Screen `atm-2m-s{3,5}` at `e6` (and check `e7/e8` only if e6 passes) on **coupled `ocn-2m`** directly, checking `noise_eqp`, `noise_eqp / noise_n4`, `a_sw`, and `ERF x4` (note `a3e6`'s `4xCO2 ERF = 17.65` vs `rc3 = 13.98` — check whether `atm-2m` drops back toward `rc3`!).

3. **Run ONE clean 2×2 experiment (~60 node-h total) to solve ENSO without breaking trends — BEFORE committing to the final CFT:**
   Once the best `atm-2m` + `ocn-2m` pair is in hand, test **why** CFT works and **why** it breaks 1990–2009 trends, using the **full 2-member span** (`0101 1940–2040` + `0201 1940–2040`, `sample_with_replacement: 7300` so epoch cost is unchanged!):
   - **Arm 1 (Stand-alone long-window stage 2 — no coupling!):** Fine-tune `atm-2m` *alone* on prescribed E3SM SST (`0101+0201` full 1940–2040) for 2 epochs at `lr = 1e-5` with the CFT window schedule `1:.25, 4:.25, 21:.30, 41:.20`. Cost: ~10 node-h.
     - *What it tells you*: If this raises `noise_eqp` and Niño3.4 SD without crashing `a_sw` or the 1990–2009 trend, **you don't even need coupled fine-tuning** — the whole paper recipe collapses to: *"stochastic ocean + stochastic atm (2-stage rollout curriculum) on the exact same 2 members."*
   - **Arm 2 (CFT against frozen stochastic `ocn-2m` with Common Random Numbers — see Idea #1 below):** Full 2-member span (`0101+0201`, 1940–2040), frozen `ocn-2m` with **shared ocean noise across `n_ensemble=2`**, plus **L2-SP weight anchor** to the parent (`alpha ~ 1e-4..1e-3`, ~15 LOC in `fme/coupled/stepper.py`) or `lr = 5e-6` to stop `a_sw` / 1990–2009 trend forgetting.
   - Evaluate both directly on **paired 40-yr 1990 (4–8 seeds) + 1950 (4 seeds)** — skip noisy 10-yr SD selection entirely.

---

### 3. Unconventional Ideas (Paper-Clean, Mechanistically Grounded)

1. **Common Random Numbers (CRN) in the frozen stochastic ocean during CFT (~10 LOC, zero deterministic model)**
   - *The trick*: During CFT with `n_ensemble = 2` against the frozen stochastic ocean (`ocn-2m`), draw **one** ocean noise field per batch item and broadcast it identically to both ensemble members (`noise[0] == noise[1]` inside the frozen ocean, while the atmosphere keeps independent noise across members).
   - *Why it beats both `De50` and naive `Se50`*: Unlike `noise_scale = 0.0` (which pushes Samudra's FiLM layers out-of-distribution), CRN keeps the frozen stochastic ocean **100% on-distribution** while eliminating the ocean-noise spread cannibalization in CRPS. It cleanly recovers the `De50` mechanism (`bD2e2` +0.185 vs `bS2e2` +0.077) using **only the shipping stochastic ocean** — and is a one-sentence, statistically textbook choice to explain in a paper.

2. **Raise `energy_score_weight` (e.g. `0.5 CRPS + 0.5 EnergyScore`, or `FiniteDifferenceCRPSLoss` — already in `fme/core/loss.py`!) during stage-2 / CFT**
   - Look at [fme/core/loss.py](file:///pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/fme/core/loss.py#L713-L758): `EnsembleLoss` currently puts `0.9` on pointwise `CRPSLoss` and only `0.1` on spherical-harmonic `EnergyScoreLoss`.
   - Since `a3e6` already matches pointwise/local `noise_n4` (97% of E3SM) and specifically lacks **basin-scale spatial coherence** (`noise_eqp / noise_n4 = 0.58` vs `0.63` in E3SM and `0.66` in `rc3`), increasing `energy_score_weight` from `0.1` → `0.3–0.5` (and/or `n_ensemble: 4` with gradient accumulation) during a 2-epoch stage-2 fine-tune directly rewards large-scale spatial covariance of equatorial wind bursts — **zero new code, one YAML line**, and completely principled ("higher spectral energy-score weight in stage 2 to match synoptic spatial coherence").

3. **Temporally correlated (AR(1)) *latent* noise at inference — without changing marginal variance ($\text{Var} = 1$)**
   - `X1` (`noise_scale = 1.2 / 1.4`) failed because changing the **marginal variance** of `isotropic_noise` pushed `NoiseConditionedSFNO`'s conditioning layers out of their $\mathcal{N}(0,1)$ training distribution, warming the mean state by `OHU ×4–9`.
   - Replacing i.i.d. 6-hourly noise $\epsilon_t \sim \mathcal{N}(0, I)$ with a **variance-preserving AR(1) process**
     $$z_t = \rho z_{t-1} + \sqrt{1 - \rho^2}\,\epsilon_t \quad (\rho \in [0.5, 0.85], \text{i.e. } \tau \approx 9\text{–}36\text{ hr})$$
     keeps the **exact** marginal distribution $\mathcal{N}(0, I)$ at every single step (so zero out-of-distribution radiative drift!), while boosting low-frequency / monthly-integrated equatorial wind forcing (`noise_eqp` and `xiT`) by $\sim\sqrt{\frac{1+\rho}{1-\rho}}$ (e.g. $+20\%$ at modest $\rho \approx 0.2$–$0.3$, or more for synoptic persistence) AND selectively adding red-noise power at >4 yr periods without strengthening `F1` (avoiding `rc3`'s biennial trap!).
   - Worth a **1-hour, zero-training** coupled test (`ρ = 0.2, 0.4, 0.6` on `a3e6-orc3`) on idle nodes right now. Even if you prefer a training-only fix for the main release, this is a razor-sharp diagnostic of whether `a3e6`'s ENSO deficit is literally 6-hourly white-noise decorrelation vs. synoptic persistence.

4. **Freeze the radiative/upper-tropospheric channels or wire L2-SP (`alpha`) in CFT to protect forced trends & `a_sw`**
   - Right now CFT updates all 100% of atmosphere parameters with unregularized AdamW, destroying `a_sw` (`1.95 → 1.2`) and `1990–2009` warming (`−0.069 → −0.116`) in **one epoch**.
   - Wiring `ParameterInitializationConfig.alpha` (L2-SP penalty $\alpha\|\theta - \theta_{\text{parent}}\|^2$) into `CoupledTrainStepper` is ~15 lines of code and is completely standard in ML fine-tuning literature. Better yet, you can combine **L2-SP + full 2-member span (1940–2040)** so CFT cannot drift away from the parent's well-calibrated forced climate (`score 1.11`, `a_sw 1.95`, `OHU 1.10`) while still adapting wind-stress variability.

5. **For OHU (Priority #2): Deep-ocean `temperatureCoarsened_13..18` tendency weighting or freezing deep drift — without retraining from scratch**
   - If `ocn-2m-s1..3` end up with the same `>2000 m` OHU spread (`0.08–0.22 W/m²`) as the 3-member oceans, **don't burn another 100 node-h retraining from scratch**:
     - First check the upgraded ocean-alone gate across `e25..e50` — because `ocn-2m` uses constant `lr = 1e-4`, an earlier epoch (e.g. `e35` or `e40`) or a 5-epoch **cosine-annealed tail** (`lr 1e-4 → 5e-6`) with **upweighted `temperatureCoarsened_12..18` (e.g. `weight: 3.0`)** and/or **pre-corrector + post-corrector OHC supervision** directly kills deep-layer drift in ~3 node-h.
     - Even simpler and completely honest for the paper: in [fme/core/corrector/ocean.py](file:///pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/fme/core/corrector/ocean.py#L244-L253), the ocean corrector already closes global OHC using `e_folding_depth = 250 m`, which forces **surface flux closure** to cancel **raw deep drift** by dumping the opposite sign into the upper 250 m (contributing directly to excess $\kappa$, i.e. too much deep storage + too little surface warming!). Measuring `H_raw - H_input` *by depth band* (`0–700`, `700–2000`, `>2000 m`) in the ocean-alone gate will immediately tell you whether `ocn-2m`'s `>2000 m` heating is driving compensating upper-ocean cooling via the corrector!

---

### Bottom Line: The Highest-Leverage Sequence Right Now
1. **Today (CPU, ~30 min):** Add depth-band OHU (`>2000 m`) to `eval/gates.py ocn` and score all existing ocean-alone gates + `ocn-2m` early gates. Drop joint `C-light` from the roadmap.
2. **Tonight (cheap GPU screen, ~5 node-h):** Test variance-preserving **AR(1) atmosphere noise** ($\rho = 0.2, 0.4, 0.6$) on `a3e6-orc3` (40-yr × 4 seeds) — instant zero-training test of the stochastic-forcing hypothesis without `X1`'s mean-state warming bug.
3. **Once `atm-2m e6` + `ocn-2m e50` finish (~40–60 node-h):** Select the best `ocn-2m` epoch (`e30..e50`) using the new deep-OHU ocean gate, then run the clean head-to-head on the **full 2-member 1940–2040 span**:
   - **(a)** No CFT (`atm-2m + ocn-2m`)
   - **(b)** Atmosphere-only stage-2 long-window (`21/41`) + higher `energy_score_weight` (no coupling!)
   - **(c)** CFT B against frozen `ocn-2m` with **Common Random Numbers** in the ocean + **L2-SP anchor**

Every single one of (a), (b), and (c) is a one-paragraph, rock-solid paper recipe with zero deterministic models and zero mixed-member compromises.
