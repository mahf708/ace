# Review — coupled fine-tuning for ENSO and OHU

**Recommendation: launch atmosphere-only B first, alongside a deliberately conservative joint C experiment. Make ENSO spectral shape and persistence explicit selection criteria.** I would give the current C2-style joint recipe a low probability of improving both ENSO and OHU.

One important discovery changes the experimental design. **The original deterministic ocean De50 is available in the CFS archive.** I independently verified its MD5. You can reproduce B4's training partner without retraining a deterministic ocean.

References below use `N` and `O` as in the brief, `A` for `/global/cfs/cdirs/m5451/mahf708/hist-v2026.10`, and `E` for `N/notes/review/2026-12-13-enso`.

## 1. Ranked experiments

| Priority | Experiment | Expected payoff | Cost | Risk |
|---|---|---|---|---|
| 1 | B-D — a3e10 against frozen original De50, deploy with Se50 | High for amplitude | Moderate | Low–medium |
| 2 | B-S — identical training against frozen Se50 | High information value | Moderate | Medium |
| 3 | C-light — a3e10 + ocn-2m-s1 e50, sparse ocean updates | Moderate for amplitude, uncertain for period | Moderate | Medium–high |
| 4 | Targeted multi-month training with recharge and flux objectives | Highest plausible period payoff | High | High |
| 5 | Repeat C2 with reduced ocean loss weight alone | Low | Moderate | High |

### Run the real B4 control

Use the following paths relative to `A`:

- `runs/ocn-prod-det-2m-s1/training_checkpoints/ema_ckpt_0050.tar`
- `configs/ocn-prod-det-2m-s1.yaml` via `--ocn-yaml`

The checkpoint MD5 is `d115a2cb6e29c9fc4798e26d2629b057`. The new generator already accepts an explicit parent YAML. The archived configuration supplies the deterministic MSE loss. (`A/_archive-manifests/p1.md5.txt:45`, `A/configs/ocn-prod-det-2m-s1.yaml:340–348`, `N/cft/make_cft_configs.py:82–93,245–250`)

B3 versus B4 already tested frozen stochastic versus deterministic oceans starting from the same atmosphere. B3 disappointed on trends, B4 supplied the release atmosphere, and B4's second training seed missed damping at e1. This favors reproducing B4 while retaining B-S as a matched experiment. (`O/scripts/cft/make_cft_configs.py:116–122,157–161`, `O/notes/CAMPAIGN-HISTORY.txt:4860–4862`)

Keep **a3e10 without CFT** as the common baseline. Comparing a3e6 with rc3 confounds pretraining seed, data and CFT. The magnitude of B4's causal contribution remains uncertain. (`O/notes/provenance/B4e3+Se50.yaml:26–34,42–55`, `N/LOG.md:455–457,489–498`)

### Ocean choice

**Se50 for reference and deployment, ocn-2m-s1 e50 for the primary new-ocean experiment, onr1e50 for immediate engineering tests.**

Onr1e50 with rc3 atmosphere already gives OHU 1.66, deep uptake 0.143 W/m² and 1990 ENSO amplitude 0.71. Se50 gives 1.21, 0.042 and 0.76. The 2m rerun restores Se50's actual training recipe, although its coupled performance remains unknown. (`N/eval/results/score.md:11,14`, `N/LOG.md:467–480`)

## 2. Joint CFT — change the update frequency

C1 reached OHU 1.96. C2 reached 1.16–1.58. Ocean-only fine-tuning produced errors in both directions. The historical evidence argues against unconstrained ocean updates. (`O/notes/CAMPAIGN-HISTORY.txt:4851–4858`, `O/notes/FINETUNE-REPORT-20261127.md:34–37`)

**I disagree with relying on the proposed two guards.**

- `optimize_single_component_per_batch` chooses uniformly among eligible components. With C2's ocean schedule, that means approximately **45% ocean and 55% atmosphere batches**, reducing atmosphere training substantially relative to B. (`fme/coupled/stepper.py:1899–1914`, `N/cft/make_cft_configs.py:69–70`)
- Reducing ocean `loss_weight` scales gradients, but AdamW's first- and second-moment normalization largely cancels constant scaling. It is a weak substitute for lowering the ocean learning rate. (`fme/coupled/stepper.py:1981–1986`, `N/cft/make_cft_configs.py:168–178`, `.venv/lib/python3.13/site-packages/torch/optim/adamw.py:79–89`)

My first C-light arm would retain B's atmosphere schedule, AdamW 1e-5 and warm-up, disable single-component selection, and use **`--ocn-steps '0:.8,1:.1,2:.1'`**, initially for two epochs. This preserves atmospheric updates and makes ocean updates sparse. Add separate ocean LR groups later if useful.

One subtle implementation issue deserves a smoke-test assertion. Both stochastic training-window samplers initialize with the same distributed seed plus 684. Their draws are consequently correlated. Log the joint histogram of atmosphere and ocean horizons, actual gradient norms and parameter displacement by component. (`fme/ace/stepper/time_length_probabilities.py:28–37,51–58`, `fme/coupled/loss.py:36–45`, `fme/coupled/stepper.py:1839–1855`)

Evaluate C's extracted components crossed with their original parents to identify which component caused any gain or damage.

## 3. ENSO — the strongest mechanism evidence is already in O

I would redefine the problem as **excessive biennial regularity and deficient slow variability**.

The old 25-member analysis is considerably more informative than a single historical realization's spectral maximum.

| Diagnostic | Release | E3SM |
|---|---:|---:|
| Niño3.4 SD, K | 1.30 | 1.29 |
| 2–3 yr power share | 0.69 | 0.48 |
| 4–8 yr power share | 0.12 | 0.22 |
| Jan–Mar lag-12 correlation | −0.54 | −0.32 |

`O/notes/enso-paper-2612.02784/REPORT.md:42–49,59–80`

The existing scorer takes the median of individual emulator periodogram maxima against one target maximum. The 2040 runs cover 24 years. A universal 5.6-year training target would overfit sampling variability. (`N/eval/metrics.py:176–192,279–284`, `N/eval/selection.yaml:5–17`)

### Mechanisms, ranked

1. **Overactive subsurface-to-SST coupling combined with weak stochastic excitation.** O's historical recharge fit found F1 = 0.43 versus 0.34, residual excitation 3.42 versus 4.03, and oscillator period 2.62 versus 2.86 years. Larger F1 accelerates the fitted oscillator. However, W3's broader comparison found practically identical oscillator periods, 2.68 versus 2.67. Treat excessive F1 as a hypothesis requiring replication. (`O/notes/enso-paper-2612.02784/REPORT.md:143–157,240–253`, `O/scripts/enso_paper/diag.py:838–862`, `A/runs/deep/w3-mechanism/summary.txt:58–61`)
2. **Weak atmospheric excitation and biased wind-response geography.** The newly completed 1990 diagnostics show Bjerknes slopes of 7.33/7.35/7.65 for rc3/a3e6/E3SM, but residual equatorial wind-stress SD of 4.30/3.61/5.34. This is a stronger lead for the amplitude difference than scalar Bjerknes strength. Residual variance alone cannot establish causality. (`E/tables/tier2_feedbacks.tsv:1–4`, `E/analyze.py:55–64`)
3. **Excess surface damping**, secondary. Six-seed 10-year net feedbacks are −9.22/−9.35 versus E3SM −7.20 W/m²/K. The two emulator atmospheres look similar here. W3 also found realistic instantaneous thermocline feedback and WWV leading by four versus five months. (`E/tables/cpl10y_feedbacks.tsv:26,54–55`, `A/runs/deep/w3-mechanism/summary.txt:26–34`)

Prescribed E3SM forcing reproducing ENSO establishes that the ocean can follow the imposed signal. It leaves its autonomous coupled response unresolved. (`O/LOG.md:2738`)

### Training objective

The existing four coupled steps span **20 days total**. Gradient accumulation detaches recurrent states, and last-step-only training disables gradients through preceding steps. Longer windows alone expose the model to drifted states without teaching the full feedback trajectory. The existing spectral energy score operates on spatial spherical harmonics. Temporal ENSO losses require new code. (`N/cft/make_cft_configs.py:21–38`, `fme/coupled/stepper.py:1497,1540–1562,2417–2446`, `fme/core/loss.py:603–635,915–946`)

I would develop a **20→60→120-day curriculum**, retaining short batches, with regional objectives on:

- Niño3.4 SST tendency conditional on WWV and initial SST.
- Equatorial wind-stress response pattern and residual ensemble variance.
- Monthly accumulated surface heat flux and depth-band heat tendencies.

Use truncated backpropagation with explicit trajectory statistics. Reserve multi-year temporal spectral loss for later research.

Memory is a real obstacle. O's five-step validation exhausted 40 GB. Current `evaluate_all_steps=False` helps validation, but post-epoch training evaluation still explicitly requests every step. Smoke-test both paths. (`O/notes/fixes-20261130/PREREG-CRPS.txt:113–128`, `fme/coupled/train/train_config.py:112–117`, `fme/core/generics/trainer.py:621–633`)

## 4. Decision rules

I would preregister the following amendments before scoring.

- **Every epoch:** EMA, damping/L6, mini-S2D, coupled 10-year stability, ice, Niño3.4 SD, wind-stress residual, TOA imbalance and depth-resolved OHU. Reject runaway immediately. Treat short-run spectra and OHU as warnings.
- **Replication:** three widely spaced training seeds per promising recipe, six paired screening noise seeds, then the existing 28-member tier 2. Require directional agreement in at least two training seeds. Confirm the winning recipe on fresh seeds.
- **ENSO promotion:** reduce mean absolute SD-ratio error across starts, with no start deteriorating by more than 0.03 against rc3. Require improved 4–8-year power share and lag-12 persistence against matched E3SM windows, with paired uncertainty. Report absolute band power alongside fractions.
- **Release:** preserve the amended May ACC thresholds, held-out confirmation, ice, collapse and trend safeguards. Add OHU within 25%, no significant worsening of deep uptake versus rc3, and piControl drift ≤0.025 K/decade. (`N/notes/EVAL-PLAN.md:34–46,62–71`, `N/eval/score.py:20–30`)

Keep free-running ENSO and forecast skill separate. A3e6 already improves May ACC by 0.018 despite its amplitude ratio of 0.615. (`N/eval/results/s2d-a3e6-orc3.md:16–20`)

## 5. Idle-node priorities

1. **ENSO-paper figures 2, 3, 9, 10 and W3.** Save monthly subsurface temperature, SSH, winds and surface fluxes. Current emulator diagnostics lack the subsurface fields needed for recharge attribution. (`E/analyze.py:5–15`, `A/runs/deep/w3-mechanism/summary.txt:3–17`)
2. **DIAG3 operator/noise decomposition**, with multiple lag choices. Its previous attribution was sensitive to fitting lag. (`O/notes/slowvar/DIAG3.md:13–40`)
3. **W2 hindcast drift, thermocline Hovmöllers, spread and W1 generalization.** (`O/LOG.md:3217–3221`)
4. **OHU closure and prescribed-flux split tests.** Audit the heat-flux definition independently of CFT. The existing bookkeeping discrepancy is comparable to rc3's excess, and constant corrections worsened surface trends. (`N/notes/review/2026-12-13-ohu/SYNTHESIS.md:9–16,25–34,60–77`)

**Bottom line:** recover the B4 control immediately, run sparse-update joint CFT as a challenger, and invest the next substantial engineering effort in recharge-aware training. The strongest evidence favors targeting ENSO's distribution of timescales over chasing one spectral peak.
