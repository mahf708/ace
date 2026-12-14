# Review: Coupled Fine-Tuning Plan for ENSO & OHU (2026-12-13)

*Shorthand: `N/` = `/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain`, `O/` = `/pscratch/sd/m/mahf708/ace/configs/experiments/2026-10-30-e3sm-hist-v2026.10.0`, `fme/` = `/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/fme`.*

## Executive Verdict & Key Disagreements

1. **Do not launch arm C (joint CFT) as designed—your two main guards are mathematically inert or wasteful.**
   - Lowering `ocean.loss_weight` (`fme/coupled/stepper.py:1986`) does **essentially nothing** under `AdamW`. `OptimizationConfig.build` puts all atmosphere and ocean parameters into one `AdamW` with a single `lr` (`fme/core/optimization.py:351-355`; `fme/coupled/stepper.py:1150-1151`), and `use_gradient_accumulation: true` detaches every step and realm boundary (`fme/coupled/stepper.py:1497,1547,1560`; `fme/core/optimization.py:162-165`). Because ocean and atmosphere parameters are disjoint with zero cross-realm gradients, multiplying the ocean loss by $w$ scales its entire gradient by $w$, which AdamW cancels ($\frac{wm}{\sqrt{w^2 v}+\epsilon}\approx \frac{m}{\sqrt{v}}$) while decoupled `weight_decay` is unchanged.
   - `optimize_single_component_per_batch: true` (`fme/coupled/stepper.py:1874-1915,1947-1952`) does not reduce gradient interference (there is none under detachment); it merely halves update steps per epoch (50/50 split) while **wasting forward compute**, because `n_required_outer_steps` (`fme/coupled/stepper.py:1926-1936`) ignores `_selected_realm` and runs `max(ocean_required, ceil(atmos_required/n_inner))` anyway.
2. **Do not default arm B's parent to `a3e10` over `a3e6`.** `a3e6-orc3` beats `a3e8-orc3` on score (`1.11` vs `1.57`), damping (`2.05` vs `1.92`), L6 (`0.060` vs `0.074`), and trends (`N/eval/results/score.md:8,10`; `N/LOG.md:432`), and O's E66 `(iii)` pass rate fell with epoch (`N/notes/review/2026-12-13-next/SYNTHESIS.md:18`). Start arm B from `a3e6` unless `a3e10` beats it on `(iii)` + coupled screens.
3. **Do not pair arm C with `onr1e50`.** `onr1e50` has the worst OHU tested (`1.66×`, `>2000 m` `+0.143` vs `rc3` `+0.042 W m⁻²`, `N/eval/results/arc3-onr1e50.json:283,395`), `1990-2009` `-0.122 K/dec` (`N/eval/results/score.md:14`). Wait for `ocn-2m-s*` e50.
4. **Reframe the ENSO period target.** Single-member 40-yr FFT peaks (`eval/metrics.py:189-192`) are noisy: E3SM's 1990 peak is `5.6 yr`, but its 1950/2040/0201 peaks are `2.4/3.3/3.5 yr` (`N/eval/results/rc3.json:86,193,298,386`), and recharge-oscillator (RO) periods across 40-yr windows are `2.54` vs `2.64 yr` pooled (`-0.10 [-0.25,+0.05]`, `O/notes/lit-1206/sec-ro.md:29,47-49`). The **real** robust deficit is **excess biennial regularity and missing 4–8 yr power**: 4–8 yr variance share `0.12` vs LE `0.22`, lag-12 ACF `-0.54` vs `-0.32`, $Q=2.11$ vs `1.41`, and multi-year La Niña persistence `0.10` vs `0.19` (`O/notes/enso-paper-2612.02784/REPORT.md:67-71`; `O/notes/lit-1205/RESULTS-P1-P3.md:178-185`). Meanwhile, non-CFT `a3e6` has an **amplitude** deficit (`0.61–0.84×` vs `rc3` `0.76–0.98×`, `N/LOG.md:491-492`) that arm B *can* fix.

---

## 1. Joint CFT (Arm C) vs. C2 Failure Modes

**Joint CFT is NOT the right next step for ENSO.** In O, every arm that trained the ocean in coupled mode degraded OHU or trends: ocean-only A1–A3 drove OHU to `0.04–0.60` (`O/notes/FINETUNE-REPORT-20261127.md:34`; `O/notes/finetunes.yaml:156-188`), C2 drove OHU to `1.16–1.58` and 1990 trends to `-0.073..-0.121` (`O/notes/FINETUNE-REPORT-20261127.md:36`; `O/notes/CAMPAIGN-HISTORY.txt:2588-2590`), and ocean fine-tunes W0/W3–W5 damped Niño3.4 to `0.55–0.73×` LE (`O/notes/CAMPAIGN-HISTORY.txt:4328`). The failure is structural: 4-step (20-day) pointwise 80-channel CRPS/MSE (`O/scripts/cft/make_cft_configs.py:108-110,200-205`) lets the ocean over-adapt to short-term emulated flux biases while staying blind to decadal OHU (`N/notes/review/2026-12-13-ohu/SYNTHESIS.md:55-56`) and ENSO recharge.

**If you run joint CFT later (only after arm B + `ocn-2m` e50), change four things vs C2:**
1. **Per-component LR** (~20 LOC in `OptimizationConfig.build`, `fme/core/optimization.py:351-355`): set ocean LR `1–3e-6` vs atmosphere `1e-5` (replaces the no-op `loss_weight`).
2. **Budget-consistent `hfds` offset during CFT** (`fme/coupled/stepper.py:352-354`, using the training-year audit `-0.2025 + 0.2356 ln(CO2/280)`, `N/LOG.md:405`) so the ocean does not learn to bury the `+0.11 W m⁻²` flux-definition excess (`N/LOG.md:400-405`).
3. **Constrain deep ocean T / corrector**: `CoupledTrainStepper` only builds `StepLoss`, not `StepOutputLoss`/`CorrectorLoss` (`fme/coupled/stepper.py:2178-2179` vs `fme/ace/stepper/single_module.py:928-947`). Either wire `CorrectorLoss` into coupled training or freeze deep-ocean tendencies / keep ocean frozen until OHU is fixed standalone (`N/notes/review/2026-12-13-ohu/SYNTHESIS.md:80-83`).
4. **Stage it (B first, then optional gentle ocean unfreeze)** on a validated `ocn-2m` checkpoint, never `onr1e50`.

---

## 2. Why ENSO Is Too Biennial/Regular & What Could Lengthen It

**Diagnosis (combining O's deep analyses + `N/notes/review/2026-12-13-enso/tables/`):**
Ocean-alone runs driven by E3SM fluxes preserve E3SM's ENSO (`1.41/1.45 K`, `4.5/4.5 yr`; `1.53/1.64 K`, `5.6/5.6 yr`, `O/LOG.md:2738`). In coupled mode, three coupled-loop defects compress power into 2–3 yr:
1. **Over-fast RO coupling $F_1$ (+19% [+9,+30%]) and under-damped BJ (0.70× E3SM, e-folding 18–20 vs 12–15 mo):** Larger $F_1$ (SST response to $h$) raises $\omega\approx\sqrt{F_1 F_2}$ while weak BJ damping creates a narrowband, high-$Q$ biennial flip-flop (`O/notes/lit-1206/sec-ro.md:25-29,50`; `O/notes/slowvar/DIAG3.md:19,78`; `O/notes/enso-paper-2612.02784/REPORT.md:242-243`).
2. **Weak atmospheric/stochastic excitation ($\xi_T = 0.85\text{–}0.86\times$, LIM $Q_{\text{EMU}}/Q_{\text{E3SM}} = 0.69$ on ENSO EOFs) + weak zonal advective feedback (`+0.045` vs `+0.071` K/mo/K):** White 6-h/5-d noise lacks multi-day/intraseasonal persistence (over-ocean T2m lag-5 ACF is 14–19% low, `O/notes/lit-1206/RESULTS.md:69-70`), starving 4–8 yr irregularity and multi-year La Niña persistence (`O/notes/enso-paper-2612.02784/REPORT.md:156,179-182`; `O/notes/slowvar/DIAG3.md:14-15,73`). Notably, persistent red noise (`t60g6`) moved $Q$ (`-0.38`) and 1-yr/2-yr transitions toward E3SM (`O/notes/lit-1205/RESULTS-P1-P3.md:210-213`).
3. **Wind-stress shape & radiative damping:** Even `arc3` alone on E3SM SST has westward-shifted `xmax` (`176.5°E` vs `178.5°E`; `170.5–175°E` coupled), weaker SW feedback (`+1.18` vs `+2.70 W m⁻² K⁻¹`), and stronger net flux damping (`-8.81` vs `-7.24`, `N/notes/review/2026-12-13-enso/tables/atm_alone_feedbacks.tsv:2-3`; `tier2_feedbacks.tsv:2-7`). Westward-shifted wind stress shortens equatorial Rossby-wave recharge times.
4. **Why 4-step (20-day) CFT cannot see period:** With `use_gradient_accumulation: true` (`fme/coupled/stepper.py:1497,1547,1560`) and `optimize_last_step_only: true` (`O/scripts/cft/make_cft_configs.py:209`), gradients never span >1 step and rollouts stop at 20 days (~1/50 of an ENSO cycle, shorter than a Kelvin-wave crossing). Even O's 20-day CRPS fine-tunes moved long-lead spread by ~0 (`O/notes/CAMPAIGN-HISTORY.txt:4283-4292`).

**Training levers & code feasibility:**
- **Out-of-the-box (`fme/core/loss.py:794-875,914-980`):** Only single-step `StepLoss` (`MSE`/`L1`/`LpLoss`/`AreaWeightedMSE`/`EnsembleLoss` + optional global-mean `LpLoss`) and per-channel `weights` (e.g., upweighting `TAUX`/`FSNS`/`LHFLX`/`sst`/`ssh`). **No** multi-step trajectory, Niño3.4 regional, ACF, or spectral loss exists.
- **Longer coupled windows (`n_coupled_steps: 12–24`, 60–120 d):** Config-only (disable inline val to avoid O's 37/40 GB CUDA OOM, `O/notes/CAMPAIGN-HISTORY.txt:4283`), **but** with `use_gradient_accumulation: true` it still detaches every step; true multi-step coupled BPTT (`use_gradient_accumulation: false`) through 20 atm steps/ocean step will OOM unless you implement truncated/ocean-only BPTT (~50–100 LOC in `fme/coupled/stepper.py:1484-1565`).
- **Trajectory spectral/variance/ACF loss on Niño3.4:** Requires $\ge 6\text{–}12$ mo continuous differentiable rollouts + rewriting `_accumulate_loss` (`fme/coupled/stepper.py:2338-2457`). **High cost, high overfitting risk—do not build yet.**
- **Higher-payoff alternatives:** (a) Test **AR(1) persistent noise** (masked to positive $Q_{\text{E3SM}}-Q_{\text{EMU}}$ per `O/notes/slowvar/DIAG3.md:206`, reusing O's `-var` branch `25c1e10f1`, `O/notes/CAMPAIGN-HISTORY.txt:4405`); (b) **stabilized tendency ocean** (`SresA` cut the S2D dynamical gap $D-C$ from `0.072` to `0.019` and raised May ACC to `0.813`, `O/notes/lit-1205/RESULTS-P1-P3.md:125-126`; `N/notes/ANALYSIS-CATALOG.md:193`, if its year-13 20–50 m T/S instability is cured, `O/notes/slowvar/DIAG3.md:130-140`).

---

## 3. Ocean Pairing & Frozen Ocean Choice for Arm B

- **Ocean choice:** Use **`Se50` now** (only ocean with low `>2000 m` OHU `0.042 W m⁻²` and `1/28` ice, `N/notes/review/2026-12-13-ocean-diff/codex.md:65-70`; `N/eval/results/score.md:11`). Switch to the best **`ocn-2m-s*` e50** only after it lands (~12-15 01:00) and passes tier-2 OHU + ice (`N/LOG.md:473`; extend `eval/common.py:66-100` first, `N/notes/review/2026-12-13-ocean-diff/codex.md:93`). **Reject `onr1e50`.**
- **Frozen stochastic vs. deterministic ocean for arm B:**
  - In O, **B4** (frozen deterministic `De50`) succeeded, whereas **B3** (frozen stochastic `Se50`) and **B11** (frozen stochastic `O11e4`) failed forced trends (`O/notes/finetunes.yaml:278`; `O/notes/CAMPAIGN-HISTORY.txt:2791,2799,3298-3299`), and **B2** (vs `Se50`) failed with `Se50` (`O/notes/FINETUNE-REPORT-20261127.md:37`).
  - Note a **code blocker**: `noise_scale=0` cannot be set in coupled training without a code edit—`noise_scale` lives only in inference `StepperOverrideConfig` (`fme/ace/stepper/single_module.py:2271,2356`), not `SamudraBuilder` (`fme/ace/registry/m2lines.py:44-58`)—and `noise_scale < 1` on `Se50` is OOD and cooled 1990–2009 by `-0.06 K/dec` (`O/LOG.md:2789`).
  - **Best play:** Run **arm B1** (frozen `Se50`, `noise_scale=1.0`) now on `a3e6`, AND train **one deterministic 2-member ocean** (`ocn-det-2m-s1`, 50 ep, only ~30 node-h, `N/LOG.md:464`) to run **arm B2** (exact B4 recipe). That cleanly tests whether a deterministic training ocean is needed without OOD hacks.

---

## 4. Guards, Monitoring, Decision Rules & Seeds

- **Per-epoch cheap checks (e1–e4):**
  1. `make_gates.py atm`: **3-seed damping** (median `1.8–2.2`), **L6 day 1** ($\le 0.10$ K) + day 10 (`N/notes/EVAL-PLAN.md:35`).
  2. **CO2 core**: `+4 K` damping $\ge 1.55$, ERF x1.25 `1.32–2.18`.
  3. **Paired 6-seed 10-yr coupled screen** (`make_gates.py cpl --cpl-seeds`, `N/LOG.md:361-367`): SST RMSE, `0` collapse, ice $\le 0.10\text{ Mkm}^2$, plus CPU `notes/review/2026-12-13-enso/analyze.py` ($\mu$, `a_lh`, `a_sw`, `xcen`, `acf12`, Niño3.4 SD; 6 seeds cuts Niño SD SE to `~0.06`).
  4. **Mini-S2D** as filter only (`d >= -0.04`).
  - **Kill after e2** if both e1 and e2 fail `(iii)`, OR any collapse month, OR 6-seed SST RMSE worsens $> +0.05$ K, OR 6-seed Niño3.4 SD drops below parent `a3e6`.
- **Tier-2 + S2D promotion criteria (top 1–2 epochs):**
  - **ENSO (#1):** Tier-2 Niño3.4 SD ratio $\ge \text{rc3}-0.03$ across all 4 starts (`1990 >= 0.73`; `0201/1950/2040 >= 0.90`) with no degradation in 4–8 yr share / `acf12` / $Q$.
  - **OHU (#2):** 1990 OHU $\le 1.25$ (PASS ii) and `>2000 m` $\le 0.06\text{ W m}^{-2}$ (report both raw and `HFDS_FIX`, `N/eval/common.py:127`).
  - **Non-regression (`N/notes/EVAL-PLAN.md:32-38,63`):** `0` collapse; spurious ice $\le 1/28$; S2D May L4–9 ACC $\hat\Delta \ge -0.02$ and `lower90 >= -0.05` vs `rc3` (plus held-out 0051/0151/0251); worst trend error within $+1$ SE (`~0.015 K/dec`) of `rc3`; 4×40 yr piControl `|SST drift| <= 0.025 K/dec`.
- **Seeds:** Run **2–3 training seeds** for any winning CFT recipe (`B4s2` failed damping at e1, `O/notes/finetunes.yaml:266`). **Space seeds by $\ge 100$** (e.g., `100, 200, 300`), not `1, 2, 3`, to avoid `seed+epoch` shuffle overlap (`N/notes/review/2026-12-13-ocean-diff/codex.md:97`).

---

## 5. Priority Old Diagnostics for Idle Nodes

Skip cloning the full 35-page dashboard/manuscript until a candidate wins. First, **add monthly `ssh`, `D20`, 3-D `u/v/T`, and surface fluxes (`FSNS/FLDS/FLUS/SHFLX`) to tier-2/R3 configs** (`N/notes/ANALYSIS-CATALOG.md:75-76`)—without them, `analyze.py` cannot compute `thermo`/`wwv`/`a_sw`/`a_net` (`N/notes/review/2026-12-13-enso/analyze.py:12-13`; `tier2_feedbacks.tsv:1-7`). Then run, in order:
1. **EN1/EN4 + EN3** (RO $F_1, F_2, \text{BJ}, \xi_T$, 4–8 yr share, $Q$, transitions; `N/notes/ANALYSIS-CATALOG.md:135,137-138`) — directly guides ENSO work.
2. **EN5 (DIAG3 LIM $L/Q$ + coupled $\lambda$)** (`O/notes/slowvar/DIAG3.md:42-126`) — splits excitation vs. operator errors on CPU.
3. **EB2/OC3 + EB8** (depth-band OHC + 4×40 yr piControl drift; `N/notes/ANALYSIS-CATALOG.md:124,130,159`) — catches hidden drift (`B4e2+O3e4` failed at `+0.034`, `O/notes/CAMPAIGN-HISTORY.txt:3249-3250`).
4. **SI3** (spurious open-ocean ice maps + C1–C6 stability; `N/notes/ANALYSIS-CATALOG.md:150`).
5. **S2/W1/P3** (S2D variant A + held-out 0051/0151/0251 + potential-skill gap; `N/notes/ANALYSIS-CATALOG.md:181,183`) — finalists only.
*Defer:* ED1/ED2 (`e3sm_diags`/`mpas_analysis`), X1–X4 daily extremes, S8 292-fig gallery, full dashboard clone.

---

## Ranked Options (Payoff / Cost / Risk)

| Rank | Option | Expected Payoff | Cost | Risk | Action |
|---:|---|---|---|---|---|
| **1** | Finish `vfx` + `ocn-2m-s*` e50 tier-2 + add `ssh/D20/flux` streams & run EN1/EN4/EN5/EB8 | High decision value (OHU bookkeeping vs $\kappa$; clean ocean; true ENSO RO metrics) | Low / sunk | Very low | **Do now** |
| **2** | **Arm B1** (`a3e6` vs frozen `Se50`, 2 spaced seeds) + train `ocn-det-2m-s1` (30 node-h) → **Arm B2** (exact B4 recipe) | High for ENSO amplitude (`0.61→~0.8+`), preserves S2D | ~150–250 node-h | Medium (B3/B11 stochastic-ocean risk hedged by B2) | **Do now** |
| **3** | Inference **AR(1)/$Q$-masked noise** test (reusing O's `-var` branch) + check wind-stress `xcen`/`a_sw` across seeds | Medium for ENSO $Q$ & 4–8 yr share (only lever that moved $Q$ in O) | ~10–20 node-h | Low (inference-only) | **Queue on idle nodes** |
| **4** | Standalone **OHU-targeted ocean FT** (budget-consistent `hfds`, pre-corrector/depth-band loss, 8–16 step windows on `ocn-2m` e50) | High for OHU / deep $\kappa$ if `vfx` + `ocn-2m` fail | ~150–250 node-h | Medium-high (ENSO damping risk) | **Conditional on Rank 1** |
| **5** | **Arm C (joint CFT)** — *only* after adding per-component LR + `hfds` offset + `ocn-2m` e50 | Low-medium (unproven for ENSO; historically bad for OHU) | ~200+ node-h | High (repeats C2 as currently written) | **Block current Arm C; redesign first** |
| **6** | Multi-month coupled BPTT + spectral/variance Niño3.4 loss | Uncertain | Very high (code + GPU RAM) | High (damping/trend regression) | **Defer** |
