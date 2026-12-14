**AGREE with promotion to full tier-2 and S2D. DISAGREE with replacing a3e6-orc3 yet.** Two issues already appear in the completed 1990 ensemble.

### 1. Epoch-selection optimism

I permuted the four bD2 epoch labels independently within each screening seed (100,000 draws). Under the equal-performance null, selecting the highest median produces **0.095 K expected optimism**, with a 95th percentile of 0.178 K. Selection across arms could add more.

The 40-year confirmation reuses seeds 101–106 and the screened decade (`eval/selection.yaml:6`). However, recomputing E1 after excluding 1990–99 gives **+0.229 ± 0.077 K**, 7/8 positive. The improvement survives.

Finish e4 and bS2e2 as planned controls. Compare all three without retrospectively choosing another winner. Both controls currently fail damping at 2.22 (`B-epochs.md:23,30`).

### 2. ENSO evidence

**Credible amplitude improvement, incomplete ENSO improvement.** I reproduce +0.185 K, nominal paired 95% CI [0.032, 0.338]. SD 1.12 approaches the LE median 1.20. E3SM 0101's 1.54 is unusually high.

However, the unrounded E1 ratio **0.72671 misses rc3 − 0.03 = 0.73007**. The release scorer independently gives 0.72622 versus 0.73039 required. Avoid rounding into a pass (`e1.json:227,1811`, `SYNTHESIS.md:30`).

### 3. Release guards

I recomputed the available 1990 annual diagnostics using `eval/metrics.py:245–282`.

| Check | Requirement / finding |
|---|---|
| OHU | **0.994**, deep 0.008 W/m². Excellent. Require 0.75–1.25 and deep ≤0.06. |
| Trends | **1990–2009 error −0.116 versus parent −0.069**, worsening −0.047 ±0.008 K/decade. Serious regression. Report all seven windows, strict ±0.086 and SE-aware tests. Worst error must remain within one SE of rc3's worst. |
| Stability | All 28 finite, zero collapse, annual absolute SST/T2m biases ≤1/2 K, ice >0.10 Mkm² in ≤1/28, preferably zero. |
| Atmosphere | Replicate damping 1.8–2.2 across three seeds. L6 ≤0.10. ERF actually 1.459745, marginally below strict F1, inside amended band. Complete full CO₂ battery including 4× ERF. |
| S2D | May L4–9 ΔACC ≥−0.02 versus rc3, lower90 ≥−0.05, spread/skill 0.7–1.3, zero collapse, held-out confirmation. |

`notes/EVAL-PLAN.md:34–38,63–64`; `co2-abD2e2.json:180–181`.

Require all-start ENSO ratios and no deterioration in 4–8-year share, acf12 or Q. Check ξT, recharge F1 and wind-to-SSH explicitly. The −0.46 acf12 suggests rc3's excessive recharge may be returning (`2026-12-13-enso/README.md:221–234`).

### 4. De50 mismatch

No inherent penalty. B4 establishes precedent (`SYNTHESIS.md:21–22`). Prefer Se50 training on a genuine tie for simplicity. Otherwise judge deployed performance. Archive both checkpoint hashes, generator commands, seed and epoch-selection rationale.
