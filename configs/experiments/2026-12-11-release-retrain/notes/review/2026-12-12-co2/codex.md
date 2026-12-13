# Retrain review — 2026-12-12 evening

**Recommendation:** Continue training both components. Preserve the registered release criteria, amend ocean selection before e50, and fix two evaluation issues before interpreting coupled results. The e3 CO₂ results warrant investigation, but premature intervention risks sacrificing forced response.

Paths below are relative to N unless prefixed with O.

## 1. Does weak land–SST coupling explain the shortcut?

**Verified:** The association is real. The causal interpretation is premature.

- s3 is particularly informative. Its AIMIP land trend matches rc3 almost exactly (0.407 K/decade), despite retaining only 49% under held CO₂ versus rc3's 63%. Yet its +1 K SST land response catches up by days 46–60 (1.025 versus 0.994 K/K), and its +4 K land/ocean amplification ratio is essentially unchanged (1.151 versus 1.137). This suggests slower adjustment and weaker ocean-air warming contribute to the apparent land deficit (`eval/results/co2-{a3e3,arc3}.md:7-10,33-34,46-48`).
- `S_X` subtracts the same old RR1 radiative estimate, 0.087 K/decade, from every checkpoint. Different radiative sensitivities therefore contaminate inferred shortcut differences (`eval/co2.py:16-23`). Report hist-minus-held directly.
- L6 samples one July IC, one six-hourly output and all land. The battery averages eight ICs, excludes polar land and normalizes by ppm (`eval/gates.py:129-142`, `eval/co2.py:440-477`). Noise replication establishes precision conditional on that IC.
- Old pinned and unpinned nets both produced 0.30 K/K land sensitivity despite radically different L6 (`O/notes/MODEL-STRENGTHS.md:197,217`).

**Cheap test:** At e3/e6/e9 compare paired, identical-mask, identical-window CO₂ and SST responses across the eight ICs, retaining individual IC differences. Add one combined CO₂×1.2/SST+1 arm to estimate interaction. Compare within-seed changes against E66S06e9 before CFT. The old equal-epoch L6 shift already weakens a purely epoch-based explanation (`LOG.md:221,232-235`). Attributing it to 0301c requires a matched training ablation. A short paired e1 replay swapping only 0301 would be informative if the old data survive.

## 2. Should higher L6 disqualify a release?

**Keep the registered 0.10 K screen** and three-seed median for the primary reproduction claim. Advance one otherwise strong high-L6 challenger separately. Avoid jitter or pinning now. Old jitter halved ERF, and pinned runs lost coupled warming (`O/notes/CAMPAIGN-HISTORY.txt:4897`, `O/notes/MODEL-STRENGTHS.md:217`).

Decide on coupled outcomes:

- May Niño3.4 ACC L4–9 ≥ **0.7091**, paired bootstrap probability of non-inferiority ≥0.90, repeated against the corresponding held-out rc3 baseline.
- Maximum absolute tier-2 SST trend error ≤ **0.133 K/decade** across all seven windows, implementing the registered one-SE allowance. rc3's largest error is actually **+0.118** on 0201, alongside −0.104 in 2040–59. Extra warming could hurt (`eval/results/rc3.md:7`, `notes/EVAL-PLAN.md:34-38`).

Report member-mean and LE comparisons separately. Historical agreement cannot establish extrapolative CO₂ fidelity.

## 3. Five cheap per-epoch diagnostics

All reuse planned outputs.

| Diagnostic | Reference or purpose |
|---|---|
| ×1.25 land warming per ERF | E3SM 0.144, rc3 0.353 K/(W m⁻²). Flag nonpositive ERF separately. |
| ×1.25 LW fraction | E3SM 0.906, rc3 0.820, s4 **0.220** despite near-perfect total ERF. |
| +1 K land adjustment fraction, days 8–14 / 46–60 | rc3 0.297. Separates delayed adjustment from persistent weakness. |
| +4 K land/ocean amplification | rc3 1.137, E3SM ≈1.36. |
| Coupled detrended Niño3.4 SD ratio | Compare with matched 10-year rc3 and E3SM. Avoid ranking on a decade's spectral peak. |

Sources: `eval/results/co2-{arc3,a4e3}.json:494-509`, `eval/results/co2-arc3.md:33-34,46-48`, `eval/metrics.py:15-17`, CFS `runs/deep/w6-co2/e3sm_piclim.txt:29-31`.

## 4. Ocean extension

**Pre-register now.** e75 matches Se50's per-member exposure. e100 doubles optimizer steps against three highly correlated histories. Risks include memorization, damped variability, accumulated subsurface drift and ramp-masked ice errors. Old release held-out ACC fell from 0.923 to 0.786 (`O/notes/MODEL-STRENGTHS.md:223`). Ramp gradients also enter SST/salinity (`notes/review/2026-12-12-gates/SYNTHESIS.md:24-30,47-49`).

My proposed rule:

1. Evaluate only e50/75/100 for selection, both training arms, identical inference ramp, fixed rc3 atmosphere and paired noise seeds.
2. Require A2, complete finite trajectories, zero collapse/spurious ice, and absolute piControl drift ≤0.025 K/decade. Inspect depth-resolved OHU and Antarctic ice.
3. Select one common arm/epoch by median coupled SST RMSE across three training seeds. Prefer e50 unless improvement exceeds one paired SE and occurs in ≥2 seeds. Break ties toward earlier epochs. Exclude failing individual checkpoints.
4. Freeze before D. Keep remaining epochs descriptive and held-out members untouched.

## 5. Evaluation blockers and improvement

**Confirmed failure:** Held-out rc3 scoring already crashed (`pool/logs/53-score-s2d-rc3-oos.sh.63017274.log:1-9`). Assembly demands all 78 A dates (`eval/s2d/assemble.py:124-130`). Port `O/scripts/deep_w1/score.py:1-15` for own-member truth, actual starts, separate climatologies and stratified paired bootstrap. Current G1 also tests −0.10, whereas sign-off requires −0.02 (`eval/s2d/s2d_gates.py:165-169`).

**False assurance:** Coupled `screen=PASS` checks only final SST bias and mean heat flux. It omits registered RMSE, collapse and spurious ice criteria (`eval/gates.py:253-273`). Implement those explicitly and reject incomplete trajectories.

**New experiment:** During CFT, add a low-weight loss on same-calendar-date differences in regional land temperature between training members. Shared CO₂ cancels, rewarding sensitivity to differing physical states while preserving the historical forcing signal. Test against identical-seed ordinary CFT before confirmation.

Read-only review completed. No files changed or jobs launched.
