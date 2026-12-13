# copilot (fusion) review — tool trace removed; full output in the session scratchpad
**Verdict:** The e3 results warrant monitoring, not a causal diagnosis or rejection. Keep the signed-off release bar, but amend the expanded selection rule before reading further candidate results.

1. **CO2 interpretation.** The new checkpoints have weaker land responses to SST and stronger early CO2 responses than the e9 references, but that does **not** establish that the former causes the latter (`N/notes/CO2-BATTERY-E3.md:7-8,17-24,28-30`). The shortcut estimate subtracts the *same old checkpoint’s* radiative response, 0.087 K/decade, from every new model; it cannot establish their individual radiative/shortcut splits (`N/eval/co2.py:17-19,336-340`). L6 uses one IC and an absolute day-1 response; the battery uses eight ICs, days 1–3, a different land mask and K/100 ppm (`N/eval/gates.py:15-17`; `N/eval/co2.py:26-27`).

   **Verified:** eight noise seeds barely change L6; training-seed spread remains substantial. The e3 comparison with old *e3* seeds also shows a shift, so epoch mismatch alone cannot explain it; 0301c causation remains unproven (`N/LOG.md:219-235`). Cheap separation: evaluate archived old e3/e4 checkpoints and new matching epochs with the **same eight ICs and paired noise**, including CO2 and SST steps; compare distributions across training seeds. A matched-seed retrain swapping only 0301 is needed for a causal data attribution.

2. **Release decision.** Higher L6 is a warning for counterfactual CO2 use, not proof of worse coupled warming or S2D. Keep the existing safety/replicated **|L6| ≤ 0.10 K** and damping screen unless formally amended; do not lower L6 by jitter or pinning merely to pass it. Old pinned arms lost forced response (`O/notes/MODEL-STRENGTHS.md:217`).

   For shipping, decide on **paired S2D non-inferiority and coupled forced SST trends**, not L6 alone: May Niño3.4 ACC ≥ rc3 − 0.02, with the registered bootstrap criterion; rc3’s measured point estimate makes that about **0.709** (`N/notes/EVAL-PLAN.md:35-38`; `N/eval/results/s2d-rc3.md:8`). For forced response, retain the registered worst-window absolute-error non-inferiority margin of **0.015 K/decade**, while reporting the original ±0.086 benchmark separately. Do not claim forced-response success merely because rc3 under-warms. Increase ensemble size for near-boundary decisions; eight members have produced false passes (`N/notes/review/2026-12-12-gates/SYNTHESIS.md:39-43`).

3. **Per-epoch additions, at most five:** report these alongside—not as new post-hoc gates:
   - **CO2 land response at days 46–60**, across the eight paired ICs; day 1 misses persistence.
   - **Land warming per ERF** at x1.25, against E3SM’s 0.265 K / 1.843 W m⁻².
   - **LW/SW ERF components**, to distinguish correct total forcing from compensating errors.
   - **Ocean heat uptake by depth / budget closure** from the coupled screen, against rc3 and E3SM.
   - **Seasonal NH/SH ice-area bias**, not just global SST; include spurious-ice area.

   The first two are already obtainable from the core outputs; the reference definitions are in `N/eval/ref/co2-reference.md:24-59`. Preserve uncertainty and matching masks/windows.

4. **Ocean extension.** Constant learning rate does not guarantee improvement: repeated exposure to three members can worsen generalization, long-term drift or ice even as validation loss falls. e75 approximately matches Se50’s per-member exposure, not its total optimization steps (`N/notes/review/2026-12-12-gates/SYNTHESIS.md:46-49`). The ramp also changes training gradients; compare ramp-on and ramp-off under identical inference settings.

   Register a **prospective amendment**, acknowledging e10–30 have already been inspected: per seed and arm, test e50, e75 and e100 identically; select the **first** in that order passing the original A2 rule, otherwise use the latest passing originally registered e10–40, or reject if none passes. Require complete runs and the same rc3-relative bias definition. Then test selected oceans for 40-year drift and ice with fixed partners; reserve held-out members and fresh noise for confirmation. Do not choose the best-looking epoch retrospectively.

5. **Fragility and new idea.** `N/eval/gates.py:253-272` labels a coupled screen PASS using only SST bias and flux—not the plan’s collapse, ice and SST-RMSE criteria—and `:79-80,187-188` can truncate on missing stress or replace missing ice with zero. Require complete lengths, finite fields and explicit checks before any pass. The S2D G1 code uses a different, much looser failure rule than the release non-inferiority rule (`N/eval/s2d/s2d_gates.py:160-172`); implement the latter explicitly. Held-out starts use each member’s own state (`N/eval/s2d/make_s2d.py:14-16`): score against that member’s E3SM trajectory, not HadISST, and register the aggregation and paired bootstrap. The generator currently fixes seed 101 (`:42`), so fresh-noise confirmation needs explicit support.

   **Exploratory improvement:** fine-tune with a weak, E3SM-calibrated **land response to prescribed SST perturbations** constraint, alongside ordinary historical loss—not CO2 jitter. Test against an otherwise identical control for coupled trends, S2D and ice; it directly targets the observed SST-response deficit without presuming that removing the CO2 pathway is safe.

