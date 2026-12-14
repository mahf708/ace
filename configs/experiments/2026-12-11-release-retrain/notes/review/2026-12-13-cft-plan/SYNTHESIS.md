# Synthesis: CFT plan review (codex gpt-6.3-astra high, agy gemini-4-neon high), 12-13 ~21:15

Both reviews: codex.md and agy.md in this directory. I checked the claims I act on.

## Agreed by both
1. **Atm-only arm B first.** B4 (frozen ocean) is the only fine-tune that improved ENSO amplitude without breaking OHU or trends.
2. **The joint arm C, as planned, would repeat C2.**
   - Ocean `loss_weight` is nearly inert under one AdamW: the scale cancels in m/sqrt(v) (fme/core/optimization.py:351-355; fme/coupled/stepper.py:1986).
   - `optimize_single_component_per_batch` only halves updates and still runs the full forward pass (fme/coupled/stepper.py:1926-1936).
   - Real guards would be per-component LR (ocean 1–3e-6; about 20 LOC, not built), sparse ocean steps, the budget-consistent hfds offset during CFT, and a clean ocean (ocn-2m e50). Never pair it with onr1e50.
3. **Reframe the ENSO target.** A single member's 40-yr periodogram peak is noisy (E3SM itself: 2.4–5.6 yr across starts).
   - The robust deficit is excess biennial regularity with too little 4–8 yr power: share 0.12 vs 0.22, Jan–Mar lag-12 r −0.54 vs −0.32, Q 2.11 vs 1.41 (O notes/enso-paper-2612.02784/REPORT.md).
   - Arm B can fix the amplitude deficit of the non-CFT atmospheres.
4. **Twenty-day windows with per-step detachment cannot teach ENSO timescales.**
   - The period needs new training code: a 20→60→120-day curriculum, truncated BPTT, and regional recharge, wind-response and flux objectives. That is a research track and memory-limited; defer.
   - Cheap lever to queue: inference-time AR(1) persistent noise (agy). In O it was the only thing that moved Q (O notes/lit-1205/RESULTS-P1-P3.md:210-213).
5. **Seeds:** use 2–3 widely spaced training seeds (100/200/300), because the sampler uses seed+epoch.
6. **Diagnostics first:** ssh/D20/thermocline/flux fields; RO F1/F2/BJ/ξ, 4–8 yr share, Q; LIM L/Q decomposition (DIAG3); depth-band OHC and piControl drift; spurious-ice maps.

## Resolved disagreements
- **Frozen ocean for B.** Codex found B4's original deterministic ocean De50 in the CFS archive (MD5 verified: /global/cfs/cdirs/m5451/mahf708/hist-v2026.10/runs/ocn-prod-det-2m-s1/.../ema_ckpt_0050.tar). So there is no need to train a deterministic ocean (agy's proposal). Run **B-D** (vs De50, the true B4 recipe) and **B-S** (vs Se50) as a matched pair. Deploy with Se50.
  - Old evidence: B3/B11 vs stochastic oceans failed trends; B4 vs De50 won.
- **Atm parent.** agy: a3e6 (best tier-2 score 1.11, damping and L6). codex: a3e10. Decision: **a3e6 is the primary parent**, and a3e10 is added only if its e10 gates beat a3e6.
- **Arm C.** Codex: "C-light" now (B's atmosphere schedule plus sparse ocean steps 0:.8,1:.1,2:.1, 2 epochs). agy: block until per-component LR exists. Decision: no C until ocn-2m e50 lands (~12-15 01:00) and per-component LR is scoped; then C-light with per-component LR.

## Plan
1. After the smoke: launch B-D and B-S on a3e6, seeds 100 and 200 (4 arms, 4 nodes each, 4 epochs).
   - Per epoch, run A1 gates, CO2 core, a 6-seed coupled screen with the ENSO feedback script, and mini-S2D.
   - Kill rule (agy): (iii) fails at e1 and e2, any collapse, coupled RMSE worse by > 0.05, or Niño SD below the parent.
   - Promotion: tier-2 Niño SD ≥ rc3 − 0.03 at every start; no loss of 4–8 yr share, acf12 or Q; OHU ≤ 1.25 with >2000 m ≤ 0.06; the usual guards.
2. Queue an inference-only AR(1)-noise ENSO test on idle nodes, once the O `-var` code (25c1e10f1) is checked against N.
3. Scope per-component LR, then C-light on ocn-2m e50.
4. ENSO training-objective research (curriculum, truncated BPTT): proposal only, for later.
