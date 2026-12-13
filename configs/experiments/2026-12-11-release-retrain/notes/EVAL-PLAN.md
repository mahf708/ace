# Evaluation plan (pre-registered) — signed off 2026-12-12

Written 2026-12-12, before any coupled result from the retrained models was read. Basis:
`notes/review/2026-12-12-gates/SYNTHESIS.md` (three-reviewer gate review), `notes/EVAL-INVENTORY.md`,
`notes/ANALYSIS-CATALOG.md`. Once signed off, changes are added below as dated amendments, never edited in place.

## 1. Candidates

- Atmosphere: atm-s1..s5, epochs 1..10 (EMA checkpoints).
- Ocean: ocn-s1..s3, epochs 10/20/30/40/50 (EMA). `ocn-noramp-s1..s3` is a control arm for the ramp question; it competes only if it is better on the same funnel.
- rc3 (shipped settings: ramp on, no guard, noise 1.0, 250 m OHC) is re-measured under this code at every stage as the reference.

## 2. Funnel

| stage | what | runs on | pass rule |
|---|---|---|---|
| A1 atm, every epoch | `make_gates.py atm`: damping, L6 day 1/10, alone 10 yr | idle pool nodes, queued as each epoch lands | screen only, recorded for all |
| A2 ocean, every 10 epochs | ocean-alone 10 yr gate | idle nodes | no NaN, no collapse, SST bias within rc3's ±0.05 K |
| B pick | per atm seed: the latest epoch with damping 1.8-2.2 and L6 ≤ 0.10 K; if none, the epoch with the smallest violation. Per ocean seed: e50 unless A2 fails, then the latest passing epoch | — | — |
| C coupled screen | the 5×3 = 15 pairs from B, coupled 10 yr from 1990 | idle nodes | stability (iv) + collapse monitor + no spurious open-ocean ice + SST RMSE ≤ rc3 + 0.05 |
| D S2D | variant A (78 May/Nov starts × 10 members, 24 months) for the top 4 of C by SST RMSE, plus rc3 | idle nodes | ranking metric below |
| E forced response | tier 2 (1990×8, 1950×8, 2040×8, 0201×4) for the top 2 of D | idle nodes | reported; §3 item 5 |
| F confirm | the winner and rc3 on held-out 0051/0151/0251 starts, fresh noise seeds | idle nodes | §3 item 4 |
| G fine-tune A/B | the winner with and without the 3-epoch coupled fine-tune, through D-F again | pool | the CFT is kept only if it beats no-CFT on D's metric |

- Ranking metric for D: May-start Niño3.4 ACC, leads 4-9, mean over members. Tie-break (within 0.01): G1-G4 gate count, then November ACC, then SST RMSE from C.
- Every rejection is logged with its reason, together with the denominator (how many were screened at each stage).
- Validation loss is not used to choose epochs. The val year 2045 overlaps the 2040-59 trend window.

## 3. Success bar (FOR SIGN-OFF)

A retrained pair ships if, and only if, all of the following hold:

1. **Safety.** No NaN and no collapse month in any C-F run. Spurious open-ocean ice occurs in no larger a fraction of members than for rc3 (rc3: 1 of 28 in tier 2).
2. **(iii) screen.** Damping 1.8-2.2 and L6 ≤ 0.10 K for the chosen atm checkpoint, replicated over 3 noise seeds (the median must pass).
3. **S2D non-inferiority** against rc3 re-measured under this code: May Niño3.4 ACC L4-9 ≥ rc3 − 0.02. A bootstrap over starts (1000 draws) gives P(Δ ≥ −0.02) ≥ 0.9.
4. **Held-out confirmation.** Item 3 holds again on the 0051/0151/0251 starts.
5. **Forced response.** Report (i), (ii) and OHU by depth for both systems. This is not a pass/fail gate, because rc3 fails (i) itself. The retrain must not be worse than rc3 by more than one ensemble SE (about 0.015 K/decade) in its largest |trend error|.

If no pair meets the bar, rc3 stays the release and the retrain is reported as a reproduction study.

## 4. Analyses per stage (from ANALYSIS-CATALOG)

- C: global and Niño3.4 SST/T2m series; ENSO std, spectrum peak and asymmetry; ice extent (both hemispheres); closure of TOA − surface flux − dOHC.
- D: ACC/RMSE by lead and region; spread/skill ratio; G1-G5 scorecard (r28 metrics).
- E: trends per window (strict and SE-aware); OHU 0-700/700-2000/>2000 m; patterns (Pacific zonal SST gradient, polar amplification); piControl drift ≤ 0.025 K/decade if a 0201 control is run.
- Finalists only: +4 K damping probe, multi-week L6.

## 5. Automation

- The hourly check-in queues the A1 gates for any new atm epoch, and the A2 gates for ocean epochs 10/20/30/40/50, with `make_gates.py` + `make_task.py`. The pool task names follow `5x-atm-gates-e<N>` and `5x-ocn-gates-e<N>`.
- Each result is scored as soon as its task's done marker appears. Results go in `eval/results/` and the dashboard.

## Amendments

- 2026-12-12, sign-off (user): the plan and the §3 bar are approved as written. Near misses are judged holistically, not mechanically. When a call is close (for example, an ACC Δ just under −0.02 or a damping value just outside 1.8-2.2), we weigh all the evidence with an open mind instead of failing it on one number. Every such judgment is logged with its reasons.
- 2026-12-12 20:10, per-epoch tracking (user: "track other metrics per epoch"). For every atm epoch, in addition to the A1 gates:
  - (a) the CO2 core set `make_co2.py <s>e<E> --core`: step x1.2/x2/x4 + SST+1 K, +4 K, ERF x1/x1.25; ~7 GPU-h per atmosphere;
  - (b) a coupled 10-yr screen with the rc3 ocean, `make_gates.py cpl a<s>e<E>-orc3`: SST bias, RMSE, ENSO, ice.
  - The full CO2 battery (adds AIMIP 1990-2029 and ERF x0.5-x4) runs at e6 and e10.
  - These are tracking metrics, not gates. They feed the holistic judgment at stage B.
- 2026-12-12 21:30, decisions after the CO2 review round (notes/review/2026-12-12-co2/SYNTHESIS.md), made before any coupled result from a retrained ocean or a selected atmosphere was read:
  - §3 item 3 (S2D non-inferiority): report the exact paired-bootstrap statistics (point Δ, one-sided 90% lower bound, P(Δ ≥ -0.02)). The working bar is option 2: Δ̂ ≥ -0.02 and lower90 ≥ -0.05. As written, P(Δ ≥ -0.02) ≥ 0.9 needs Δ̂ ≈ +0.01 at the measured bootstrap SD of ~0.023. The final call is holistic (user: "always judge holistically as well as report exact metrics").
  - §3 item 2 (L6 ≤ 0.10): kept as registered. Every candidate also reports the pathway guards: +4K land K/K, ERF(x1.25) vs the 1.32-2.18 band, fast land/ERF, the AIMIP T_0 pathway, and sst1 land d8-14 and d46-60. The judgment is holistic.
  - Ocean epoch: e50 is the default. e75/e100 replace it only if demonstrably better under identical inference settings: coupled SST RMSE lower by more than 1 paired SE in ≥ 2 of 3 seeds, with no degradation in the Nino3.4 SD ratio (≥ e50's - 0.03), spurious ice or the Sept Arctic ice response. Ties go to the earlier epoch. All candidates are counted.
  - Per-epoch tracking adds a mini-S2D (May starts subset, 3 members, 12 months, minimal output; rc3 on the same subset). It is a tracking metric, not a gate. Its raw outputs are deleted after scoring to keep scratch clean.
- 2026-12-13 ~09:00, next-phase decisions after the review round notes/review/2026-12-13-next/SYNTHESIS.md (user):
  - Stage G (coupled fine-tune) is DEFERRED. The user's hypothesis: the CFT is only marginally helpful and not fundamental, and fine-tuning against a deterministic ocean is not important. We first assess the retrained system without any CFT (stages B-F on no-CFT candidates), then revisit G with that evidence. Old evidence consistent with this: B4's S2D gain was +0.009 [-0.026, +0.052] (O/notes/CAMPAIGN-HISTORY.txt:3259).
  - Replicated screening: finalists get 6 coupled noise seeds (`make_gates.py cpl --cpl-seeds`), compared paired; single 10-yr screens and mini-S2D are filters, not rankers.
  - The pair a3e6+o1e50 is evaluated directly (it had only been screened with rc3 halves).
  - Atmosphere extension to e15 (not e30) for a3 and at most one other seed, decided at e10 from e6-e10 evidence (A1 (iii) passes, coupled passes, CO2 pathway), at constant lr; earlier EMA checkpoints are kept and stay eligible. Stop a run early if (iii) fails at two consecutive epochs AND its coupled screen fails.
  - Not pursued: checkpoint averaging/soups, LR anneal, ocean-only/joint/chained fine-tunes, lower inference noise (all failed in the old campaign; see SYNTHESIS "Do not do").
