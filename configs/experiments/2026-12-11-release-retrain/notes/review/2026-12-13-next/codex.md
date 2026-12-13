# Review — 2026-12-13

**My recommendation is to finish e10, preserve a3e6, and spend the next substantial compute allocation on coupled fine-tuning and replicated evaluation.** I would extend one atmosphere to e15 experimentally. I would not extend all five to e30.

The old campaign provides considerably stronger evidence for improving climate fidelity through atmosphere-only CFT than for improving S2D through additional pre-training. Even B4’s historical May ACC gain was only **+0.009 [−0.026, +0.052]** (`O/notes/SHORTLIST-20261129.md:43-53`).

## Ranked experimental plan

Costs are incremental GPU-hours, estimated from `N/LOG.md:22,36,93,216,333` and `O/notes/FINETUNE-RL-POINTERS-20261128.md:49-51`.

| Priority | Experiment | Approx. GPU-h | Pre-register success |
|---|---|---:|---|
| 1 | Establish the actual retrained baseline and replicate screens | 200–300 | Pass (iii)/(iv), amended S2D bar and forced-response safeguards |
| 2 | Atmosphere-only CFT against frozen o1e50, two ocean-noise settings, two training seeds each | 240 training + 100–200 screening | Improve full May ACC over the untreated parent, retain pathway and climate safeguards |
| 3 | Independently confirm the best CFT and untreated systems | 600–1,000 | Replicated ACC improvement, held-out confirmation, improved or equivalent forced response |
| 4 | Extend a3 to e15 conditionally | 360–400 training + ~55 tracking | At least one later checkpoint retains replicated (iii), improves variability and survives coupled screening |
| 5 | If only a3 remains competitive, train two more independent seeds through e8 | 1,150–1,280 training | Obtain another stable, pathway-credible parent competitive with a3 |

These are proposed experiments beyond the signed-off funnel. Record the additions before inspecting their results.

## 1. Establish the baseline first

**a3e6+o1e50 remains untested as a pair.** The two successful component swaps do not establish joint performance. Run that pairing immediately alongside the registered e10 selection. Preserve a3e6 even if a later epoch passes.

Keep a2 as a conditional second parent. Its mini-S2D advantage accompanies weaker SST coupling and excessive direct CO₂ sensitivity. Also reconsider a4 if recovery persists. It actually passed the e6 coupled screen after four poor epochs (`N/LOG.md:346-354`).

Retain the registered ocean e50/e75/e100 rule. The old four-member Arctic result changed substantially at twelve members, and neither earlier epoch demonstrated superior decline (`O/LOG.md:3806`; `N/notes/EVAL-PLAN.md:65`).

## 2. Reproduce the useful parts of B4

The important distinction is that **B4 trained against frozen deterministic De50**, then shipped with stochastic Se50. Training against frozen stochastic Se50 was B3, whose 1990 errors with S were −0.10 to −0.12 (`O/notes/MODEL-STRENGTHS.md:26`).

I would run two matched arms:

- **Primary:** frozen o1e50, ocean noise zero during training.
- **Control:** frozen o1e50, ocean noise 1 during training.

Evaluate both at shipped noise 1. Zero-noise stochastic Samudra is an experimental approximation to De50. Its learned dynamics may differ substantially.

Use B4’s AdamW 1e−5, 100-step warmup, four coupled steps, two-member 90/10 CRPS/energy loss, last-step supervision, and atmospheric windows 1/4/21/41 with probabilities .25/.25/.30/.20. Save EMA e1–e3. Keep atmosphere stochastic and ocean parameters frozen (`O/configs/cpl-cft-B4.yaml:178-238`).

Replicate training because B4 seed 2 already missed damping at e1 (`O/notes/CAMPAIGN-HISTORY.txt:4861-4863`). Advance a second parent only after its untreated screening results justify it.

## 3. Measure improvement honestly

- **Coupled screens:** use 4–8 matched noise seeds per finalist. Estimate paired SD directly. If it is 0.06 K, detecting 0.05 K improvement requires roughly nine pairs, and 0.02 K roughly 56 pairs at 80% power, one-sided 5%.
- **S2D:** use all 78 starts, repeat finalists with 2–3 inference seeds, bootstrap paired starts, and report seed sensitivity. An old identical-model rerun shifted ACC by −0.031 (`O/notes/CAMPAIGN-HISTORY.txt:4891`). Require positive paired improvement with lower90 above zero for a convincing superiority claim. Keep the amended non-inferiority rule separately.
- **Trends:** tier 2 for selection, then 24–32 fresh members for decisive windows. Include 0201, where rc3’s **+0.118** is actually its largest error (`N/eval/results/rc3.md:7`). Report OHU by depth, ENSO amplitude/period and uninterrupted drift.

Reserve 0051/0151/0251 for confirmation. Explicitly use `--ref rc3` and calculate the amended paired statistics. The held-out scorer defaults to old B4 and retains the old W1 verdict (`N/eval/s2d/score_oos.py:524-537,595`). Avoid 2045 validation selection.

## 4. Why stop pre-training early?

I counted historical E66 single-probe (iii) passes across ten seeds:

| Epoch | 6 | 9 | 12 | 15 | 20 | 24 | 30 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Passing | 7 | 3 | 3 | 3 | 0 | 0 | 1 |

Source: `N/eval/ref/old-e66-gates.json:4-1422`. L6 passed all ten at e20–30. Damping deteriorated through reflected shortwave feedback. Variability improved, but e15/e24 showed no consistent S2D gain and e24 suffered eddy collapse (`O/HANDOFF.md:189-213,261-264`).

Track shortwave damping, wind stress, Southern Ocean ice, SST-response timing, fast land/ERF and mini-S2D. Treat these as diagnostics. None reliably predicts forced trends.

## What I would skip

- **SWA and LR decay:** epoch averaging cooled 0.77 K in ten years and annealing failed to restore damping (`O/HANDOFF.md:189-194`).
- **Ocean-only/joint CFT, piControl mixing, volcanic and energy corrections:** documented OHU failures, compensating trend errors or damping loss (`O/notes/FINETUNE-REPORT-20261127.md:18-48`). Longer stochastic ocean windows improved ENSO but failed to improve trends (`O/notes/finetunes.yaml:458-466`).
- **Freeze-most and +4K supervision:** worthwhile second-generation research, still unproven here (`O/HANDOFF.md:244-254`).

Finally, distinguish rc3’s **2.05 criterion-(iii) damping from its 1.56 +4K damping** (`N/eval/results/rc3.md:7`; `N/eval/results/co2-arc3.md:69`). Preserving a3e6’s unusually good performance on both probes is a particularly valuable constraint on CFT.
