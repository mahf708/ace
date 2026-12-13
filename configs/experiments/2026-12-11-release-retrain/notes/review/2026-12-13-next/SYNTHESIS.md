# Next-phase review, 2026-12-13: synthesis (Claude, coordinator)

Question (PROMPT.md): how to improve on the current best retrained pieces (atm a3e6, ocean o1e50) by more pre-training
and/or fine-tuning. Reviewers: codex (codex.md), copilot (copilot.md), an independent Opus subagent (opus.md); agy
pending (agy.md). Claims marked VERIFIED were checked against the files.

## Corrections to the framing (agreed)

1. **a3e6 + o1e50 has never been run as a pair.** Each was screened with the other half = rc3. (codex, copilot)
2. **rc3's fine-tune B4 trained against the frozen deterministic ocean De50**, not a stochastic one
   (O/notes/finetunes.yaml:237, VERIFIED). Fine-tunes against stochastic oceans made forced trends worse (B3; B11 kill,
   finetunes.yaml:278, VERIFIED). This retrain has no deterministic ocean; noise 0 on a stochastic Samudra is only an
   approximation (lower inference noise cooled 1990-2009 by ~0.06 K/dec, O/LOG.md:2789 per opus).
3. **B4 did not improve S2D**: +0.009 [-0.026, +0.052] vs its parent (O/notes/CAMPAIGN-HISTORY.txt:3259, VERIFIED). Its gains
   were OHU, ENSO amplitude and the slow CO2 response.
4. **Checkpoint averaging and LR decay already failed**: EMA epoch average e4-e8 cooled the coupled run 0.77 K in 10 yr;
   cosine decay (E69) and late anneal lowered damping (CAMPAIGN-HISTORY.txt:3255-3257, VERIFIED).
5. **Late epochs**: old E66 single-probe (iii) passes over 10 seeds: e6 7/10, e9 3, e12 3, e15 3, e20 0, e24 0, e30 1
   (codex, from eval/ref/old-e66-gates.json). e15/e24 gave no S2D gain; e24 had eddy collapse.
6. a3e6 is the best of ~30 seed-epoch screens (expect regression to the mean); its L6 at day 10 is 0.43 vs 0.17 (rc3).
   Its e5->e6 damping jump is within single-probe noise. (opus)
7. Two different "damping" numbers: criterion (iii) probe (rc3 2.05) vs +4K (rc3 1.56); a3e6 is good on both (2.05/2.05).
8. Criterion (i) forced trends: old split test puts 1990-2009 ~98% on the atmosphere, 2040-59 ~91% on the ocean (opus).
   Neither more epochs nor CFT is likely to fix (i).
9. score_oos.py defaults to `--ref old:B4e3-S`; stage F must pass `--ref rc3` (VERIFIED, score_oos.py:7).

## Ranked plan (consensus)

1. **Finish the funnel, no new training cost.** e7-e10 tracking continues; keep a3e6 regardless. Run the pair
   **a3e6+o1e50** now. Replicate: 4-8 noise seeds for coupled screens of the finalists (rc3, a3e6-orc3, arc3-o1e50,
   a3e6-o1e50), 3 seeds for damping/L6; the full S2D + tier-2 for the chosen pair. (all three)
2. **B4-like CFT on the chosen parent (a3e6 or the e10 pick) against frozen o1e50**: B4's recipe (AdamW 1e-5, 100-step
   warmup, 4 coupled steps, CRPS/energy 90/10, windows 1/4/21/41, EMA e1-e3; O/configs/cpl-cft-B4.yaml). Two arms:
   ocean noise 0 (primary, closest to De50) and noise 1 (control), 2 training seeds each (B4's second seed missed damping).
   ~120-250 GPU-h training + evaluation. Success: paired full S2D vs the no-CFT parent (lower90 > 0 for "better", the bar-3
   rule for "not worse"), all release bars and CO2-pathway guards kept; expected gains are OHU / ENSO amplitude. (all three)
3. **Extend 1-2 stable seeds (a3 + one) to e15, not e30**, constant lr, with stop rules on (iii) and coupled stability.
   ~400-800 GPU-h. (all three; copilot/opus: two seeds)
4. **Ocean e75/e100 under the registered rule**, with paired multi-seed screens, not single runs. (all three)
5. **Multi-seed S2D ensemble** (pool members from 2-3 good atm seeds; no training; ~92 GPU-h per extra seed): targets
   under-dispersion; proposed in the old campaign, never tested. (opus)
6. More independent atm seeds through e8 if only a3 stays competitive (~1,200 GPU-h). (codex)

## Do not do

Checkpoint averaging / soups / LR anneal; ocean-only or joint CFT; chained CFT; piControl / volcanic / new-data
fine-tunes; energy-corrector tuning; CO2 jitter/pinning; lower inference noise; >15 epochs blind; selecting by val loss
(2045 overlaps a trend window) or on scored S2D starts; ranking by mini-S2D or single 10-yr screens (filters only).

## User decision (2026-12-13 ~09:00)

Agree with the plan except the coupled fine-tune: defer it. Assess the retrained system without CFT first, then revisit.
The user doubts both the value of CFT and of a deterministic training ocean. Recorded in notes/EVAL-PLAN.md amendments.

Note: agy produced no output (stalled 1.5 h waiting on its own background task) and was stopped at ~09:00; this synthesis rests on codex, copilot and opus.
