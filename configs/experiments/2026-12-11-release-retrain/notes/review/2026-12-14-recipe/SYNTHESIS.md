# Synthesis: codex (gpt-6.3-astra) + agy (gemini-4-neon), open prompt on the release recipe, 12-14

Prompt: PROMPT.md (short and open on purpose). Full answers: codex.md, agy.md.

## Verified by me
- The CFT data covers half of the two members: 0101 1940-1990 + 0201 1990-2040 (cft/make_cft_configs.py TRAIN; agy). This is a legacy split from the old campaign.
- The tier-2 trends in MANUSCRIPT-REPRO are SST (`sst_p`), not T2m (codex). The label is fixed; T2m errors are larger (1990-2009: rc3 -0.141, a3e6 -0.123).
- ocn-2m early screens (gates.py, seed 101; codex aggregated all 6 seeds): very large seed spread at e10/e15. Only arc3-o2m1e15 passes stage C. o2m3e10 has spurious ice of 3.7 Mkm2, and o2m2e15 has the cleanest bias (+0.01) but the weakest ENSO. Too immature to judge; keep training.

## Where they agree independently (strongest signal)
1. **Shared ocean noise across the CFT ensemble members** ("common random numbers"). The ocean stays the frozen shipped stochastic model. Both reviewers propose the same mechanism for why De50 CFT raises ENSO: independent ocean noise per member already provides CRPS spread, which removes the gradient that pushes the atm to make its own. This is inside the recipe and would explain rc3's De50 effect without a deterministic model. It needs a small fme change (frozen ocean noise broadcast over n_ensemble).
2. **More widely spaced 2-member ocean seeds.** Seeds 1/2/3 share 48-49 of 50 epoch sampler sequences, and ocean seed sensitivity is the dominant uncertainty. Codex: seeds 101/201/301. agy: one seed, plus an LR decay tail.
3. **Deep OHU (>2000 m) as the central ocean diagnostic**, including the 2040 start. Excess deep uptake grows after the first 5 years (codex: a3e6 +0.084 -> +0.215 W m-2) and is compensated by too little upper-ocean uptake. Add depth-band OHC to the ocean-alone gate (agy: a cheap selector across e30-e50, to be validated against tier-2).
4. **The CFT loss-step schedule**: half the batches supervise the atm before any ocean update, the other half only at the first step after one. Codex: spread the late steps over 21-60. agy: an atm-only stage 2 with the same long windows, to separate "coupling" from "longer rollouts".

## Other ideas worth recording
- bS1e4/bS2e4 40-yr controls (codex): bD2e4 keeps ENSO (1.18) AND removes the trend regression (-0.064). Side arm, evidence only.
- CFT full 2-member span 1940-2040 (agy): simpler to explain, and it includes 0101's strong-ENSO decades.
- L2-SP anchor to the parent during CFT (agy): protects a_sw and the trends.
- Variance-preserving AR(1) atm noise at inference (agy): a zero-training diagnostic of the coherence hypothesis. Not a release change.
- Higher energy-score weight during stage 2 (agy) / time-averaged wind loss (codex): target basin-scale wind coherence. a3e6's 3-6 month residual wind-stress SD is the most deficient quantity (codex: 2.33 vs E3SM 3.81 at 3 months).
- piControl: a3e6 Niño SD 0.82/0.91 vs E3SM 1.20, so the deficit is not a historical-window artefact (codex).
- EVAL-PLAN ranking still puts May S2D ACC first: amend it to ENSO-first (codex).

## Where they differ
- agy would pause the 3-member oceans. They finish e100 within ~a day, so letting them finish costs little. Keep them.
- agy warns about budget (11.2k node-h); the user said allocation is not a constraint (12-14).

## Proposed (needs user approval; not launched)
A. 3 widely spaced ocn-2m seeds (101/201/301), ~90 node-h.
B. CFT option "shared frozen-ocean noise" + full 1940-2040 2-member span, used for the release CFT of atm-2m against the frozen ocn-2m/Se50 (two CFT seeds each: ordinary B vs shared-noise).
C. Zero-GPU: depth-band OHC in the ocean gate, validated against the existing tier-2 deep OHU.

## C done (12-14): the ocean-alone deep-OHU gate is NOT a selector
- eval/gates.py `ocn` now reports OHU emu-E3SM by depth band (W m-2) for ocean-alone runs (E3SM-forced).
- Validation over the 10 oceans with tier-2 ensembles (rc3, o{1,2,3}e50, onr{1,2,3}e50, o{1,2,3}e75 (alone e70/e80 mean)):
  the correlation of the alone >2000 m excess with the tier-2 >2000 m excess is r = -0.33 / -0.27 / -0.20 / +0.30 for the 1950 / 1990 / 0201 / 2040 starts.
- The alone deep excess also swings +-0.1-0.4 W m-2 between adjacent epochs of one seed (e.g. o1 e10..e80).
- Conclusion: the coupled deep-heat excess (+0.18-0.41 at the 2040 start for every ocean, rc3 included) is a coupled phenomenon, not the
  ocean's own drift under E3SM fluxes. Ocean checkpoints still need coupled 40-yr checks. Next, look at it coupled: the pre- vs
  post-corrector heat tendency by depth band (codex section 5).
