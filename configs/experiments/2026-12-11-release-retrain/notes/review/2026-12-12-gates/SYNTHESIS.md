# Gate review 2026-12-12: synthesis (Claude, coordinator)

Reviewers (same prompt, `PROMPT.md`, read-only access to both campaigns):
- `codex.md`: codex, gpt-6.3-astra, reasoning high
- `agy.md`: agy, gemini-4-neon, effort high
- `copilot.md`: copilot, fusion (auto-tier intelligence)

Each claim below was checked against the files by me; the status says how.

## Agreed by all three

1. **rc3 was selected for S2D, and it does not pass (i)-(ii) itself.**
   - Status: VERIFIED. `O/notes/SHORTLIST-20261129.md:43-55` has the fresh confirmation: 1990-2009 -0.099 +/- 0.017, 2040-59 -0.094 +/- 0.019 against a limit of +/-0.086. `O/notes/provenance/B4e3+Se50.yaml` gives OHU 1.17-1.70.
   - Consequence: "a retrain combo passes all four and sits inside rc3's spread" is self-contradictory. The bar must be: non-inferior to rc3 (re-measured under this code) on rc3's intended use (S2D), with forced response (i)-(iv) reported separately as its own claim.
2. **0101, 0201 and CFS-0301 are all training members (1940-2039).**
   - Scores against them are in-sample.
   - 0051, 0151 and 0251 are staged and never trained on. Reserve them now as held-out confirmation data, and use the 25-member LE mean as the forced-response reference.
3. **Pre-register the selection funnel before any coupled result is read.** Freeze:
   - the candidate epochs (EMA) and the pairing matrix (5 atm x 3 ocn = 15);
   - the screens, the rank metric and the tie-breaks;
   - the confirmation design (fresh noise seeds plus held-out members);
   - the fine-tune A/B: the same parents with and without the 3-epoch CFT.
   Report every rejection and the denominator.
4. **The ocean now trains with the freezing ramp [2, 8]; Se50 trained without it.** rc3 only applies it at inference, through a stepper override.
   - Status: VERIFIED (`O/release-staging/public-rc3-verify_configs.txt` lines 5-9).
   - agy's mechanism is also verified (`fme/core/corrector/ocean.py:181-190`). `torch.minimum(sif, cap)` has no keep-gradient path, and `keep_gradient_through_clamps` is false in our config.
     - Where SST is more than 8 K above freezing, cap = 0: positive predicted ice gets no gradient, so the network is never taught to predict no ice there.
     - In the 2-8 K band, the ice loss gradient flows into `sst` and `salinityCoarsened_0` through the cap.
   - Training and inference are consistent (the ramp is always on), so this is a recipe change, not a bug. Its effect is unmeasured.
   - Proposed control: 3 ocean seeds with the ramp off in training (Se50 recipe + 0301) on idle nodes. Both arms get the ramp at inference.
5. **Stability (iv) is too lenient.** Restore the old monthly collapse monitor (|tau|, LH).
   - Add counts of spurious open-ocean ice and an Antarctic runaway check (7 of 8 B4e3+Se50 runs had spurious ice after 2038).
   - Add a piControl drift check: <= 0.025 K/decade (`O/notes/PREREG-TIEBREAK-20261128.md`).
6. **(ii) OHU over the full depth hides where the heat goes.** Split it into 0-700, 700-2000 and >2000 m, and add TOA - surface flux - dOHC closure and corrector increments. This needs no extra GPU time on existing runs.
7. **(iii) probes are screens, not proof.**
   - Replicate damping over noise seeds.
   - The day-1 L6 check misses the multi-week CO2 shortcut (`O/notes/STATUS-20261208.md:42`).
   - Add a +4 K probe for finalists, since +/-1 K damping overstates +4 K damping (1.87 -> 1.59, `O/notes/MODEL-STRENGTHS.md:85`).
8. **Power.**
   - 8 members give a trend SE of about 0.015 K/decade.
   - Five nominal 2-sigma windows reject about 21% of perfect models.
   - In the old campaign, n=8 gave false passes that failed at n=40-48.
   - Resample whole trajectories, and report the strict and SE-aware results separately.

## Raised by one reviewer, checked

- **agy: the ocean sees one third fewer passes per member than Se50.** `sample_with_replacement: 6570` was kept while 0301 was added.
  - Status: TRUE but by design: the total gradient steps match Se50.
  - Relevant to the 50 vs 100 epoch decision: about 75 epochs would match Se50's per-member exposure.
- **agy: make_configs string replacement is brittle (quoted paths).**
  - Status: CHECKED, not an issue for the generated configs. No `0301.aigo_cpl/run` path remains in any config (grep), and the data check built every member from them.
  - Still worth hardening if configs are regenerated.
- **agy/codex: narrow validation (0101, 2045, Jan-Jul for atm) and `inference: []` for atm.** Inherited unchanged from the release configs.
  - Validation in 2045 overlaps the 2040-59 trend window, so do not use val loss to choose among epochs for (i).
- **agy: `max_epochs: 10` may stop before e12-15, where some old seeds passed damping.** Noted; the user decides on extension after the epoch-10 gates.
- **copilot/codex: NEW-CAMPAIGN.md said rc3 has the 277 K guard.**
  - Status: WRONG in our doc, fixed 12-12. Shipped rc3 has ramp ON and guard OFF, ocean noise 1.0 and a 250 m heat corrector.
- **codex: the 0.043 K/decade SD came from 5 members, TS over 50S-50N, CI [0.034, 0.061].** Re-estimate it per window from the LE.
- **codex: use the LE `sst_all` proxy, not `ts_ocn`, which warms about 30% faster** (`O/LOG.md:3628`, `O/notes/refhier`). Not yet checked.
