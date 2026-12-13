# Opus subagent review (independent, read-only), 2026-12-12 ~20:45 — condensed by the coordinator, numbers as reported

1. The "weak land-SST coupling -> CO2 shortcut" reading is only partly sound.
   - Across the 7 checkpoints, L6 d1 and the sst1 land d8-14 response correlate at r = -0.93.
   - The weak coupling is NOT land-specific. sst1 ocean T2m d8-14 is 0.46-0.52 for the new seeds vs 0.61-0.63 for rc3/E66S06e9 (coordinator VERIFIED from co2-*.json). +4K ocean T2m is 0.54-0.65 vs 0.77.
   - This fits under-training at e3 better than a land-specific trade with CO2.
   - Epoch effect: old damping falls after e4-6 in every from-scratch arm (O/notes/CAMPAIGN-HISTORY.txt:2148), so "+4K damping closer to E3SM" at e3 is likely transient.
   - Metric definitions:
     - S_X uses a constant radiative term R_RAD_RR1 = 0.087 measured on old B4e3 (coordinator VERIFIED, eval/co2.py:58), so S_X is unmeasured for the new nets.
     - The E3SM d46-60 reference is a 10-yr piClim x1.25, not a 60-day step.
     - rc3 includes the coupled fine-tune (CFT) (d46-60 0.96 vs E66S06e9 0.39), so E66S06e9 is the right comparator for uncoupled nets.
   - Noise:
     - ERF rests on 2 seeds with no SE; s5's ERF is non-monotonic.
     - The s5 AIMIP land trend is NOISE-LIMITED (hist_se 0.494), so "matches E3SM for s1, s3, s5" should read s1 and s3.
   - Cheap tests:
     - (a) the per-epoch core set;
     - (b) restore 2-3 old E66 e3/e4 EMA ckpts from HPSS and run sst1 + x1.2 steps (epoch-matched reference);
     - (c) a CPU data check of land T2m vs CO2 vs SST collinearity with old 0301 vs 0301c (a scratch copy of the old 0301 appears to exist at /pscratch/sd/m/mahf708/v3.LR.historical_0301.aigo_cpl/run-1940-2039, unchecked);
     - (d) one seed to e3 with the old 0301 (~64 node-h).
2. Higher L6 is not a problem for S2D: old Nino3.4 L4-9 ACC was 0.80-0.81 whether CO2 was frozen or doubled (O/notes/MODEL-STRENGTHS.md:121,197).
   - For the forced response, decide on the stage E coupled trends (EVAL-PLAN §3.5), with a pathway guard: +4K land ≥ 0.75 K/K and sst1 land d8-14 ≥ 0.20.
   - Amend §3.2 now (L6 ≤ 0.10 is hard) to "≤ 0.17 (old-family max)" or "≤ rc3 + 0.05".
3. Per-epoch additions:
   - (1) a W20 AIMIP hist/held pair (1 seed);
   - (2) a mini-S2D: 12 May starts × 3 members × 12 months, with rc3 on the same subset;
   - (3) damping/L6 over 3 noise seeds + collapse months;
   - (4) the old E66 S01-S10 per-epoch band on the dashboard;
   - (5) SEs everywhere.
4. Ocean to 100: old evidence is against late epochs.
   - Sept Arctic ice response 0.55 at e20 -> 0.30 at e40-50 (coordinator VERIFIED, O/notes/lit-1205/RESULTS-P6.md:61-63).
   - Split-half correlation 0.99 (near-deterministic).
   - The 150-epoch twin at e70 had worse Nino3.4 SD (O/notes/CAMPAIGN-HISTORY.txt:4801).
   - Val is one year.
   - Proposed rule: default e50. e75/e100 only if May ACC gain ≥ 0.02 with P > 0.9 AND Nino3.4 SD ratio ≥ e50 - 0.03 AND spread/skill ≥ 0.85 AND Sept Arctic ice response ≥ e50's. All 9 candidates count in the denominator.
5. Fragile:
   - s2/s4 land cools on days 1-3 after SST +1 K (-0.07/-0.09 K/K, SE ~0.008), which is unphysical.
   - Stage B's "latest epoch with damping 1.8-2.2" conflicts with declining damping.
   - The AIMIP truth 0101 is in-sample.
   - Idea: keep the old scratch 0301 as a 4th atm training member alongside 0301c (its own SST/ice is valid physics; it breaks CO2-T collinearity without jitter's ERF loss). Test 1 seed to e4.
