# CO2 / per-epoch / ocean-extension review, 2026-12-12 evening: synthesis (Claude, coordinator)

Reviewers (same PROMPT.md, read-only): codex (gpt-6.3-astra, high), agy (gemini-4-neon, high), copilot (fusion), an
independent Opus subagent (opus.md, condensed). Each claim's status says how I checked it.

## Agreed by all four

1. **The CO2-BATTERY-E3 reading "weak land-SST coupling -> CO2 shortcut" is too strong.**
   - The weak SST coupling is not land-specific: sst1 ocean-air T2m d8-14 is 0.46-0.52 for a1-a5 e3 vs 0.61-0.63 for rc3/E66S06e9. VERIFIED (co2-*.json).
   - +4K ocean T2m is also depressed (agy, opus).
   - At d46-60, a1e3/a3e3 catch up to E66S06e9/rc3 (sst1 land 0.82/1.03 vs 0.86/0.99) (agy, codex). This means slower adjustment, not only weaker coupling.
   - The epoch effect is visible already:
     - L6 day 1 fell on all 5 seeds from e3 to e4. VERIFIED: e3 .122/.189/.075/.149/.107 -> e4 .114/.166/.058/.120/.078.
     - The ±1 K t2m_per_k climbs e1 -> e4 (agy).
   - But the epoch-matched old E66 e3 seeds were still lower (0.005-0.110), so a residual shift remains. 0301c is plausible, unproven.
2. **S_X (shortcut) subtracts a constant radiative term measured on old B4e3** (R_RAD_RR1 = 0.087; eval/co2.py:58). VERIFIED. S_X is not measured for new checkpoints; report hist-held directly and/or scale by ERF.
3. **Compare against E66S06e9, not rc3.** rc3 includes the coupled fine-tune (CFT); d46-60 CO2 step 0.96 (rc3) vs 0.39 (E66S06e9). VERIFIED (co2-*.md).
4. **L6 is not an S2D problem.** Old Nino3.4 L4-9 ACC 0.80-0.81 with CO2 frozen or doubled (O/notes/MODEL-STRENGTHS.md:197). VERIFIED (line read).
   - For the forced response, decide on coupled outcomes (stage E), not L6.
   - Do not "fix" L6 with jitter or pinning: both lost forced warming before.
5. **Ocean 50 -> 100: pre-register the epoch choice now.** Candidates are {e50, e75, e100} only. Default to e50; take a later epoch only on a clear, multi-seed gain without degrading guards.
   - Old evidence against late epochs:
     - Sept Arctic ice response 0.55 (e20) -> 0.30 (e40-50) (O/notes/lit-1205/RESULTS-P6.md:61-63). VERIFIED.
     - Near-deterministic 20-yr means at e40-50 (same file). VERIFIED.
     - The 150-epoch twin had worse Nino3.4 SD at e70 (opus, not checked).

## Code issues (verified; fixes delegated 12-12 ~21:00, no sign-off needed)

- **A2 ocean-alone gates apply no inference override** (eval/make_gates.py ocn_gate). VERIFIED.
  - ocn-s* run with their trained ramp; orc3 (Se50) and ocn-noramp-s* run WITHOUT the ramp.
  - So "rc3 +0.02" is Se50 without the ramp, and ramp vs noramp is confounded.
  - Fix: rc3-as-shipped override for all, and re-run e10-e30.
- **The coupled screen PASS checks only last-year SST bias and G3** (eval/gates.py:253-273). VERIFIED. The stage-C rule (RMSE, collapse, spurious ice) is not implemented.
- **S2D G1 uses the old -0.10 rule** (s2d_gates.py:168). VERIFIED. The §3 bar is not implemented.
- **G3 in score_s2d.py reads the first "nino_std_ratio" (start 0201, 0.968)** instead of 1990 (0.760). VERIFIED (rc3.json starts: 0201 .968, 1950 .979, 1990 .760, 2040 .934).
- **The held-out S2D scorer is missing** (already known; port in progress).

## Needs the user's decision

A. **§3 item 3 is stricter than intended** (agy). VERIFIED by arithmetic.
   - The rule P(Δ ≥ -0.02) ≥ 0.9 with a paired-bootstrap SD of ~0.023 (rc3 vs old set: d -0.020 [-0.073, +0.018]) requires Δ̂ ≥ -0.02 + 1.28 × 0.023 ≈ +0.01.
   - So a perfect rc3 twin fails; the candidate must beat rc3.
   - Options:
     - (a) keep it;
     - (b) point Δ̂ ≥ -0.02 AND one-sided 90% lower bound ≥ -0.05 (agy);
     - (c) report P and judge holistically under the sign-off amendment.
B. **L6 ≤ 0.10 in §3 item 2.** Reviewers split.
   - codex and copilot: keep it as registered (decide on coupled outcomes; don't amend post hoc).
   - opus and agy: amend now to ≤ 0.17 (old-family max) or a soft flag ≤ 0.13 with pathway guards. Proposed guards:
     - +4K land ≥ 0.75-0.80 K/K;
     - ERF(x1.25) in 1.32-2.18;
     - fast land/ERF ≤ 0.45;
     - AIMIP T_0 "right pathway".
   - Coordinator: keep 0.10 as registered, but report the guards for every candidate. A high-L6 candidate that passes the guards and the coupled bars is judged holistically (as signed off).
C. **The ocean epoch rule** (to freeze before any e50+ coupled read). Proposed:
   - Per arm (ramp, noramp) and seed, candidates e50/e75/e100 under identical inference settings.
   - Evaluated by:
     - (1) the A2 gate (fixed);
     - (2) a 40-yr ocean-alone run on held-out 0051 (agy): finite, spurious ice ≤ 0.10 Mkm², OHU by depth, Arctic Sept ice trend;
     - (3) coupled 10-yr screens with the rc3 atmosphere, paired noise.
   - Choose e50 unless a later epoch lowers coupled SST RMSE by > 1 paired SE in ≥ 2 of 3 seeds without degrading the Nino3.4 SD ratio (≥ e50's - 0.03), spurious ice, or the Sept Arctic ice response. Ties go to the earlier epoch. All candidates are counted.

## Per-epoch additions (cheap; adopt)

- From existing outputs (CPU):
  - coupled collapse, spurious ice, Nino3.4 SD ratio, OHU by depth, budget closure (part of the screen fix);
  - ERF(x1.25) LW share and land/ERF;
  - sst1 d46-60 and ocean-air rows;
  - atm-alone 10-yr T2m/precip spatial RMSE (agy).
- Dashboard: the old E66 S01-S10 per-epoch damping/L6 band (opus).
- Optional (GPU, ~9 node-h per epoch): a mini-S2D, 12 May starts × 3 members × 12 months, rc3 on the same subset (opus). This tracks the ranking metric per epoch.

## Ideas offered (not adopted; for the user)

- opus: add the old scratch 0301 as a 4th atm training member alongside 0301c. Its different climate at identical CO2 breaks CO2-T collinearity without jitter's ERF loss. Test 1 seed to e4.
- codex: a CFT auxiliary loss on same-date land-T differences between members (shared CO2 cancels).
- copilot: a CFT constraint on the land response to prescribed SST perturbations, calibrated to E3SM.
- agy: stage-G CFT against the frozen retrained stochastic ocean with noise_scale 0 (old B4 used deterministic De50; B2 against stochastic Se50 cratered year-2 ACC).
  - This gives clean gradients and climate alignment with the shipped ocean.
  - Cheap and close to the old successful recipe.

## Not adopted / corrected

- agy's "drain nid003880": no per-node exclusion exists; tasks use min_pool_nodes or self-guards (settled 12-12 17:45).
