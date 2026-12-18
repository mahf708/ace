### 1. How the `rc3` run plan changes for Part 4

Reading the manuscript flips the priority. [part4_overview.tex](file:///pscratch/sd/m/mahf708/e3sm-v3lr-emus/manuscript/part4_overview.tex) is a **mid-January JAMES overview** with Interpretability, Ensembles, and S2D carved into separate papers ([paper_allocation.tsv](file:///pscratch/sd/m/mahf708/e3sm-v3lr-emus/manuscript/paper_allocation.tsv), [meeting_outline.txt](file:///pscratch/sd/m/mahf708/e3sm-v3lr-emus/manuscript/meeting_outline.txt)); [sync_overleaf/part4_overview.tex](file:///pscratch/sd/m/mahf708/e3sm-v3lr-emus/sync_overleaf/part4_overview.tex) even cut [later_drafts/discussion_outlook.tex](file:///pscratch/sd/m/mahf708/e3sm-v3lr-emus/later_drafts/discussion_outlook.tex) (where 4×CO2 lived). Meanwhile, both internal reviews flagged a single submission blocker: **Part 4 evaluates no-ramp runs and training member `0101` in headline Figs. 2, 4, 7 and C37** ([COAUTHOR_NOTE_2026-12-15.md](file:///pscratch/sd/m/mahf708/e3sm-v3lr-emus/manuscript/COAUTHOR_NOTE_2026-12-15.md), [PERLMUTTER_PLAN.md](file:///pscratch/sd/m/mahf708/e3sm-v3lr-emus/manuscript/PERLMUTTER_PLAN.md)).

- **Defer ~80% of the 225-run suite to the topical papers:** Move `cpl140`, `cpl70`, `pisst`, `amipco2`, `s2s`, `mjofree`, and my earlier `rc4`/SST-pattern proposals to Indu’s and Olawale’s papers (still drop `fx1pct` and `amip-{x2,x4,p4x4,p6}`, and fix `pisst`/`erfx` grids before Indu runs them). Drop `extremes` unless Olawale needs the TC block; 22 ramped daily runs already back C19/Fig. S1.
- **Keep for Part 4 (fast, high leverage):** `histctl` and `sst0` (now added to [make_suite.py](file:///pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/make_suite.py)), `held` (`co2held1950`), `step473`, `sst`, and `amiplong` (`amiphist` 1940–2064).
- **Add two tiny Part 4 rescue runs (~25 GPU-h):**
  1. **Multi-seed `aimip` (4 seeds, 1990–2029, saving `T_0..7` and `TAUX`/`TAUY` on `0101` + one held-out `T2` SST, ~4 GPU-h):** Fixes the embarrassing $n=1$ transient profile in Fig. 5b ([05a_physical_response.tex](file:///pscratch/sd/m/mahf708/e3sm-v3lr-emus/manuscript/sections/05a_physical_response.tex#L5)) and closes the ENSO wind-stress gap.
  2. **Expand the 6-IC spread test from 12 to 24–30 members (6 ICs × 4–5 seeds, ~20 node-h):** Resolves C18’s noisy 1970–2014 spread contrast (`0.61` vs `0.90`, ±20–25% error in [05b_ensembles.tex](file:///pscratch/sd/m/mahf708/e3sm-v3lr-emus/manuscript/sections/05b_ensembles.tex#L13)) while supplying full `rc3` spatial maps and post-2039 output.

---

### 2. Which claims and figures change

- **Replace:** `histctl` + `roll-rc3` replace no-ramp/`0101` in **Fig. 2 / C08–C10** (adding `rc3 − T2` T2m/precip bias maps), **Fig. 4 / C13** (rc3 OHU), and **C37** (rc3 2015–2039 vs 2040–2063 T2m/precip). Already-completed `co2-pichist1940f/1945f` fixed-SST runs ([MANUSCRIPT-REPRO.md](file:///pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/notes/MANUSCRIPT-REPRO.md#L89-L90)) should **replace Fig. 5c’s** protocol-mismatched evolving-SST contrast (same ~1.5× result vs `piClim-histall`, no apology needed). Existing `rc3` S2D runs replace no-ramp in **Fig. 7 / Table 3 / C26–C29**.
- **Strengthen:** Multi-seed `aimip` fixes **Fig. 5b / C21**; `histctl` + `pi-rc3` add the missing `rc3` **ENSO spectrum figure (C16)** and replace no-ramp **C17**; `histctl − co2held1950` explains **C11–C13**.
- **Weaken (prepare prose):** Switching to `rc3` lowers May Niño3.4 ACC (`0.749`→`0.729`, now significantly below E3SM: `−0.089 [−0.247, −0.010]`), and re-run `le-rc3` lowers C18’s 1950–2014 trend-spread ratio (`0.55`→`0.481`) and C15’s annual Niño3.4 ratio (`0.90`→`0.84`).

---

### 3. The untold story and the single run that changes minds

Part 4 currently reads like four disconnected flaws (weak warming, deep OHU excess, post-2039 precipitation stall, narrow spread/biennial ENSO). **They are one physical story about emulating a single historical→SSP2-4.5 pathway:**
1. *Forcing–heat-uptake mismatch:* Over 1985–2014, SamudrACE already takes in *more* TOA/surface energy (`0.43/0.50` vs `0.35/0.43` W/m²) yet warms SST 30% slower while dumping `+19%` excess heat below 2000 m ([04_climate.tex](file:///pscratch/sd/m/mahf708/e3sm-v3lr-emus/manuscript/sections/04_climate.tex#L12-L55)). Past 2015, omitted aerosol cleanup ends and super-linear CO2 extrapolation + weakening high-SST damping create a *false* T2m/ice catch-up while **breaking global precipitation** past 2039 (C37).
2. *Multiscale memory deficit:* Daily hot-day persistence (`0.87×`), 2–3 yr ENSO compression (`67%` vs `52%`), subpolar North Atlantic 300-m forecast collapse (`0.09` vs `0.73` persistence), and 1950–2014 trend underdispersion (`55%`) are one red-noise loss across timescales.

**Run that most changes a reader’s mind:** **`suite-amiphist` (1940–2064) paired with `suite-co2held1950` minus `suite-histctl`.** If `amiphist` reproduces the post-2039 precipitation stall *under exact E3SM SSTs*, it proves C37 is an atmospheric CO2-extrapolation artifact ($\Delta R_{\mathrm{atm}}$), while `histctl − co2held1950` separates forced response from unforced deep-ocean drift—turning Part 4’s failures into a sharp diagnosis of coupled ML generalization.

---

### 4. What a tough reviewer will ask that we still cannot answer

1. **Does the 250-m heat corrector pump heat out of the upper ocean to pay for deep drift?** None of the 225 runs logs pre- vs post-projection $\Delta T_{\mathrm{corr}}(z,t)$ or tests a flux-consistent (`vfx`) corrector.
2. **Why does subpolar 300-m skill collapse to `0.09` (persistence `0.73`) and May Niño3.4 drift `+0.94` vs `−2.50` K ([05c_prediction.tex](file:///pscratch/sd/m/mahf708/e3sm-v3lr-emus/manuscript/sections/05c_prediction.tex#L18-L36))?** Nothing separates JRA55 initialization shock from intrinsic Samudra subsurface memory loss.
3. **True out-of-sample skill & scenario transfer:** No nested outer CV over the 32 candidates exists for May skill, and no non-SSP2-4.5 E3SMv3 test (or non-CO2 forcing) is possible.
4. **Train–deploy ocean mismatch & seed variance:** No ablation compares `B4e3+D` vs `B4e3+Se50` vs `pretrained+Se50`, or clamps `iceVolumeTotal` alongside `f_ice` in Eq. (1).

---

*Checked (read-only):* [part4_overview.tex](file:///pscratch/sd/m/mahf708/e3sm-v3lr-emus/manuscript/part4_overview.tex), `manuscript/sections/01`–`07` (incl. `05a`–`05c`), [claims.tsv](file:///pscratch/sd/m/mahf708/e3sm-v3lr-emus/manuscript/claims.tsv), [paper_allocation.tsv](file:///pscratch/sd/m/mahf708/e3sm-v3lr-emus/manuscript/paper_allocation.tsv), [meeting_outline.txt](file:///pscratch/sd/m/mahf708/e3sm-v3lr-emus/manuscript/meeting_outline.txt), [discussion_outlook.tex](file:///pscratch/sd/m/mahf708/e3sm-v3lr-emus/later_drafts/discussion_outlook.tex), [sync_overleaf/part4_overview.tex](file:///pscratch/sd/m/mahf708/e3sm-v3lr-emus/sync_overleaf/part4_overview.tex), [COAUTHOR_NOTE_2026-12-15.md](file:///pscratch/sd/m/mahf708/e3sm-v3lr-emus/manuscript/COAUTHOR_NOTE_2026-12-15.md), [PERLMUTTER_PLAN.md](file:///pscratch/sd/m/mahf708/e3sm-v3lr-emus/manuscript/PERLMUTTER_PLAN.md), [review_2026-12-15.txt](file:///pscratch/sd/m/mahf708/e3sm-v3lr-emus/manuscript/review_2026-12-15.txt), [supporting_information.tex](file:///pscratch/sd/m/mahf708/e3sm-v3lr-emus/manuscript/supporting_information.tex), and updated [RC3-SUITE.md](file:///pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/notes/RC3-SUITE.md), [make_suite.py](file:///pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/make_suite.py), and [MANUSCRIPT-REPRO.md](file:///pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/notes/MANUSCRIPT-REPRO.md).
