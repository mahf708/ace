# Review of the release retrain

**Keep the old gates for comparability, but change the experimental design and the definition of success.** The central question is whether the stochastic training recipe reproducibly produces a release-quality emulator.

Importantly, B4e3+Se50 was selected for **S2D**. Its fresh, pre-ramp confirmation failed the 1990 and 2040 trend gates (−0.099 and −0.094 K/decade). Requiring all four gates is already more ambitious than reproducing the original selection.

`O/notes/SHORTLIST-20261129.md:43–55`, `O/notes/MODEL-STRENGTHS.md:111`.

## 1. Are the gates appropriate?

| Gate | Assessment and recommendation |
|---|---|
| SST trends | Retain ±0.086 as a historical benchmark. Use ensemble forced response as the primary scientific target. The original 0.043 estimate came from five members, TS over 50°S–50°N, with uncertainty [0.034, 0.061]. Re-estimate window-specific variability. |
| OHU | Necessary but too permissive in isolation. Report absolute W/m² error, uptake by depth and energy residuals. Compare against multiple E3SM trajectories. |
| Fixed SST | Keep L6 as a shortcut screen. Passing it does not establish physically correct CO₂ sensitivity. Replicate damping over four noise seeds, years 2–5, and add +4 K for finalists. |
| Stability | Necessary but too lenient spatially. Restore monthly wind-stress/LH collapse detection, Antarctic runaway and physically implausible ice checks. Require uninterrupted long runs. |

`O/LOG.md:245`, `O/HANDOFF.md §3`, `O/notes/MODEL-STRENGTHS.md:84–87`, `O/drafts/roadmap.md`.

**Reference hierarchy**

- **Training diagnostics** — 0101, 0201 and CFS 0301. The old tier-2 design actually included two additional 0201 windows. Neither those nor 0101 establish generalization here.
- **Independent verification** — reserve 0051, 0151 and 0251 immediately. CFS 0301 loses its former held-out status. Stratify by build and inspect ice, flux and circulation differences. The old scratch 0301 anomalies cannot automatically be attributed to CFS 0301.
- **Forced-response benchmark** — use the 25-member LE where available. It lacks MPAS fields and complete post-2024 coverage. Use the validated `sst_all` proxy, since `ts_ocn` warms approximately 30% faster. Use held-out coupled members for later windows and OHU.

`O/notes/refhier/{README,INVENTORY}.md`, `O/LOG.md:3628`, `O/configs/selection.yaml`.

**Power:** Assuming trend SD 0.043, eight emulator members give SE 0.015 K/decade, four give 0.022. Even infinitely many emulator members cannot eliminate single-reference uncertainty. Five independent nominal two-sigma tests would reject approximately 21% of perfect models. Estimate joint uncertainty by resampling complete trajectories, preserving window dependence. Report strict and SE-aware results separately.

## 2. Missing diagnostics, ranked by GPU value

| Priority | Diagnostic |
|---|---|
| 1 — existing rollouts | TOA imbalance, integrated surface flux versus ΔOHC, corrector magnitude/trend, uptake at 0–700, 700–2000 and >2000 m. Closure enforced by a corrector can conceal biased fluxes. |
| 2 — existing rollouts | Both hemispheres’ seasonal ice area/volume, Arctic amplification, regional warming, ENSO amplitude, 2–3-year power fraction, phase locking, skewness and residual variability after removing each ensemble's forced mean. |
| 3 — hindcasts | May **and** November; leads 4–9 and 13–24. ACC, raw drift, cross-validated CRPSS, rank histograms and finite-ensemble-adjusted spread/RMSE (0.7–1.3). Separate HadISST verification from E3SM perfect-model verification. |
| 4 — finalists | Uninterrupted 1940–2064 and piControl runs, coarsened-definition AMOC, heat-wave persistence and daily precipitation tails. Save reduced diagnostics online. |

These address measured deficiencies. rc3 ENS25 had only one-quarter of E3SM’s historical September ice decline and 1.23–1.30× its biennial ENSO power share despite excellent amplitude.

`O/notes/ENS25.md`, `O/notes/PREREG-S2D-SHORTLIST-20261128.md`, `O/drafts/s2d-gates.md`, `O/notes/MODEL-STRENGTHS.md:126,167`.

## 3. Pre-register selection now

1. Freeze EMA candidates at ACE e6/e9/e10 and ocean e50. Treat e100 as a separately declared extension. Freeze noise, correctors, starts, scoring code and exclusion rules.
2. Screen all 15 seed pairings cheaply. Use fixed-SST probes, standalone diagnostics and 10-year coupled 1990/2005 screens. Rank survivors with four-member 1990 ensembles. Publish every rejection.
3. Select at most three diverse finalists before opening confirmation data. The old ranking RMS covers only the two 1990-start trends and OHU. Explicitly define the broader final ranking.
4. Confirm with fresh rollout seeds, preferably 16–32 per critical start, plus held-out members and paired hindcasts. Bootstrap start-year blocks. No reselection on confirmation results.

Compare coupled fine-tuning against untreated parents on the **same preselected pairs**, using frozen stochastic oceans and identical evaluation budgets. Predeclare the required improvement and S2D non-regression margin.

`O/scripts/campaign_score.py`, `O/configs/selection.yaml`, `O/notes/provenance/B4e3+Se50.yaml`.

## 4. Better success criterion

One winning combination establishes existence. It substantially overstates recipe reliability.

I would require a confirmed finalist, replication across at least three atmosphere and two ocean training seeds, and paired non-inferiority to rerun rc3 on primary S2D metrics (proposed ACC margin 0.05). Report the entire seed matrix and median performance. Distinguish training-seed variability from rc3’s inference-noise spread. Report forced-response qualification separately.

## 5. Config risks

- `N/make_configs.py:90–136` splits 0301 around missing MPAS data. Verify sampling proportional to usable windows, temporal alignment and no crossing of the gap.
- `N/configs/atm-s1.yaml:14,194–215` and `ocn-s1.yaml:14–32,385–399` use narrow 0101/2045 validation. ACE has no inline inference. Selection here compromises independent interpretation of 2040–59.
- Ocean training adds both 0301 and the freezing ramp. This changes the recipe. Audit inherited normalization and effective samples per member.
- `N/configs/ocn-s1.yaml:147–156,544–570,742–743` uses MPAS-derived `hfds` for correction. Audit its difference from coupled ACE-derived fluxes and standalone FLDS leakage.
- `N/NEW-CAMPAIGN.md` mentions a 277 K guard. **Shipped rc3 uses the [2,8] ramp without that guard**, noise 1.0 and 250 m correction (`O/notes/ENS25.md`). Match those settings exactly.
