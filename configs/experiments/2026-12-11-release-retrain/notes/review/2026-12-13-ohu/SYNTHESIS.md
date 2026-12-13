# Synthesis: excess ocean heat uptake (2026-12-13 ~15:30)

Inputs: PROMPT.md; codex.md; agy.md; copilot.raw (Copilot); literature.md (subagent); upstream.md (subagent);
diag-toa.md (mine, fluxdiag.py). The user's question: can we fix OHU "for once and for all", for example with better correctors, and
is coupled fine-tuning (CFT) the only real cure?

## Facts all reviewers agree on (verified against the cited files)

1. **Global OHU is set by the coupled hfds integral.** The additive-profile OHC corrector forces dOHC = integral of
   s * hfds (fme/core/corrector/ocean.py:1250-1258). The atmosphere conserves energy (energy corrector, +0.09 W m-2
   unaccounted). So the excess enters at the TOA and is passed down (diag-toa.md: surface excess = dN_TOA within 0.02).
2. **Part of it is bookkeeping.** The coupled hfds formula (FSNS+FLDS-FLUS-LHFLX-SHFLX-L_f*snow) omits freshwater
   enthalpy (evaporation, rain, runoff), sea-ice heat flux and ice-runoff melt. O measured on E3SM 0101 (O/LOG.md:2848-2849):
   per m2 of Earth, coupled-style hfds is 0.509 vs E3SM dOHC/dt 0.395 (1990-2009, about x1.29) and 0.912 vs 0.868 (2040-59,
   x1.05). So even with a perfect atmosphere the emulator would show OHU about x1.29 for 1990. Our own code says the same
   (fme/coupled/stepper.py:322-336: "about 0.5 W/m2", "fit it on the training years"), yet every eval config has offset 0.0.
   Ai2 hit the same gap: open PR ai2cm/ace#1559 ("about 1 W/m2 of ocean heat that the atmosphere never delivered"),
   #1556 and #1645 (under-ice, runoff and calving terms). Not merged.
3. **The rest is coupled feedback**, from the ocean (SST/ice pattern, and how fast heat goes deep) and from the atmosphere's
   radiative response:
   - Ocean swap, same a3e6 atmosphere (orc3 -> o1e50): dN_TOA +0.06 to +0.17 W m-2 at all starts, even where the global
     dSST is about 0, so the pattern matters.
   - Atmosphere swap, same ocean Se50 (a3e6 -> B4e3 = rc3): dN_TOA +0.14 (1990) / +0.27 (2040).
   - 2040 start: OLR is too low by 0.5-1.1 W m-2 at unbiased TS. This is the atmosphere's response outside the training range.
4. **Constant offsets trade OHU for surface warming.** In O, coupled offsets of -0.12 / -0.25 W m-2 brought OHU to 0.99 / 0.96
   but made the 1990 SST trend worse (-0.106 / -0.130 K/dec). Ocean-alone at -0.25 removed the deep excess but cut 0-230 m
   uptake (O/LOG.md:2856, 2870). The model under-warms the surface and over-stores at depth: a heat-uptake efficiency
   (kappa) that is too high (the Kuhlbrodt & Gregory 2012 analogue; literature.md).
5. **Ineffective or circular:**
   - Latitude-dependent hfds offsets act exactly like a global constant: hfds feeds only the corrector, not the network
     (agy; ocn-s1 train.yaml in_names).
   - Changing e-folding depth: 100 m gave piControl drift of +0.28 K/dec (O/LOG.md:4018-4041).
   - OHC restoring toward E3SM: circular.
   - The hfds corrector modes need a generated hfds, which our checkpoints do not produce.
6. **The CFT we have made it worse, not better.** rc3's atmosphere (B4: CFT against frozen deterministic ocean D) adds TOA
   excess compared with the non-CFT a3e6 on the same ocean.
   - O's ocean-side CFTs gave OHU from 0.04 to 1.54.
   - Joint CFT failed.
   - Deterministic CFT J improved the forced response but lost 15-30% of ENSO amplitude.
   - The literature has no coupled ML emulator with forced OHU validated against its parent model. SamudrACE-CM4 and
     SamudrACE-E3SMv3 are piControl-only, and neither constrains OHC.
7. **Scoring caveats** (codex, Copilot):
   - (ii) uses only the 1990 start. rc3 1.21 passes it in N; O's 1.25 failed.
   - The scorer computes OHU from first- and last-year annual means, with full level areas and nominal dz. That is not
     guaranteed to match the corrector's integral, so check it.
   - The 2040 runs have target data for only part of their 40 years.

## Answer to the user's question

CFT is the only place where the *feedback* part (3, 4) can be learned, because neither component trained alone sees it.
But it is not the first step, and not a cure on its own:
- The bookkeeping part (2) is a definitional error that no fine-tune should be asked to learn. It is about the same size as
  rc3's whole 1990 excess (+0.10 W m-2).
- The CFT we have (B4) learned the wrong partner.
- CFT windows of about 80 days cannot see a decadal heat build-up unless the loss includes regional surface flux and
  cumulative heat terms.

## Ranked plan (pre-registered here; decision rules before results)

1. **Flux-definition audit and fix (CPU, now).** Reuse O/scripts/budget/hfds_closure.py on E3SM training years only
   (member 0101 and others, years that are not evaluation windows):
   - (a) Close coupled-formula hfds against E3SM dOHC/dt in the corrector metric. Check the area basis (Earth vs ocean,
     sea-surface fraction), the frozen-precipitation term and 5-day timing.
   - (b) Check that the scorer's OHU matches the corrector's integral within 0.01 W m-2. If not, fix the scorer first.
   - (c) Derive the missing terms: freshwater enthalpy, sea-ice heat flux, ice-runoff. Decide between a constant and a
     state-dependent form (the x1.29 vs x1.05 change between periods argues for state-dependent: sea-ice and
     evaporation terms).

   Decision: adopt a correction only if it closes the budget within 0.02 W m-2 on held-out E3SM years (both 1990-2009 and
   2040-59 periods) without using emulator output.
2. **Read the six queued tier-2 ensembles** (rc3 atmosphere x ocn-s1..3 and noramp-s1..3, all e50). Attribute a ramp effect
   only if paired direction agrees in at least 2 of 3 seeds. H1 seed spread / H2 recipe / H3 interaction as in LOG 14:40.
3. **Test the step-1 correction coupled.** Paired with/without, tier-2 1990 + 2040 (8+8 members) on rc3, a3e6-orc3 and the
   best new pair.

   Decision: keep it if the absolute OHU error falls at every start AND the SST trend error does not worsen by more than
   1 SE AND Nino3.4 SD, spurious ice and piControl drift (<= 0.025 K/dec) do not worsen.

   If OHU improves but SST trends worsen (as for O's offsets), the remaining error is kappa, and we go to step 4.
4. **If kappa or feedback error remains: targeted training, ocean first.**
   - Ocean multi-step rollouts with depth-band tendency losses, trained on budget-consistent fluxes. Supervise the raw
     (pre-corrector) output (Chapman et al.).
   - Optionally, flux-perturbation training data (E3SM runs with an imposed extra flux) to learn the SST response per W m-2.
   - Then, and only then, a CFT designed for OHU:
     - partner = the stochastic ocean we ship;
     - longer windows;
     - losses on regional net surface flux and cumulative heat input over training years;
     - hard guards on ENSO amplitude (Nino3.4 SD ratio >= rc3 - 0.03), mini-S2D (d >= -0.02) and damping.
5. **Atmosphere TOA response at high forcing (2040: OLR too low).** Longer term: more diverse training data
   (independent SST/CO2 perturbations, Clark et al. 2026). Report it, do not tune it.

Not pursued: hand-tuned constant or regional offsets fitted to historical OHU; OHC restoring; corrector depth changes.
