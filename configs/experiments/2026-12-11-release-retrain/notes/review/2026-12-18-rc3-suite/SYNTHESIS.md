# Synthesis (12-18): what to do with the rc3 runs

Asked twice: codex gpt-6.3-astra medium and agy gemini-4-neon high (first the suite, then with the manuscript); Fable 5.2 xhigh once, with both.

## Checked by me
- Fable: rc3's fixed-SST CO2 forcing is linear in ppm. TRUE: W m-2 per ppm 0.0178 (x0.5), 0.0185 (x1.25), 0.0193 (x1.5), 0.0190 (x2), 0.0164 (x4); per doubling it climbs from 2.5 to 7.0 (co2-arc3.json). A log law would be constant per doubling.
- codex, agy: the SST controls had no monthly maps and the le raw output is deleted. TRUE: 18 control reruns added.
- codex: no 140-yr abrupt 2x existed although the plan named one. TRUE: note fixed.
- agy: pisst/erfx might contain missing values. NOT TRUE for these runs (no missing T or OLR in co2-erf x1/x4 over 10 yr nor in the tests). They do use the CFS copy of piControl, not the pm copy of the coupled runs; their controls use the same copy.
- Fable: SST -2 and -4 K put open water below freezing. TRUE (uniform offset; the loader has no floor). Score 50S-50N only.

## Agreement
1. The in-range 313 to 473 ppm step is the key CO2 experiment; nominal 4xCO2 and late 1 %/yr are stress tests.
2. A matching TCR may come from cancelling errors (forcing, damping, heat uptake). Not tested yet.
3. Use released rc3 throughout the paper (fig04, fig07; fig02 per agy); replace fig05c with the finished piClim-histall-like runs.
4. Deep heat uptake: separate drift, the 250 m corrector and surface-flux error.
5. Low value: coupled x0.5, +6 K, -4 K, the 70-yr x4 and 1 %/yr given the 140-yr ones. Kept (the user wants as much as possible) but they run last when nodes are short.

## Story options for the paper (the user's call)
- codex, agy: climate memory. Anomalies do not last long enough, from hot days to ENSO to decades. Hypothesis.
- Fable: right along the training path, wrong in predictable ways off it (forcing linear in ppm; total land trend right, split wrong). Better supported by numbers we have. CHOSEN by the user, 12-18 15:00, as the paper's main story; climate memory stays a hypothesis to test.

## Added to the suite now (30 runs)
- cpl140eq: x2.2 and +2.37 ppm/yr, 140 yr x4: the CO2 that gives rc3 about E3SM's 4xCO2 and 1 %/yr forcing.
- step473 extended from 50 to 114 yr; fixed-SST 313 and 473 ppm (fxstep) for its forcing.
- SST +0.5 and +1.5 K. CO2-held runs with ocean noise 0 and 0.5 (is ENSO noise-driven?).

## Next, needs building
- Ocean alone 1950-2014 on E3SM fluxes, with and without the 250 m heat corrector (Fable, codex).
- El Nino / La Nina SST patterns (codex, agy). CO2 up and back down, 313-473-313 (codex).
- Subsurface ocean state swapped between forecasts (codex). E3SM 4xCO2 and 1 %/yr references from HPSS (Fable).
- Remapping the CO2 input so the forcing matches E3SM, as a fix that needs no training (Fable). Belongs with the post-training plan.
