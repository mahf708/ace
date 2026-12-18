**I would keep rc3, change the emphasis of the suite, and spend another 50–100 node-hours on experiments that explain its behavior.** The most interesting manuscript is about how an emulator can have considerable seasonal predictive skill, reproduce ENSO amplitude, and nevertheless get important parts of the coupled dynamics wrong.

## 1. Make ENSO the centerpiece

The strongest result is already hiding in `ens25/le-rc3/summary.txt`. Over 1950–2014, Niño3.4 SD is **1.283 versus 1.292 K**, yet the fraction of 2–7-year power at 2–3 years is **0.663 versus 0.516**. Meanwhile, the atmosphere under identical SST damps Niño3.4 anomalies too strongly, particularly cold anomalies.

I would investigate **why ENSO reverses too quickly**.

- Add prescribed-SST experiments with realistic eastern- and central-Pacific El Niño patterns, both signs, amplitudes 0.5/1/2 K, initialized in contrasting seasons. Measure zonal wind stress, convection and heat-flux response. Repeat selected cases on a +2 K background.
- Add paired coupled perturbations to equatorial upper-ocean heat content, positive and negative, with 20–30 stochastic members each. Follow recharge, SST growth and reversal for three years.
- Diagnose event duration, consecutive La Niñas, transition probabilities, spring predictability barrier, and warm/cold asymmetry alongside spectra.
- Relate forecast errors to initial warm-water volume and subsequent wind-stress errors. Does the overly biennial oscillator explain year-two skill loss?

The existing `amiplong` saves TAUX/TAUY, which is excellent. Add another E3SM SST realization and more atmospheric seeds to separate atmospheric noise from systematic feedback errors.

## 2. Explain the abyssal warming

I verified `fig04_heat_uptake.tsv`. For 1970–2014, uptake below 2000 m by subtraction is **+0.070 versus −0.007 W/m²**. That discrepancy exceeds the entire full-depth bias.

Run a small paired historical ensemble with the ocean heat-content correction disabled, plus an alternative correction profile. The shipped configuration imposes global heat-budget closure with a 250 m exponential profile. Diagnose the correction magnitude, basin/depth heating, Southern Ocean ventilation and overturning.

Most importantly, use held-CO2 and piControl runs to distinguish initial adjustment, persistent drift and forced abyssal uptake. Compare against multiple E3SM members. This could substantially change the interpretation of the historical warming deficit.

## 3. Turn the CO₂ experiments into a stringent falsification test

Keep the 140-year runs, in-range step and historical pairs. Add **a 313→473→313 ppm reversal**, with 30–50 years at elevated CO₂ followed by recovery. Does surface temperature recover while deep heat persists? Does ENSO recover?

Also add a fixed-SST counterpart to the exact 313→473 step. Decompose forcing, feedback and uptake on identical forcing intervals. Test whether apparently accurate TCR emerges through compensating errors.

Treat 4× as an extrapolation stress test. The 13.98 versus 6.3 comparison mixes fixed-SST ERF and a Gregory estimate. The 1990–2024 fast-land excess against E3SM histall is closer to 1.5× than 3×. Call the experiment historical-CO₂-only.

## 4. Fix these before production

- **SST controls:** Existing p0 has monthly output disabled. Regenerate p0/p2/p4 with the new monthly fields for spatial attribution. The quoted 1.99 is a centered ±1 K estimate, with a shorter averaging window.
- **Historical pairs:** Raw LE outputs were deleted. Cached OHC survives, but regional subsurface and wind-stress attribution needs regenerated matching controls.
- **S2S:** May/November alone undersamples MJO seasonality. Add winter starts and save daily stress plus five-day SST/SSH. Connect MJO propagation and westerly wind bursts to ENSO initiation.
- **TCR:** Use years 61–80 consistently. There is no 140-year abrupt-2× in the generator despite the scoring note.

## 5. What I would cut

Deprioritize −4 K, +6 K, coupled half-CO₂, duplicate short 4× runs, and some extremes members until the diagnostics work. Retain the long controls and extremes diversity.

I confirmed 207 configurations. No files or jobs were changed.
