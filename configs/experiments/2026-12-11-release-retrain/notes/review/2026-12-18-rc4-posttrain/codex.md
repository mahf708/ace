**Keep rc4 provisional. I would prioritize fixing the atmosphere’s response to SST and CO₂ jointly, and leave rc4’s global damping alone for now.** There is evidence of compensating errors that a damping-only fix could make worse.

### 1. The promotion assessment contains an error

[rc4’s CO₂ results](eval/results/co2-axS1e4.json) give a stratospheric cooling ratio of **1.037 vs rc3’s 1.020**, whereas EXPERIMENTS.md says both are 1.00. Strictly, rule 5 fails. Both pass the physical pathway test, so I would document a small exception or establish an uncertainty-based tolerance. The held-share comparison (0.628 vs 0.630) also lacks a measured E3SM held-CO₂ counterpart.

The scores check out, including the 1.33 sibling average. But [the scorer](eval/score.py) rewards only two 1990-start temperature trends and OHU. ENSO contributes zero to the ranking. Both systems still fail criterion (i).

### 2. ENSO remains the biggest unresolved problem

[The results](eval/results/score-xS-seeds.md) show identical Niño3.4 amplitude ratios (0.76), with peak periods **2.5 years for rc4, 2.7 for rc3, 5.6 for E3SM**. November forecast ACC differences of −0.025 [−0.092,+0.010] pass the written rule but allow a substantial degradation.

Before another training campaign, use the exploratory paper runs to compare:

- ENSO spectral power at 2–3 versus 3–7 years, seasonal phase locking and event persistence.
- Wind-stress response to Niño SST, thermocline recharge/discharge and local surface-flux damping.
- Those quantities against the E3SM member distribution, including the weak-score sibling.

A particularly useful new probe would impose **positive and negative ENSO-shaped SST anomalies** and measure atmospheric wind and heat-flux responses. Uniform warming barely tests the feedbacks that determine ENSO.

### 3. The +4 K result hides a much larger atmospheric error

From [rc4’s battery](eval/results/co2-axS1e4.md):

| Response per K SST | rc4 | E3SM |
|---|---:|---:|
| Surface damping | 1.949 | 1.934 |
| Marine T2m | 0.731 | 1.014 |
| Land T2m | 0.843 | 1.384 |
| Precipitation (%/K) | 2.54 | 3.69 |

**Even marine air barely follows prescribed SST.** Investigate near-surface coupling, humidity, boundary-layer stability and individual turbulent/radiative fluxes first. Matching their global sum could conceal substantial cancellation.

Keep the agreed ±1 K/+4 K split. Add separate warming and cooling slopes to expose curvature. Estimate inference noise from repeated seeds within checkpoints. The reported 0.087 SD mixes training-seed variability with probe noise.

### 4. Separate CO₂ forcing from temperature adjustment

The 355→426 ppm ERF increment is excellent (1.32 vs 1.31), but land warming over that same increment is **0.505 vs 0.170 K**. That is unusually clean evidence of excess adjustment within training support. At 4×, rc4 actually warms land slightly *less* than rc3 (6.002 vs 6.167 K), despite substantially greater ERF.

I would test a fixed radiative pathway with vertically resolved heating and surface LW, alongside a residual model trained on paired SST/CO₂ perturbations. Revisit the old rerouting experiments first. Include a crossed SST × CO₂ factorial test to detect interactions. Protect historical warming throughout. Treat 4× as an extrapolation stress test given the mismatched reference.

### 5. OHU deserves a separate diagnosis

The [rc4](eval/results/axS1e4-orc3.json) OHU excess is remarkably constant across 1950/1990/2040 starts: **+0.106/+0.097/+0.098 W/m²**. Investigate control drift, integrated ocean flux versus heat-content closure, and depth-resolved storage before modifying atmospheric forcing. Two of five siblings fail the OHU gate. Previous constant-offset experiments damaged ENSO, so avoid repeating that shortcut.

All checks were read-only. I left the held-out results untouched.
