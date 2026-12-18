# Three reviews of rc4 and the post-training plan (12-18)

Reviewers: codex (gpt-6.3-astra medium), agy (gemini-4-neon high), Fable 5.2 (high), each working independently. Numbers marked "checked" were recomputed here from
notes/posttrain-baseline.tsv and eval/results. Nothing below changes the rc4 decision or the agreed plan; proposals need the user.

## Agreed by at least two, and checked
- **rc4's +4 K damping match hides compensating errors.** W m-2 per K of SST, net / OLR / SW: E3SM 1.85 / 2.46 / -0.61; rc4 1.90 / 2.25 / -0.35; rc3 1.51 / 2.16 / -0.65.
  OLR is below E3SM in all 177 atmospheres with a value (max 2.30). Marine air warms 0.73 K/K (E3SM 1.01), precipitation 2.5 %/K (3.7).
- **±1 K damping barely predicts +4 K across atmospheres.** r = 0.20 (n 169, +4 K >= 1.5), 0.12 inside the 1.8-2.2 gate, 0.24 for 1.8-2.3 (n 157).
  NOT yet proof that ±1 K is a bad tuning target: one ±1 K seed each, the scatter between the two (SD 0.13 for fine-tuned) is close to the seed SD of ±1 K (0.09) plus
  that of +4 K, and the fine-tuned +4 K range is narrow (1.89-2.19). A correlation across checkpoints also does not say what a fix to one checkpoint does.
  Seeds 951-954 (now 37-x-probe-seeds, was 80-x) measure the noise.
- **Forcing is close to linear in ppm, not logarithmic.** rc4 1.80 / 1.80 / 1.83 / 1.92 / 2.01 W m-2 per 100 ppm at x0.5 / 1.25 / 1.5 / 2 / 4. In range (355 to 426 ppm)
  the slope is 1.86 vs E3SM all-GHG 1.84. The large 4xCO2 forcing is therefore extrapolation.
- **The tier score has no ENSO term.** Niño ratio 0.76 = 0.76, 1990 OHU 1.20 vs 1.21: the score gain is in the two SST trends.

## One reviewer only, checked
- Fable: the CO2 targets are GHG-only, but CO2 is the emulator's only anthropogenic input. Against piClim-histall the fast land excess is 1.5-1.9x (arc3), not ~3x;
  1850-start TOA +0.715 vs histall +0.442, histGHG +0.932 (arc3, 1950-1978). These were measured for rc3's atmosphere, not rc4's.
- Fable: land and CO2 errors look like one defect. rc4 land trend 1990-2029 is 0.384 vs 0.412 in total, but SST-only 0.241 vs ~0.367 and CO2 0.143 vs ~0.045 K/decade
  (E3SM split derived, not run). Removing the CO2 part alone would make the already low trend worse.
- Fable: the x1 control is 284 ppm, below the training floor of 311.
- agy: 1950-start OHU ratio 2.12 (rc3 1.61). True; but 2040 is 1.11 vs 1.34 and 0201 1.26 vs 1.32.

## Corrections to the reviews
- agy: PDO Nov year-2 0.21 vs 0.40 is right but selective: May year-2 is 0.47 vs 0.37.
- agy: L6 vs land/ERF is r = 0.35 (n 170, +4 K >= 1.5), not 0.19. Still weak.
- agy's remap C_eff = C0(1+ln(C/C0)), C0 = 370, changes in-range inputs and sends x0.5 to 16 ppm. Estimated rc4 4x ERF ~10.1.
  Fable's version is identity on 311-473 ppm, logarithmic outside: estimated 4x ERF ~12.0 (Fable said ~11; now 17.1), in-range behaviour unchanged.
  Both estimates interpolate rc4's own ladder; neither was run. No input remap changes land warming per unit forcing.

## Proposals, in suggested order (user to decide)
1. Add an all-forcing (histall) column to the CO2 targets, and judge CO2 on the in-range increment.
2. Guard on the total land trend, so a fix moves warming from the CO2 channel to the SST channel instead of deleting it.
3. Judge damping on OLR and SW separately as well as the net.
4. Before an El Niño-shaped SST probe (codex), regress surface flux on Niño3.4 SST in the existing AIMIP runs and in member 0101 (Fable): no GPU, and it supplies the
   E3SM target that a probe would lack. Run the probe afterwards, on rc3 and rc4, if the regression shows a difference.
5. Test the out-of-range-only CO2 remap on rc4 if 4xCO2 matters for the manuscript.
6. Keep the agreed ±1 K / +4 K split until the extra seeds are scored, then revisit it.
