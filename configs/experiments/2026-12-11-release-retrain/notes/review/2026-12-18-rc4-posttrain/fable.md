**Review: rc4 post-training plan** (independent; I did not open the oos runs or the 12-18 review folder)

**1. The CO2 targets are GHG-only, and your own 12-15 analysis says that is the wrong comparator.**
- Verified in `notes/MANUSCRIPT-REPRO.md` (fig05 sections): the CO2 input is the emulator's only anthropogenic input, so it stands in for all forcing.
- Against v3 piClim-histall the fast land excess is 1.5-1.9x, not about 3x.
- In the 1850-start run, net TOA is +0.715 against histall +0.442 and histGHG +0.932. So "forcing too low at 1.25x" probably flips sign against all-forcing.
- `POSTTRAIN-BASELINE.md` section 3 still uses 1.84 and 0.144. Tuning to those would strip real warming from a 1990-2029 land trend that is already low (0.384 vs 0.412, `co2-axS1e4.json`).

**2. The forcing is linear in ppm, not logarithmic.**
- Verified by arithmetic on the TSV: rc4 gives 1.80 / 1.80 / 1.83 / 1.92 / 2.01 W m-2 per 100 ppm at x0.5 / 1.25 / 1.5 / 2 / 4. rc3 gives 1.78-1.93 (x4: 1.64).
- rc4 land T2m is 0.70-0.74 K per 100 ppm on every rung.
- The in-range slope (355 to 426 ppm) is 1.86 vs E3SM all-GHG 1.84. So "curve too steep" is linear extrapolation; in range it is right.
- The x1 control arm is 284 ppm (`make_co2.py` `PIC_CO2`), below the 311 ppm training floor. The note calls x1.25 in-range, but its baseline is not.
- Suggested fix (judgement): remap the CO2 input at inference, identity on 311-473 ppm and log-continued outside. No training, and in-range behaviour cannot change. My estimate for 4x ERF: about 11 with edge-matched slope, about 7.5 with E3SM's CO2-only slope.
- No input remap can change land/ERF; that needs weight changes.

**3. rc4's +4 K match is compensating errors.**

Verified in the TSV and the `co2.py` E3SM dictionary (W m-2 K-1):

| | net TOA | OLR | SW |
|---|---|---|---|
| E3SM | 1.85 | 2.46 | -0.61 |
| rc4 | 1.90 | 2.25 | -0.35 |
| rc3 | 1.51 | 2.16 | -0.65 |

- The rc3 to rc4 gain is mostly shortwave (+0.30 of +0.39).
- OLR response is low in all 176 atmospheres with +4 K runs (maximum 2.30).
- Air over ocean warms 0.73 K/K vs 1.01, and precipitation rises 2.5 vs 3.7 %/K. So "land too weak" is a whole near-surface under-response (land/ocean ratio 1.15 vs 1.36), and it is there at ±1 K too (0.82 K/K global).
- Judgement: fixing the air response raises OLR and pushes damping above 1.93 unless shortwave moves. Judge on components, not the sum. The ±1 K probe stores no OLR; add it.

**4. The land and CO2 problems are one defect.**
- My arithmetic from the AIMIP JSON: SST-only land trend 0.241 vs E3SM's SST-mediated 0.367 (0.412 x (1 - 0.109)), ratio 0.66. At +4 K the land ratio is 0.84 / 1.38 = 0.61.
- The CO2 channel makes up the difference: 0.143 vs 0.045 K/decade.
- Judgement: CO2 and global SST are collinear in training, so the network split the forced response between them arbitrarily. A fix must transfer warming between channels with the sum conserved.
- Section 6's judges for CO2 (ERF ladder, held share) do not test the sum. Make the AIMIP hist land trend a hard guard.

**5. Tuning on ±1 K and judging on +4 K is nearly blind.**
- Verified from the TSV: across 157 atmospheres with ±1 K damping in 1.8-2.3, the correlation with +4 K is 0.24, and the difference has SD 0.145.
- There is no E3SM ±1 K target. rc4 already sits at 1.95 with seed SD 0.02, so for rc4 there is nothing to tune toward.
- Caveat: single-seed ±1 K noise (0.09) lowers that correlation. Wait for seeds 951-954 before trusting ±1 K at all.

**6. The score cannot see your priorities.**
- Verified in `eval/score.py`: the score is the RMS of three z-values (two 1990-start SST trends and OHU). I reproduced 1.05 and 1.60 by hand. It has no ENSO term.
- rc4 vs rc3: Niño ratio 0.76 vs 0.76, OHU 1.20 vs 1.21, S2D not significantly different. The whole gain is the two trend terms, each about 1.3-1.7 SE.
- Judgement: the trends are measured against one E3SM member whose own SD is the z unit, so a perfect emulator scores about 1. Scores of 0.87-1.3 are indistinguishable.
- OHU did not move despite +0.39 damping, so an atmosphere fix buys manuscript claims, not ENSO or OHU.

**What I would do next**
1. Rewrite the section 3 targets against piClim-histall, and judge ERF on in-range increments (355 to 426 ppm, and the 1940-start pichist runs).
2. Try the input remap first: zero cost, zero in-range risk.
3. Build an in-range damping reference from runs you already have: in the AIMIP hist runs, regress net surface flux (and its SW and latent parts, plus zonal wind stress) on SST, globally and over Niño3.4, against member 0101 over the same years. That gives a real E3SM target that is ENSO-relevant.
4. If weights must change, fine-tune briefly on data that breaks the collinearity (v3 piClim-histall, piControl). Keep amip+4K and the AIMIP held share untouched as judges.
5. Add the +4 K component split and the Niño3.4 flux feedback to section 6 item 4.
