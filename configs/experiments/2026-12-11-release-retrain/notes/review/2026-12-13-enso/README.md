# ENSO diagnosis of the coupled ACE+Samudra emulator (2026-12-13, existing outputs only, CPU)

Dir: `N/notes/review/2026-12-13-enso/` (N = this campaign). Everything here was computed from runs already on disk.
No GPU, no training, no pool tasks.

## What was used

**Saved monthly fields.** I checked each run type:
- tier-2 members `eval/runs/ens-<sys>-<start>-m<k>/` save atmosphere `TAUX TAUY LHFLX FSUTOA TS Tat2m` and ocean `sst ocean_sea_ice_fraction`. They have no FSNS, no LW/SH fluxes, and no SSH or subsurface fields.
- the 10-yr coupled screens `eval/runs/cpl-<sys>[-n10x]-10y` (seeds 101-106 for rc3, a3e6-orc3 and the arc3-o*/a3e6-o1e50 systems; one seed for a3e8/a2e8) also save `FSNS FLDS FLUS SHFLX FLUT`. They have no ocean subsurface fields either. Their `enso_coefficient_diagnostics.nc` regresses onto a fixed observed AMIP Nino3.4 index, so it cannot be used for a coupled run.
- the atmosphere-alone gates `eval/runs/gate-a<s>e<E>-alone-10y` and `gate-arc3-alone-10y` save all the surface fluxes. Their SST is E3SM 0101's, prescribed from 1990-01 for 10 yr. This makes them a paired test of the atmosphere's response to identical SST.
- E3SM members 0051/0101/0151/0201/0251/0301 (`/pscratch/sd/m/mahf708/e3sm-members/*/run/*fmeDerivedFields5D*`, 1940-2065; 0201 ends 2056) have sst, ssh, windStressZonal and the surface flux terms. I used them for the cross-member spread, the thermocline feedback and the WWV (SSH) recharge.
- The old W3 scripts and outputs (`O/runs/deep/w3-mechanism/`) **no longer exist on disk**. I re-implemented the CLIVAR-2020 / Planton et al. 2021 definitions in `common.py` and `analyze.py`.

**Thermocline and recharge feedbacks cannot be computed for the emulator from existing output**, because no run saved SSH or subsurface T monthly. They are computed for E3SM only.

**Scripts** (all run with `.venv/bin/python -I`):
- `extract_emu.py`: box series and regression maps per run, written to `data/<run>.npz` (396 runs, ~0.8 MB in total).
- `extract_e3sm.py`: writes `data/e3sm-<member>.npz`.
- `analyze.py`: writes `tables/{tier2_feedbacks,cpl10y_feedbacks,atm_alone_feedbacks,e3sm_members_feedbacks,e3sm_nino34_sd_sliding40}.tsv` and `tables/summary.json`.
- `supplement.py`: writes `tables/{pooled_spectra,amp_vs_noise,mean_state}.tsv`.

**Definitions.** Anomalies are taken against the monthly climatology, with the linear trend removed.
- mu (Bjerknes): Nino4 zonal stress regressed on Nino3 SST, in 1e-3 N m-2 K-1. Sign: + means westerly stress on the ocean. For the emulator I used -TAUX; for E3SM members, windStressZonal. The two agree: 0101 1990-2029 gives 7.65 from TAUX and 7.82 from windStressZonal.
- a_x: heat flux into the ocean over Nino3, regressed on Nino3 SST, in W m-2 K-1. a_swtoa = -FSUTOA. It is the only SW field in the 40-yr members.
- noise_n4 / noise_eqp: SD of monthly zonal stress over Nino4, or over the 5S-5N 120-280E basin band, after removing the part linearly explained by Nino3 SST. Units 1e-3 N m-2. This is the stochastic (weather) wind forcing.
- xmax: longitude of the peak of the 5S-5N wind-stress regression on Nino3.4.
- The spectral/ACF metrics are in `common.period_stats` and `supplement.pooled`.

## Q1. Feedbacks

### Tier-2, 40-yr coupled

Values are the median over members (8 per start, 4 at 0201); the E3SM target is each start's own member. Source: `tables/tier2_feedbacks.tsv` and `tables/summary.json["tier2"]`.

| start | system | Nino3.4 SD | mu | noise_eqp | noise_n4 | a_lh | a_swtoa | xmax (E) | acf12 |
|---|---|---|---|---|---|---|---|---|---|
| 1990 | E3SM 0101 | 1.62 | 7.65 | 5.34 | 9.31 | -9.58 | 0.57 | 178.5 | -0.16 |
| 1990 | rc3 | 1.26 | 7.33 | 4.30 | 7.90 | -10.37 | 1.42 | 170.5 | -0.45 |
| 1990 | a3e6-orc3 | 1.01 | 7.35 | 3.61 | 7.32 | -9.37 | 1.59 | 175.0 | -0.34 |
| 1990 | a3e8-orc3 | 1.06 | 7.19 | 3.68 | 7.26 | -9.68 | 1.76 | 170.5 | -0.42 |
| 1990 | a2e8-orc3 | 1.07 | 6.98 | 3.76 | 6.86 | -9.98 | 2.33 | 170.5 | -0.45 |
| 1950 | E3SM 0101 | 1.26 | 6.60 | 4.95 | 9.25 | -9.38 | 1.74 | 179.5 | -0.42 |
| 1950 | rc3 | 1.23 | 7.17 | 4.14 | 7.90 | -10.07 | 2.10 | 171.5 | -0.50 |
| 1950 | a3e6-orc3 | 1.06 | 7.20 | 3.65 | 7.24 | -9.37 | 2.67 | 175.0 | -0.45 |
| 1950 | a3e8-orc3 | 1.08 | 6.67 | 3.76 | 7.53 | -9.76 | 2.35 | 170.5 | -0.50 |
| 2040 | E3SM 0101 | 1.20 | 7.37 | 4.77 | 8.35 | -9.69 | 1.27 | 176.5 | -0.10 |
| 2040 | rc3 / a3e6-orc3 | 1.12 / 0.99 | 7.65 / 7.84 | 3.78 / 3.60 | 6.99 / 7.31 | -9.99 / -9.48 | 0.59 / -0.65 | 170.5 / 176.5 | -0.38 / -0.30 |
| 0201 | E3SM 0201 | 1.34 | 7.35 | 4.65 | 8.41 | -10.13 | 1.53 | 175.5 | -0.40 |
| 0201 | rc3 / a3e6-orc3 | 1.31 / 1.07 | 6.91 / 7.18 | 4.38 / 3.60 | 7.93 / 7.27 | -10.30 / -9.74 | 0.99 / 1.39 | 170.5 / 174.0 | -0.42 / -0.38 |

E3SM spread across members and windows (`tables/e3sm_members_feedbacks.tsv`, 6 members x 40-yr windows):
- mu 6.1-8.6
- noise_eqp 4.09-4.92 (median ~4.5); noise_n4 8.3-9.9
- a_lh -8.6 to -11.0
- thermocline feedback (Nino3 SST on Nino3 SSH): 16-21 K m-1. The SSH unit is m, so this is 0.16-0.21 K cm-1, consistent with O's W3 value of 0.20.
- WWV proxy (eq. Pacific SSH) leads Nino3.4 by 3 months (2-4), r = 0.77-0.90.

### 10-yr coupled screens, full surface heat budget

Values are medians over 6 seeds, all from 1990. Source: `tables/cpl10y_feedbacks.tsv`.

| system | SD | mu | noise_eqp | a_sw | a_lw | a_lh | a_sh | a_net |
|---|---|---|---|---|---|---|---|---|
| E3SM 0101 1990-99 | 1.39 | 6.08 | 4.66 | 2.65 | -1.20 | -8.43 | -0.22 | -7.20 |
| rc3 | 1.13 | 7.16 | 3.89 | 1.63 | -0.67 | -9.56 | -0.34 | -9.22 |
| a3e6-orc3 | 1.06 | 7.20 | 3.53 | 1.81 | -0.89 | -9.36 | -0.38 | -9.35 |
| arc3-o1e50 | 1.07 | 7.77 | 3.98 | 2.05 | -0.85 | -9.76 | -0.30 | -9.33 |

### Atmosphere alone, identical E3SM SST (1990-99)

Source: `tables/atm_alone_feedbacks.tsv`.

| atm | mu | noise_eqp | noise_n4 | a_sw | a_lw | a_lh | a_net | xmax |
|---|---|---|---|---|---|---|---|---|
| E3SM | 6.15 | 4.63 | 7.33 | 2.70 | -1.23 | -8.50 | -7.24 | 178.5 |
| arc3 (CFT B4e3) | 6.54 | 4.44 | 6.71 | 1.18 | -0.76 | -8.82 | -8.81 | 176.5 |
| a3e6 | 6.74 | 4.13 | 7.10 | 1.95 | -0.96 | -8.77 | -8.17 | 171.5 |
| a3e8 | 5.89 | 3.74 | 7.28 | 1.86 | -0.93 | -8.96 | -8.36 | 165.5 |
| a2e8 | 5.32 | 4.59 | 7.38 | 2.31 | -1.01 | -9.22 | -8.30 | 170.5 |

All 45 atm epochs are in the table. Several a4/a5 epochs have a broken wind response: a4e8 has mu 1.3, a5e4 0.5, a5e6 -1.5.

## Q2. Which feedbacks differ, and do they explain the amplitude and the period?

**Bjerknes (mu): no deficit.** The emulators sit at 6.2-8.1 against E3SM's 6.6-7.7 for the same windows, and 6.1-8.6 across E3SM members. rc3 and a3e6 are identical at 1990 (7.33 vs 7.35). The atmosphere-alone mu is close to or above E3SM's (arc3 6.54, a3e6 6.74, E3SM 6.15). Across system x start, the amplitude ratio does not track mu (r = -0.26 to 0.28 within a start; `tables/amp_vs_noise.tsv`).

**Heat-flux damping is about 25% too strong in every emulator, but it does not separate rc3 from a3e6.**
- *Update 12-13 23:40:* over 40-yr windows of the paper-output runs, a_net matches the 0101 target to within -11 to +3 % (see "Thermocline, WWV, recharge" below). The 25 % excess is a 10-yr 1990-99 screen result.
- Coupled a_net is -9.2 to -9.4 against E3SM's -7.2 (10-yr screens).
- Atmosphere-alone a_net is -8.2 to -8.8 against -7.24.
- The main cause is a too-weak positive SW (cloud) feedback: a_sw 1.2-2.3 against 2.70. A weaker LW term and slightly stronger LH damping add to it.
- The CFT atmosphere has the *weakest* SW feedback (1.18 alone, against a3e6 1.95), yet the strongest ENSO. LH damping is weaker in a3e6 than in rc3 in coupled mode (-9.4 vs -10.0 to -10.4).
- So damping contributes to the common deficit against E3SM but not to the CFT vs non-CFT gap.

**Stochastic wind forcing is the feedback-like quantity that tracks amplitude.**
- noise_eqp ratio to E3SM: rc3 0.79-0.94; a3e6/a3e8/a2e8 0.68-0.84. Every non-CFT value is below the lowest E3SM member-window (4.09).
- Across systems, the correlation of the Nino3.4 SD ratio with the noise_eqp ratio is 0.88 / 0.88 / 0.88 / 0.92 at starts 1990 / 1950 / 2040 / 0201, and 0.80 pooled over n = 36 (`tables/amp_vs_noise.tsv`).
- With identical SST the deficit is smaller but has the same order: arc3 0.96, a3e6 0.89, a3e8 0.81 of E3SM's noise_eqp. So part of it is intrinsic to the atmosphere, and the coupled run amplifies it.
- Caveat: the residual wind in a coupled run partly responds to SST that Nino3 does not capture, so the 0.88 correlation is not purely causal. The paired atmosphere-alone test supports the direction.
- Monthly means only: daily wind bursts cannot be checked from what was saved.

**Mean state.** Small differences, the same for all systems (`tables/mean_state.tsv`):
- the equatorial warm pool is 0.3-0.5 K too warm;
- the zonal SST contrast is 5.8-6.1 K against 5.38 K;
- a3e6's mean Nino4 easterlies are 8% weak (rc3 4%).

**(a) The amplitude gap.**
- Emulator vs E3SM: weaker stochastic wind forcing plus about 25% stronger heat-flux damping (SW cloud feedback too weak), with Bjerknes intact.
- rc3 vs a3e6: entirely in the stochastic wind forcing (about 15-20% less basin-scale residual wind in a3e6). The deterministic feedbacks favour a3e6, if anything.

**(b) The "too short" period.**
- Much of it comes from comparing against one E3SM member. The headline 5.6 yr at 1990 is 0101's; the same 0101 window gives a 3.3-yr peak with my method.
- Pooled over 17 non-overlapping 40-yr E3SM member windows (`tables/pooled_spectra.tsv`): peak 3.3 yr, share of variance at periods > 4 yr 0.23, 2-3 yr share 0.33, acf12 -0.32, acf24 -0.08.
- Emulators: peak 2.5-2.7 yr, > 4 yr share 0.13 (rc3) to 0.21 (a3e6), 2-3 yr share 0.44-0.53, acf12 -0.40 to -0.47, acf24 +0.05 to +0.09.
- So the emulators are moderately too biennial, and rc3 is the *most* biennial. The period is not set by the CFT difference.
- The one consistent deterministic difference is the wind-response position: xmax 170.5-176.5E against E3SM 175.5-179.5E for the same windows, i.e. 5-8 deg west in rc3. It is also west with true SST (arc3 176.5, a3e8 165.5, against 178.5).
- In recharge-oscillator theory a westward-shifted wind response shortens the period. Combined with stronger damping and weaker low-frequency noise, this plausibly gives the 2.5-yr preference. Width (about 9-10 deg) matches E3SM.
- This attribution is plausible but not proven: there is no emulator SSH or WWV to close the recharge loop.

## Q3. Is the 1990 deficit an E3SM-member feature?

**Largely yes.** E3SM Nino3.4 SD for 1990-2029 (`tables/e3sm_members_feedbacks.tsv`):

| 0051 | 0101 | 0151 | 0201 | 0251 | 0301 |
|---|---|---|---|---|---|
| 1.17 | **1.62** | 1.33 | 1.34 | 1.31 | 1.13 |

- The six-member median is 1.32.
- 0101's windows starting 1985-2015 (1.51-1.63) are the highest of all 106 sliding 40-yr windows (5-yr steps) across the six members (`tables/e3sm_nino34_sd_sliding40.tsv`).
- Every 40-yr window of the other five members lies in 1.05-1.45. 0101's own 1940s-1960s windows are 1.21-1.30.
- Against the cross-member median: rc3's 1990 ratio becomes 1.26/1.32 = **0.95**; a3e6 0.77, a3e8 0.80, a2e8 0.81.
- So rc3's 0.76 is mostly target sampling, consistent with rc3 at 0.97/0.98/0.93 at the other starts. The non-CFT atmospheres are about 0.80 everywhere: a real deficit.
- The scored nino_std_ratio and peak at start 1990 should be read against the member spread, not 0101 alone.

## Q4. Levers, ranked by expected payoff / cost / risk

1. **Inference-time atmosphere noise scale.** Payoff medium-high, cost very low, risk low-medium.
   - `fme/coupled/inference/evaluator.py` already exposes `atmosphere_stepper_override: StepperOverrideConfig` with `noise_scale`.
   - The atmosphere is noise-conditioned (`NoiseConditionedSFNO`, CRPS weight 0.9 in `configs/atm-s3.yaml`).
   - The diagnosed deficit is in residual wind variance (-10 to -30%). A coupled 10-yr screen sweep of noise_scale 1.0/1.2/1.4 on a3e6-orc3 and rc3, scored on noise_eqp, Nino3.4 SD, pooled spectrum and the SST/T2m guards, is cheap and directly tests the mechanism.
   - Risks: changed weather statistics, spread, climate drift. Watch the stage-C guards.
2. **Coupled fine-tuning of the atmosphere (re-do CFT for the new atmosphere).** Payoff high, cost medium, risk medium.
   - CFT is what separates rc3 from a3e6: it restores the residual-wind variance.
   - Keep the ensemble CRPS objective over multi-step coupled rollouts (CRPS rewards correct spread, which is what is missing).
   - Optionally add a spread/variance-matching or spectral term on equatorial TAUX/TS anomalies.
   - Validate on noise_eqp (target 4.1-4.9), a_sw (target about 2.7) and Nino3.4 SD against the member spread, not 0101.
3. **Atmosphere-only fine-tune targeting the flux response.** Payoff medium for amplitude, cost medium, risk medium.
   - The main deterministic error is a weak SW cloud feedback (1.2-2.0 vs 2.7 W m-2 K-1), giving about 2 W m-2 K-1 of extra damping, plus a westward-shifted wind response.
   - A wind-stress-only target is *not* indicated: mu is already right.
   - Possible objective: up-weight FSNS/TAUX in the equatorial Pacific under SST perturbations. The existing +-1 K sstprobe gates could measure this offline.
4. **Ocean changes.** Low payoff for ENSO, cost high.
   - Forced by true E3SM fluxes, the Samudra ocean keeps E3SM's ENSO: SD 1.41/1.45, period 4.5/4.5 yr (O/LOG.md line 2738).
   - Here, swapping the ocean with rc3's atmosphere moves amplitude only within noise, except at 1990 (arc3-o1e50 1.09 vs rc3 1.26), while mu and noise stay similar.
   - What the ocean needs is monitoring, not retraining: future runs should save `ssh` (and ideally `temperatureCoarsened` 0-300 m) monthly, so thermocline and WWV feedbacks can be computed for the emulator.

**Bookkeeping change (free).** Score the ENSO amplitude and period against the E3SM cross-member distribution (or the 0201 start), not 0101's 1990-2029 alone.

## Thermocline, WWV, recharge (paper-output runs)

Added 2026-12-13 23:40. The 32 paper-output runs `eval/runs/ens-{rc3,a3e6-orc3}-{1950,1990}-po-m{1..8}` save `ssh`, `temperatureCoarsened_0..18` and the full surface fluxes monthly, so the ocean half of the feedback loop can now be computed for the emulator.

**Scripts.**
- `extract_ocn.py` writes `data/ocn-<run>.npz` (prediction `p_*`, target `t_*` = E3SM 0101) and `data/ocn-e3sm-{0051,...,0301,pi}.npz`. The E3SM files are raw MPAS-O 5-day files averaged to months. It ran as pool task `56-diag-enso-ocn` (1 CPU node, 5 min).
- `analyze_ocn.py` writes `tables/ocn_feedbacks.tsv` (one row per run or window), `tables/ocn_summary.md` and `analyze_ocn.out`. The definitions are in its docstring.

**Method.**
- Z20 is linearly interpolated between the layer centres of the 12 upper coarsened levels. The interfaces are 0, 20, 30, 40, 50, 80, 110, 140, 170, 230, 410, 530 and 1020 m (`idepth_*` in the MPAS files). This is the old `enso_paper/extract.py d20_from_profile`.
- WWV is the mean Z20 over 5S-5N, 120-280E. The slope (tilt) is Z20 east (205-280E) minus Z20 west (120-205E). T_sub is the 80-140 m layer mean.
- The RO fit is the old `diag.py ro_fit` (LIM on Nino3.4 and WWV-Z20), unchanged.
- Each run covers 40 yr (1950-89 or 1990-2029). Anomalies are taken against the monthly climatology with the linear trend removed within the window.
- E3SM reference:
  - the 0101 target of the runs, which uses the same atmosphere-side fluxes as the emulator;
  - 6 raw members x the same 2 windows;
  - piControl, as its first and last 40 yr (71 yr in total, so the two windows overlap by 9 yr).
- For raw members, a_net is not computed: MPAS `surfaceHeatFluxTotal` gives -3.6 W m-2 K-1 against the atmosphere-side -9.3 for 0101, so it is a different quantity.

**Pooled over both starts** (median [min, max]; E3SM = 16 windows: 0101 target x 2, 6 members x 2, piControl x 2):

| | E3SM | rc3 (16) | a3e6-orc3 (16) |
|---|---|---|---|
| Nino3.4 SD (K) | 1.26 [1.05, 1.62] | 1.27 [1.08, 1.52] | **1.03** [0.72, 1.18] |
| mu, Bjerknes (1e-3 N m-2 K-1) | 6.93 [6.08, 7.82] | 7.20 | 7.17 |
| a_net Nino3 (W m-2 K-1), 0101 target only | -9.27 (1950) / -10.7 (1990) | -9.55 / -11.0 | -9.38 / -9.55 |
| Z20 on Nino4 stress (m per 1e-2 N m-2) | 6.30 [5.63, 6.94] | **6.84** [6.17, 7.59] | 5.99 [4.45, 6.72] |
| SSH on Nino4 stress (m per N m-2) | 3.60 [3.32, 4.01] | **4.05** (+12 %) | 3.66 |
| SST on Z20 (K per 10 m) | 0.885 [0.824, 0.95] | 0.975 (+10 %) | 0.943 (+7 %) |
| SST on SSH (K m-1) | 20.0 [18.8, 21.3] | 20.0 | 20.1 |
| T_sub on stress (K per 1e-2 N m-2) | 0.81 [0.72, 0.90] | 0.91 | 0.81 |
| tilt on stress (m per 1e-2 N m-2) | 7.86 [6.98, 9.41] | 8.47 | 8.16 |
| Z20 pivot (deg E) | 200 [196, 205] | 197 | 202 |
| WWV -> Nino3.4 max r / lag (mo) | 0.52 / 7 | 0.58 / 6 | 0.51 / 6.5 |
| Nino3.4 -> WWV min r / lag | -0.73 / -7 | -0.71 / -8 | -0.72 / -8 |
| RO growth rate BJ (yr-1) | -0.57 [-0.70, -0.39] | -0.56 | -0.61 [-1.06, -0.46] |
| RO F1 (K m-1 yr-1) | 0.396 [0.364, 0.494] | **0.503** (+27 %) | 0.434 (+10 %) |
| RO F2 (m K-1 yr-1) | 13.0 [10.3, 15.3] | 10.8 (-17 %) | 11.6 (-11 %) |
| RO period (yr) | 2.76 [2.43, 3.17] | 2.69 | 2.78 |
| RO noise xiT (K yr-1) | 3.60 [3.15, 4.12] | 3.41 (0.95x) | **3.13** (0.87x) |
| variance index xiT^2/(2 abs BJ) | 11.4 [7.1, 20.9] | 10.0 | **8.05** |
| acf12 / >4-yr share | -0.37 / 0.21 | **-0.48 / 0.13** | -0.39 / 0.19 |

The table by start is in `tables/ocn_summary.md`.

Old references, for orientation only (different windows and detrending; enso_paper REPORT 2.8-2.9 and lit-1206 sec-ro):
- 0101 1950-2014: SST-on-SSH 20.6, SSH-wind 3.70, BJ -0.31, F1 0.34, F2 14.3, period 2.86.
- E3SM piControl: 19.9, 3.54, -0.385, 0.38, 16.3, 2.52.
- lit-1206 pooled E3SM 40-yr windows: F1 0.394, F2 14.7, BJ -0.41, xiT 3.70, period 2.64.
- No LE subsurface data exist.

**Findings.**
1. **Thermocline feedbacks are in range for a3e6 and slightly strong for rc3.**
   - SST on Z20/SSH (thermocline -> SST) is inside the E3SM range for both systems (SST-on-SSH 20.0-20.1 against 18.8-21.3).
   - Wind -> thermocline: a3e6 is inside the range (5.99, SSH 3.66). rc3 is at the top of it (Z20 6.84, SSH 4.05, +12 %; the manuscript had +17 %).
   - The recharge coupling F1 is +27 % in rc3 (median outside the E3SM range) and +10 % in a3e6 (inside). The discharge F2 is 11-17 % weak but inside the range.
   - The WWV lead (6-6.5 against 7 mo, r 0.51-0.58 against 0.52) and the RO period (2.7-2.8 against 2.76 yr) match E3SM.
   - So C17 holds for a3e6-orc3. For rc3 it holds except for F1 and the wind-to-SSH response, which sit at or just above the E3SM edge.
2. **Over 40 yr the heat-flux damping is not too strong.**
   - Against the same 0101 window with the same atmosphere-side fluxes, a_net is -9.4/-9.6 (a3e6), -9.6/-11.0 (rc3) and -9.3/-10.7 (E3SM).
   - The "~25 % too strong" above came from the 10-yr 1990-99 screens. Over 40-yr windows the emulators are within -11 % to +3 % of E3SM, and a3e6 damps *less* than rc3 and E3SM.
   - Damping therefore does not explain a3e6's lower amplitude.
3. **Why a3e6 is about 20 % weaker than rc3 and E3SM.**
   - The RO variance index xiT^2/(2|BJ|) is 8.05 for a3e6, against 10.0 for rc3 and 11.4 for E3SM.
   - Most of the gap is the stochastic SST forcing: xiT 0.87x E3SM (0.92x rc3), so 0.76x the variance. A slightly more negative BJ (-0.61 against -0.56/-0.57) adds to it.
   - Across the 32 runs, Nino3.4 SD correlates with xiT at r = 0.87 and with the variance index at r = 0.85. Its correlation with a_net is negative.
   - This is the same weaker residual wind noise found in Q2 (noise_eqp), now seen from the ocean side.
   - rc3 has about as little noise as a3e6 (0.95x). Its deterministic Bjerknes-thermocline chain is stronger, though: mu x Z20/tau x SST/Z20 = 48 against a3e6's 40.5 and E3SM's 38.6. That compensates the noise and gives rc3 E3SM's amplitude. a3e6's chain is E3SM-like, so its noise deficit shows up directly.
4. **Biennial tendency: in these runs it is rc3's, not a3e6's.**
   - acf12 is -0.48 for rc3, -0.39 for a3e6 and -0.37 [-0.42, -0.16] for E3SM. The >4-yr share is 0.13, 0.19 and 0.21. The spectral peak is 2.35, 2.86 and 2.68 yr.
   - The RO period is the same in all three (2.7-2.8 yr), because F1 x F2 compensates: rc3 has larger F1 and smaller F2.
   - rc3's extra biennial character goes with its fast recharge path: F1 +27 %, WWV lead 6 against 7 mo, and Z20 pivot 197E against 200E (west, consistent with its westward wind response, xmax).
   - a3e6's pivot (202E) and acf12 are E3SM-like. Its period metrics differ from E3SM only through the stronger damping and weaker noise, which broaden the spectrum, not sharpen it.
   - The "too biennial" label for a3e6 in Q2 (tier-2 1990, acf12 -0.34) is not reproduced as a deficit here. Across E3SM windows acf12 ranges from -0.42 to -0.16.

**Lever (update to Q4).** For a3e6 the target is the stochastic forcing (atmosphere noise scale or CFT, Q4 items 1-2), not the thermocline or the damping. Any fix that adds noise should be checked against F1 and the wind-to-SSH response, which must not rise toward rc3's level, so that the period does not become more biennial.
