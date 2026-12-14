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
