You are a reviewer on a climate-emulator team (a coupled ACE atmosphere + Samudra ocean emulator of E3SMv3 historical/SSP runs). Read-only: do not modify files, submit jobs, or run heavy computations. Write your answer as plain markdown to stdout.

Context. A public release "rc3" (atmosphere B4e3 = from-scratch stochastic ACE fine-tuned 3 epochs in coupled mode against a frozen deterministic ocean; ocean Se50 = stochastic Samudra epoch 50) was chosen by an earlier campaign. We are now retraining from scratch, cleanly: 5 stochastic ACE seeds (10 epochs) and 3 stochastic Samudra seeds (50 epochs, maybe 100) on members 0101, 0201, 0301; then coupling them; then deciding whether the 3-epoch coupled fine-tune is still needed. Nothing deterministic in the mix this time.

- New campaign: N=/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain (README.md, LOG.md, configs/, make_configs.py).
- Old campaign: O=/pscratch/sd/m/mahf708/ace/configs/experiments/2026-10-30-e3sm-hist-v2026.10.0. Release criteria (authoritative): docstring of O/scripts/campaign_score.py and section 3 of O/HANDOFF.md. Screening gates and their history: O/drafts/roadmap.md, O/drafts/s2d-gates.md, O/notes/PREREG-S2D-SHORTLIST-20261128.md, O/notes/MODEL-STRENGTHS.md, O/notes/STATUS-20261208.md. Large record: O/LOG.md (grep it, do not read it all).

Plan. We will judge the retrain with the old gates:
- (i) 20-yr ensemble-mean global SST trends within 2 x 0.043 K/decade of E3SM member 0101 in 1950-69, 1970-89, 1990-2009, 2010-29, 2040-59;
- (ii) 40-yr ocean heat uptake from 1990 within 25% of E3SM;
- (iii) fixed-SST probes: CO2 x1.2 land T2m day-1 |L6| <= 0.1 K and damping 1.8-2.2 W m-2 K-1;
- (iv) stability: all members finish, |annual global SST bias| <= 1 K, |T2m bias| <= 2 K;
- plus S2D hindcast skill.
We will also run the same battery on rc3 under the new code as the reference, and define success as at least one (atm seed, ocean seed, epoch) combination passing all four with scores inside rc3's seed spread.

Please review critically:
1. Are these gates well-posed for THIS retrain (reference = one member 0101 vs the 25-member LE; training now includes 0201/0301; 0301 is a different E3SM build; stochastic ocean; seed spread)? Any gate that is leaky, too lenient, too strict, or statistically underpowered with the planned member counts?
2. What is missing that a reviewer of the eventual paper/release would ask for (energy closure, ENSO amplitude/period, sea ice, AMOC, extremes, spread-skill, ...)? Prioritise by value per GPU-hour.
3. How should checkpoint/epoch selection be done to avoid selection bias (the old campaign scored many epochs x oceans)? Propose a pre-registration and a held-out check.
4. Is "success = at least one combo inside rc3's spread" the right bar? Propose a better one if not.
5. Anything in the new configs (N/configs/atm-s1.yaml, N/configs/ocn-s1.yaml) or N/make_configs.py that looks risky.

Be concrete and cite file paths. Keep it under ~900 words.
