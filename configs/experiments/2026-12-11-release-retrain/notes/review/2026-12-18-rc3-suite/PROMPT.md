Read only: do not change, create or delete any file, and do not submit, queue or stop any job.

We are in configs/experiments/2026-12-11-release-retrain of an ACE/Samudra emulator of E3SM v3. rc3 is the release: our candidate rc4 improved the +4 K damping but lost to rc3 on the held-out forecast test (Nino3.4, leads 4-9: May -0.021, Nov -0.062), so it was dropped. Priorities: ENSO first, ocean heat uptake second.

The goal now is the fullest useful set of rc3 runs for a manuscript: piControl, 4xCO2, 1%CO2, historical, a piClim-histall equivalent, SST +1/+2/+4 K, extremes, sub-seasonal forecasts. 207 runs are configured and tested but have barely started, so the design can still change. Compute is about 120 node-hours for the set, and more is available. Separately, someone may later try to fix damping and the CO2 response after training.

Known so far: training CO2 was 311-473 ppm, CO2 is the only forcing agent, 4xCO2 forcing is 14 W/m2 against E3SM's ~6.3, the fast land response to CO2 is too strong, damping falls with warming (1.99 / 1.81 / 1.56 W/m2/K at 1 / 2 / 4 K).

Start with notes/RC3-SUITE.md and eval/make_suite.py, then notes/POSTTRAIN-BASELINE.md, notes/RC4.md and notes/MANUSCRIPT-REPRO.md. Check our numbers and reasoning against the files where you can.

What would you do with this? What is missing, wrong or not worth running, and what would be the most interesting thing to learn from it? Be creative and concrete. Under 700 words, most important first.
