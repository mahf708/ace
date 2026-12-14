We are retraining a coupled ML climate emulator (ACE atm + ocean, emulating E3SM historical) for a release. Campaign dir: /pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain (read README.md, notes/EXPERIMENTS.md, the tail of LOG.md, notes/MANUSCRIPT-REPRO.md).

The goal is a recipe that is simple to explain in a paper: ocean and atm trained on the same 2 or 3 E3SM members, both stochastic, plus an optional coupled fine-tune of the atm against the frozen stochastic ocean. Priorities: ENSO amplitude first, ocean heat uptake second. The current 2-member track is still training.

Looking at where we are: what would you do next, and what are we missing or not seeing? Feel free to propose unconventional ideas.
