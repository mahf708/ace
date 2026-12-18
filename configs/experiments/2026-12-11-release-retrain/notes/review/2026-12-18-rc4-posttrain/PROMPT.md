Read only: do not change, create or delete any file, and do not submit, queue or stop any job. Do not read results under eval/s2d/runs/axS1e4-orc3-oos* (held-out test in progress).

We are in configs/experiments/2026-12-11-release-retrain of an ACE/Samudra emulator of E3SM v3. We just named axS1e4-orc3 "rc4" (score 1.05 vs rc3 1.60; other seeds of the recipe average 1.33), pending a held-out forecast test. Priorities: ENSO first, ocean heat uptake second.

Next, someone may try a post-training method to fix the atmosphere's damping and CO2 responses. Plan so far: tune damping on a +-1 K SST test, judge on +4 K. At +4 K: rc3 1.56, rc4 1.95, E3SM 1.93 W/m2/K. The fast land response to CO2 is about 3x E3SM's, the forcing is too low at 1.25x and far too high at 4x CO2, and the land response to SST warming is too weak.

Start with notes/RC4.md, notes/POSTTRAIN-BASELINE.md, notes/EXPLORE-SEEDS.md (and notes/EXPERIMENTS.md for the promotion rule). Check our numbers and reasoning against the result files where you can.

What are we getting wrong or missing, and what would you do next? Be creative and concrete. Under 700 words, most important first.
