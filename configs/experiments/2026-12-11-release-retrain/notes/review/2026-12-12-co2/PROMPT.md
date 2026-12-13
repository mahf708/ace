# Review request, 2026-12-12 evening: CO2 response, per-epoch tracking, ocean extension

You are a reviewer on a team retraining a coupled ML climate emulator (ACE atmosphere + Samudra ocean, E3SM historical
data) from scratch to reproduce release rc3. Read-only: do not edit files, run jobs or push. Be concrete, cite
file:line, separate what you verified from what you infer, and say what you would change in the plan. <= 900 words.

Campaign dir N = /pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain
Old campaign O = /pscratch/sd/m/mahf708/ace/configs/experiments/2026-10-30-e3sm-hist-v2026.10.0 (rich notes; see
O/notes/MODEL-STRENGTHS.md, O/notes/CAMPAIGN-HISTORY.txt, O/notes/aimip-consistency/, O/notes/co2-reroute/,
O/notes/PREREG-CO2FIX-20261130.md).

Read first: N/README.md, N/notes/EVAL-PLAN.md (pre-registered funnel, success bar, amendments), N/LOG.md (last ~150
lines), N/notes/CO2-BATTERY-E3.md (main new result), N/eval/ref/co2-reference.md, N/eval/results/gates-a*e[34].json,
N/eval/results/s2d-rc3.md, N/notes/review/2026-12-12-gates/SYNTHESIS.md (previous review round).

Situation:
- Atmosphere seeds s1-s5 (10 epochs, at epoch 4) track the rc3 parent's val loss exactly. But the CO2 probe L6 (day-1
  land T2m response to CO2 x1.2 at fixed SST) is ~2x the old seeds' (median 0.12 vs 0.065 K); noise-seed spread is
  negligible. Training config/stats are identical to the old run; the one data change is member 0301 (old scratch 0301
  had a different sea-ice/ocean setup and ran 0.13-0.39 K colder; new CFS 0301c has the correct setup).
- The CO2 battery at epoch 3 says the new atmospheres lean more on CO2 and less on SST over land (weak land-SST
  coupling), yet match E3SM's AIMIP land trend for 3 of 5 seeds and have ERF(x1.25) and +4K damping closer to E3SM than
  rc3. The references (rc3, E66S06e9) are epoch-9 checkpoints.
- Old campaign lessons: CO2 jitter kills the clock but halves ERF and failed forced trends; CO2-pinned nets failed forced
  trends; the clock partly compensates missing aerosol/volcanic forcing.
- Plan: per-epoch tracking (gates + CO2 core set + coupled 10-yr screen with the rc3 ocean), full CO2 battery at e6 and
  e10; ocean training extended from 50 to 100 epochs (constant lr) with every-epoch EMA checkpoints.

Questions:
1. Is the "weak land-SST coupling -> CO2 shortcut" reading of CO2-BATTERY-E3 sound? What alternative explanations
   (epoch effect, metric definitions, member 0301c, noise) and what test would separate them cheaply?
2. Is the higher L6 a problem for the release purpose (S2D + forced response), given rc3 under-warms? Which metric should
   decide, and with what threshold?
3. What is missing from per-epoch tracking? Propose at most 5 metrics, cheap, with references available here.
4. Ocean 50 -> 100 epochs: risks (overfitting to 3 members, drift, ice), and how to pick the epoch without peeking
   bias (pre-register a rule).
5. Anything in the eval code, the plan or the design you think is wrong or fragile. Include one idea we have not
   considered that could make the retrain better than rc3.
