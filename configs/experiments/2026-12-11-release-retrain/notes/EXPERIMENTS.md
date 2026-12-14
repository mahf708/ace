# Experiments on top of the clean retrain (one change each)

Baseline candidate (user, 12-13 22:30): **a3e6** (atm-s3 EMA epoch 6) **+ Se50** (release ocean), with rc3's inference settings
(eval/common.py). Reference: **rc3** (B4e3 + Se50). Priorities: **ENSO first, ocean heat uptake (OHU) second**.

Rules:
- One change per experiment, relative to a named parent.
- Every config comes from a committed generator (command below).
- The result is one line, with a pointer to the full numbers.
- Decide with the existing scorers: eval/gates.py, eval/co2.py, eval/score.py (tier 2), and notes/review/2026-12-13-enso/analyze.py for ENSO against the E3SM member spread.

| id | parent | the one change | generator / config | cost | status | result |
|---|---|---|---|---|---|---|
| X1 | rc3, a3e6-orc3 | atm noise_scale 1.2 / 1.4 at inference | `eval/make_gates.py cpl <sys>-van12/-van14 --cpl-seeds 101..106` (variants in eval/common.py) | 24 × 10 yr | **rejected** 12-13 | Niño SD does not rise (a3e6 0.70 → 0.55 → 0.38). The mean state warms (0–700 m OHU ×4–9) and collapses appear at 1.4. LOG 12-13 21:45 |
| X2 | rc3, a3e6-orc3, a3e6-o1e50 | constant hfds offset (flux-definition fix, fit on training years) | variants fx1950/fx1990/fx2040; tasks 55-ens-*-vfx-{a,b} | 48 × 40 yr | running | rule: notes/review/2026-12-13-ohu/SYNTHESIS.md step 3 |
| X3 | a3e6 | CFT arm B: atm trains 4 epochs vs frozen **De50** (B4's own ocean), seeds 100/200 | `cft/make_cft_configs.py train B-a3e6-De50-s<seed> --recipe B --atm runs/atm-s3/training_checkpoints/ema_ckpt_0006.tar --ocn De50 --seed <seed>` | 2 × 20 node-h | running (e1 done) | per epoch: notes/review/2026-12-13-cft-plan/B-epochs.md |
| X4 | a3e6 | CFT arm B vs frozen **Se50**, seeds 100/200 | same, `--ocn torchcmp/rc3/checkpoints/ocean.tar` | 2 × 20 node-h | running (e1 done) | same file |
| X5 | Se50 recipe | ocean retrained on 0101+0201 only (Se50's data; current code) | `make_configs.py` → configs/ocn-2m-s{1,2,3}.yaml | 3 × 30 node-h | training (e5/50) | tier 2 with rc3 atm at e50 |
| X6 | a3 recipe | atm trained on 0101+0201 only | configs/atm-2m-s{3,5}.yaml | 2 × 190 node-h | training (e0/10) | gates at e6/e10 |
| X7 | Se50 recipe | old (pre-fix) sampler | configs/ocn-oldsamp*-s*.yaml | — | **stopped** 12-13 | premise wrong (Se50 used the fixed sampler). LOG 12-13 19:35 |

## Next candidates (not started; each needs a short reason in LOG before launch)
- **C-light** (joint fine-tune): a3e6 + ocn-2m e50; sparse ocean steps; separate ocean learning rate. Blocked on two small code changes, per-component LR and decorrelated window samplers (LOG 12-13 20:26).
- **B on the winner pair**: if X5 gives a clean ocean, repeat X3/X4 with that ocean frozen.
- **hfds fix inside CFT training**: only if X2 passes.
