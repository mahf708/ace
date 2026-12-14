## Decision 1 — AGREE with rejecting X2

**The verdict is correct, but the stated statistical justification needs correction.**

I verified all 70 completed variant/base pairs against their saved `config.yaml` files. Apart from output directories, only the hfds offset differs. Seeds, checkpoints, initialization and evaluation lengths match (`eval/selection.yaml:3–17`, `eval/make_ens.py:82–89`).

I recomputed the 1990–2009 trend differences using the eight paired members, with SE = SD of paired differences / √8.

| System | Δ trend ± paired SE (K/dec) | Worsening | Niño SD ratio |
|---|---:|---:|---:|
| a3e6-orc3 | −0.0387 ± 0.0086 | 4.52 SE | .615 → .580 |
| rc3 | −0.0115 ± 0.0139 | **0.83 SE** | .760 → .723 |
| a3e6-o1e50 | −0.0136 ± 0.0091 | 1.49 SE | .585 → .592 |

Sources: `eval/results/{a3e6-orc3,rc3,a3e6-o1e50}.json:225–240,296` and corresponding `-vfx1990.json:33–48,104`.

- Correct `LOG.md:613` and `notes/EXPERIMENTS.md:15`. rc3 fails the ENSO guard independently, despite passing the trend guard. o1e50 actually improves ENSO slightly.
- The registered rule is conjunctive (`2026-12-13-ohu/SYNTHESIS.md:73–79`). Additional failures include rc3’s 2040 OHU ratio of 1.34326 → 1.34355 and a3e6-orc3’s 1950 ratio of 1.114 → 0.568 (`rc3.json:349–350`, `rc3-vfx2040.json:50–51`, `a3e6-orc3.json:154–155`, `a3e6-orc3-vfx1950.json:67–68`).
- Cancelling m5/m6 was justified. Avoid comparing six against eight members, pooled ice counts across unequal starts, or the four-member 0201 baseline against 0101 variants.
- The 2040 offset represents 2040–59 but runs for 24 years (`audit/README.md:197–203`, `eval/selection.yaml:10`). Rejection applies to these constant approximations. Excess κ remains a plausible explanation, not an established causal diagnosis.

## Decision 2 — AGREE with queuing X8 as an exploratory arm

Se50 provides the cleanest matched X4 control and remains the release ocean. The deviation is justified and documented. Retain the registered ocn-2m experiment (`LOG.md:610,620`, `2026-12-13-cft-plan/SYNTHESIS.md:24`).

**Configuration and commit 4cd918e6c look correct.**

- Both components train without explicit freezes. Both loss weights are 1.0. Ocean receives gradients on 20% of batches, averaging 0.3 optimized steps per batch. Atmosphere retains B’s last-step-only schedule (`configs/cpl-cft-C-a3e6-Se50-s100.yaml:201–248`).
- AdamW reaches atmosphere/ocean rates of 1e−5/2e−6 after 100 iterations. Module ordering, optimizer groups and trainer wiring agree (`fme/coupled/stepper.py:1150–1151,2333–2340`, `fme/core/optimization.py:384–394,417–437`, `fme/coupled/train/train_config.py:686–694`).
- EMA .999 covers both trainable components every batch. Separate sampler seeds preserve the atmosphere window sequence (`fme/core/generics/trainer.py:585–589`, `fme/coupled/loss.py:49–60`, `stepper.py:2212–2230`). Resume can replay sampler sequences (`stepper.py:1867–1874`).

**Critical evaluation trap:** `cft/eval_epoch.py:43,69–75,90–98` extracts only the atmosphere and hardcodes Se50. Evaluate X8’s **same-epoch EMA atmosphere and trained EMA ocean together**, plus ocean-alone with matching inference overrides. Otherwise the comparison misses the intervention.

### Epoch decisions

- **Kill** on any collapse/nonfinite, median RMSE >1.034 K, median Niño SD <1.06, or (iii) failing both epochs. Require all six seeds before median decisions (`B-epochs.md:5,11–17`). Check ocean-alone SST bias within rc3 ±0.05 K (`notes/EVAL-PLAN.md:18`).
- **Advance** only with an ENSO advantage over same-epoch X4-s100, satisfactory CO₂ and mini-S2D gates, then tier-2 Niño amplitude ≥rc3−0.03 every start, preserved spectral diagnostics, OHU 0.75–1.25 and deep uptake ≤0.06 W/m² (`cft-plan/SYNTHESIS.md:27–30`).

One training seed supports screening only. Replicate a winner before attributing improvement to joint training.
