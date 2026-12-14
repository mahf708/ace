#!/usr/bin/env python3
"""Joint distribution of the atmosphere / ocean training window lengths of a coupled training config, sampled with
fme's own TimeLengthProbabilities seeded as in training (fme.core.rand.set_seed(seed) -> Distributed seed seed + 5;
each sampler: np.random.RandomState(Distributed seed + 684), one draw per batch per realm).

    python cft/window_hist.py <train.yaml> [n_batches]
"""
import collections
import sys

import yaml

from fme.ace.stepper.time_length_probabilities import TimeLengthProbabilities, TimeLengthProbability

cfg = yaml.safe_load(open(sys.argv[1]))
n = int(sys.argv[2]) if len(sys.argv) > 2 else 1830  # ~4 epochs of ~457 batches
st = cfg["stepper_training"]
seed = cfg.get("seed") or 0
samplers = {}
for realm in ("atmosphere", "ocean"):
    ns = st[realm].get("n_steps")
    if isinstance(ns, dict):
        s = TimeLengthProbabilities(outcomes=[TimeLengthProbability(**o) for o in ns["outcomes"]])
        s.seed_rng(seed + 5 + 684)
        samplers[realm] = s
    else:
        samplers[realm] = ns
joint = collections.Counter()
for _ in range(n):
    a, o = (int(s.sample()) if isinstance(s, TimeLengthProbabilities) else s for s in
            (samplers["atmosphere"], samplers["ocean"]))
    joint[(a, o)] += 1
print(f"{sys.argv[1]}: seed {seed}, {n} training batches; joint counts (atmosphere steps, ocean steps):")
for (a, o), c in sorted(joint.items(), key=lambda x: (x[0][0] or 0, x[0][1] or 0)):
    print(f"  atm {a!s:>4}  ocn {o!s:>4}  {c:6d}  {c / n:.3f}")
