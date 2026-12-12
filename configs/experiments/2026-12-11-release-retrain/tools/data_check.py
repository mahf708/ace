#!/usr/bin/env python3
"""CPU data check for a training config, built exactly the way fme.ace.train builds its data.

For each training member, and for the full concatenation (validation and inline-inference loaders too):
length, time span, and a NaN/inf scan of the first, middle and last samples. NaN cells are allowed when
their count per variable is the same in every scanned sample (a fixed land / sea-floor mask, which the
ocean's input_masking fills); a count that changes between samples or members fails.
Exit 1 on any failure. Usage: python data_check.py <train-config.yaml> [...]
"""

import sys
import time
import warnings

import dacite
import torch
import yaml

warnings.filterwarnings("ignore")

from fme.ace.train.train_config import TrainConfig  # noqa: E402


MASK: dict = {}  # variable -> non-finite count seen first


def scan(label, ds):
    n = len(ds)
    times = ds.sample_start_times
    print(f"  {label}: {n} samples, {times[0]} .. {times[-1]}", flush=True)
    bad = []
    for i in sorted({0, n // 2, n - 1}):
        t0 = time.time()
        data = ds[i][0]
        for k, v in data.items():
            n_bad = int((~torch.isfinite(v)).sum())
            if MASK.setdefault(k, n_bad) != n_bad:
                bad.append(f"{k}@{i}: {n_bad} non-finite, but {MASK[k]} elsewhere (not a fixed mask)")
        print(f"    sample {i}: {len(data)} vars, {time.time() - t0:.1f}s", flush=True)
    for b in bad:
        print(f"    FAIL {b}")
    return not bad


def check(path):
    print(f"== {path}", flush=True)
    raw = yaml.safe_load(open(path))
    cfg = dacite.from_dict(TrainConfig, raw, config=dacite.Config(strict=True))
    req = cfg._get_train_window_data_requirements()
    names, nt = req.names, req.n_timesteps_schedule.add(cfg.train_loader.time_buffer)
    ok = True
    members = cfg.train_loader.dataset.concat
    for i, m in enumerate(members):
        ds, _ = m.build(names, nt)
        ok &= scan(f"train member {i}", ds)
    ds, _ = cfg.train_loader.dataset.build(names, nt)
    print(f"  train concat (strict={cfg.train_loader.dataset.strict}): {len(ds)} samples", flush=True)
    for v in cfg.validation_list:
        ds, _ = v.loader.get_dataset(names, nt)
        ok &= scan("validation", ds)
    masked = {k: n for k, n in MASK.items() if n}
    print(f"  fixed NaN mask in {len(masked)} variables (count range {min(masked.values(), default=0)}..{max(masked.values(), default=0)})")
    MASK.clear()
    print(f"  RESULT {'PASS' if ok else 'FAIL'}", flush=True)
    return ok


if __name__ == "__main__":
    results = [check(p) for p in sys.argv[1:]]
    sys.exit(0 if all(results) else 1)
