"""Shorten a generated training config to a smoke test: same model, less data."""

import sys

import yaml

with open(sys.argv[1]) as f:
    c = yaml.safe_load(f)
# two epochs of two months, one month of validation, one 10-day rollout
c["max_epochs"] = 2
year = int(c["train_loader"]["dataset"]["subset"]["start_time"][:4])
c["train_loader"]["dataset"]["subset"]["stop_time"] = f"{year:04d}-03-31T18:00:00"
val = c["validation"]["loader"]["dataset"]["subset"]
val["stop_time"] = val["start_time"][:5] + "01-31T18:00:00"
for entry in c["inference"]:
    entry["n_forward_steps"] = 40
    entry["epochs"] = {"start": 1, "step": 1}
    times = entry["loader"]["start_indices"]["times"]
    entry["loader"]["start_indices"]["times"] = times[:1]
with open(sys.argv[2], "w") as f:
    yaml.safe_dump(c, f, sort_keys=False)
