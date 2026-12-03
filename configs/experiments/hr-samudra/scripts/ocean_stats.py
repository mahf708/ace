#!/usr/bin/env python
"""Ocean normalization statistics, computed through the training loader.

Reads the training dataset of a config as fme does (renames, sign flips, unit
offsets and masks included), so the statistics match what the network sees.
Conventions as for the LR ones: unweighted over (time, lat, lon) and valid
points only, population std.

    python ocean_stats.py CONFIG OUT_DIR [--stride 3] [--workers 8]
"""

import argparse
import math
import pathlib

import dacite
import torch
import xarray as xr
import yaml

from fme.ace.data_loading.config import DataLoaderConfig
from fme.core.dataset.schedule import IntSchedule


def main():
    p = argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("out", type=pathlib.Path)
    p.add_argument("--stride", type=int, default=3, help="use every Nth 5-day record")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    with open(args.config) as f:
        c = yaml.safe_load(f)
    step = c["stepper"]["step"]["config"]
    names = sorted(set(step["in_names"]) | set(step["out_names"]))
    loader = dacite.from_dict(
        DataLoaderConfig, c["train_loader"], config=dacite.Config(strict=True)
    )
    dataset, _ = loader.get_dataset(names, IntSchedule.from_constant(1))
    subset = torch.utils.data.Subset(dataset, range(0, len(dataset), args.stride))
    n = dict.fromkeys(names, 0)
    s1 = dict.fromkeys(names, 0.0)
    s2 = dict.fromkeys(names, 0.0)
    shift: dict[str, float] = {}
    items = torch.utils.data.DataLoader(
        subset, batch_size=None, num_workers=args.workers, collate_fn=lambda x: x[0]
    )
    for data in items:
        for k in names:
            x = data[k][torch.isfinite(data[k])].double()
            if k not in shift:  # keeps the sums of squares well conditioned
                shift[k] = float(x.mean())
            d = x - shift[k]
            n[k] += d.numel()
            s1[k] += float(d.sum())
            s2[k] += float((d * d).sum())
    mean = {k: shift[k] + s1[k] / n[k] for k in names}
    std = {k: math.sqrt(max(s2[k] / n[k] - (s1[k] / n[k]) ** 2, 0.0)) for k in names}
    constant = [k for k in names if not std[k] > 0]
    if constant:
        raise SystemExit(f"zero std: {constant}")
    args.out.mkdir(parents=True, exist_ok=True)
    attrs = {"config": args.config, "n_records": len(subset), "stride": args.stride}
    for name, d in (("centering", mean), ("scaling-full-field", std)):
        ds = xr.Dataset({k: ((), v) for k, v in d.items()}, attrs=attrs)
        ds.to_netcdf(args.out / f"{name}.nc")
    print(f"{len(names)} variables from {len(subset)} of {len(dataset)} records")


if __name__ == "__main__":
    main()
