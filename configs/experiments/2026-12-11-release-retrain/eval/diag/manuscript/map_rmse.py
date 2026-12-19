#!/usr/bin/env python3
"""Area-weighted RMSE between the 1979-2014 mean maps of the 25-member rc3 ensemble and E3SM 0101 (npz caches only).
    python eval/diag/manuscript/map_rmse.py -> eval/diag/out/manuscript/map_rmse_1979-2014.json"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import ens25 as E  # noqa: E402

W = (1979, 2014)


def maps(p):
    d = np.load(p)
    s = (d["year"] >= W[0]) & (d["year"] <= W[1])
    assert s.sum() == 36, p
    return {k: d[k][s].astype(float).mean(0) for k in d.files if k.startswith("ann_") and d[k].ndim == 3}, d["lat"]


ref, lat = maps(f"{E.CACHE}/le-rc3-m1.target.npz")
mem = [maps(p)[0] for _, p in E.set_members("le-rc3")]
out = {"window": W, "n": len(mem), "reference": "E3SMv3 0101"}
for k in ref:
    w = np.broadcast_to(np.cos(np.deg2rad(lat))[:, None], ref[k].shape)

    def rm(x):
        e = x - ref[k]
        m = np.isfinite(e)
        return float(np.sqrt((w[m] * e[m] ** 2).sum() / w[m].sum())), float((w[m] * e[m]).sum() / w[m].sum())
    one = [rm(m[k])[0] for m in mem]
    r, b = rm(np.mean([m[k] for m in mem], 0))
    out[k] = {"rmse_ens_mean": r, "bias_ens_mean": b, "rmse_members": [min(one), max(one)]}
    print(k, out[k])
json.dump(out, open(f"{E.OUTROOT}/map_rmse_1979-2014.json", "w"), indent=1)
