#!/usr/bin/env python3
"""Cess +4 K feedback of the rc3 atmosphere: prescribed SST and the same SST + 4 K, sea ice and CO2 unchanged.

lambda = -(change in net TOA) / (change in global T2m), W m-2 K-1, positive = damping: the usual Cess convention divides by the
global air warming, not by the 4 K added to the sea. Both are given. Standard error over seeds (paired by seed).
Net TOA comes from the model's own budget diagnostic (annual_diagnostics). Land and sea T2m need monthly maps: time means of those.
    python eval/cess.py  -> eval/results/cess.{md,json}
"""
import json
import os

import numpy as np
import xarray as xr

H = os.path.dirname(os.path.realpath(__file__))
PAIRS = {"0101 SST 1979-2014": [(f"suite-aimip79-p4k-arc3-s{s}", f"suite-aimip79-hist-arc3-s{s}", 1) for s in (101, 102, 103, 104)],
         "0101 SST 1990-1994 (years 2-5)": [(f"suite-amip-p4-arc3-s{s}", f"suite-amip-p0-arc3-s{s}", 1) for s in (1, 2, 3, 4)],
         "preindustrial SST, 10 yr (years 2-10)": [(f"suite-pisst-p4-arc3-s{s}", f"co2-erf-arc3-x1-s{s}", 1) for s in (1, 2)]}
V = {"ntoa": "net_energy_flux_toa_into_atmosphere", "t2m": "Tat2m", "olr": "FLUT", "rsut": "FSUTOA", "pr": "surface_precipitation_rate"}


def ser(run, skip):
    p = f"{H}/runs/{run}"
    if not os.path.exists(f"{p}/DONE"):
        return None
    with xr.open_dataset(f"{p}/annual_diagnostics.nc") as d:
        d = d.sel(source="prediction") if "source" in d.dims else d
        y = d["year"].values[skip:]
        return y, {k: d[v].isel(sample=0).values.astype(float)[skip:] for k, v in V.items() if v in d}


res, L = {}, ["# Cess +4 K feedback, rc3 atmosphere", "", __doc__.split("\n\n")[1], "",
              "| base state | seeds | years | net TOA (W m-2) | global T2m (K) | per K of air warming | per K of SST | OLR | reflected SW | precip (% per K air) |",
              "|---|---|---|---|---|---|---|---|---|---|"]
for name, prs in PAIRS.items():
    R = []
    for w, c, skip in prs:
        a, b = ser(w, skip), ser(c, skip)
        if a is None or b is None:
            continue
        assert (a[0] == b[0]).all(), w
        d = {k: float((a[1][k] - b[1][k]).mean()) for k in a[1]}
        d["prc"] = 100 * d["pr"] / float(b[1]["pr"].mean()) / d["t2m"]
        d.update(lam=-d["ntoa"] / d["t2m"], per_sst=-d["ntoa"] / 4, n=len(a[0]))
        R.append(d)
    if not R:
        L.append(f"| {name} | 0 | not run yet | | | | | | | |")
        continue
    m = {k: (float(np.mean([r[k] for r in R])), float(np.std([r[k] for r in R], ddof=1) / len(R) ** 0.5) if len(R) > 1 else float("nan")) for k in R[0]}
    res[name] = {"mean_se": m, "seeds": R}
    f = lambda k: f"{m[k][0]:+.2f} ± {m[k][1]:.2f}"  # noqa: E731
    L.append(f"| {name} | {len(R)} | {R[0]['n']} | {f('ntoa')} | {f('t2m')} | {f('lam')} | {f('per_sst')} | {f('olr')} | {f('rsut')} | {f('prc')} |")
import csv  # noqa: E402
T = {r["Variables"]: r for r in csv.DictReader(open(f"{H}/ref/e3sm-cess/ANN_metrics_table.csv"))}
e = {k: float(T[v]["Mean_Bias"]) for k, v in (("ntoa", "RESTOM global"), ("t2m", "TREFHT global"), ("olr", "FLUT global"), ("land", "TREFHT land"), ("pr", "PRECT global"), ("cre", "NETCF global"))}
e.update(lam=-e["ntoa"] / e["t2m"], per_sst=-e["ntoa"] / 4, rsut=-float(T["FSNTOA global"]["Mean_Bias"]), prc=100 * e["pr"] / float(T["PRECT global"]["Ref._mean"]) / e["t2m"])
res["E3SMv3 v3b02 F2010"] = e
L.append(f"| E3SMv3 (v3b02, F2010, years 2-11) | 1 | 10 | {e['ntoa']:+.2f} | {e['t2m']:+.2f} | {e['lam']:+.2f} | {e['per_sst']:+.2f} | {e['olr']:+.2f} | {e['rsut']:+.2f} | {e['prc']:+.2f} |")
open(f"{H}/results/cess.md", "w").write("\n".join(L) + "\n")
json.dump(res, open(f"{H}/results/cess.json", "w"), indent=1)
print("\n".join(L))
