#!/usr/bin/env python3
"""All-forcing reference for the CO2 TUNING case of the post-training protocol (notes/POSTTRAIN-BASELINE.md, section 6):
change in net TOA and land T2m at fixed preindustrial SST in E3SMv3 piClim-histall between two windows without major eruptions,
both inside the training CO2 range, with the CO2 means of the same windows. histGHG is printed for comparison only.
    python -I eval/diag/posttrain_co2_reference.py   -> eval/results/posttrain-co2-reference.json"""
import json
import os
import sys

import netCDF4
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f"{HERE}/manuscript")
import fig05_pichist as P  # noqa: E402

LO, HI = (1950, 1962), (2005, 2019)
co2 = {}
for (a, b), st, y0 in ((LO, "1850", 401 - 1850), (HI, "1940", 440 - 1940)):  # the 1850 file ends in 1979
    with netCDF4.Dataset(f"{HERE}/../ref/co2/forcing/pichist-inputdata-start{st}/global_mean_co2.nc") as d:
        t = d["time"]
        c = np.ma.filled(d["global_mean_co2"][:].astype(float), np.nan) * 1e6
        yr = np.floor(t[:] / 365).astype(int) + 1 - y0  # noleap days since 0001-01-01
        k = (yr >= a) & (yr <= b)
        assert k.sum() == (b - a + 1) * 1460, k.sum()
        co2[f"{a}-{b}"] = float(c[k].mean())
E, out = P.e3sm(), {"windows": [LO, HI], "co2_ppm": co2}
for e in ("histall", "histGHG"):
    y = np.asarray(E[e]["years"])
    q = {k: [float(np.asarray(m)[(y >= HI[0]) & (y <= HI[1])].mean() - np.asarray(m)[(y >= LO[0]) & (y <= LO[1])].mean()) for m in E[e][f"{k}_members"]] for k in ("N", "land")}
    out[e] = {k: {"members": m, "mean": float(np.mean(m)), "se": float(np.std(m, ddof=1) / len(m) ** .5)} for k, m in q.items()}
    for k, v, sgn in (("SW", "FSNT", 1), ("LW", "FLNT", -1)):  # net downward parts
        m = []
        for mem in P.EXPS[e]:
            y, x = P.e3sm_glb(f"piClim-{e}_{mem}", v)
            m.append(sgn * float(x[(y >= HI[0]) & (y <= HI[1])].mean() - x[(y >= LO[0]) & (y <= LO[1])].mean()))
        out[e][k] = {"members": m, "mean": float(np.mean(m)), "se": float(np.std(m, ddof=1) / len(m) ** .5)}
    assert abs(out[e]["SW"]["mean"] + out[e]["LW"]["mean"] - out[e]["N"]["mean"]) < 1e-6
    out[e]["land_per_N"] = out[e]["land"]["mean"] / out[e]["N"]["mean"]
json.dump(out, open(f"{HERE}/../results/posttrain-co2-reference.json", "w"), indent=1)
print(json.dumps(out, indent=1))
