#!/usr/bin/env python3
"""Effective radiative forcing and fast land warming relative to PREINDUSTRIAL at preindustrial SST: rc3's atmosphere with
historical CO2 (its only anthropogenic input) against E3SM v3 piClim-histall and piClim-histGHG (3 members each, minus piClim-control).
rc3: co2-pichist{1945f,1940f}-hist minus co2-pichist1850f-held (284.317 ppm). Start years 0445/0440/0401 = 1945/1940/1850, so the same
calendar year has the same piControl SST in both runs and the difference is paired year by year (fig05_pichist.py instead subtracts
CO2 held at the 1940s value). Same masks and E3SM reductions as fig05_pichist.py.
    python -I eval/diag/manuscript/erf_histall.py   -> eval/diag/out/manuscript/erf_histall.{json,md}"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig05_pichist as P  # noqa: E402

WINS = [(1979, 2014), (1950, 2014), (1990, 2024), (2005, 2014), (2015, 2024)]
lat, wl, wg = P.landmask()
ctl = [P.ace_run(f"co2-pichist1850f-arc3-held-{s}", wl, wg) for s in P.SEEDS]
cy = 1850 + np.arange(min(len(c["N"]) for c in ctl))
E = P.e3sm()
print("held run years", cy[0], cy[-1])
A = {}
for st in ("1945f", "1940f"):
    y0 = P.STARTS[st]
    h = [P.ace_run(f"co2-pichist{st}-arc3-hist-{s}", wl, wg) for s in P.SEEDS]
    n = min(len(x["N"]) for x in h)
    y = y0 + np.arange(n)
    ok = np.isin(y, cy)
    c = {k: np.mean([x[k][: len(cy)] for x in ctl], 0) for k in ("N", "land")}
    # paired where the 1850f held run covers the year, else its climatology (SST years repeat nothing beyond 1978)
    A[st] = {"years": y, "paired_to": int(y[ok][-1]), "runs": [{k: np.where(ok, x[k][:n] - np.interp(y, cy, c[k]), x[k][:n] - c[k].mean()) for k in c} for x in h]}
out, L = {}, ["# ERF and fast land T2m relative to preindustrial, at preindustrial SST", "",
              f"rc3 control: CO2 284.317 ppm, {cy[0]}-{cy[-1]} on the piControl axis. Years after {cy[-1]} use its climatology.",
              "USE THE MEANS ONLY: after that year the difference is not paired by SST year, so rc3 trends here carry piControl SST noise. Trends: fig05_pichist.md (hist - held, paired).", "",
              "| window | quantity | rc3 (4 runs) | E3SM histall | E3SM histGHG | rc3/histall | rc3/histGHG |", "|---|---|---|---|---|---|---|"]
R = [(v["years"], r) for v in A.values() for r in v["runs"]]
for a, b in WINS:
    for k, u in (("N", "ERF (W m-2)"), ("land", "land T2m (K)")):
        for j, stat in ((1, "mean"), (0, "trend/dec")):
            m = [P.win(y, r[k], a, b) for y, r in R]
            if any(x is None for x in m):
                continue
            q = {"rc3": [x[j] for x in m]}
            for e in ("histall", "histGHG"):
                w = [P.win(E[e]["years"], v, a, b) for v in E[e][f"{k}_members"]]
                q[e] = [x[j] for x in w] if all(w) else None
            out[f"{a}-{b} {k} {stat}"] = q
            f = lambda v: "-" if v is None else f"{np.mean(v):+.3f} [{min(v):+.3f}, {max(v):+.3f}]"  # noqa: E731
            g = lambda e: "-" if q[e] is None else f"{np.mean(q['rc3']) / np.mean(q[e]):.2f}"  # noqa: E731,B023
            L.append(f"| {a}-{b} | {u} {stat} | {f(q['rc3'])} | {f(q['histall'])} | {f(q['histGHG'])} | {g('histall')} | {g('histGHG')} |")
L += ["", "Control net TOA by 30-yr block (drift check): " + ", ".join(f"{np.mean([x['N'][i:i + 30].mean() for x in ctl]):+.3f}" for i in range(0, len(cy) - 29, 30))]
json.dump(out, open(f"{P.F.OUT}/erf_histall.json", "w"), indent=1, default=float)
open(f"{P.F.OUT}/erf_histall.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
