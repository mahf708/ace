#!/usr/bin/env python3
"""Annual series behind manuscript Figure 3 (rc3 25 members, E3SM T2, T3, 0101; 1950-2063) and sea-ice area statistics on one mask.
Ice: rc3 and 0101 count the cells the ocean emulator carries; the T2 series here use the same cells ("wet" in
eval/diag/cb2/reduce_members.py). T3 ice counts all sea cells (+0.06 in Sep, +0.55 million km2 in Mar), so T3 is left out.
    python eval/diag/manuscript/fig03_series.py  -> eval/diag/out/manuscript/fig03_series.json   (npz caches only)"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import ens25 as E  # noqa: E402

YR = np.arange(1950, 2064)
WIN = ((1979, 2014), (1950, 2014), (2015, 2063))


def grid(y, x):
    return E.on_years(np.asarray(y), np.asarray(x, float), YR)


def t2(m):
    d = np.load(f"{E.CACHE}/cb2/mem_{m}.npz")
    ym = d["ym"]
    ann = [d["A_t2m"][ym[:, 0] == y, 0, 0].astype(float).mean() if (ym[:, 0] == y).sum() == 12 else np.nan for y in YR]
    mon = {k: grid(ym[ym[:, 1] == i, 0], d["ice_area_nh"][ym[:, 1] == i]) for k, i in (("ice_sep", 9), ("ice_mar", 3))}
    return {"t2m": np.array(ann), **mon}


def std(q):
    r = {"t2m": grid(q["year"], q["t2m"]), "sst": grid(q["year"], q["sst"])}
    ice = np.asarray(q["ice_nh"], float)
    r["ice_sep"], r["ice_mar"] = grid(q["year"], ice[:, 8]), grid(q["year"], ice[:, 2])
    return r


G = {"rc3": [std(E.from_collect(p, maps=False)) for _, p in E.set_members("le-rc3")],
     "0101": [std(E.from_collect(f"{E.CACHE}/le-rc3-m1.target.npz", maps=False))],
     "T2": [t2(m) for m in ("0051", "0151", "0251", "0301")],
     "T3": [{k: v for k, v in std(q).items() if not k.startswith("ice")} for q in E.le_members(maps=False)]}
assert len(G["rc3"]) == 25 and len(G["T3"]) == 25
out = {"year": YR.tolist(), "series": {}, "ice_stats": {}}
for g, mem in G.items():
    out["series"][g] = {k: [[None if not np.isfinite(v) else round(float(v), 4) for v in m[k]] for m in mem] for k in mem[0]}
    for k in ("ice_sep", "ice_mar"):
        if k not in mem[0]:
            continue
        for a, b in WIN:
            s = (YR >= a) & (YR <= b)
            x = np.array([m[k][s] for m in mem])
            x = x[np.isfinite(x).all(1)]
            tr = np.polyfit(YR[s], x.T, 1)[0] * 10
            out["ice_stats"][f"{g}_{k}_{a}_{b}"] = {"n": len(x), "mean": round(float(x.mean()), 4), "trend": round(float(tr.mean()), 4),
                                                    "trend_min": round(float(tr.min()), 4), "trend_max": round(float(tr.max()), 4)}
json.dump(out, open(f"{E.OUTROOT}/fig03_series.json", "w"))
for k, v in out["ice_stats"].items():
    print(k, v)
