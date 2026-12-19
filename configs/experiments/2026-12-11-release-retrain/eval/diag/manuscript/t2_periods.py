#!/usr/bin/env python3
"""Trends and means of the E3SM members withheld from training (T2) and of 0201 on the manuscript's common periods, from the monthly
regional series of eval/diag/cb2/reduce_members.py. Sea ice is left out: its mask differs from the emulator's.
    python eval/diag/manuscript/t2_periods.py  -> eval/diag/out/manuscript/periods_t2.json"""
import json
import os

import numpy as np

EV = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
TREND = ((1979, 2014), (1950, 2014), (2015, 2063))
MEAN = ((1979, 2014), (2015, 2039), (2040, 2063))
out = {}
for m in ("0051", "0151", "0251", "0301", "0201"):
    d = np.load(f"{EV}/diag/cache/cb2/mem_{m}.npz")
    y = d["ym"][:, 0]
    r = out.setdefault("0301c" if m == "0301" else m + ("c" if m != "0201" else ""), {})
    for n, v, k in (("t2m", "A_t2m", 0), ("t2m_land", "A_t2m", 1), ("precip", "A_precip", 0)):
        yy = np.array([a for a in np.unique(y) if (y == a).sum() == 12])
        a = np.array([d[v][y == b, 0, k].astype(float).mean() for b in yy])
        for lab, wins in (("trend", TREND), ("mean", MEAN)):
            for w in wins:
                s = (yy >= w[0]) & (yy <= w[1])
                if s.sum() == w[1] - w[0] + 1:
                    r[f"{n}_{lab}_{w[0]}_{w[1]}"] = float(np.polyfit(yy[s], a[s], 1)[0] * 10 if lab == "trend" else a[s].mean())
out["units"] = "trends per decade; T2m in K, precipitation in mm/day"
json.dump(out, open(f"{EV}/diag/out/manuscript/periods_t2.json", "w"), indent=1)
print({k: round(np.mean([out[m][k] for m in ("0051c", "0151c", "0251c", "0301c")]), 4) for k in out["0051c"]})
