#!/usr/bin/env python3
"""Nino3.4 hindcast numbers the manuscript still took from the no-ramp runs: RMSE (mean of monthly RMSE, leads 4-9), second-year
and correlation of 12-month means (leads 13-24), for rc3, the no-ramp set and E3SM against HadISST.
Published no-ramp values are the known answer: RMSE May/Nov 0.909/0.500 (E3SM 0.789/0.635), 12-month ACC 0.36/0.64.
Drift is in eval/s2d/skill/rc3/scorecard_shock.tsv (model frame, 38 starts).
    python eval/diag/manuscript/s2d_extra_scores.py -> eval/diag/out/manuscript/s2d_extra_scores.json"""
import json
import os
import sys

import numpy as np

EV = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
sys.path.insert(0, f"{EV}/s2d")
import lib_w4 as L  # noqa: E402

LEADS = list(range(1, 25))
SETS = {"rc3": f"{EV}/s2d/skill/rc3/hindcast_emu.nc", "no-ramp": f"{EV}/ref/s2d-baseline/old-sets/A-B4e3-S/hindcast_emu.nc", "E3SM": "E3SM"}
obs = L.obs_series("hadisst")
out = {}
for name, path in SETS.items():
    for mon, lab in ((5, "May"), (11, "Nov")):
        h = L.select_inits(L.load_system(path), mon, range(1980, 2016))
        h = h.transpose("init", "lead", "member").isel(lead=slice(0, 24))
        fc, ob, yrs = h.values.astype(float), L.verif(h, obs, LEADS), h.init_year.values
        assert len(yrs) == 36 and np.isfinite(ob).all(), (name, lab, len(yrs))
        r = {"n": len(yrs)}
        for mode in ("in", "cv"):
            a, o = L.anomalies(fc, ob, yrs, mode)
            m = np.nanmean(a, -1)
            rm = np.sqrt(((m - o) ** 2).mean(0))
            r[f"rmse_4-9_{mode}"], r[f"rmse_13-24_{mode}"] = float(rm[3:9].mean()), float(rm[12:24].mean())
            r[f"acc_12mo_yr2_{mode}"] = float(np.corrcoef(m[:, 12:24].mean(1), o[:, 12:24].mean(1))[0, 1])
        out[f"{name}|{lab}"] = r
        print(name, lab, {k: round(v, 4) for k, v in r.items()})
json.dump(out, open(f"{EV}/diag/out/manuscript/s2d_extra_scores.json", "w"), indent=1)
