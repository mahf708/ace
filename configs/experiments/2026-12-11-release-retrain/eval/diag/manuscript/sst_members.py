#!/usr/bin/env python3
"""Global-mean SST (finite ocean cells, cos-lat weights, as O_sst of collect.py) of six E3SMv3 simulations, and five-run statistics for 2015-2063
and for Arctic sea ice: the four held-out runs plus 0101, on the cells of the emulated ocean. Reads fig03_series.json for T2m and ice.
Check: 0101 months against the cached target.
    python -I eval/diag/manuscript/sst_members.py  (compute node) -> eval/diag/out/manuscript/five_runs.json"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import netCDF4 as nc
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
from ohc_members import CASE, HELD  # noqa: E402

EV = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
ROOT, OUT = "/pscratch/sd/m/mahf708/e3sm-members", f"{EV}/diag/out/manuscript"
YR = np.arange(1950, 2064)


def month(a):
    m, y, mo = a
    with nc.Dataset(f"{ROOT}/{CASE[m]}/run/{CASE[m]}.mpaso.hist.am.fmeDerivedFields5D.{y:04d}-{mo:02d}.remapped.nc") as d:
        x = np.ma.filled(d["sst"][:].astype(float), np.nan)
        lat = np.asarray(d["lat"][:], float)
    x[np.abs(x) > 1e3] = np.nan
    x = x.mean(0)
    w = np.cos(np.deg2rad(lat))[:, None] * np.isfinite(x)
    return float((np.nan_to_num(x) * w).sum() / w.sum() + 273.15)


def stat(x, r):
    return {"values": [float(v) for v in x], "mean": float(np.mean(x)), "min": float(np.min(x)), "max": float(np.max(x)), "rc3_mean": float(np.mean(r)),
            "rc3_min": float(np.min(r)), "rc3_max": float(np.max(r)), "rc3_runs_outside_range": int(((r < np.min(x)) | (r > np.max(x))).sum())}


def main():
    jobs = [(m, y, mo) for m in CASE for y in YR if not (m == "0201" and y > 2055) for mo in range(1, 13)]
    with ProcessPoolExecutor(100) as ex:
        v = dict(zip(jobs, ex.map(month, jobs, chunksize=12)))
    s = {m: np.array([np.mean([v.get((m, y, q), np.nan) for q in range(1, 13)]) for y in YR]) for m in CASE}
    t = np.load(f"{EV}/diag/cache/le-rc3-m1.target.npz")
    dif = [abs(v["0101", int(y), int(q)] - t["O_sst"][i, 0]) for i, (y, q) in enumerate(t["ym"]) if ("0101", int(y), int(q)) in v and (y, q) != (1950, 1)]   # the cached run starts on 6 January 1950
    print("0101 SST, largest monthly difference from the cached target (K):", max(dif), "n", len(dif))
    f = json.load(open(f"{OUT}/fig03_series.json"))
    assert f["year"] == YR.tolist()
    A = {g: {k: np.array(x, float) for k, x in d.items()} for g, d in f["series"].items()}
    runs = list(HELD) + ["0101"]
    A["five"] = {k: np.concatenate([A["T2"][k], A["0101"][k]]) for k in ("t2m", "ice_sep", "ice_mar")}
    A["five"]["sst"] = np.stack([s[m] for m in runs])
    out = {"definition": __doc__, "runs": runs, "check_max_abs_K": float(max(dif)), "sst_annual": {m: [None if np.isnan(q) else round(float(q), 4) for q in x] for m, x in s.items()}, "stats": {}}
    for k in ("t2m", "sst", "ice_sep", "ice_mar"):
        for a, b in ((1979, 2014), (1950, 2014), (2015, 2063)):
            q = (YR >= a) & (YR <= b)
            tr = [np.polyfit(YR[q], A[g][k][:, q].T, 1)[0] * 10 for g in ("five", "rc3")]
            out["stats"][f"{k}_trend_{a}_{b}"] = stat(*tr)
            out["stats"][f"{k}_mean_{a}_{b}"] = stat(*(A[g][k][:, q].mean(1) for g in ("five", "rc3")))
    for k, x in out["stats"].items():
        if "trend" in k or "ice" in k:
            print(k, {a: (np.round(b, 3).tolist() if a == "values" else round(b, 3)) for a, b in x.items()})
    json.dump(out, open(f"{OUT}/five_runs.json", "w"), indent=1)
    assert max(dif) < .01


if __name__ == "__main__":
    main()
