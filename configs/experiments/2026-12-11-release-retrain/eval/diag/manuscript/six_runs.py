#!/usr/bin/env python3
"""rc3 (25 runs) against the six E3SMv3 simulations on the emulator grid, split by their use in training:
  in-sample      0101, 0201 (both components trained on them, 1940-2039)
  out-of-sample  0051c, 0151c, 0251c, 0301c (withheld)
0201 ends in March 2056, so 2015-2063 has five runs and 2015-2055 has all six. Inputs: ohc_members_*.npz (ohc_members.py), five_runs.json (SST,
sst_members.py), cb2/mem_*.npz (T2m and ice, reduce_members.py), fig03_series.json and the le-rc3 caches.
Ice check, 1979-2014: the ice series of every run against the MPAS ice of e3sm-monthly (definition of collect.py).
    python -I eval/diag/manuscript/six_runs.py  (compute node) -> eval/diag/out/manuscript/six_runs.json"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import netCDF4 as nc
import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
import ens25 as E  # noqa: E402
import fig04_heat_uptake as H  # noqa: E402
from ohc_members import S, W  # noqa: E402

sys.path.insert(0, os.path.dirname(HERE))
from collect import grid  # noqa: E402

EV = os.path.dirname(os.path.dirname(HERE))
OUT, CA = f"{EV}/diag/out/manuscript", f"{EV}/diag/cache"
IN, OOS = ("0101", "0201"), ("0051c", "0151c", "0251c", "0301c")
RUNS = IN + OOS
YR = np.arange(1950, 2064)
WINS = ((1979, 2014), (1950, 2014), (2015, 2055), (2015, 2063))


def on(y, x):
    o = np.full(len(YR), np.nan)
    for a, b in zip(y, x):
        if YR[0] <= a <= YR[-1]:
            o[a - YR[0]] = b
    return o


def heat(p):
    y, lev, _ = H.from_cache(p)
    return {k: on(y, lev @ w) for k, w in W.items()}


def icecheck(a):
    m, x = a
    with nc.Dataset(f"{CA}/e3sm-monthly/{m}/ocean/monthly_mean_target.nc") as d:
        lat, lon = np.asarray(d["lat"][:], float), np.asarray(d["lon"][:], float)
        g = grid(lat, lon)
        r = {}
        for k, q in (("ice_sep", 8), ("ice_mar", 2)):
            ok = np.isfinite(np.ma.filled(d["sst"][0, q::12], np.nan))
            f = np.clip(np.nan_to_num(np.ma.filled(d["ocean_sea_ice_fraction"][0, q::12].astype(float), np.nan)), 0, 1) * ok
            v = (f * (g["area"] * g["sea"])[None] * (lat > 0)[None, :, None]).sum((1, 2)) / 1e12
            s = x[k][29:65]
            r[k] = {"mean_difference": float((s - v).mean()), "trend_difference": float(np.polyfit(np.arange(36), s - v, 1)[0] * 10)}
    return m, r


def main():
    f3, five = json.load(open(f"{OUT}/fig03_series.json")), json.load(open(f"{OUT}/five_runs.json"))
    A = {m: {"sst": np.array(five["sst_annual"][m], float)} for m in RUNS}
    for m in RUNS[1:]:
        d = np.load(f"{CA}/cb2/mem_{m[:4]}.npz")
        y, q = d["ym"].T
        A[m]["t2m"] = on(np.unique(y), [d["A_t2m"][y == a, 0, 0].astype(float).mean() for a in np.unique(y)])
        for k, i in (("ice_sep", 9), ("ice_mar", 3)):
            A[m][k] = on(y[q == i], d["ice_area_nh"][q == i])
    for k in ("t2m", "ice_sep", "ice_mar"):
        A["0101"][k] = np.array(f3["series"]["0101"][k][0], float)
        for j, m in enumerate(OOS):
            assert np.nanmax(abs(A[m][k] - np.array(f3["series"]["T2"][k][j], float))) < 1e-3, (m, k)
    for m in RUNS:
        d = np.load(f"{CA}/ohc_members_{m}.npz")
        A[m].update({k: on(d["years"], d["ohc_lev"] @ w) for k, w in W.items()})
    R = {k: np.array(f3["series"]["rc3"][k], float) for k in ("t2m", "sst", "ice_sep", "ice_mar")}
    with ProcessPoolExecutor(25) as ex:
        h = list(ex.map(heat, [p for _, p in E.set_members("le-rc3")]))
        chk = dict(ex.map(icecheck, [(m, A[m]) for m in RUNS]))
    R.update({k: np.stack([x[k] for x in h]) for k in W})
    out = {"definition": __doc__, "in_sample": IN, "out_of_sample": OOS, "year": YR.tolist(), "ice_check": chk, "stats": {},
           "series": {m: {k: [None if np.isnan(q) else round(float(q), 4) for q in A[m][k]] for k in ("t2m", "sst", "ice_sep", "ice_mar")} for m in RUNS}}
    rng = np.random.default_rng(0)
    for a, b in WINS:
        s = (YR >= a) & (YR <= b)
        for k in list(R):
            for kind in (("trend", "mean") if k.startswith("ice") else ("trend",)):
                def st(x):
                    if kind == "mean":
                        return float(x[s].mean())
                    c = np.polyfit(YR[s], x[s], 1)[0]
                    return float(c / S if k in W else c * 10)
                v = {m: st(A[m][k]) for m in RUNS if np.isfinite(A[m][k][s]).all()}
                r = np.array([st(x) for x in R[k]])
                o = {"runs": v, "rc3": {"mean": float(r.mean()), "sd": float(r.std(ddof=1)), "min": float(r.min()), "max": float(r.max())}}
                for g, ms in (("in_sample", IN), ("out_of_sample", OOS), ("all", RUNS)):
                    e = np.array([v[m] for m in ms if m in v])
                    q = [rng.choice(r, len(r)).mean() / rng.choice(e, len(e)).mean() for _ in range(20000)] if len(e) > 3 else None
                    o[g] = {"n": len(e), "mean": float(e.mean()), "min": float(e.min()), "max": float(e.max()), "sd": float(e.std(ddof=1)) if len(e) > 1 else None,
                            "ratio": float(r.mean() / e.mean()), "ratio_ci95": [float(z) for z in np.percentile(q, (2.5, 97.5))] if q else None}
                o["rc3_runs_above_every_E3SM_run"] = int((r > max(v.values())).sum())
                out["stats"][f"{k}_{kind}_{a}_{b}"] = o
                print(f"{k}_{kind}_{a}_{b}: rc3 {r.mean():.3f} | in {o['in_sample']['mean']:.3f} out {o['out_of_sample']['mean']:.3f} all {o['all']['mean']:.3f} "
                      f"({o['all']['min']:.3f}..{o['all']['max']:.3f}, n={len(v)}) ratio {o['all']['ratio']:.2f} {np.round(o['all']['ratio_ci95'], 2)} out-ratio {o['out_of_sample']['ratio']:.2f} {np.round(o['out_of_sample']['ratio_ci95'], 2)}")
    old = json.load(open(f"{OUT}/ohu_members.json"))["members"]
    bad = max(abs(out["stats"][f"{k}_trend_{a}_{b}"]["runs"][m] - old[m][f"{k}_{a}_{b}"]) for k in W for a, b in ((1979, 2014), (1950, 2014), (2015, 2063)) for m in RUNS if f"{k}_{a}_{b}" in old[m])
    print("ice check", json.dumps(chk), "\nheat uptake, largest difference from ohu_members.json", bad)
    json.dump(out, open(f"{OUT}/six_runs.json", "w"), indent=1)
    assert bad < 1e-6


if __name__ == "__main__":
    main()
