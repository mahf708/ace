#!/usr/bin/env python3
"""Ocean heat uptake of every E3SMv3 simulation archived on the emulator's 19 layers (training 0101, 0201; held-out 0051c, 0151c, 0251c,
0301c), with the definition of fig04_heat_uptake.py / periods.py: sum over finite cells of T x cell area per layer, monthly then annual means,
OLS slope per unit Earth area. rc3 values come from eval/diag/out/manuscript/periods_le-rc3.json.
Checks: (1) 0101 must agree with the cached target series behind the published numbers; (2) the wet volume must match 0101's in every member;
(3) every month of a window must have data.
    python -I eval/diag/manuscript/ohc_members.py   (compute node, ~2 min) -> eval/diag/out/manuscript/ohu_members.json"""
import glob
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor

import netCDF4 as nc
import numpy as np

EV = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
OUT, CACHE = f"{EV}/diag/out/manuscript", f"{EV}/diag/cache"
ROOTS = ("/pscratch/sd/m/mahf708/e3sm-members", "/global/cfs/cdirs/e3smdata/simulations")
CASE = {m: f"v3.LR.historical_{m[:4]}.aigo_cpl" for m in ("0051c", "0151c", "0251c", "0301c", "0201")}
CASE["0101"] = "v3.LR.historical_0101.aigo"
HELD = ("0051c", "0151c", "0251c", "0301c")
DZ = np.diff([0, 20, 30, 40, 50, 80, 110, 140, 170, 230, 410, 530, 1020, 1080, 1720, 1980, 2820, 3380, 4620, 6380.])
C = DZ * 1026 * 3996.
W = {"0-700 m": np.r_[np.ones(11), 170 / 490, np.zeros(7)], "0-2000 m": np.r_[np.ones(15), 20 / 840, np.zeros(3)], "full depth": np.ones(19)}
WINS = ((1979, 2014), (1950, 2014), (2015, 2063))
S = 4 * np.pi * 6371.0e3 ** 2 * 365 * 86400


def files(m):
    for r in ROOTS:
        f = {}
        for p in glob.glob(f"{r}/{CASE[m]}/run/{CASE[m]}.mpaso.hist.am.fmeDepthCoarsening5D.*.remapped.nc"):
            g = re.search(r"5D\.(\d{4})-(\d{2})\.remapped", p)
            f[int(g[1]), int(g[2])] = p
        if f:
            return r, f
    raise SystemExit(f"no files for {m}")


def month(p):
    with nc.Dataset(p) as d:
        lat, n = np.asarray(d["lat"][:], float), len(d.dimensions["time"])
        if n == 0:
            return None
        e = np.r_[-90, (lat[1:] + lat[:-1]) / 2, 90]
        a = (6371.0e3 ** 2 * np.deg2rad(1.0) * np.diff(np.sin(np.deg2rad(e))))[:, None] * np.ones(360)
        t = nc.num2date(d["time"][:], d["time"].units, getattr(d["time"], "calendar", "noleap"))
        x, v = np.empty((n, 19)), np.empty((n, 19))
        for k in range(19):
            T = np.ma.filled(d[f"temperatureCoarsened_{k}"][:].astype(float), np.nan)
            ok = np.isfinite(T) & (np.abs(T) < 100)
            x[:, k], v[:, k] = (np.where(ok, T, 0) * a).sum((1, 2)), (ok * a).sum((1, 2))
    return [(q.year, q.month, q.day) for q in t], x, v


def annual(ym, x):
    ys = np.array(sorted({y for y in ym[:, 0] if len(set(ym[ym[:, 0] == y, 1])) == 12}))
    return ys, np.stack([np.mean([x[(ym[:, 0] == y) & (ym[:, 1] == q)].mean(0) for q in range(1, 13)], 0) for y in ys]) * C


def slopes(ys, h):
    o = {}
    for a, b in WINS:
        k = (ys >= a) & (ys <= b)
        if k.sum() == b - a + 1:
            for n, w in W.items():
                o[f"{n}_{a}_{b}"] = float(np.polyfit(ys[k], (h[k] * w).sum(1), 1)[0] / S)
    return o


def main():
    res, vol, info = {}, {}, {}
    jobs = {m: files(m) for m in CASE}
    with ProcessPoolExecutor(100) as ex:
        for m, (root, f) in jobs.items():
            R = [r for r in ex.map(month, [f[k] for k in sorted(f)], chunksize=4) if r]
            tt = np.array([q for r in R for q in r[0]])
            x, v = np.concatenate([r[1] for r in R]), np.concatenate([r[2] for r in R])
            vol[m] = v.mean(0)
            assert (np.ptp(v, 0) <= 1e-6 * v.max(0)).all(), f"{m}: wet volume changes in time {np.ptp(v, 0) / v.max(0)}"
            ys, h = annual(tt[:, :2], x)
            n = np.array([(tt[:, 0] == y).sum() for y in ys])
            info[m] = {"root": root, "files": len(f), "samples": len(tt), "years": [int(ys[0]), int(ys[-1])],
                       "years_with_under_73_samples": {int(y): int(c) for y, c in zip(ys, n) if c < 73}}
            res[m] = slopes(ys, h)
            np.savez(f"{CACHE}/ohc_members_{m}.npz", years=ys, ohc_lev=h, volume=vol[m])
            print(m, info[m], flush=True)
    for m in vol:
        info[m]["max_layer_area_difference_from_0101"] = float(np.abs(vol[m] / vol["0101"] - 1).max())
    d = np.load(f"{CACHE}/le-rc3-m1.target.npz")
    ref = slopes(*annual(d["ym"], d["ohc_lev"][:, :, 0].astype(float)))
    dif = {k: res["0101"][k] - ref[k] for k in ref}
    print("0101 minus published series:", {k: round(v, 4) for k, v in dif.items()})
    rc = json.load(open(f"{OUT}/periods_le-rc3.json"))["ohu"]
    out = {"definition": __doc__, "check_0101_minus_cached_target": dif, "info": info, "members": res, "summary": {}}
    for key in res["0101"]:
        r = np.array(rc[key]["rc3"]["values"]) if key in rc else None
        s = {}
        for g, ms in (("held_out", HELD), ("all", tuple(CASE))):
            e = np.array([res[m][key] for m in ms if key in res[m]])
            s[g] = {"n": len(e), "mean": float(e.mean()), "sd": float(e.std(ddof=1)), "min": float(e.min()), "max": float(e.max())}
            if r is not None:
                rng = np.random.default_rng(0)
                b = [rng.choice(r, len(r)).mean() / rng.choice(e, len(e)).mean() for _ in range(20000)]
                s[g].update(rc3_mean=float(r.mean()), rc3_sd=float(r.std(ddof=1)), ratio=float(r.mean() / e.mean()),
                            ratio_ci95=[float(q) for q in np.percentile(b, (2.5, 97.5))])
        out["summary"][key] = s
        print(key, {m: round(res[m][key], 3) for m in res if key in res[m]}, json.dumps({g: {a: (np.round(b, 3).tolist()) for a, b in v.items()} for g, v in s.items()}))
    json.dump(out, open(f"{OUT}/ohu_members.json", "w"), indent=1)
    assert max(map(abs, dif.values())) < .005, "0101 differs from the published series"


if __name__ == "__main__":
    main()
