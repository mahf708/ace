#!/usr/bin/env python3
"""Mean climate and energy budget, 1979-2014, of rc3 (25 runs) against six E3SMv3 simulations (from e3sm_monthly.py).
Maps: area-weighted RMS difference between the rc3 ensemble mean and the mean of the six; as a scale, each E3SMv3 simulation against the mean of
the other five. Budget: global means, rc3 per run and E3SMv3 per simulation, same formulas as collect.py / periods.py.
Check: 0101 from e3sm_monthly.py against the cached target used before.
    python -I eval/diag/manuscript/e3sm_members.py  -> eval/diag/out/manuscript/e3sm_members_1979-2014.json"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import netCDF4 as nc
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import ens25 as E  # noqa: E402
import periods as PR  # noqa: E402
from ohc_members import CASE, HELD  # noqa: E402

EV = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
W, LF = (1979, 2014), 3.337e5
V = {"ann_t2m": ("atmosphere", "Tat2m", 1.), "ann_precip": ("atmosphere", "surface_precipitation_rate", 86400.), "ann_sst": ("ocean", "sst", 1.)}


def member(m):
    D = {k: nc.Dataset(f"{EV}/diag/cache/e3sm-monthly/{m}/{k}/monthly_mean_target.nc") for k in ("atmosphere", "ocean")}
    lat = np.asarray(D["atmosphere"]["lat"][:], float)
    e = np.r_[-90, (lat[1:] + lat[:-1]) / 2, 90]
    w = np.diff(np.sin(np.deg2rad(e)))[:, None] * np.ones(360)
    w /= w.sum()
    nd = np.tile([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], 36).astype(float)
    g, mp = {}, {}
    for v in ("FLUT", "FSUTOA", "SOLIN", "FSNS", "FLDS", "FLUS", "LHFLX", "SHFLX", "frozen_precipitation_rate", "surface_precipitation_rate"):
        x = np.ma.filled(D["atmosphere"][v][0].astype(float), np.nan)
        g[v] = float(((x * w).sum((1, 2)).reshape(36, 12)).mean())
    for k, (c, v, s) in V.items():
        x = np.ma.filled(D[c][v][0].astype(float), np.nan) * s
        n = np.asarray(D[c]["counts"][0], float) if c == "ocean" else nd      # collect.py: annual means weight months by their samples
        mp[k] = np.mean([np.tensordot(n[i:i + 12] / n[i:i + 12].sum(), x[i:i + 12], 1) for i in range(0, len(n), 12)], 0)
    asr = g["SOLIN"] - g["FSUTOA"]
    return m, lat, mp, {"asr": asr, "olr": g["FLUT"], "net_toa": asr - g["FLUT"], "precip": g["surface_precipitation_rate"] * 86400,
                        "sfc_net": g["FSNS"] + g["FLDS"] - g["FLUS"] - g["LHFLX"] - g["SHFLX"] - LF * g["frozen_precipitation_rate"]}


def rc3(p):
    d = np.load(p)
    s = (d["year"] >= W[0]) & (d["year"] <= W[1])
    y, b = PR.budget(p)
    k = (y >= W[0]) & (y <= W[1])
    return {q: d[q][s].astype(float).mean(0) for q in V}, {q: float(v[k].mean()) for q, v in b.items()}


def main():
    with ProcessPoolExecutor(8) as ex:
        M = {m: (a, b) for m, lat, a, b in ex.map(member, CASE)}
        _, lat, _, _ = member("0101")
        paths = [p for _, p in E.set_members("le-rc3")]
        R = list(ex.map(rc3, paths))
    tm, tb = rc3(f"{E.CACHE}/le-rc3-m1.target.npz")
    c = np.cos(np.deg2rad(lat))[:, None] * np.ones(360)

    def rms(a, b):
        e = a - b
        k = np.isfinite(e)
        return float(np.sqrt((c[k] * e[k] ** 2).sum() / c[k].sum()))
    out = {"definition": __doc__, "n_rc3": len(R), "maps": {}, "budget": {}, "check": {}}
    for k in V:
        mem = {m: M[m][0][k] for m in CASE}
        em = np.mean(list(mem.values()), 0)
        hm = np.mean([mem[m] for m in HELD], 0)
        im = np.mean([mem[m] for m in ("0101", "0201")], 0)
        r = np.mean([x[0][k] for x in R], 0)
        loo = {m: rms(mem[m], np.mean([mem[q] for q in mem if q != m], 0)) for m in mem}
        out["maps"][k] = {"rc3_mean_vs_E3SM_mean": rms(r, em), "rc3_mean_vs_heldout_mean": rms(r, hm), "rc3_mean_vs_in_sample_mean": rms(r, im), "rc3_mean_vs_0101": rms(r, mem["0101"]),
                          "rc3_mean_vs_each": {m: rms(r, mem[m]) for m in mem}, "E3SM_member_vs_others": loo,
                          "E3SM_member_vs_others_mean": float(np.mean(list(loo.values())))}
        out["check"][f"rms 0101 here minus cached target, {k}"] = rms(mem["0101"], tm[k])
    for k in ("asr", "olr", "net_toa", "sfc_net", "precip"):
        e, r = np.array([M[m][1][k] for m in CASE]), np.array([x[1][k] for x in R])
        out["budget"][k] = {"rc3_mean": float(r.mean()), "rc3_sd": float(r.std(ddof=1)), "E3SM_mean": float(e.mean()), "E3SM_sd": float(e.std(ddof=1)),
                            "E3SM_min": float(e.min()), "E3SM_max": float(e.max()), "E3SM": {m: M[m][1][k] for m in CASE}}
        out["check"][f"0101 here minus cached target, {k}"] = M["0101"][1][k] - tb[k]
    print(json.dumps({a: out[a] for a in ("maps", "budget", "check")}, indent=1))
    json.dump(out, open(f"{EV}/diag/out/manuscript/e3sm_members_1979-2014.json", "w"), indent=1)


if __name__ == "__main__":
    main()
