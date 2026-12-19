#!/usr/bin/env python3
"""Scores of eval/make_inrange.py (questions and reading rules: notes/INRANGE.md). Paired by seed, mean and standard error over seeds.

    python -I eval/inrange.py [--known-answer]      CPU node (reads E3SM 0101 six-hourly files for the reference; cached)
Means over model years 2-10 (inr) and 2-5 (pat), months weighted by their number of days. Land: land fraction >= 0.5; sea: open ocean 50S-50N.
net = -(FLUT + FSUTOA) change (insolation is the same in every arm of a set), positive into the atmosphere. Surface damping: upward surface heat flux
per K of global-mean open-sea SST change. --known-answer: suite-amip-p4 minus p0 must give the values of results/suite-sst.json."""
import json
import os
import sys
from multiprocessing import Pool

import netCDF4
import numpy as np

H = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, H)
import co2 as C2  # noqa: E402

SRC, K = "/pscratch/sd/m/mahf708/e3sm-members/v3.LR.historical_0101.aigo/run", "v3.LR.historical_0101.aigo"
CACHE, OUT = f"{H}/ref/inrange/e3sm0101.json", f"{H}/results/inrange"
FLUX = {"LHFLX": 1, "SHFLX": 1, "FLUS": 1, "FLDS": -1, "FSNS": -1}
V = ("Tat2m", "FLUT", "FSUTOA", "surface_precipitation_rate", *FLUX)
DAYS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], float)


def regions(lat, lf, w):
    sea = lf < 0.5
    return {"glob": w, "land": w * ~sea, "sea": w * sea * (np.abs(lat)[:, None] <= 50)}


def red(x, r):
    return {k: float((x * m).sum() / m.sum()) for k, m in r.items()}


def run(a):
    name, last = a
    p = f"{H}/runs/{name}"
    if not os.path.exists(f"{p}/DONE"):
        return None
    g = C2.grid()
    r = regions(np.asarray(g["lat"]), np.asarray(g["lf"]), np.asarray(g["w"]) * np.ones_like(g["lf"]))
    with netCDF4.Dataset(f"{p}/monthly_mean_predictions.nc") as d:
        c = np.asarray(d["counts"][0], float)[12:12 * last]
        o = {v: red(np.average(np.asarray(d[v][0][12:12 * last], float), axis=0, weights=c), r) for v in V}
    assert len(c) == 12 * (last - 1) and all(np.isfinite(x) for q in o.values() for x in q.values()), name
    o["net"] = {k: -o["FLUT"][k] - o["FSUTOA"][k] for k in r}
    o["sfc"] = {k: sum(s * o[v][k] for v, s in FLUX.items()) for k in r}
    return o


def e3sm_month(a):
    y, m = a
    with netCDF4.Dataset(f"{SRC}/{K}.eam.h0.{y}-{m:02d}.nc") as d:
        lat, lf = np.asarray(d["lat"][:], float), np.asarray(d["LANDFRAC"][0], float)
        r = regions(lat, lf, np.cos(np.deg2rad(lat))[:, None] * np.ones_like(lf))
        o = {v: red(np.asarray(d[v][:], float).mean(0), r) for v in ("Tat2m", "FLUT", "FSUTOA", "SOLIN")}
    o["net"] = {k: o["SOLIN"][k] - o["FLUT"][k] - o["FSUTOA"][k] for k in r}
    return o


def e3sm():
    """0101: years 2-10 of both decades, and the s.d. of the change between pairs of 9-year means (from detrended annual means)."""
    if os.path.exists(CACHE):
        return json.load(open(CACHE))
    ys = [y for a in (1951, 2031) for y in range(a, a + 9)]
    with Pool(32) as p:
        q = p.map(e3sm_month, [(y, m) for y in ys for m in range(1, 13)])
    ann = {v: {k: [float(np.average([q[12 * i + m][v][k] for m in range(12)], weights=DAYS)) for i in range(18)] for k in ("glob", "land", "sea")} for v in ("Tat2m", "net")}
    t = np.arange(9.0)
    res = {}
    for v, e in ann.items():
        for k, x in e.items():
            a, b = np.array(x[:9]), np.array(x[9:])
            s = np.sqrt(sum(((z - np.polyval(np.polyfit(t, z, 1), t)) ** 2).sum() for z in (a, b)) / 14)
            res[f"{v}_{k}"] = [float(b.mean() - a.mean()), float(s * np.sqrt(2 / 9))]
    json.dump(res, open(CACHE, "w"), indent=1)
    return res


def ms(v):
    v = np.asarray(v, float)
    return [float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan"), len(v)]


def main():
    known = "--known-answer" in sys.argv
    inr, pat = ("base", "all", "co2", "sstice", "sst", "uni"), ("p0", "m4", "p4", "tr4", "ex4", "cap4", "hot4", "cap4m4")
    jobs = [(f"inr-{a}-arc3-s{s}", 10) for a in inr for s in range(1, 5)] + [(f"{'suite-amip' if a in ('p0', 'm4', 'p4') else 'pat'}-{a}-arc3-s{s}", 5) for a in pat for s in range(1, 5)]
    with Pool(16) as p:
        Q = dict(zip([j[0] for j in jobs], p.map(run, jobs)))
    name = lambda a, s: f"suite-amip-{a}-arc3-s{s}" if a in ("p0", "m4", "p4") else f"{'pat' if a in pat else 'inr'}-{a}-arc3-s{s}"  # noqa: E731

    def diff(terms, v, k):  # terms: {arm: sign}
        ss = [s for s in range(1, 5) if all(Q[name(a, s)] for a in terms)]
        return ms([sum(g * Q[name(a, s)][v][k] for a, g in terms.items()) for s in ss]) if ss else None

    f = lambda x, n=2: "-" if x is None else f"{x[0]:+.{n}f} ± {x[1]:.{n}f}"  # noqa: E731
    with open(f"{H}/ref/inrange/info.json") as fh:
        info = json.load(fh)
    P = json.load(open(f"{H}/ref/inrange/pattern_dsst.json"))
    P |= {"hot4": 4 - P["cap4"], "cap4m4": P["cap4"]}  # cap4m4 is compared with m4
    res, L = {"info": info, "inr": {}, "pat": {}}, ["# CO2, SST and sea ice changed separately (rc3 atmosphere alone)", "", "Scorer eval/inrange.py, rules notes/INRANGE.md.", "",
        "| change | seeds | net TOA (W m-2) | global T2m (K) | land T2m (K) | sea T2m 50S-50N (K) | into the surface (W m-2) |", "|---|---|---|---|---|---|---|"]
    T = {a: {a: 1, "base": -1} for a in inr[1:]}
    T["interaction: all - co2 - sstice"] = {"all": 1, "co2": -1, "sstice": -1, "base": 1}
    T["ice: sstice - sst"] = {"sstice": 1, "sst": -1}
    cols = (("net", "glob"), ("Tat2m", "glob"), ("Tat2m", "land"), ("Tat2m", "sea"), ("sfc", "glob"))
    for lab, t in T.items():
        q = {f"{v}_{k}": diff(t, v, k) for v, k in cols}
        if q["net_glob"] is None:
            continue
        q["sfc_glob"][0] *= -1
        res["inr"][lab] = q
        L.append(f"| {lab} | {q['net_glob'][2]} | " + " | ".join(f(q[f"{v}_{k}"]) for v, k in cols) + " |")
    E = res["e3sm0101"] = e3sm()
    L += [f"| E3SM 0101, 2031-39 minus 1951-59 (± from year-to-year variability) | 1 | {f(E['net_glob'])} | {f(E['Tat2m_glob'])} | {f(E['Tat2m_land'])} | {f(E['Tat2m_sea'])} | |", "",
          "| +4 K pattern | seeds | mean SST change (K) | surface damping (W m-2 K-1) | net TOA per K of SST | global T2m per K of SST | net TOA per K of air |", "|---|---|---|---|---|---|---|"]
    for a in pat[2:]:
        s, n, t = (diff({a: 1, "m4" if a == "cap4m4" else "p0": -1}, v, "glob") for v in ("sfc", "net", "Tat2m"))
        if s is None:
            continue
        dk = P[a]
        q = {"dsst": dk, "damping": [s[0] / dk, s[1] / dk], "toa": [-n[0] / dk, n[1] / dk], "t2m": [t[0] / dk, t[1] / dk], "per_air": -n[0] / t[0], "n": s[2]}
        res["pat"][a] = q
        L.append(f"| {a} | {s[2]} | {dk:.2f} | {f(q['damping'])} | {f(q['toa'])} | {f(q['t2m'])} | {q['per_air']:.2f} |")
    print("\n".join(L))
    if known:
        r = json.load(open(f"{H}/results/suite-sst.json"))["steps"]["p4"]
        q = res["pat"]["p4"]
        for lab, x, y in (("damping", q["damping"][0], r["damping"][0]), ("toa", q["toa"][0], r["toa"][0])):
            print(f"known answer {lab}: {x:.3f} against {y:.3f}", "PASS" if abs(x - y) < 0.02 else "FAIL")
        return
    with open(OUT + ".md", "w") as fh:
        fh.write("\n".join(L) + "\n")
    with open(OUT + ".json", "w") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    if "--dsst" in sys.argv:  # area-mean open-sea SST change of each pattern over 1991-94, from the files the runs read
        import make_inrange as I
        out = {"p4": 4.0}
        with netCDF4.Dataset(f"{I.SRC}/{I.OCN}.1990-01.remapped.nc") as d:
            w = np.cos(np.deg2rad(np.asarray(d["lat"][:], float)))[None, :, None]
        for arm in I.PAT[:3]:
            n = t = 0.0
            for y in range(1991, 1995):
                for m in (1, 4, 7, 10):
                    with netCDF4.Dataset(f"{I.SRC}/{I.OCN}.{y}-{m:02d}.remapped.nc") as a, netCDF4.Dataset(f"{I.OUT}/{arm}/{I.OCN}.{y}-{m:02d}.remapped.nc") as b, \
                            netCDF4.Dataset(f"{I.SRC}/{I.ICE}.{y}-{m:02d}.remapped.nc") as i:
                        x = np.ma.filled(b["sst"][:].astype(float), np.nan) - np.ma.filled(a["sst"][:].astype(float), np.nan)
                        q = np.where(np.isfinite(x), 1 - np.clip(np.ma.filled(i["iceAreaTotal"][:].astype(float), 0), 0, 1), 0) * w
                    n, t = n + (np.nan_to_num(x) * q).sum(), t + q.sum()
            out[arm] = float(n / t)
        with open(f"{I.OUT}/pattern_dsst.json", "w") as fh:
            json.dump(out, fh, indent=1)
        print(out)
    else:
        main()
