#!/usr/bin/env python3
"""Scores of eval/make_vert.py (questions and reading rules: notes/VERTICAL.md) -> eval/results/vert.{json,md}.

    python -I eval/vert.py            CPU node      python -I eval/vert.py --self-test
Means over years 2-5, months weighted by their length, minus the x1 run of the same seed; mean over 2 seeds. Layer 0 is the top. Land: land fraction
>= 0.5; sea: open ocean 50S-50N; trop: ocean 20S-20N. net = -(FLUT + FSUTOA), positive into the atmosphere.
Check first: months 1-60 of every 5-year run must equal the stored run it copies. Timing: day on which the 5-day running mean of the 30-day runs (mean of 4
seeds, minus x1) first reaches 50 and 90% of the January change of years 2-5."""
import json
import os
import sys
from multiprocessing import Pool

import netCDF4
import numpy as np

H = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, H)
import co2 as C2  # noqa: E402
from make_vert import SRC  # noqa: E402

LAY = [f"{v}_{k}" for v in ("T", "STW") for k in range(8)]
V = ["Tat2m", "FLUT", "FSUTOA", *LAY]
ARMS = [a for a in SRC if a != "x1"]


def regions():
    g = C2.grid()
    lat, lf = np.asarray(g["lat"], float), np.asarray(g["lf"], float)
    w = np.asarray(g["w"]) * np.ones_like(lf)
    sea, al = lf < 0.5, np.abs(lat)[:, None]
    return {"glob": w, "land": w * ~sea, "sea": w * sea * (al <= 50), "trop": w * sea * (al <= 20)}


def red(x, r):  # (time, lat, lon) -> region: series
    return {k: np.einsum("tij,ij->t", x, m) / m.sum() for k, m in r.items()}


def add_net(o):
    o["net"] = {k: -o["FLUT"][k] - o["FSUTOA"][k] for k in o["FLUT"]}
    return o


def slow(a):
    arm, s = a
    p = f"{H}/runs/vert-{arm}-arc3-s{s}"
    if not os.path.exists(p + "/DONE"):
        raise SystemExit(f"{p} is not DONE")
    r, worst, o = regions(), 0.0, {}
    with netCDF4.Dataset(p + "/monthly_mean_predictions.nc") as d, netCDF4.Dataset(f"{H}/runs/{SRC[arm]}-s{s}/monthly_mean_predictions.nc") as q:
        c = np.asarray(d["counts"][0], float)
        for v in V:
            x = np.asarray(d[v][0][:60], float)
            if v in ("Tat2m", "FLUT", "FSUTOA"):
                worst = max(worst, float(np.abs(x - np.asarray(q[v][0][:60], float)).max()))
            e = red(x, r)
            o[v] = {k: [float(np.average(y[12:60], weights=c[12:60])), float(y[12:60:12].mean())] for k, y in e.items()}
    for k in r:
        assert np.isfinite(o["T_3"][k]).all(), (arm, s, k)
    o["net"] = {k: [-o["FLUT"][k][i] - o["FSUTOA"][k][i] for i in (0, 1)] for k in r}
    return arm, s, o, worst


def fast(a):
    arm, s = a
    r, p = regions(), f"{H}/runs/vertf-{arm}-arc3-s{s}"
    if not os.path.exists(p + "/DONE"):
        raise SystemExit(f"{p} is not DONE")
    with netCDF4.Dataset(p + "/autoregressive_predictions.nc") as d:
        o = {v: red(np.asarray(d[v][0], float), r) for v in V}
    return arm, s, add_net(o)


def reach(y, end, share, per_day=4, win=20):
    """First day on which the running mean of y reaches share of end; None if it does not."""
    z = np.convolve(y, np.ones(win) / win, "valid") / end
    i = np.flatnonzero(z >= share)
    return round(float((i[0] + win / 2) / per_day), 1) if len(i) else None


def self_test():
    t = (np.arange(120) + 1) / 4
    y = 2 * (1 - np.exp(-t / 5))
    a, b = reach(y, 2.0, 0.5), reach(y, 2.0, 0.9)
    assert abs(a - 5 * np.log(2)) < 1.0 and abs(b - 5 * np.log(10)) < 1.0, (a, b)
    assert reach(-y, -2.0, 0.5) == a and reach(0.3 * y, 2.0, 0.5) is None
    print("self-test PASS: 50% on day", a, "(exact 3.5), 90% on day", b, "(exact 11.5)")


if __name__ == "__main__":
    self_test()
    if "--self-test" in sys.argv:
        sys.exit()
    with Pool(32) as p:
        S = p.map_async(slow, [(a, s) for a in SRC for s in (1, 2)], chunksize=1)
        F = p.map_async(fast, [(a, s) for a in ("x1", "x2", "x4", "p4") for s in (1, 2, 3, 4)], chunksize=1)
        S, F = S.get(), F.get()
    worst = max(x[3] for x in S)
    print("largest difference from the stored runs, months 1-60:", worst)
    if worst > 1e-3:
        raise SystemExit("the runs do not reproduce the stored ones: nothing written")
    sl, fa = {(a, s): o for a, s, o, _ in S}, {(a, s): o for a, s, o in F}
    R = {"worst_difference": worst, "change": {}, "timing": {}}
    for a in ARMS:
        R["change"][a] = {v: {k: [sl[a, s][v][k][0] - sl["x1", s][v][k][0] for s in (1, 2)] for k in ("glob", "land", "sea", "trop")} for v in [*V, "net"]}
    base = {v: {k: float(np.mean([sl["x1", s][v][k][0] for s in (1, 2)])) for k in ("glob", "land", "sea", "trop")} for v in V}
    R["control"] = base
    for a in ("x2", "x4", "p4"):
        R["timing"][a] = {}
        for v, k in [("Tat2m", "sea"), ("Tat2m", "land"), ("net", "glob"), ("FLUT", "glob"), ("FSUTOA", "glob"), *[(f"T_{i}", "glob") for i in range(8)]]:
            y = np.mean([fa[a, s][v][k] - fa["x1", s][v][k] for s in (1, 2, 3, 4)], 0)
            end = float(np.mean([sl[a, s][v][k][1] - sl["x1", s][v][k][1] for s in (1, 2)]))
            R["timing"][a][f"{v} {k}"] = {"january": end, "day50": reach(y, end, .5), "day90": reach(y, end, .9), "first_day": float(y[:4].mean()), "days26_30": float(y[-20:].mean())}
    m = lambda a, v, k: float(np.mean(R["change"][a][v][k]))  # noqa: E731
    L = ["# Vertical structure of the CO2 and SST responses, atmosphere alone", "", "Scorer eval/vert.py, rules notes/VERTICAL.md. Change from the control, years 2-5, mean of 2 seeds. Layer 0 is the top.",
         f"Months 1-60 equal the stored runs (largest difference {worst:.1g}).", ""]
    for k, lab in (("sea", "open ocean 50S-50N"), ("trop", "ocean 20S-20N"), ("land", "land")):
        L += [f"## Temperature (K), {lab}", "", "| run | " + " | ".join(f"layer {i}" for i in range(8)) + " | 2 m |", "|---" * 10 + "|"]
        L += [f"| {a} | " + " | ".join(f"{m(a, f'T_{i}', k):+.2f}" for i in range(8)) + f" | {m(a, 'Tat2m', k):+.2f} |" for a in ARMS] + [""]
    L += ["## Total water, change in % of the control, open ocean 50S-50N", "", "| run | " + " | ".join(f"layer {i}" for i in range(8)) + " |", "|---" * 9 + "|"]
    L += [f"| {a} | " + " | ".join(f"{100 * m(a, f'STW_{i}', 'sea') / base[f'STW_{i}']['sea']:+.0f}" for i in range(8)) + " |" for a in ARMS]
    L += ["", "## TOA, global (W m-2, downward)", "", "| run | net | shortwave | longwave |", "|---|---|---|---|"]
    L += [f"| {a} | {m(a, 'net', 'glob'):+.2f} | {-m(a, 'FSUTOA', 'glob'):+.2f} | {-m(a, 'FLUT', 'glob'):+.2f} |" for a in ARMS]
    for a in ("x2", "x4", "p4"):
        L += ["", f"## Timing, {a}", "", "| quantity | first day | days 26-30 | January, years 2-5 | day of 50% | day of 90% |", "|---|---|---|---|---|---|"]
        L += [f"| {q} | {t['first_day']:+.2f} | {t['days26_30']:+.2f} | {t['january']:+.2f} | {t['day50'] or '> 30'} | {t['day90'] or '> 30'} |" for q, t in R["timing"][a].items()]
    json.dump(R, open(f"{H}/results/vert.json", "w"), indent=1)
    open(f"{H}/results/vert.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))
