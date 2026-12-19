#!/usr/bin/env python3
"""Coupled rc3 with the ocean heat correction changed (eval/make_corr.py; reading rules: notes/CORRECTION.md).

2x CO2: years 1-35, anomalies from a linear fit to the own control, Gregory fit of the member mean (eval/suite_cpl.py). The shipped arm is the
first 35 years of the paper's runs. History: 1979-2014 linear trends and full-depth ocean heat uptake, four members per arm.
    python -I eval/corr.py                 -> eval/results/corr.{md,json}; arms without finished runs are left out
    python -I eval/corr.py --known-answer  shipped arm against a suite-cpl.json of first halves: corr.py --known-answer FILE"""
import json
import os
import sys

import numpy as np

H = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, H)
import suite_cpl as S  # noqa: E402

S.HALVES = "a"  # the paper's runs: first piece only, as long as the runs compared with it
R, OUT = f"{H}/runs", f"{H}/results/corr"
ARMS = ("e250", "e1000", "off")


def ms(v):
    v = np.asarray(v, float)
    return [float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan"), len(v)]


def f(x, n=2):
    return f"{x[0]:+.{n}f} ± {x[1]:.{n}f}"


def abrupt(arm):
    out = {}
    for m, ctl in S.CTL70.items():
        e, c = (f"{R}/suite-x2-rc3-m{m}", f"{R}/{ctl}") if arm == "e250" else (f"{R}/corr-x2-{arm}-rc3-m{m}", f"{R}/corr-ctl-{arm}-rc3-m{m}")
        e, c = S.load(e), S.load(c)
        if e is None or c is None:
            continue
        assert e["year"][0] == c["year"][0], (arm, m)
        n = min(len(e["year"]), len(c["year"]))
        a = {v: S.detr(e[v], c[v][:len(e[v])]) for v in ("t2m", "ntoa", "sst", "ohc")}
        a["n"], a["ctl_toa"], a["ctl_ohu"] = n, float(c["ntoa"][:n].mean()), S.uptake(c["ohc"], 0, n)
        out[m] = a
    return out


def hist(arm):
    out = {}
    for m in (1, 2, 3, 4):
        d = S.load(f"{R}/corr-hist-{arm}-rc3-m{m}")
        if d is None:
            continue
        k = (d["year"] >= 1979) & (d["year"] <= 2014)
        assert k.sum() == 36, (arm, m, d["year"][[0, -1]])
        t = np.arange(36)
        out[m] = {**{v: 10 * float(np.polyfit(t, d[v][k], 1)[0]) for v in ("t2m", "sst")}, "ohu": S.uptake(d["ohc"][k], 0, 36), "toa": float(d["ntoa"][k].mean())}
    return out


def main():
    res, L = {"x2": {}, "hist": {}}, ["# Coupled rc3 with the ocean heat correction changed", "", "Scorer eval/corr.py, rules notes/CORRECTION.md. Shipped setting: e250.", "",
        "## 2x CO2", "", "| arm | members | years | intercept (W m-2) | slope (W m-2 K-1) | sensitivity (K) | T2m, last 15 yr (K) | SST (K) | net TOA (W m-2) | ocean heat uptake | control: net TOA / uptake |",
        "|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm in ARMS:
        a = abrupt(arm)
        if not a:
            continue
        n = min(len(x["t2m"]) for x in a.values())
        g = S.gregory(S.mean(a, "t2m"), S.mean(a, "ntoa"), 2.0)
        one = [S.gregory(x["t2m"][:n], x["ntoa"][:n], 2.0)["ECS"] for x in a.values()]
        w = {v: float(S.mean(a, v)[n - 15:n].mean()) for v in ("t2m", "sst", "ntoa")}
        w["ohu"] = float(np.mean([S.uptake(x["ohc"], n - 15, n) for x in a.values()]))
        res["x2"][arm] = {**g, "members": len(a), "ECS_members": one, **w, "ctl_toa": float(np.mean([x["ctl_toa"] for x in a.values()])), "ctl_ohu": float(np.mean([x["ctl_ohu"] for x in a.values()]))}
        q = res["x2"][arm]
        L.append(f"| {arm} | {len(a)} | {n} | {g['F']:.2f} | {g['lambda']:+.2f} | {g['ECS']:.2f} ({min(one):.2f}-{max(one):.2f}) | {w['t2m']:.2f} | {w['sst']:.2f} | {w['ntoa']:+.2f} | "
                 f"{w['ohu']:+.2f} | {q['ctl_toa']:+.2f} / {q['ctl_ohu']:+.2f} |")
    L += ["", "## 1979-2014", "", "| arm | members | T2m trend (K per decade) | SST trend | ocean heat uptake (W m-2) | net TOA (W m-2) |", "|---|---|---|---|---|---|"]
    HI = {arm: hist(arm) for arm in ARMS}
    for arm, h in HI.items():
        if h:
            q = res["hist"][arm] = {v: ms([x[v] for x in h.values()]) for v in ("t2m", "sst", "ohu", "toa")}
            L.append(f"| {arm} | {len(h)} | {f(q['t2m'], 3)} | {f(q['sst'], 3)} | {f(q['ohu'])} | {f(q['toa'])} |")
    for arm in ARMS[1:]:
        if HI["e250"] and HI[arm]:
            q = res["hist"][f"{arm} - e250"] = {}
            for v in ("t2m", "sst", "ohu", "toa"):  # same start and seed, but unrelated weather after a few months: unpaired error
                a, b = res["hist"][arm][v], res["hist"]["e250"][v]
                q[v] = [a[0] - b[0], float(np.hypot(a[1], b[1])), min(a[2], b[2])]
            L.append(f"| {arm} - e250 | {q['t2m'][2]} | {f(q['t2m'], 3)} | {f(q['sst'], 3)} | {f(q['ohu'])} | {f(q['toa'])} |")
    print("\n".join(L))
    if "--known-answer" in sys.argv:
        s = json.load(open(sys.argv[sys.argv.index("--known-answer") + 1]))["series"]["rc3"]["x2"]["mean"]
        k = S.gregory(np.array(s["t2m"]), np.array(s["ntoa"]), 2.0)
        for v in ("F", "lambda", "ECS"):
            print(f"known answer {v}: {res['x2']['e250'][v]:.3f} against {k[v]:.3f}", "PASS" if abs(res["x2"]["e250"][v] - k[v]) < 0.005 else "FAIL")
        return
    with open(OUT + ".md", "w") as fh:
        fh.write("\n".join(L) + "\n")
    with open(OUT + ".json", "w") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
