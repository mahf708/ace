#!/usr/bin/env python3
"""rc3 suite: response of the atmosphere alone to uniform SST steps and to CO2 on top of them (EXPLORATORY).

Runs (eval/make_suite.py groups sst, sst0, amipco2, fxstep): suite-amip-<arm>-arc3-s{1..4}, same seeds and start per s,
so every number is a paired difference from suite-amip-p0-arc3 (same seed).
  damping(dT)  surface heat-flux change per K over the whole globe, co2.py p4k definition (years 2-5 annual means)
  local slope  between neighbouring SST steps, shows curvature without sharing the zero run
  CO2 arms     x2, x4 at fixed SST; p4x4 against p4 + x4 (do warming and CO2 add?)
  c313, c473   held CO2 inside the training range, no reference SST change
The -2 and -4 K arms have open water below freezing: 50S-50N sea values are given next to the global ones.

  python -I eval/suite_sst.py [--runs-dir eval/runs] [--out eval/results/suite-sst]
Only runs with DONE are used; the table states the number of seeds.
"""
import argparse
import json
import os
import sys

import netCDF4
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import co2 as C2  # noqa: E402

STEPS = {"m4": -4.0, "m2": -2.0, "m1": -1.0, "p0": 0.0, "p0p5": 0.5, "p1": 1.0, "p1p5": 1.5, "p2": 2.0, "p3": 3.0,
         "p4": 4.0, "p6": 6.0}
CO2 = ("x2", "x4", "c313", "c473", "p4x4")
FLUX = {"LHFLX": 1, "SHFLX": 1, "FLUS": 1, "FLDS": -1, "FSNS": -1}
SEEDS = (1, 2, 3, 4)


def sea50(run):
    """Open-sea 50S-50N means of the surface fluxes and T2m from the monthly maps, months 13-60 (years 2-5)."""
    g = C2.grid()
    w = g["w"] * ((1 - g["lf"]) >= 0.5) * (np.abs(g["lat"])[:, None] <= 50)
    out = {}
    with netCDF4.Dataset(f"{run}/monthly_mean_predictions.nc") as d:
        cnt = np.asarray(d["counts"][0], float)[12:60]
        for v in (*FLUX, "Tat2m"):
            x = np.asarray(d[v][0][12:60], float)
            out[v] = float(np.average((x * w).sum((1, 2)) / w.sum(), weights=cnt))
    return out


def sfc(s):
    return sum(k * s[v] for v, k in FLUX.items())


def toa(s):
    return s["FLUT"] + s["FSUTOA"]


def ms(v):
    v = np.asarray(v, float)
    return [float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan"), len(v)]


def f(m, n=3):
    return f"{m[0]:+.{n}f} ± {m[1]:.{n}f} ({m[2]})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default=f"{HERE}/runs")
    ap.add_argument("--out", default=f"{HERE}/results/suite-sst")
    a = ap.parse_args()
    st, se = {}, {}
    for arm in (*STEPS, *CO2):
        for s in SEEDS:
            r = f"{a.runs_dir}/suite-amip-{arm}-arc3-s{s}"
            if os.path.exists(f"{r}/DONE"):
                st[arm, s] = C2._p4k_stats(r, False)
                se[arm, s] = sea50(r)
                bad = [k for k, v in {**st[arm, s], **se[arm, s]}.items() if not np.isfinite(v)]
                if bad:
                    raise SystemExit(f"{r}: non-finite {bad}")
    have = {arm: [s for s in SEEDS if (arm, s) in st] for arm in (*STEPS, *CO2)}
    res = {"have": have, "steps": {}, "local": {}, "co2": {}}
    base = have["p0"]
    L = ["# rc3 atmosphere: uniform SST steps and CO2 at fixed SST", "",
         "Scorer eval/suite_sst.py. Paired with p0 by seed; mean ± standard error over seeds (number of seeds). "
         "Global means are years 2-5. E3SM +4 K: damping 1.934, TOA 1.853, land T2m 1.384 per K.", "",
         "| SST step (K) | damping, global (W m-2 K-1) | damping, sea 50S-50N | TOA, global | land T2m per K | sea T2m per K | precip (% per K) |",
         "|---|---|---|---|---|---|---|"]
    for arm, dk in STEPS.items():
        ss = [s for s in have[arm] if s in base]
        if not dk or not ss:
            continue
        q = {k: [] for k in ("damping", "sea50", "toa", "t2m_land", "t2m_ocn", "pr_pct_per_K")}
        for s in ss:
            r = C2._p4k_response(st[arm, s], st["p0", s], dk)
            for k in ("damping", "toa", "t2m_land", "t2m_ocn", "pr_pct_per_K"):
                q[k].append(r[k])
            q["sea50"].append((sfc(se[arm, s]) - sfc(se["p0", s])) / dk)
        q = {k: ms(v) for k, v in q.items()}
        res["steps"][arm] = {"dT": dk, **q}
        L.append(f"| {dk:+g} | " + " | ".join(f(q[k], 2) for k in ("damping", "sea50", "toa", "t2m_land", "t2m_ocn", "pr_pct_per_K")) + " |")
    L += ["", "## Slope between neighbouring steps", "", "| from → to (K) | damping, global | damping, sea 50S-50N | TOA, global |", "|---|---|---|---|"]
    arms = [x for x in STEPS if have[x]]
    for lo, hi in zip(arms[:-1], arms[1:]):
        ss = [s for s in have[lo] if s in have[hi]]
        if not ss:
            continue
        dk = STEPS[hi] - STEPS[lo]
        q = {"damping": ms([(sfc(st[hi, s]) - sfc(st[lo, s])) / dk for s in ss]),
             "sea50": ms([(sfc(se[hi, s]) - sfc(se[lo, s])) / dk for s in ss]),
             "toa": ms([(toa(st[hi, s]) - toa(st[lo, s])) / dk for s in ss])}
        res["local"][f"{lo}>{hi}"] = q
        L.append(f"| {STEPS[lo]:+g} → {STEPS[hi]:+g} | " + " | ".join(f(q[k], 2) for k in q) + " |")
    L += ["", "## CO2 at fixed SST", "", "Net downward TOA change (W m-2), positive = warming. Same years and seeds.", "",
          "| arm | minus | net TOA | surface (into the sea surface) | land T2m (K) |", "|---|---|---|---|---|"]

    def pair(x, y):
        ss = [s for s in have[x] if s in have[y]]
        if not ss:
            return None
        return {"ntoa": ms([toa(st[y, s]) - toa(st[x, s]) for s in ss]), "sfc": ms([sfc(st[y, s]) - sfc(st[x, s]) for s in ss]),
                "land": ms([st[x, s]["t2m_land"] - st[y, s]["t2m_land"] for s in ss])}

    for x, y in (("x2", "p0"), ("x4", "p0"), ("p4x4", "p4"), ("p4x4", "p0"), ("p4", "p0"), ("c473", "c313")):
        p = pair(x, y)
        if p:
            res["co2"][f"{x}-{y}"] = p
            L.append(f"| {x} | {y} | " + " | ".join(f(p[k], 2) for k in ("ntoa", "sfc", "land")) + " |")
    ss = [s for s in SEEDS if all((k, s) in st for k in ("p4x4", "p4", "x4", "p0"))]
    if ss:
        x = ms([-(toa(st["p4x4", s]) - toa(st["p4", s]) - toa(st["x4", s]) + toa(st["p0", s])) for s in ss])
        res["co2"]["interaction_ntoa"] = x
        L += ["", f"Interaction, (p4x4 - p4) - (x4 - p0), net TOA: {f(x, 2)} W m-2. Zero means warming and CO2 add."]
    L += ["", "Runs used: " + ", ".join(f"{k} {len(v)}/4" for k, v in have.items())]
    with open(a.out + ".json", "w") as fh:
        json.dump(res, fh, indent=1)
    with open(a.out + ".md", "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
