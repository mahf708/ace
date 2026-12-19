#!/usr/bin/env python3
"""rc3 suite: SST steps and CO2 on the preindustrial SST (groups pisst, erfx; EXPLORATORY).

Runs suite-pisst-{m4,p1,p2,p4,p4x4}-arc3-s1,2 and suite-erf-{x1p65,x3}-arc3-s1,2, paired by seed with co2-erf-arc3-x1.
Damping as eval/suite_sst.py (co2.py p4k definition, years 2-5, also years 2-10); forcing as co2.py erf (years 2-10).
Known answer, checked first: the forcing of the stored rungs x0p5..x4 must equal eval/results/co2-arc3.md.
  PYTHONPATH=$R python eval/suite_pi.py
"""
import json
import os
import re
import sys
from multiprocessing import Pool

import netCDF4
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import co2 as C2  # noqa: E402
import suite_sst as S  # noqa: E402

OUT = f"{HERE}/results/suite-pi"
PPM = 284.317
STEPS = {"m4": -4.0, "x1": 0.0, "p1": 1.0, "p2": 2.0, "p4": 4.0}
KX = {"x0p5": .5, "x1": 1.0, "x1p25": 1.25, "x1p5": 1.5, "x1p65": 1.65, "x2": 2.0, "x3": 3.0, "x4": 4.0}


def path(k, s):
    if k in ("m4", "p1", "p2", "p4", "p4x4"):
        return f"{HERE}/runs/suite-pisst-{k}-arc3-s{s}"
    return f"{HERE}/runs/{'suite' if k in ('x1p65', 'x3') else 'co2'}-erf-{k if k in ('x1p65', 'x3') else 'arc3-' + k}{'-arc3' if k in ('x1p65', 'x3') else ''}-s{s}"


def load(a):
    k, s = a
    r = path(k, s)
    if not os.path.exists(f"{r}/DONE"):
        raise SystemExit(f"{r} is not done")
    st = C2._p4k_stats(r, False)
    with netCDF4.Dataset(f"{r}/annual_diagnostics.nc") as d:
        ip = [str(x) for x in d["source"][:]].index("prediction")
        n = d["FLUT"].shape[2]
        late = {v: float(np.asarray(d[v][ip, 0, 1:10], float).mean()) for v in (*S.FLUX, "FLUT", "FSUTOA")}
    se = C2._erf_series(r, False)
    if n < 10 or not all(np.isfinite(v) for v in (*st.values(), *late.values())) or not np.isfinite(se["ntoa"][:10]).all():
        raise SystemExit(f"{r}: {n} years or non-finite values")
    return a, (st, late, se)


def main():
    ks = [*STEPS, "p4x4", *[k for k in KX if k != "x1"]]
    with Pool(26) as p:
        D = dict(p.map(load, [(k, s) for k in ks for s in (1, 2)], chunksize=1))
    sd = (1, 2)
    erf = lambda x, y: {k: S.ms([C2._erf_diff(D[x, s][2], D[y, s][2], 1)[k] for s in sd]) for k in ("ntoa", "t2m_land", "marine", "t2m", "flut", "fsutoa")}  # noqa: E731
    old = open(f"{HERE}/results/co2-arc3.md").read()
    for k in ("x0p5", "x1p25", "x1p5", "x2", "x4"):
        w = float(re.search(rf"\| erf \| {k} ERF[^|]*\| ([+-][\d.]+) ", old).group(1))
        g = erf(k, "x1")["ntoa"][0]
        print(f"known answer {k}: {g:+.3f}, stored {w:+.2f}")
        if abs(g - w) > 0.0051:
            raise SystemExit("known answer FAILED")
    J = {"damping": {}, "local": {}, "co2": {}}
    L = ["# rc3 atmosphere on the preindustrial SST: SST steps and CO2", "",
         "Scorer eval/suite_pi.py. Paired by seed with co2-erf-arc3-x1 (piControl SST and ice); mean ± standard error (seeds). Sea ice held.", "",
         "| SST step (K) | damping (W m-2 K-1), years 2-5 | years 2-10 | TOA, years 2-10 | land T2m per K | precip (% per K) |", "|---|---|---|---|---|---|"]
    tv = lambda x, y, dk: S.ms([(S.sfc(D[x, s][1]) - S.sfc(D[y, s][1])) / dk for s in sd])  # noqa: E731
    ta = lambda x, y, dk: S.ms([(S.toa(D[x, s][1]) - S.toa(D[y, s][1])) / dk for s in sd])  # noqa: E731
    for k, dk in STEPS.items():
        if dk:
            r = [C2._p4k_response(D[k, s][0], D["x1", s][0], dk) for s in sd]
            q = {"y2_5": S.ms([x["damping"] for x in r]), "y2_10": tv(k, "x1", dk), "toa": ta(k, "x1", dk),
                 "land": S.ms([x["t2m_land"] for x in r]), "pr": S.ms([x["pr_pct_per_K"] for x in r])}
            J["damping"][k] = q
            L.append(f"| {dk:+g} | " + " | ".join(S.f(v, 2) for v in q.values()) + " |")
    L += ["", "| from → to (K) | damping, years 2-10 | TOA |", "|---|---|---|"]
    a = list(STEPS)
    for lo, hi in zip(a[:-1], a[1:]):
        dk = STEPS[hi] - STEPS[lo]
        q = J["local"][f"{lo}>{hi}"] = {"damping": tv(hi, lo, dk), "toa": ta(hi, lo, dk)}
        L.append(f"| {STEPS[lo]:+g} → {STEPS[hi]:+g} | {S.f(q['damping'], 2)} | {S.f(q['toa'], 2)} |")
    L += ["", "| CO2 | ppm | forcing at fixed SST (W m-2) | per 100 ppm | per doubling | land T2m (K) |", "|---|---|---|---|---|---|"]
    for k, x in KX.items():
        if k != "x1":
            q = J["co2"][k] = erf(k, "x1")
            m = q["ntoa"][0]
            L.append(f"| x{x:g} | {x * PPM:.0f} | {S.f(q['ntoa'], 2)} | {m / (x - 1) / PPM * 100:.2f} | {m / np.log2(x):.2f} | {S.f(q['t2m_land'], 2)} |")
    w = J["co2"]["p4x4-p4"] = erf("p4x4", "p4")
    it = J["interaction_ntoa"] = S.ms([C2._erf_diff(D["p4x4", s][2], D["p4", s][2], 1)["ntoa"] - C2._erf_diff(D["x4", s][2], D["x1", s][2], 1)["ntoa"] for s in sd])
    L += ["", f"4xCO2 on the +4 K sea surface: {S.f(w['ntoa'], 2)} W m-2, land T2m {S.f(w['t2m_land'], 2)} K. Minus the forcing on the unwarmed sea: {S.f(it, 2)} W m-2 (0 = warming and CO2 add)."]
    with open(OUT + ".json", "w") as fh:
        json.dump(J, fh, indent=1)
    with open(OUT + ".md", "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
