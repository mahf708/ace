#!/usr/bin/env python3
"""Long historical runs (roll-<SYS>-m*, 1940-2064, one 0101 start) of the candidates against rc3, paired by member number
(same start and seed).  EXPLORATORY: rc3 is the release; written 12-19 before any candidate run had finished.

Per run and window (1979-2014, 2015-2063): monthly Nino3.4 SD (climatology and trend removed), share of 2-7-year power at 2-3
years (definition of ens25.py), trends of annual global T2m, land-free SST (K per decade), full-depth ocean heat uptake
(W m-2 of the Earth, as fig04_heat_uptake.py) and mean net TOA.  E3SM 0101 = the target of roll-rc3-m1.
Reading rule: a candidate differs from rc3 in a quantity if the paired 95% t interval excludes zero in BOTH windows; with
6 quantities and 6 systems about 2 of 36 single-window exceptions are expected by chance.  It says nothing about skill.
Known answer (--check): rc3 Nino3.4 against the hist-enso cache, rc3 heat uptake against fig04_heat_uptake.json.
    python -I eval/diag/roll_compare.py [--check] [SYS ...]     (compute node)  -> eval/results/roll-compare.{json,md}
"""
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import netCDF4 as nc
import numpy as np
from scipy.stats import t as tdist

N = os.path.abspath(f"{os.path.dirname(os.path.abspath(__file__))}/../..")
sys.path[:0] = [f"{N}/eval", f"{N}/eval/diag/manuscript"]
WINS = ((1979, 2014), (2015, 2063))
Q = {"nino34_sd": "Nino3.4 SD (K)", "share_2_3yr": "2-3 yr share", "t2m_trend": "T2m trend (K/decade)", "sst_trend": "SST trend (K/decade)",
     "ohu": "ocean heat uptake (W m-2)", "ntoa": "net TOA (W m-2)"}


def anom(x):
    x = x.reshape(-1, 12)
    x = (x - x.mean(0)).ravel()
    t = np.arange(len(x))
    return x - np.polyval(np.polyfit(t, x, 1), t)


def nino(run, src):
    with nc.Dataset(f"{N}/eval/runs/{run}/ocean/monthly_mean_{src}.nc") as o:
        t = nc.num2date(o["valid_time"][0, :], o["valid_time"].units, o["valid_time"].calendar)
        lat, lon = (np.asarray(o[v][:], float) for v in ("lat", "lon"))
        j, i = np.where(abs(lat) <= 5)[0], np.where((lon >= 190) & (lon <= 240))[0]
        x = np.ma.filled(o["sst"][0, :, j[0]:j[-1] + 1, i[0]:i[-1] + 1].astype(np.float32), np.nan)
    w = np.cos(np.deg2rad(lat[j]))[None, :, None] * np.isfinite(x)
    return np.array([(q.year, q.month) for q in t]), (np.nan_to_num(x) * w).sum((1, 2), dtype=float) / w.sum((1, 2), dtype=float)


def one(job):
    import fig04_heat_uptake as F
    run, src = job
    ym, n34 = nino(run, "target" if src == "target" else "predictions")
    ys, lev, _ = F.from_annual(run, src)
    d = f"{N}/eval/runs/{run}"
    with nc.Dataset(f"{d}/atmosphere/annual_diagnostics.nc") as a, nc.Dataset(f"{d}/ocean/annual_diagnostics.nc") as o:
        k = [str(s) for s in a["source"][:]].index(src)
        t2m, toa = (np.ma.filled(a[v][k, 0], np.nan).astype(float) for v in ("Tat2m", "net_energy_flux_toa_into_atmosphere"))
        sst = np.ma.filled(o["sst"][[str(s) for s in o["source"][:]].index(src), 0], np.nan).astype(float)
    r = {}
    for y0, y1 in WINS:
        m, y = (ym[:, 0] >= y0) & (ym[:, 0] <= y1), (ys >= y0) & (ys <= y1)
        assert m.sum() == 12 * (y1 - y0 + 1) and y.sum() == y1 - y0 + 1, (run, y0, m.sum(), y.sum())
        x = anom(n34[m])
        p = np.abs(np.fft.rfft(x * np.hanning(len(x))))[1:] ** 2
        per = 1 / np.fft.rfftfreq(len(x), 1 / 12)[1:]
        b = lambda lo, hi: p[(per >= lo) & (per < hi)].sum()  # noqa: E731
        r[f"{y0}-{y1}"] = dict(nino34_sd=float(x.std()), share_2_3yr=float(b(2, 3) / b(2, 7)), t2m_trend=float(np.polyfit(ys[y], t2m[y], 1)[0] * 10),
                               sst_trend=float(np.polyfit(ys[y], sst[y], 1)[0] * 10), ohu=float(F.ohu(ys, lev.sum(1), y0, y1)), ntoa=float(toa[y].mean()))
        assert np.isfinite(list(r[f"{y0}-{y1}"].values())).all(), run
    return run, src, r, (ym, n34), {w: float(F.ohu(ys, lev.sum(1), *w)) for w in F.WINS}


def check(out):
    import fig04_heat_uptake as F
    bad = 0
    for run, src, _, (ym, n34), o in out:
        p = f"{N}/eval/diag/cache/hist-enso/{run}.{'target' if src == 'target' else 'predictions'}.npz"
        z = np.load(p)
        s = (ym[:, 0] >= 1949) & (ym[:, 0] <= 2014)
        dn = abs(anom(n34[s]).std() / anom(np.asarray(z["nino34"], float)).std() - 1)
        c = f"{N}/eval/diag/cache/{run}{'.target' if src == 'target' else ''}.npz"
        do = np.nan
        if os.path.exists(c):
            ys, lev, _ = F.from_cache(c)
            do = max(abs(float(F.ohu(ys, lev.sum(1), *w)) - o[w]) for w in F.WINS)
        ok = dn < .01 and not do > .01
        bad += not ok
        print(f"check {run} {src}: Nino3.4 SD ratio off by {dn:.4f}, heat uptake off by {do:.4f} W m-2 at most  {'ok' if ok else 'FAIL'}")
    return bad


def main():
    a = [x for x in sys.argv[1:] if x != "--check"]
    sysn = ["rc3"] + [s for s in a if s != "rc3"]
    runs = {s: sorted((os.path.basename(p) for p in glob.glob(f"{N}/eval/runs/roll-{s}-m*") if os.path.exists(f"{p}/DONE")),
                      key=lambda r: int(r.rsplit("-m", 1)[1])) for s in sysn}
    jobs = [(r, "prediction") for s in sysn for r in runs[s]] + [("roll-rc3-m1", "target")]
    with ProcessPoolExecutor(12) as ex:
        out = list(ex.map(one, jobs))
    if "--check" in sys.argv:
        sys.exit(1 if check([o for o in out if o[0].startswith("roll-rc3-")]) else 0)
    R = {(o[0], o[1]): o[2] for o in out}
    res, L = {"e3sm_0101": R["roll-rc3-m1", "target"], "runs": {f"{k[0]}": v for k, v in R.items() if k[1] == "prediction"}, "paired": {}}, []
    L += ["# Long historical runs of the candidates against rc3 (1940-2064, paired by seed)", "", "Exploratory; rules in eval/diag/roll_compare.py.", ""]
    for w in [f"{a}-{b}" for a, b in WINS]:
        L += [f"## {w}", "", "| system | n | " + " | ".join(Q.values()) + " |", "|" + "---|" * (len(Q) + 2)]
        L.append("| E3SM 0101 | 1 | " + " | ".join(f"{res['e3sm_0101'][w][q]:.3f}" for q in Q) + " |")
        x = np.array([[R[r, "prediction"][w][q] for q in Q] for r in runs["rc3"]])
        L.append(f"| rc3 | {len(x)} | " + " | ".join(f"{m:.3f} (s.d. {s:.3f})" for m, s in zip(x.mean(0), x.std(0, ddof=1))) + " |")
        for s in sysn[1:]:
            if len(runs[s]) < 3:
                L.append(f"| {s} | {len(runs[s])} | " + " | ".join("too few runs" for _ in Q) + " |")
                continue
            d = np.array([[R[r, "prediction"][w][q] - R[r.replace(f"roll-{s}-", "roll-rc3-"), "prediction"][w][q] for q in Q] for r in runs[s]])
            h = tdist.ppf(.975, len(d) - 1) * d.std(0, ddof=1) / np.sqrt(len(d))
            res["paired"].setdefault(s, {})[w] = {q: [float(m), float(c), len(d)] for q, m, c in zip(Q, d.mean(0), h)}
            L.append(f"| {s} minus rc3 | {len(d)} | " + " | ".join(f"{'**' if abs(m) > c else ''}{m:+.3f} ± {c:.3f}{'**' if abs(m) > c else ''}" for m, c in zip(d.mean(0), h)) + " |")
        L.append("")
    both = [(s, q) for s, v in res["paired"].items() for q in Q if all(abs(v[w][q][0]) > v[w][q][1] for w in v) and len({np.sign(v[w][q][0]) for w in v}) == 1]
    L += ["Interval excludes zero with the same sign in both windows: " + ("; ".join(f"{s} {Q[q]}" for s, q in both) or "none") + "."]
    json.dump(res, open(f"{N}/eval/results/roll-compare.json", "w"), indent=1)
    open(f"{N}/eval/results/roll-compare.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
