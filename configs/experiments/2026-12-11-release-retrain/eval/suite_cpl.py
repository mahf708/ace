#!/usr/bin/env python3
"""rc3 suite, coupled CO2 runs: forcing, feedback, warming and ocean heat uptake against E3SM (EXPLORATORY).

Anomaly of a year = run - linear fit of its own control over the same years (old campaign's definition,
O/scripts/idealized_co2/analyze.py). Controls have the same start and seed. Members are averaged before a fit
(one point per year); the ± on a fit is the OLS standard error inflated for lag-1 autocorrelation, and the spread
over single-member fits is given next to it.
  Gregory  OLS of net TOA on T2m. F per doubling = intercept / log2(ratio), ECS = -intercept / slope / log2(ratio)
  TCR      1 %/yr: mean warming of years 61-80 (140-yr runs, as E3SM); 70-yr runs: last 20 years x ln2 / ln(ratio there)
E3SM: abrupt-4xCO2 and 1pctCO2 (0101_bcdt15m) against piControl years 101-250, global monthly series.
The published E3SM numbers follow from subtracting the control YEAR BY YEAR (F2x 3.15, lambda -0.81, ECS 3.89). The linear
fit gives 3.01, -0.76, 3.95 from the same data: the control's noise enters T2m and TOA together and steepens the slope.
So the known answer is tested year by year; emulator and E3SM are compared with the linear fit, and both are tabulated.

  python -I eval/suite_cpl.py --known-answer      E3SM only; must give the published ECS 3.90, F2x 3.15, TCR 2.33
  python -I eval/suite_cpl.py [--out eval/results/suite-cpl]
"""
import argparse
import glob
import json
import os
import sys

import netCDF4
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import metrics as M  # noqa: E402

REF = f"{HERE}/ref/e3sm-co2"
PI = "/global/cfs/cdirs/e3smdata/simulations/v3.LR.piControl/post/atm/glb/ts/monthly/10yr"
SUB = "post/atm/glb/ts/monthly/10yr"
PUB = {"ECS": 3.90, "F2x": 3.15, "lambda": -0.81, "TCR": 2.33}
DAYS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], float)
CTL70 = {5: "pi-rc3-m5", 6: "pi-rc3-m6", 7: "suite-ctl-rc3-m7", 8: "suite-ctl-rc3-m8"}
CTL140 = {m: f"suite-ctl140-rc3-m{m}" for m in (11, 12, 13, 14)}
RATIO = {"x0p5": 0.5, "x1p65": 1.65, "x2": 2.0, "x4": 4.0, "x4140": 4.0, "x2p2140": 2.2}
EXPS = {**{e: CTL70 for e in ("x0p5", "x1p65", "x2", "x4", "pct1")},
        **{e: CTL140 for e in ("x2p2140", "x4140", "pct1140", "lin140")}}


def infl(r):
    r = r - r.mean()
    r1 = min(max((r[1:] * r[:-1]).sum() / (r * r).sum(), 0.0), 0.95)
    return float(np.sqrt((1 + r1) / (1 - r1)))


def ols(x, y):
    A = np.vstack([x, np.ones_like(x)]).T
    b, a = np.linalg.lstsq(A, y, rcond=None)[0]
    r = y - b * x - a
    cov = (r ** 2).sum() / (len(x) - 2) * np.linalg.inv(A.T @ A)
    return float(b), float(a), float(np.sqrt(cov[0, 0])) * infl(r), float(np.sqrt(cov[1, 1])) * infl(r)


def gregory(dT, dN, ratio):
    b, a, sb, sa = ols(dT, dN)
    k = np.log2(ratio)
    return {"F": a, "F_se": sa, "F2x": a / k, "lambda": b, "lambda_se": sb, "ECS": -a / b / k if b < 0 else float("nan"),
            "n": len(dT)}


def ratio_1pct(i):
    return 1.01 ** (np.asarray(i, float) + 0.5)


def paired(e, c):
    n = min(len(e), len(c))
    return e[:n] - c[:n]


def detr(e, c):
    """e - linear fit of c; both are whole records from the same first year; cut to the shorter one."""
    n = min(len(e), len(c))
    t = np.arange(n)
    return e[:n] - np.polyval(np.polyfit(t, c[:n], 1), t)


# ------------------------------------------------------------------------------------------- E3SM
def glb(d, v, y0, y1):
    """Annual means (365-day weights) of a zppy global series; first index of a region dimension is the globe."""
    x, seen = [], []
    for f in sorted(glob.glob(f"{d}/{v}_*.nc")):
        a, b = (int(s[:4]) for s in os.path.basename(f)[len(v) + 1:-3].split("_"))
        if b < y0 or a > y1:
            continue
        with netCDF4.Dataset(f) as nc:
            q = np.ma.filled(nc[v][:], np.nan).astype(float)
        q = q.reshape(len(q), -1)[:, 0]
        if len(q) != 12 * (b - a + 1):
            raise SystemExit(f"{f}: {len(q)} months for years {a}-{b}")
        for i, y in enumerate(range(a, b + 1)):
            if y0 <= y <= y1:
                seen.append(y)
                x.append((q[12 * i:12 * i + 12] * DAYS).sum() / DAYS.sum())
    if seen != list(range(y0, y1 + 1)):
        raise SystemExit(f"{d} {v}: years {seen[:1]}..{seen[-1:]}, {len(seen)} of {y1 - y0 + 1}")
    return np.array(x)


def e3sm(n=150, sub=detr):
    def ser(d, y0):
        sw, lw = glb(d, "FSNTOA", y0, y0 + n - 1), -glb(d, "FLUT", y0, y0 + n - 1)
        return {"t2m": glb(d, "TREFHT", y0, y0 + n - 1), "ntoa": sw + lw, "sw": sw, "lw": lw}

    c = ser(PI, 101)
    out = {}
    for k, d in (("x4", "x4-atm"), ("pct1", "1pct-atm")):
        e = ser(f"{REF}/{d}/{SUB}", 1)
        out[k] = {v: sub(e[v], c[v]) for v in e}
    return out


# ------------------------------------------------------------------------------------------- emulator
HALVES = None  # --first-halves: "a"; --pieces: e.g. "abc"


def pieces(run):
    """Directories of the pieces a run is cut into, from its configs (eval/make_suite_split.py)."""
    name = os.path.basename(run)
    q = "".join(h for h in "abcd" if (HALVES is None or h in HALVES) and os.path.exists(f"{HERE}/configs/{name}-seg{h}.yaml"))
    return [f"{run}/segment_{h}" for h in q]


def longwave(run):
    """Annual global longwave at the TOA, positive into the atmosphere."""
    import xarray as xr

    x = []
    for s in (pieces(run) if os.path.isdir(f"{run}/segment_a") else [run]):
        with xr.open_dataset(f"{s}/atmosphere/annual_diagnostics.nc") as a:
            a = a.sel(source="prediction") if "source" in a.dims else a
            x.append(-a["FLUT"].isel(sample=0).values.astype(float))
    return np.concatenate(x)


def load_split(run):
    """segment_a (evaluator) + segment_b (forcing-only inference, no target): annual means joined; the cut is on 1 January."""
    import xarray as xr

    seg = pieces(run)
    if not all(M.run_done(s) for s in seg):
        return None
    area, x = M._level_areas(seg[0]), {k: [] for k in ("year", "t2m", "ntoa", "sst", "ohc")}
    for s in seg:
        with xr.open_dataset(f"{s}/ocean/annual_diagnostics.nc") as o, xr.open_dataset(f"{s}/atmosphere/annual_diagnostics.nc") as a:
            o, a = (d.sel(source="prediction") if "source" in d.dims else d for d in (o, a))
            assert (o["year"].values == a["year"].values).all(), s
            x["year"].append(o["year"].values.astype(int))
            for k, d, v in (("t2m", a, "Tat2m"), ("ntoa", a, "net_energy_flux_toa_into_atmosphere"), ("sst", o, "sst")):
                x[k].append(d[v].isel(sample=0).values.astype(float))
            x["ohc"].append(sum(o[f"temperatureCoarsened_{k}"].isel(sample=0).values.astype(float) * area[k] * M.DZ[k] for k in range(19)) * M.RHO_CP)
    x = {k: np.concatenate(v) for k, v in x.items()}
    if not (np.diff(x["year"]) == 1).all():
        raise SystemExit(f"{run}: years not contiguous across the cut: {x['year']}")
    return {**x, "nino": float("nan")}


def load(run):
    if os.path.isdir(f"{run}/segment_a"):
        return load_split(run)
    z = M.reduce_run(run)
    if z is None or not int(z["annual"]):
        return None
    return {"year": z["year"], "t2m": z["t2m_p"][0], "ntoa": z["ntoa_p"][0], "sst": z["sst_p"][0], "ohc": z["ohc_p"][0],
            "nino": M._nino_stats(z["nino_p"][0])[0] if "nino_p" in z else float("nan")}


def anoms(runs, exp):
    out = {}
    for m, c in EXPS[exp].items():
        e, k = load(f"{runs}/suite-{exp}-rc3-m{m}"), load(f"{runs}/{c}")
        if e is None or k is None:
            continue
        e["lw"], k["lw"] = longwave(f"{runs}/suite-{exp}-rc3-m{m}"), longwave(f"{runs}/{c}")
        if len(e["lw"]) != len(e["t2m"]) or len(k["lw"]) != len(k["t2m"]):
            raise SystemExit(f"{exp} m{m}: longwave and T2m have different years")
        if e["year"][0] != k["year"][0]:
            raise SystemExit(f"{exp} m{m}: starts {e['year'][0]}, control {k['year'][0]}")
        out[m] = {v: detr(e[v], k[v]) for v in ("t2m", "ntoa", "sst", "ohc", "lw")}
        out[m].update(t2m_yy=paired(e["t2m"], k["t2m"]), ntoa_yy=paired(e["ntoa"], k["ntoa"]))
        out[m]["sw"] = out[m]["ntoa"] - out[m]["lw"]  # net shortwave, as E3SM's FSNTOA
        out[m].update(nino=e["nino"], nino_ctl=k["nino"])
        if not all(np.isfinite(out[m][v]).all() for v in ("t2m", "ntoa", "sst", "ohc")):
            raise SystemExit(f"{exp} m{m}: non-finite annual means")
    return out


def mean(an, v):
    n = min(len(a[v]) for a in an.values())
    return np.mean([a[v][:n] for a in an.values()], axis=0)


def uptake(ohc, i, j):
    return float(np.polyfit(np.arange(j - i), ohc[i:j], 1)[0] / M.SEC_YR / M.A_EARTH)


def greg_row(name, dT, dN, ratio, singles=()):
    g = gregory(dT, dN, ratio)
    s = [gregory(a, b, ratio) for a, b in singles]
    rng = (lambda k: f" [{min(x[k] for x in s):.2f}, {max(x[k] for x in s):.2f}]") if len(s) > 1 else (lambda k: "")
    return {**g, "singles": s}, (f"| {name} | {len(s) or 1} | {g['n']} | {g['F']:+.2f} ± {g['F_se']:.2f}{rng('F')} | {g['F2x']:.2f} | "
                                f"{g['lambda']:+.2f} ± {g['lambda_se']:.2f}{rng('lambda')} | {g['ECS']:.2f}{rng('ECS')} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--known-answer", action="store_true")
    ap.add_argument("--runs-dir", default=f"{HERE}/runs")
    ap.add_argument("--out", default=f"{HERE}/results/suite-cpl")
    ap.add_argument("--first-halves", action="store_true", help="years 1-35 only, to test the figure; not a result")
    ap.add_argument("--pieces", help="score the runs cut into pieces from these only, e.g. abc = years 1-105; needs its own --out")
    a = ap.parse_args()
    global HALVES
    if a.first_halves:
        HALVES = "a"
        assert "results" not in a.out, "--first-halves needs its own --out"
    elif a.pieces:
        assert "abcd".startswith(a.pieces) and os.path.basename(a.out) != "suite-cpl", "--pieces: a, ab, abc; with its own --out"
        HALVES = a.pieces
    E, Y = e3sm(), e3sm(sub=paired)
    g = gregory(Y["x4"]["t2m"], Y["x4"]["ntoa"], 4.0)
    tcr = float(Y["pct1"]["t2m"][60:80].mean())
    print(f"E3SM from files: ECS {g['ECS']:.2f} (published {PUB['ECS']}), F2x {g['F2x']:.2f} ({PUB['F2x']}), "
          f"lambda {g['lambda']:.2f} ({PUB['lambda']}), TCR {tcr:.2f} ({PUB['TCR']})")
    ok = abs(g["ECS"] - PUB["ECS"]) < 0.1 and abs(g["F2x"] - PUB["F2x"]) < 0.1 and abs(tcr - PUB["TCR"]) < 0.1
    print("known answer:", "PASS" if ok else "FAIL")
    if a.known_answer:
        return 0 if ok else 1
    res = {"e3sm": {"gregory150": g, "TCR": tcr, "known_answer_ok": ok}, "runs": {}}
    L = ["# rc3 coupled CO2 runs", "", "Scorer eval/suite_cpl.py. Range in brackets = single members.", "",
         "## Gregory fits", "", "| run | members | years | forcing (W m-2) | per doubling | feedback (W m-2 K-1) | ECS (K) |",
         "|---|---|---|---|---|---|---|"]
    AN = {e: anoms(a.runs_dir, e) for e in EXPS}
    for e, r in RATIO.items():
        an = AN[e]
        if not an:
            continue
        n = len(mean(an, "t2m"))
        for w in sorted({n, min(n, 70)}):
            o, line = greg_row(f"{e}, years 1-{w}", mean(an, "t2m")[:w], mean(an, "ntoa")[:w], r,
                               [(x["t2m"][:w], x["ntoa"][:w]) for x in an.values()])
            res["runs"][f"gregory {e} {w}"] = o
            L.append(line)
        o, line = greg_row(f"{e}, years 1-{n}, control year by year", mean(an, "t2m_yy"), mean(an, "ntoa_yy"), r,
                           [(x["t2m_yy"], x["ntoa_yy"]) for x in an.values()])
        res["runs"][f"gregory {e} {n} year by year"] = o
        L.append(line)
    for w in (70, 140, 150):
        L.append(greg_row(f"E3SM x4, years 1-{w}", E["x4"]["t2m"][:w], E["x4"]["ntoa"][:w], 4.0)[1])
        L.append(greg_row(f"E3SM x4, years 1-{w}, control year by year", Y["x4"]["t2m"][:w], Y["x4"]["ntoa"][:w], 4.0)[1])
    L += ["", "## Warming, TOA imbalance and ocean heat uptake", "",
          "| run | members | window (years) | T2m (K) | SST (K) | net TOA (W m-2) | ocean heat uptake (W m-2 of Earth) | TCR estimate (K) | Nino3.4 SD, run / control |",
          "|---|---|---|---|---|---|---|---|---|"]
    for e, an in AN.items():
        if not an:
            continue
        n = len(mean(an, "t2m"))
        for i, j in ([(60, 80)] if n >= 80 else []) + [(n - 20, n)]:
            v = {k: np.array([x[k][i:j].mean() for x in an.values()]) for k in ("t2m", "sst", "ntoa")}
            v["ohu"] = np.array([uptake(x["ohc"], i, j) for x in an.values()])
            t = None
            if e.startswith("pct1"):
                t = v["t2m"] if (i, j) == (60, 80) else v["t2m"] * np.log(2) / np.log(ratio_1pct((i + j - 1) / 2))
            s = lambda x: f"{x.mean():+.2f} [{x.min():+.2f}, {x.max():+.2f}]"  # noqa: E731
            res["runs"][f"window {e} {i + 1}-{j}"] = {k: x.tolist() for k, x in v.items()} | {"TCR": None if t is None else t.tolist()}
            nn = np.mean([[x["nino"], x["nino_ctl"]] for x in an.values()], axis=0)
            L.append(f"| {e} | {len(an)} | {i + 1}-{j} | {s(v['t2m'])} | {s(v['sst'])} | {s(v['ntoa'])} | {s(v['ohu'])} | "
                     f"{'' if t is None else s(t)} | {nn[0]:.2f} / {nn[1]:.2f} |")
    for k in ("x4", "pct1"):
        for i, j in ((50, 70), (60, 80), (120, 140)):
            L.append(f"| E3SM {k} | 1 | {i + 1}-{j} | {E[k]['t2m'][i:j].mean():+.2f} |  | {E[k]['ntoa'][i:j].mean():+.2f} |  | "
                     f"{f'{E[k]['t2m'][i:j].mean():.2f}' if k == 'pct1' and i == 60 else ''} |  |")
    # annual anomalies (linear control fit) for figures: member means, and each member's T2m and net TOA
    res["series"] = {"e3sm": {k: {v: x.tolist() for v, x in E[k].items()} for k in E},
                     "rc3": {e: {"mean": {v: mean(an, v).tolist() for v in ("t2m", "ntoa", "sst", "sw", "lw")},
                                 "members": {str(m): {v: x[v].tolist() for v in ("t2m", "ntoa")} for m, x in an.items()}}
                             for e, an in AN.items() if an}}
    with open(a.out + ".json", "w") as fh:
        json.dump(res, fh, indent=1)
    with open(a.out + ".md", "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
