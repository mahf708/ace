#!/usr/bin/env python3
"""rc3 suite, coupled runs from the 1950 start inside the training CO2 range (EXPLORATORY). Every arm is paired with
suite-co2held1950-rc3-m<k> (CO2 constant at 312.82 ppm) of the same member k = same start and seed; ± = standard error over members.

  histctl  CO2 as historical + SSP2-4.5: minus held = the warming the emulator attributes to the CO2 input
  step473  CO2 constant at 473 ppm: minus held = in-range step
  rev      CO2 up 312.82 to 473 ppm in 57 yr and back. Year y on the way up has the CO2 of year 4013 - y on the way down.
           Difference (down - up) at equal CO2 = path dependence; E3SM has no such run.
  n0, n05  held with ocean noise 0 / 0.5 (held has 1): Nino3.4 SD and year-to-year SD of global T2m
Other forcing of the historical run (sea ice and SST are predicted; sunlight is prescribed) is the same in all arms.

  python -I eval/suite_hist.py --self-test
  python -I eval/suite_hist.py [--runs-dir D] [--out eval/results/suite-hist]
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

ARMS = {"histctl": "suite-histctl-rc3-m{}", "step473": "suite-co2step473-rc3-m{}", "rev": "suite-co2rev-rc3-m{}",
        "n0": "suite-co2held1950-n0-rc3-m{}", "n05": "suite-co2held1950-n05-rc3-m{}"}
HELD = "suite-co2held1950-rc3-m{}"
KEYS = ("t2m", "sst", "ntoa", "ohc")
MIRROR = 4013
WIN = (("393 ppm (middle of the ramp)", 1974, 1983), ("460-473 ppm (around the peak)", 2002, 2006), ("313-341 ppm (start and end)", 1951, 1960))


def ms(x):
    x = np.asarray(x, float)
    return [float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan"), len(x)]


def fmt(v, u=1.0, d=2):
    return f"{v[0] * u:+.{d}f}" + (f" ± {v[1] * u:.{d}f}" if np.isfinite(v[1]) else "") + f" ({v[2]})"


def diff(a, h):
    """Arm minus held, year by year, over the years both have."""
    y = np.intersect1d(a["year"], h["year"])
    ia, ih = np.searchsorted(a["year"], y), np.searchsorted(h["year"], y)
    return {"year": y, **{k: a[k][ia] - h[k][ih] for k in KEYS}}


def window(d, k, y0, y1):
    m = (d["year"] >= y0) & (d["year"] <= y1)
    if m.sum() != y1 - y0 + 1:
        raise SystemExit(f"years {y0}-{y1} incomplete: {m.sum()}")
    return float(d[k][m].mean())


def path(d, k, y0, y1):
    """down minus up at equal CO2, for the up-years y0..y1"""
    return window(d, k, MIRROR - y1, MIRROR - y0) - window(d, k, y0, y1)


def lag(ds):
    """Years from the CO2 peak (start of 2007) to the maximum of member-mean T2m, 11-yr running mean."""
    t = np.mean([d["t2m"] for d in ds], 0)
    s = np.convolve(t, np.ones(11) / 11, "valid")
    return float(ds[0]["year"][5 + int(np.argmax(s))] + 0.5 - 2007)


def self_test():
    y = np.arange(1950, 2064)
    c = 1 - np.abs((y + 0.5 - 2007) / 57)
    assert abs(c[y == 1974] - c[y == MIRROR - 1974]).max() < 1e-12 and abs(c[y == 2006] - c[y == 2007]).max() < 1e-12
    rng = np.random.default_rng(0)

    def arm(tau, noise, base):
        x, t = 0.0, []
        for q in c:
            x = q if tau == 0 else x + (q - x) / tau
            t.append(x)
        return {"year": y, **{k: base + np.array(t) + noise * rng.normal(size=y.size) for k in KEYS}}

    held = {"year": y, **{k: np.full(y.size, 5.0) for k in KEYS}}
    a, b = diff(arm(0, 0, 5.0), held), diff(arm(20, 0, 5.0), held)
    for _, y0, y1 in WIN:
        assert abs(path(a, "t2m", y0, y1)) < 1e-12
    assert lag([a]) in (-0.5, 0.5), lag([a])
    v = path(b, "t2m", 1974, 1983)
    i = (y >= 1974) & (y <= 1983)
    e = b["t2m"][::-1][i].mean() - b["t2m"][i].mean()
    assert abs(v - e) < 1e-12 and v > 0.2 and lag([b]) > 5, (v, e, lag([b]))
    n = ms([path(diff(arm(0, 0.1, 5.0), held), "t2m", 1974, 1983) for _ in range(400)])
    assert abs(n[0]) < 4 * n[1] and abs(n[1] * 20 - 0.1 * np.sqrt(0.2)) < 0.005, n
    short = {k: (v[:50] if k != "year" else v[:50]) for k, v in held.items()}
    assert len(diff(arm(0, 0, 5.0), short)["year"]) == 50
    print(f"self-test ok: no lag gives 0; a 20-yr lag gives {v:+.3f} at mid-ramp and a peak {lag([b]):.1f} yr late")


def nino34(dirs):
    """Monthly Nino3.4 SST, 5-month centred mean, from the monthly maps of a run or of its consecutive pieces (a month cut
    between two pieces is joined by its sample counts)."""
    import netCDF4
    s, c = {}, {}
    for d in dirs:
        with netCDF4.Dataset(f"{d}/ocean/monthly_mean_predictions.nc") as f:
            la, lo = np.asarray(f["lat"][:]), np.asarray(f["lon"][:])
            i, j = np.flatnonzero(np.abs(la) <= 5), np.flatnonzero((lo >= 190) & (lo <= 240))
            x = np.ma.filled(f["sst"][0, :, i[0]:i[-1] + 1, j[0]:j[-1] + 1].astype(float), np.nan)
            w = np.cos(np.deg2rad(la[i]))[None, :, None] * np.isfinite(x)
            m = np.nansum(x * w, (1, 2)) / w.sum((1, 2))
            for t, n, v in zip(netCDF4.num2date(f["valid_time"][0], f["valid_time"].units, f["valid_time"].calendar), np.asarray(f["counts"][0]), m):
                k = 12 * t.year + t.month - 1
                if n > 0:
                    s[k], c[k] = s.get(k, 0) + n * v, c.get(k, 0) + n
    k = np.array(sorted(s))
    assert (np.diff(k) == 1).all(), dirs
    x = np.array([s[q] / c[q] for q in k])
    y = np.full(len(x), np.nan)
    y[2:-2] = np.convolve(x, np.ones(5) / 5, "valid")
    return y[(-k[0]) % 12:]  # from a January


def load_pieces(run, M):
    """A run cut into segment_a, b, c (eval/make_suite_split.py --hist)."""
    import suite_cpl as C
    seg = [f"{run}/segment_{q}" for q in "abc"]
    if not all(M.run_done(q) for q in seg):
        return None
    C.HALVES = "abc"
    x = C.load_split(run)
    return {**{k: x[k] for k in ("year", *KEYS)}, "nino": float(M._nino_stats(nino34(seg))[0])}


def load(run, M):
    if os.path.isdir(f"{run}/segment_a"):
        return load_pieces(run, M)
    z = M.reduce_run(run)
    if z is None:
        return None
    if not int(z["annual"]):
        raise SystemExit(f"{run}: no annual series")
    r = {"year": z["year"], **{k: z[f"{k}_p"][0] for k in KEYS}, "nino": float(M._nino_stats(z["nino_p"][0])[0])}
    if not all(np.isfinite(r[k]).all() for k in KEYS) or (np.diff(r["year"]) != 1).any():
        raise SystemExit(f"{run}: non-finite or missing years")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--runs-dir", default=f"{HERE}/runs")
    ap.add_argument("--out", default=f"{HERE}/results/suite-hist")
    a = ap.parse_args()
    self_test()
    if a.self_test:
        return
    import metrics as M
    held = {k: load(f"{a.runs_dir}/{HELD.format(k)}", M) for k in range(1, 7)}
    runs = {n: {k: load(f"{a.runs_dir}/{p.format(k)}", M) for k in range(1, 7)} for n, p in ARMS.items()}
    runs = {n: {k: r for k, r in v.items() if r is not None and held[k] is not None} for n, v in runs.items()}
    D = {n: {k: diff(r, held[k]) for k, r in v.items()} for n, v in runs.items()}
    res, L = {}, ["# rc3 coupled runs from 1950 inside the training CO2 range", "", "Scorer eval/suite_hist.py. All values are minus the run with CO2 held at "
                  "312.82 ppm, same member and seed; mean ± standard error (members).", ""]
    uz = 1e-21  # J to ZJ
    L += ["| arm | years | T2m (K) | SST (K) | net TOA (W m-2) | ocean heat (ZJ) |", "|---|---|---|---|---|---|"]
    for n in ("histctl", "step473", "rev"):
        if not D[n]:
            continue
        y = np.intersect1d(*(lambda q: (q[0], q[-1]))([d["year"] for d in D[n].values()]))
        for y0 in (int(y[0]) + 1, int(y[len(y) // 2]) - 10, int(y[-1]) - 19):
            v = {k: ms([window(d, k, y0, y0 + 19) for d in D[n].values()]) for k in KEYS}
            res[f"{n} {y0}-{y0 + 19}"] = v
            L.append(f"| {n} | {y0}-{y0 + 19} | {fmt(v['t2m'])} | {fmt(v['sst'])} | {fmt(v['ntoa'])} | {fmt(v['ohc'], uz, 0)} |")
    if D["rev"]:
        ds = list(D["rev"].values())
        L += ["", "## CO2 up and down: way down minus way up at equal CO2", "", "| CO2 | T2m (K) | SST (K) | net TOA (W m-2) | ocean heat (ZJ) |", "|---|---|---|---|---|"]
        for nm, y0, y1 in WIN:
            v = {k: ms([path(d, k, y0, y1) for d in ds]) for k in KEYS}
            res[f"path {nm}"] = v
            L.append(f"| {nm} | {fmt(v['t2m'])} | {fmt(v['sst'])} | {fmt(v['ntoa'])} | {fmt(v['ohc'], uz, 0)} |")
        res["peak_lag_years"] = lag(ds)
        L += ["", f"Warmest 11-year mean: {res['peak_lag_years']:+.1f} years after the CO2 peak."]
    L += ["", "## Variability", "", "| arm | members | Nino3.4 SD (K), arm / held | year-to-year SD of global T2m (K), arm / held |", "|---|---|---|---|"]

    def ysd(r):
        return float(np.diff(r["t2m"]).std() / np.sqrt(2))

    for n, v in runs.items():
        if v:
            q = np.mean([[r["nino"], held[k]["nino"], ysd(r), ysd(held[k])] for k, r in v.items()], 0)
            res[f"variability {n}"] = q.tolist()
            L.append(f"| {n} | {len(v)} | {q[0]:.2f} / {q[1]:.2f} | {q[2]:.3f} / {q[3]:.3f} |")
    with open(a.out + ".json", "w") as fh:
        json.dump(res, fh, indent=1)
    with open(a.out + ".md", "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
