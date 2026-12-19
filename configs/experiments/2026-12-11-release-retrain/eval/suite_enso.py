#!/usr/bin/env python3
"""rc3 suite: atmosphere response to E3SM's El Nino SST pattern at +-1 and +-2 K in Nino3.4 (EXPLORATORY).

Prescribed: suite-amip-enso{m2,m1,p1,p2}-arc3-s{1..4} minus suite-amip-p0-arc3 of the same seed, years 2-5, per K of Nino3.4.
Reference: monthly anomalies (climatology and linear trend removed) regressed at lag 0 on Nino3.4 TS in 70-yr piControl runs:
E3SM itself (monthly_mean_target) and the coupled rc3 (monthly_mean_predictions, pi-rc3-m5, m6).
The two are not the same quantity: in a coupled run the atmosphere also drives the SST, which lowers the apparent damping, and
the SST outside the tropical Pacific moves too. Compare E3SM-coupled with rc3-coupled; use the prescribed runs for linearity.
  damping  upward heat flux (LH + SH + LWup - LWdown - SWnet) averaged over the box, W m-2 per K
  wind     TAUX over Nino4 (5S-5N, 160E-150W), 1e-2 N m-2 per K, in the files' own sign (checked: mean trades are printed)
  rain     mm/day per K
  python -I eval/suite_enso.py [--out eval/results/suite-enso]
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

AMP = {"ensom2": -2.0, "ensom1": -1.0, "ensop1": 1.0, "ensop2": 2.0}
FLUX = {"LHFLX": 1, "SHFLX": 1, "FLUS": 1, "FLDS": -1, "FSNS": -1}
VARS = (*FLUX, "TAUX", "surface_precipitation_rate", "TS", "Tat2m")
BOX = {"n34": (190, 240), "n4": (160, 210), "n3": (210, 270)}
ROWS = (("damp_n34", "damping, Nino3.4"), ("damp_n3", "damping, Nino3"), ("lh_n34", "of which latent"), ("sw_n34", "of which shortwave"),
        ("lw_n34", "of which longwave"), ("taux_n4", "wind stress, Nino4"), ("rain_n34", "rain, Nino3.4"), ("rain_n4", "rain, Nino4"),
        ("t2m_glob", "global T2m"))


def series(path):
    """Monthly box means -> dict of (months,) arrays, with derived quantities."""
    with netCDF4.Dataset(path) as d:
        lat, lon = np.asarray(d["lat"][:]), np.asarray(d["lon"][:])
        w = np.cos(np.deg2rad(lat))[:, None] * np.ones(len(lon))
        m = {b: w * ((np.abs(lat)[:, None] <= 5) & (lon >= a) & (lon <= e)) for b, (a, e) in BOX.items()}
        m["glob"] = w
        r = {}
        for v in VARS:
            x = np.asarray(d[v][0], float)
            for b, q in m.items():
                r[v, b] = (x * q).sum((1, 2)) / q.sum()
    o = {f"damp_{b}": sum(s * r[v, b] for v, s in FLUX.items()) for b in ("n34", "n3")}
    o.update(lh_n34=r["LHFLX", "n34"], sw_n34=-r["FSNS", "n34"], lw_n34=r["FLUS", "n34"] - r["FLDS", "n34"],
             taux_n4=100 * r["TAUX", "n4"], rain_n34=86400 * r["surface_precipitation_rate", "n34"],
             rain_n4=86400 * r["surface_precipitation_rate", "n4"], t2m_glob=r["Tat2m", "glob"], idx=r["TS", "n34"])
    for k, x in o.items():
        if not np.isfinite(x).all():
            raise SystemExit(f"{path}: non-finite {k}")
    return o


def regress(path):
    o = series(path)
    n = len(o["idx"]) // 12 * 12

    def an(x):
        x = x[:n].reshape(-1, 12)
        x = (x - x.mean(0)).ravel()
        t = np.arange(n)
        return x - np.polyval(np.polyfit(t, x, 1), t)

    i = an(o["idx"])
    G = np.stack([np.maximum(i, 0), np.minimum(i, 0), np.ones(n)], 1)  # separate slopes for warm and cold months

    def two(y, keep):
        q = np.linalg.lstsq(G[keep], y[keep], rcond=None)[0]
        return np.array([q[0], q[1], q[0] - q[1]])

    e = 12 * 10  # 10-year blocks for the standard error
    out = {}
    for k, _ in ROWS:
        y = an(o[k])
        b = float((i * y).sum() / (i * i).sum())
        jk, j2 = [], []
        for s in range(0, n - n % e, e):
            keep = np.ones(n, bool)
            keep[s:s + e] = False
            jk.append((i[keep] * y[keep]).sum() / (i[keep] ** 2).sum())
            j2.append(two(y, keep))
        jk = np.array(jk)
        out[k] = [b, float(np.sqrt((len(jk) - 1) / len(jk) * ((jk - jk.mean()) ** 2).sum()))]
        j2 = np.array(j2)
        out[k + "_warm_cold_diff"] = [two(y, np.ones(n, bool)).tolist(), np.sqrt((len(j2) - 1) / len(j2) * ((j2 - j2.mean(0)) ** 2).sum(0)).tolist()]
    out["nino_sd"] = float(i.std())
    out["taux_mean"] = float(o["taux_n4"].mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default=f"{HERE}/runs")
    ap.add_argument("--out", default=f"{HERE}/results/suite-enso")
    a = ap.parse_args()
    per = {}
    for arm, amp in AMP.items():
        for s in (1, 2, 3, 4):
            x, c = (f"{a.runs_dir}/suite-amip-{q}-arc3-s{s}" for q in (arm, "p0"))
            if not (C2.done(x) and C2.done(c)):
                continue
            x, c = (series(f"{r}/monthly_mean_predictions.nc") for r in (x, c))
            d = (x["idx"][12:60] - c["idx"][12:60]).mean()
            if abs(d - amp) > 0.02:
                raise SystemExit(f"{arm} s{s}: Nino3.4 TS changed by {d:.3f} K, not {amp}")
            per.setdefault(arm, {})[s] = {k: float((x[k][12:60] - c[k][12:60]).mean() / amp) for k, _ in ROWS}
    ref = {"E3SM piControl (coupled)": regress(f"{a.runs_dir}/pi-rc3-m5/atmosphere/monthly_mean_target.nc")}
    for m in (5, 6):
        ref[f"rc3 piControl m{m} (coupled)"] = regress(f"{a.runs_dir}/pi-rc3-m{m}/atmosphere/monthly_mean_predictions.nc")
    L = ["# Response to El Nino and La Nina SST", "", "Scorer eval/suite_enso.py. All values per K of Nino3.4; prescribed = mean ± standard error over "
         "seeds, coupled = regression ± 10-year-block jackknife. Damping and its parts in W m-2, wind stress in 1e-2 N m-2, rain in mm/day.", "",
         "| quantity per K | " + " | ".join([f"prescribed {AMP[k]:+g} K ({len(v)})" for k, v in per.items()] + list(ref)) + " |",
         "|---|" + "---|" * (len(per) + len(ref))]
    for k, nm in ROWS:
        c = []
        for v in per.values():
            y = np.array([q[k] for q in v.values()])
            c.append(f"{y.mean():+.2f} ± {y.std(ddof=1) / np.sqrt(len(y)):.2f}" if len(y) > 1 else f"{y.mean():+.2f}")
        L.append(f"| {nm} | " + " | ".join(c + [f"{r[k][0]:+.2f} ± {r[k][1]:.2f}" for r in ref.values()]) + " |")
    L += ["", "## Warm and cold months of the coupled runs", "", "Slopes fitted separately to months above and below normal Nino3.4 (one fit, joined at zero).", "",
          "| quantity per K | " + " | ".join(f"{k}: cold / warm / warm - cold" for k in ref) + " |", "|---|" + "---|" * len(ref)]
    for k, nm in ROWS:
        c = []
        for r in ref.values():
            (w, q, d), (sw, sq, sd) = r[k + "_warm_cold_diff"]
            c.append(f"{q:+.2f} ± {sq:.2f} / {w:+.2f} ± {sw:.2f} / {d:+.2f} ± {sd:.2f}")
        L.append(f"| {nm} | " + " | ".join(c) + " |")
    L += ["", "Nino3.4 SD (K): " + ", ".join(f"{k} {r['nino_sd']:.2f}" for k, r in ref.items()),
          "Mean Nino4 TAUX (1e-2 N m-2, easterly trades): " + ", ".join(f"{k} {r['taux_mean']:+.2f}" for k, r in ref.items())]
    with open(a.out + ".json", "w") as fh:
        json.dump({"prescribed": per, "coupled": ref}, fh, indent=1)
    with open(a.out + ".md", "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
