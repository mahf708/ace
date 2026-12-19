#!/usr/bin/env python3
"""Preindustrial control: rc3 (pi-rc3-m1..6), the published Wu et al. 2026 emulator (pi-wu-m1..6) and E3SMv3 piControl
(0500-0569, target of pi-rc3-m5), reduced from monthly means by the same code.

The two emulators use different regriddings and land masks, so maps are compared with E3SM only for rc3 here; the Wu runs
enter through global and regional means, variability and drift.  Their time labels start at 0425; only elapsed time is used.
Whole years; the first two years are dropped for trends and means.
Per run: trend per century (95% interval, AR(1)-adjusted) and s.d. of detrended annual means for global T2m, land T2m,
precipitation, SST, full-depth ocean temperature (as W m-2 over the Earth) and March/September ice area; monthly Nino3.4 s.d.
(climatology and trend removed) and the share of 2-7-year power at 2-3 years.
Means, s.d. and Nino3.4 use each run's years 3-40, so that 40- and 70-year runs are comparable; trends use the full run.
    python -I eval/diag/pi_compare.py [--reduce]      (compute node for --reduce)
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import netCDF4 as nc
import numpy as np
from scipy.signal import welch

N = os.path.abspath(f"{os.path.dirname(os.path.abspath(__file__))}/../..")
CA, OUT = f"{N}/eval/diag/cache/pi-compare", f"{N}/eval/results/pi-compare.json"
LF = {"rc3": "/pscratch/sd/m/mahf708/e3sm-hist-inputs/landfrac5d/landfrac5d.1990.nc",
      "wu": "/pscratch/sd/m/mahf708/wu2026-samudrace-pi/pkg/forcing_data/atmosphere-forcing-1yr.nc"}
JOBS = [("rc3", m, "predictions") for m in range(1, 7)] + [("rc3", 5, "target")] + [("wu", m, "predictions") for m in range(1, 7)]
LF["wupub"] = LF["wu"]
JOBS += [("wupub", m, "predictions") for m in range(1, 5)]  # same model from the published starting states
DZ = np.diff([0, 20, 30, 40, 50, 80, 110, 140, 170, 230, 410, 530, 1020, 1080, 1720, 1980, 2820, 3380, 4620, 6380.])
RHOCP, AE = 1026 * 3996., 5.101e14


def reduce(job):
    sysn, m, src = job
    d = f"{N}/eval/runs/pi-{sysn}-m{m}"
    out = f"{CA}/{sysn}-m{m}.{src}.npz"
    if not os.path.exists(f"{d}/DONE"):
        return out, "not finished"
    a, o = (nc.Dataset(f"{d}/{r}/monthly_mean_{src}.nc") for r in ("atmosphere", "ocean"))
    t = nc.num2date(a["valid_time"][0, :], a["valid_time"].units, a["valid_time"].calendar)
    mo = np.array([x.month for x in t])
    cnt = np.asarray(a["counts"][0, :], float)
    i0 = int(np.where((mo == 1) & (cnt >= .9 * cnt.max()))[0][0])   # first January with full data
    n = (len(mo) - i0) // 12 * 12
    if cnt[i0 + n - 1] < .9 * cnt.max():
        n -= 12
    s = slice(i0, i0 + n)
    lat, lon = (np.asarray(a[v][:], float) for v in ("lat", "lon"))
    w = np.cos(np.deg2rad(lat))[:, None] * np.ones(len(lon))
    cell = w / w.sum() * AE
    with nc.Dataset(LF[sysn]) as f:
        v = f["LANDFRAC"]
        lf = np.ma.filled(v[0] if v.ndim == 3 else v[:], 0).astype(float)

    def rd(ds, v):
        return np.ma.filled(ds[v][0, s].astype(np.float32), np.nan)

    def mean(x, W):
        ok = np.isfinite(x)
        return (np.where(ok, x, 0) * W).sum((1, 2), dtype=float) / (ok * W).sum((1, 2), dtype=float)
    r = {}
    x = rd(a, "Tat2m")
    r["t2m"], r["t2m_land"] = mean(x, w), mean(x, w * lf * (lat[:, None] > -60))
    r["precip"] = mean(rd(a, "surface_precipitation_rate"), w) * 86400
    x = rd(o, "sst")
    r["sst"] = mean(x, w * (1 - lf))
    r["nino34"] = mean(x, w * (1 - lf) * ((abs(lat)[:, None] <= 5) & (lon >= 190) & (lon <= 240)))
    x = np.nan_to_num(rd(o, "ocean_sea_ice_fraction")) * cell * (1 - lf)
    r["ice_nh"], r["ice_sh"] = (x[:, k].sum((1, 2), dtype=float) / 1e12 for k in (lat > 0, lat < 0))
    h = 0
    for k in range(19):
        h = h + np.nansum(rd(o, f"temperatureCoarsened_{k}") * cell * (1 - lf), (1, 2), dtype=float) * DZ[k]
    r["ohc"] = h * RHOCP / AE          # J per m2 of the Earth
    np.savez(out, **r)
    return out, n // 12


def trend(y):
    t = np.arange(len(y), dtype=float)
    b, a = np.polyfit(t, y, 1)
    e = y - a - b * t
    p = np.clip(np.corrcoef(e[1:], e[:-1])[0, 1], 0, .95)
    ne = max(len(y) * (1 - p) / (1 + p), 3.5)
    return b, 1.96 * np.sqrt((e ** 2).sum() / (ne - 2) / ((t - t.mean()) ** 2).sum()), e.std(ddof=2)


def score(p):
    z = {k: np.asarray(v, float).reshape(-1, 12) for k, v in np.load(p).items()}
    r = {"years": len(z["t2m"])}
    q = {k: z[k].mean(1) for k in ("t2m", "t2m_land", "precip", "sst", "ohc")}
    for h, nm in (("ice_nh", "arctic"), ("ice_sh", "antarctic")):
        q[f"{nm}_mar"], q[f"{nm}_sep"] = z[h][:, 2], z[h][:, 8]
    for k, y in q.items():
        b, c, _ = trend(y[2:])
        f = 1 / (365 * 86400) if k == "ohc" else 100      # W m-2, otherwise per century
        r[k] = dict(mean=float(y[2:40].mean()), trend=float(b * f), trend_ci95=float(c * f), sd=float(trend(y[2:40])[2]))
    x = z["nino34"][2:40]
    x = (x - x.mean(0)).ravel()
    t = np.arange(len(x))
    x = x - np.polyval(np.polyfit(t, x, 1), t)
    f, p = welch(x, fs=12, nperseg=240, detrend="linear")
    b = lambda lo, hi: p[(f >= 1 / hi) & (f <= 1 / lo)].sum()  # noqa: E731
    r["nino34_sd"], r["nino34_share_2_3yr"] = float(x.std()), float(b(2, 3) / b(2, 7))
    return r


def main():
    os.makedirs(CA, exist_ok=True)
    if "--reduce" in sys.argv:
        with ProcessPoolExecutor(7) as ex:
            for x in ex.map(reduce, JOBS):
                print(*x, flush=True)
    res = {}
    for s, m, src in JOBS:
        p = f"{CA}/{s}-m{m}.{src}.npz"
        if os.path.exists(p):
            res["e3sm" if src == "target" else f"{s}-m{m}"] = score(p)
    json.dump(res, open(OUT, "w"), indent=1)
    for k in next(iter(res.values())):
        print(f"\n{k}")
        for n, r in res.items():
            v = r[k]
            print(f"  {n:8s}", v if not isinstance(v, dict) else f"mean {v['mean']:.5g}  trend {v['trend']:+.3f} +- {v['trend_ci95']:.3f}  sd {v['sd']:.3f}")


if __name__ == "__main__":
    main()
