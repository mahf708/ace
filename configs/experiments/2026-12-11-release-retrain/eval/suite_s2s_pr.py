#!/usr/bin/env python3
"""rc3 suite: weekly precipitation skill of the sub-seasonal forecasts (suite-s2s-rc3-*, 1 May and 1 Nov, 10 members, 60 days), EXPLORATORY.

Weekly means on 5-degree boxes (area-overlap weights), anomalies from the mean over the starts of the same month (forecast and
observations apart), correlation over starts in each box, then the area mean over a region. Main reference GPCP daily 3.3 (starts from
1998), second IMERG (2001-2018). Baseline: persistence of the observed anomaly of the 7 days before the start.
Intervals: 90 % bootstrap over starts within each month. Nothing like this was scored in December and E3SM has no daily hindcasts left.
Checks before scoring: observations as forecast give 1; observations of another year give about 0; the two products agree; units by global means.
  python -I eval/suite_s2s_pr.py [--nproc 39]
Also stores every member's weekly 1-degree precipitation (eval/ref/s2s/rc3_pr_weekly.nc) so the raw daily output can go.
"""
import argparse
import datetime as dt
import glob
import json
import os
import warnings
from multiprocessing import Pool

import netCDF4 as nc
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
T = "/global/cfs/cdirs/e3sm/diagnostics/observations/Atm/time-series"
OBS = {"GPCP": (f"{T}/GPCPDAY_3.3/precip_199801_202312.nc", "precip", 1.0, dt.date(1998, 1, 1)),
       "IMERG": (f"{T}/20250527_IMERG_Daily/PRECT_200101_202012_corrected.nc", "PRECT", 86400e3, dt.date(2001, 1, 1))}
NW = 8
NB = 1000
REG = ("tropics 20S-20N", "N 20-60", "S 20-60", "land 60S-60N", "ocean 60S-60N", "Nino3.4 box", "Maritime Continent")


def edges(lat):
    return np.concatenate([[-90.0], 0.5 * (lat[1:] + lat[:-1]), [90.0]])


def box_weights(lat):
    """(36, 180) share of each source band in each 5-degree band, by area"""
    s, b = np.sin(np.deg2rad(edges(lat))), np.sin(np.deg2rad(np.linspace(-90, 90, 37)))
    w = np.clip(np.minimum(s[1:], b[1:, None]) - np.maximum(s[:-1], b[:-1, None]), 0, None)
    return w / w.sum(1, keepdims=True)


def box(x, lat):
    """5-degree means of the valid cells; a box needs half its area"""
    ok = np.isfinite(x)
    q = [np.einsum("jk,...kx->...jx", box_weights(lat), z) for z in (np.where(ok, x, 0), ok.astype(float))]
    v, w = (z.reshape(*z.shape[:-1], 72, 5).mean(-1) for z in q)
    return np.where(w >= 0.5, v / np.maximum(w, 1e-9), np.nan)


def gmean(x, lat):
    w = np.diff(np.sin(np.deg2rad(edges(lat))))
    return float((x.mean(-1) * w).sum(-1).mean() / w.sum())


def forecast(run):
    s = run[-6:]
    with nc.Dataset(f"{run}/atmosphere/daily.nc") as d:
        lat, lon = np.asarray(d["lat"][:], float), np.asarray(d["lon"][:], float)
        x = np.ma.filled(d["surface_precipitation_rate"][:], np.nan).astype(np.float32) * 86400
        days = np.asarray(d["valid_time"][:], float)[0] / 86400e6
        it = np.asarray(d["init_time"][:], float) / 86400e6
    n = x.shape[0]
    if n != (7 if s == "201105" else 10) or not np.isfinite(x).all() or not np.allclose(days, it[0] + 0.625 + np.arange(60)):
        raise ValueError(f"{run}: {x.shape}, non-finite values or unexpected dates")
    w = x[:, :NW * 7].reshape(n, NW, 7, 180, 360).mean(2)
    return np.concatenate([w, np.full((10 - n, *w.shape[1:]), np.nan, np.float32)]), lat, lon


def observed(a):
    """weeks -1, 1..NW of one start -> (NW + 1, 180, 360) mm/day, or None outside the record"""
    name, s = a
    f, v, fac, t0 = OBS[name]
    i = (dt.date(int(s[:4]), int(s[4:]), 1) - t0).days - 7
    with nc.Dataset(f) as d:
        if i < 0 or i + 7 * (NW + 1) > d[v].shape[0]:
            return None
        x = np.ma.filled(d[v][i:i + 7 * (NW + 1)].astype(np.float64), np.nan) * fac
        lat, lon = np.asarray(d["lat"][:], float), np.asarray(d["lon"][:], float)
    assert lat[0] < lat[-1] and np.allclose(lon, np.arange(360) + 0.5), name
    if name == "GPCP":
        x = x[:, ::-1]  # this file stores the data north to south under a south-to-north latitude axis (daily correlation with IMERG 0.95 flipped, 0.08 as labelled)
    x[x < 0] = np.nan
    ok = np.isfinite(x).mean()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # weeks or cells without any valid day stay NaN
        return np.nanmean(x.reshape(NW + 1, 7, 180, 360), 1), lat, float(ok)


def windows(w):
    """(..., week, y, x) -> weeks 1, 2, 3, 4 and 3-4"""
    return np.concatenate([w[..., :4, :, :], w[..., 2:4, :, :].mean(-3, keepdims=True)], -3)


WN = ("week 1", "week 2", "week 3", "week 4", "weeks 3-4")


def cormap(f, o, mon):
    """(start, window, y, x) -> correlation over starts, each month's mean removed"""
    f, o = f.copy(), o.copy()
    for m in np.unique(mon):
        f[mon == m] -= f[mon == m].mean(0)
        o[mon == m] -= o[mon == m].mean(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (f * o).sum(0) / np.sqrt((f ** 2).sum(0) * (o ** 2).sum(0))


def regions(land):
    y, x = np.meshgrid(np.arange(-87.5, 90, 5), np.arange(2.5, 360, 5), indexing="ij")
    m = (np.abs(y) < 20, (y > 20) & (y < 60), (y < -20) & (y > -60), (land > 0.5) & (np.abs(y) < 60), (land <= 0.5) & (np.abs(y) < 60),
         (np.abs(y) < 5) & (x > 190) & (x < 240), (np.abs(y) < 10) & (x > 95) & (x < 150))
    w = np.cos(np.deg2rad(y))
    return np.stack([q * w for q in m])


def rmean(c, W):
    """(window, y, x) -> (region, window), boxes without a value left out"""
    ok = np.isfinite(c)
    return np.einsum("ryx,wyx->rw", W, np.where(ok, c, 0)) / np.einsum("ryx,wyx->rw", W, ok.astype(float))


def boot(f, o, mon, W, rng):
    g = [np.where(mon == m)[0] for m in np.unique(mon)]
    r = []
    for _ in range(NB):
        k = np.concatenate([rng.choice(q, len(q)) for q in g])
        r.append(rmean(cormap(f[k], o[k], mon[k]), W))
    return np.percentile(r, [5, 95], axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nproc", type=int, default=39)
    ap.add_argument("--out", default=f"{HERE}/results/suite-s2s-pr")
    a = ap.parse_args()
    runs = sorted(glob.glob(f"{HERE}/runs/suite-s2s-rc3-*"))
    assert len(runs) == 78 and all(os.path.exists(r + "/DONE") for r in runs), len(runs)
    starts = [r[-6:] for r in runs]
    with nc.Dataset("/pscratch/sd/m/mahf708/e3sm-members/v3.LR.historical_0101.aigo/run/v3.LR.historical_0101.aigo.eam.h0.1990-01.nc") as d:
        lf = np.ma.filled(d["LANDFRAC"][0].astype(float), 0.0)
    with Pool(a.nproc) as p:
        fc = p.map(forecast, runs, chunksize=1)
        ob = {k: p.map(observed, [(k, s) for s in starts], chunksize=1) for k in OBS}
    lat, lon = fc[0][1], fc[0][2]
    weekly = np.stack([q[0] for q in fc])  # (start, member, week, 180, 360)
    with nc.Dataset(f"{HERE}/ref/s2s/rc3_pr_weekly.nc.tmp", "w") as d:
        for k, n in zip(("start", "member", "week", "lat", "lon"), weekly.shape):
            d.createDimension(k, n)
        d.createVariable("lat", "f8", ("lat",))[:] = lat
        d.createVariable("lon", "f8", ("lon",))[:] = lon
        d.createVariable("start", "i4", ("start",))[:] = [int(s) for s in starts]
        v = d.createVariable("precip", "f4", ("start", "member", "week", "lat", "lon"), zlib=True, complevel=1, chunksizes=(1, 1, NW, 180, 360))
        v.units = "mm/day"
        v[:] = weekly
    with nc.Dataset(f"{HERE}/ref/s2s/rc3_pr_weekly.nc.tmp") as d:
        assert np.array_equal(np.ma.filled(d["precip"][:], np.nan), weekly, equal_nan=True), "stored weekly file differs"
    os.replace(f"{HERE}/ref/s2s/rc3_pr_weekly.nc.tmp", f"{HERE}/ref/s2s/rc3_pr_weekly.nc")
    f5 = windows(box(np.nanmean(weekly, 1).astype(float), lat))
    W = regions(box(lf, lat))
    rng = np.random.default_rng(20261218)
    out = {"global_mean_mm_day": {"rc3": gmean(np.nanmean(weekly, (0, 1, 2)).astype(float), lat)}}
    b = {}
    for k in OBS:
        ix = np.array([i for i, q in enumerate(ob[k]) if q is not None])
        la = ob[k][ix[0]][1]
        good = [np.isfinite(box(ob[k][i][0][:5], la)[:, 6:30]).all() for i in ix]  # 60S-60N, week before and weeks 1-4
        out[f"{k}_starts_dropped"] = [starts[i] for i, q in zip(ix, good) if not q]
        ix = ix[good]
        o = np.stack([ob[k][i][0] for i in ix])
        out["global_mean_mm_day"][k] = gmean(np.nan_to_num(np.nanmean(o[:, :5], (0, 1))), la)
        out[f"{k}_valid"] = min(ob[k][i][2] for i in ix)
        z = box(o, la)
        b[k] = (ix, windows(z[:, 1:]), np.repeat(z[:, :1], 5, 1))
    print(out, flush=True)
    for k, v in out["global_mean_mm_day"].items():
        if not 2.3 < v < 3.6:
            raise SystemExit(f"units check FAILED: {k} {v}")
    mon = np.array([s[4:] for s in starts])
    ix, o, _ = b["GPCP"]
    one = rmean(cormap(o, o, mon[ix]), W)
    sh = np.concatenate([np.roll(np.where(mon[ix] == m)[0], 7) for m in ("05", "11")])
    back = np.concatenate([np.where(mon[ix] == m)[0] for m in ("05", "11")])
    nul = rmean(cormap(o[sh], o[back], mon[ix][back]), W)
    print("known answers: itself", one.min(), one.max(), "other year", np.round(nul[[0, 1, 2]], 3).tolist(), flush=True)
    if not np.allclose(one, 1) or np.abs(nul[:3]).max() > 0.15:
        raise SystemExit("known answer FAILED")
    ii = np.intersect1d(b["GPCP"][0], b["IMERG"][0])
    two = rmean(cormap(b["IMERG"][1][np.isin(b["IMERG"][0], ii)], b["GPCP"][1][np.isin(b["GPCP"][0], ii)], mon[ii]), W)
    print("IMERG against GPCP, lowest of the five wide regions:", two[:5].min(), flush=True)
    if two[:5].min() < 0.7:
        raise SystemExit("the two observed products disagree: check their grids and dates")
    sets = {}
    for k, (ix, o, pr) in b.items():
        sets[f"rc3 against {k}"] = (f5[ix], o, mon[ix])
        sets[f"persistence against {k}"] = (pr, o, mon[ix])
    sets["IMERG against GPCP"] = (b["IMERG"][1][np.isin(b["IMERG"][0], ii)], b["GPCP"][1][np.isin(b["GPCP"][0], ii)], mon[ii])
    for m, nm in (("05", "May"), ("11", "Nov")):
        ix, o, _ = b["GPCP"]
        q = mon[ix] == m
        sets[f"rc3 against GPCP, {nm}"] = (f5[ix][q], o[q], mon[ix][q])
    L = ["# Weekly precipitation skill of the sub-seasonal forecasts", "",
         "Scorer eval/suite_s2s_pr.py. Correlation over starts of weekly precipitation anomalies on 5-degree boxes, area mean per region [90% bootstrap over starts].",
         "Starts left out for gaps in the observations: " + ", ".join(f"{k} {out[f'{k}_starts_dropped'] or 'none'}" for k in OBS) + ".",
         "Global mean precipitation (mm/day): " + ", ".join(f"{k} {v:.2f}" for k, v in out["global_mean_mm_day"].items()) + ".", "",
         "| set | starts | region | " + " | ".join(WN) + " |", "|---|---|---|" + "---|" * 5]
    for nm, (f, o, m) in sets.items():
        c = rmean(cormap(f, o, m), W)
        lo, hi = boot(f, o, m, W, rng)
        out[nm] = {"n": len(m), "cor": dict(zip(REG, c.tolist())), "lo90": dict(zip(REG, lo.tolist())), "hi90": dict(zip(REG, hi.tolist()))}
        for r, g in enumerate(REG):
            L.append(f"| {nm} | {len(m)} | {g} | " + " | ".join(f"{c[r, w]:.2f} [{lo[r, w]:.2f}, {hi[r, w]:.2f}]" for w in range(5)) + " |")
    L += ["", f"Checks: observations against themselves 1; against observations 7 starts away at most {np.abs(nul[:3]).max():.2f} in the three wide belts."]
    with open(a.out + ".json", "w") as fh:
        json.dump(out, fh, indent=1)
    with open(a.out + ".md", "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
