#!/usr/bin/env python3
"""rc3 suite: sub-seasonal skill of the 78 May/Nov starts x 10 members x 60 days (suite-s2s-rc3-*), EXPLORATORY.

Same method as the old release's W9 analysis (scripts/deep_w9/w9_{prep,mjo}.py), so the stored curves of rc3 itself (hcA: same checkpoints, starts and seed, old code) and E3SM S2D
(work/mjo.json) can be set beside it: RMM index on OLR/U850/U200 15S-15N with the stored observed EOFs, forecast climatology by
start month and lead, previous 120-day observed mean removed; BAM index from the 120-508 hPa eddy kinetic energy, 20-70S.
Known answer, checked before anything is scored: the observed RMM rebuilt here must match the stored work/rmm_obs.npz.
The E3SM daily hindcasts are gone, so E3SM differences are between curves; they have no paired interval.
  python -I eval/suite_s2s.py [--nproc 39]
"""
import argparse
import datetime as dt
import glob
import json
import os
import sys
from multiprocessing import Pool

import netCDF4 as nc
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s2s_lib as L  # noqa: E402

W9 = "/global/cfs/cdirs/m5451/mahf708/hist-v2026.10/runs/deep/w9-s2s"
OLR = f"{HERE}/ref/s2s/olr.day.mean.nc"
KEYS = ("olr", "u850", "u200")
CUM = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
NBOOT = 2000


def ymd_noleap(days):
    d = np.floor(np.asarray(days) + 1e-6).astype(int)
    doy = d % 365
    m = np.searchsorted(CUM, doy, side="right")
    return np.stack([1970 + d // 365, m, doy - CUM[m - 1] + 1], -1)


def doy_of(ymd):
    return CUM[ymd[:, 1] - 1] + ymd[:, 2] - 1


def band(x, lat):
    return L.lat_band_mean(x, lat, -15, 15)


def forecast(path):
    """-> band means (member, lead, 360) of OLR, U850, U200; zonal EKE (member, lead, lat); dates (lead, 3)"""
    with nc.Dataset(path) as d:
        lat, lon = np.asarray(d["lat"][:], float), np.asarray(d["lon"][:], float)

        def g(k):
            x = np.ma.filled(d[k][:], np.nan).astype(np.float32)
            if not np.isfinite(x).all():
                raise ValueError(f"{path}: non-finite {k}")
            return x

        r = {"olr": band(g("FLUT"), lat), "u850": band(g("U_6"), lat)}
        u3, v3 = g("U_3"), g("V_3")
        r["u200"] = band(u3, lat)
        r["eke"] = L.zonal_eke(L.layer_wind_300(u3, g("U_4")), L.layer_wind_300(v3, g("V_4")))
        vt = np.asarray(d["valid_time"][:], float) / 86400e6
        it = np.asarray(d["init_time"][:], float) / 86400e6
    if not (vt == vt[:1]).all() or not np.allclose(vt[0], it[0] + 0.625 + np.arange(vt.shape[1])):
        raise ValueError(f"{path}: unexpected dates")
    n = vt.shape[0]
    if n != (7 if path.split("/")[-3].endswith("201105") else 10):  # the 2011-05 initial states have 7 members
        raise ValueError(f"{path}: {n} members")
    r = {k: np.concatenate([x, np.full((10 - n, *x.shape[1:]), np.nan, x.dtype)]) for k, x in r.items()}
    r["ymd"], r["lat"], r["lon"] = ymd_noleap(vt[0]), lat, lon
    return r


def noleap_days(v):
    ds = nc.num2date(v[:], v.units, only_use_cftime_datetimes=False)
    k = [i for i, x in enumerate(ds) if not (x.month == 2 and x.day == 29)]
    return k, np.array([(ds[i].year, ds[i].month, ds[i].day) for i in k])


def obs_year(a):
    y, lat = a
    with nc.Dataset(f"{W9}/obs/era5/u200u850_1deg_{y}.nc") as d:
        k, ymd = noleap_days(d["time"])
        r = {n: band(np.asarray(d[n][:], np.float32)[k], lat) for n in ("u200", "u850")}
    with nc.Dataset(f"{W9}/obs/era5/uv_eke_{y}.nc") as d:
        k2, ymd2 = noleap_days(d["time"])
        r["eke"] = L.zonal_eke(np.asarray(d["ulay"][:], np.float32)[k2], np.asarray(d["vlay"][:], np.float32)[k2])
    assert len(ymd) == 365 and (ymd == ymd2).all(), y
    r["ymd"] = ymd
    return r


def obs_olr(lat1, lon1):
    """15S-15N mean after the same bilinear step to the 1-degree grid as obs_olr_rmm.py."""
    with nc.Dataset(OLR) as d:
        t = [dt.date(1800, 1, 1) + dt.timedelta(hours=float(h)) for h in d["time"][:]]
        i0, i1 = t.index(dt.date(1979, 1, 1)), t.index(dt.date(2019, 12, 31))
        t = t[i0:i1 + 1]
        lat, lon = np.asarray(d["lat"][:], float), np.asarray(d["lon"][:], float)
        x = np.ma.filled(d["olr"][i0:i1 + 1].astype(np.float32), np.nan)
    assert all((b - a).days == 1 for a, b in zip(t, t[1:])), "OLR dates are not contiguous"
    x = x[[i for i, q in enumerate(t) if not (q.month == 2 and q.day == 29)]]
    o = np.argsort(lat)
    lat, x = lat[o], x[:, o]
    j = np.searchsorted(lat, lat1) - 1
    use = (lat1 >= -15) & (lat1 <= 15)
    j = j[use]
    wy = ((lat1[use] - lat[j]) / (lat[j + 1] - lat[j]))[None, :, None]
    y = (1 - wy) * x[:, j] + wy * x[:, j + 1]
    i = np.searchsorted(np.append(lon, 360.0), lon1) - 1
    wx = (lon1 - lon[i]) / 2.5
    y = (1 - wx) * y[:, :, i] + wx * y[:, :, (i + 1) % lon.size]
    return band(y, lat1[use])


def anom(x, ymd):
    return L.anomalies(np.asarray(x, float), doy_of(ymd))[0]


def cor_rmse(em, ver):
    c = np.array([L.bivariate_cor_rmse(em[:, l, 0], em[:, l, 1], ver[:, l, 0], ver[:, l, 1]) for l in range(em.shape[1])])
    return c[:, 0], c[:, 1]


def horizon(c, thr=0.5):
    b = np.where(c < thr)[0]
    return int(b[0]) if len(b) else len(c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nproc", type=int, default=39)
    ap.add_argument("--out", default=f"{HERE}/results/suite-s2s")
    a = ap.parse_args()
    runs = sorted(glob.glob(f"{HERE}/runs/suite-s2s-rc3-*"))
    starts = [r[-6:] for r in runs]
    assert len(runs) == 78 and all(os.path.exists(r + "/DONE") for r in runs), len(runs)
    with Pool(a.nproc) as p:
        fc = p.map(forecast, [r + "/atmosphere/daily.nc" for r in runs], chunksize=1)
        lat, lon = fc[0]["lat"], fc[0]["lon"]
        ob = p.map(obs_year, [(y, lat) for y in range(1979, 2020)], chunksize=1)
    assert all(f["olr"].shape == (10, 60, 360) for f in fc)
    for s, f in zip(starts, fc):
        assert tuple(f["ymd"][0]) == (int(s[:4]), int(s[4:]), 1), (s, f["ymd"][0])
    O = {k: np.concatenate([q[k] for q in ob]) for k in ob[0]}
    O["olr"] = obs_olr(lat, lon)
    oy = O["ymd"]
    assert len(O["olr"]) == len(oy)
    E = {k: v for k, v in np.load(f"{W9}/work/rmm_eofs.npz").items()}
    oa = {k: anom(O[k], oy) for k in KEYS}
    orm = L.rmm_project([L.to_lon(L.remove_prev_mean(oa[k], 120), lon, L.RMM_LON) for k in KEYS], E)
    z = np.load(f"{W9}/work/rmm_obs.npz")
    assert (z["ymd"] == oy).all()
    dif = float(np.nanmax(np.abs(orm - z["rmm"])))
    print(f"known answer: rebuilt observed RMM differs from the stored one by at most {dif:.2e}", flush=True)
    if not (dif < 5e-3 and (np.isfinite(orm) == np.isfinite(z["rmm"])).all()):
        raise SystemExit("known answer FAILED")

    idx = {tuple(q): i for i, q in enumerate(oy.tolist())}
    at = np.array([[idx[tuple(q)] for q in f["ymd"].tolist()] for f in fc])  # (start, lead)
    mon = np.array([s[4:] for s in starts])

    def fanom(key):
        x = np.stack([f[key] for f in fc]).astype(float)
        c = np.zeros_like(x)
        for m in ("05", "11"):
            c[mon == m] = np.nanmean(x[mon == m], (0, 1), keepdims=True)
        return x - c

    fl = []
    for k in KEYS:
        x = fanom(k)
        for s in range(len(starts)):
            x[s] -= oa[k][at[s, 0] - 120:at[s, 0]].mean(0)
        fl.append(L.to_lon(x.reshape(-1, 360), lon, L.RMM_LON).reshape(*x.shape[:3], -1))
    r = L.rmm_project(fl, E)  # (start, member, lead, 2)
    em, ver = np.nanmean(r, 1), orm[at]
    spread = np.sqrt(np.nanvar(r, 1, ddof=1).sum(-1).mean(0))
    ea = anom(O["eke"], oy)
    B = L.bam_eof(ea[(oy[:, 0] >= 1990) & (oy[:, 0] <= 2009)], lat)
    bo = L.bam_project(ea, B)[at]
    x = fanom("eke")
    bf = L.bam_project(x.reshape(-1, len(lat)), B).reshape(x.shape[:3])
    bf = np.nanmean(bf, 1)

    def bam_cor(ix):
        return np.array([np.corrcoef(bf[ix, l], bo[ix, l])[0, 1] for l in range(60)])

    rng = np.random.default_rng(20261201)
    out = {"known_answer_max_diff": dif}
    for name, ix in (("all", np.arange(78)), ("May", np.where(mon == "05")[0]), ("Nov", np.where(mon == "11")[0])):
        c, e = cor_rmse(em[ix], ver[ix])
        bs = [rng.choice(ix, len(ix)) for _ in range(NBOOT)]
        bc = np.array([cor_rmse(em[b], ver[b])[0] for b in bs])
        q = bam_cor(ix)
        bq = np.array([horizon(bam_cor(b)) for b in bs])
        out[name] = {"n": len(ix), "rmm_cor": c.tolist(), "rmm_rmse": e.tolist(), "rmm_cor_ci90": np.percentile(bc, [5, 95], axis=0).tolist(),
                     "horizon": horizon(c), "horizon_ci90": np.percentile([horizon(b) for b in bc], [5, 95]).tolist(),
                     "bam_cor": q.tolist(), "bam_horizon": horizon(q), "bam_horizon_ci90": np.percentile(bq, [5, 95]).tolist()}
    out["all"]["rmm_spread"] = spread.tolist()
    out["amplitude"] = {"member": np.nanmean(np.hypot(r[..., 0], r[..., 1]), (0, 1)).tolist(), "obs": np.hypot(ver[..., 0], ver[..., 1]).mean(0).tolist()}
    old = json.load(open(f"{W9}/work/mjo.json"))["hc"]
    ld = [1, 5, 10, 15, 20, 25, 30]
    T = ["# Sub-seasonal forecasts: MJO (RMM) and Southern Hemisphere storm-track (BAM) index", "",
         "Scorer eval/suite_s2s.py. 78 starts (1 May, 1 Nov 1980-2018), 10 members (2011-05: 7), ensemble mean against observations (NOAA OLR, ERA5). "
         "Horizon = days with correlation >= 0.5 [90% bootstrap over starts]. The December run used the same checkpoints, starts and seed with the old code: "
         "it is a reproduction check, not another model.", "",
         "| system | RMM horizon (days) | RMM correlation at day " + "/".join(map(str, ld)) + " | RMM RMSE at day 10/20 | spread at day 10/20 | BAM horizon (days) |",
         "|---|---|---|---|---|---|"]
    n = out["all"]
    T.append(f"| rc3 | {n['horizon']} {[round(v) for v in n['horizon_ci90']]} | " + " / ".join(f"{n['rmm_cor'][i - 1]:.2f}" for i in ld)
             + f" | {n['rmm_rmse'][9]:.2f} / {n['rmm_rmse'][19]:.2f} | {spread[9]:.2f} / {spread[19]:.2f} | {n['bam_horizon']} {[round(v) for v in n['bam_horizon_ci90']]} |")
    for k, nm in (("hcA", "rc3, December run (stored)"), ("s2d", "E3SM S2D (stored)")):
        v = old[k]
        T.append(f"| {nm} | {v['rmm_horizon_days_cor_ge_0.5']} {v['rmm_horizon_ci90']} | " + " / ".join(f"{v['rmm_cor_by_lead'][i - 1]:.2f}" for i in ld)
                 + " | " + " / ".join(f"{v['rmm_rmse_by_lead'][i]:.2f}" for i in (9, 19)) + " | " + " / ".join(f"{v['rmm_spread_by_lead'][i]:.2f}" for i in (9, 19))
                 + f" | {v['bam_horizon_days_cor_ge_0.5']} |")
    T += ["", f"rc3 by start month: RMM horizon May {out['May']['horizon']} {[round(v) for v in out['May']['horizon_ci90']]}, "
          f"Nov {out['Nov']['horizon']} {[round(v) for v in out['Nov']['horizon_ci90']]} days.",
          "rc3 90% interval of the RMM correlation at day 15: " + " to ".join(f"{q[14]:.2f}" for q in n["rmm_cor_ci90"]) + ".",
          "Mean RMM amplitude of single members at day 1/10/20/30: " + "/".join(f"{out['amplitude']['member'][i]:.2f}" for i in (0, 9, 19, 29))
          + "; observed " + "/".join(f"{out['amplitude']['obs'][i]:.2f}" for i in (0, 9, 19, 29)) + ".",
          f"Known answer: rebuilt observed RMM matches the stored one to {dif:.1e}."]
    with open(a.out + ".json", "w") as fh:
        json.dump(out, fh, indent=1)
    with open(a.out + ".md", "w") as fh:
        fh.write("\n".join(T) + "\n")
    np.savez(f"{HERE}/ref/s2s/rc3_rmm.npz", rmm=r, ver=ver, starts=starts, bam=bf, bam_obs=bo)
    print("\n".join(T))


if __name__ == "__main__":
    main()
