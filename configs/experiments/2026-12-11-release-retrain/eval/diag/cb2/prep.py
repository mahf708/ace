#!/usr/bin/env python3
"""Inputs of the ClimateBench v2 checks that are not in eval/diag/cache: zonal fluxes, observed series and maps, LE maps and
series, and seasonal 2-degree TS / precipitation maps for the ENSO teleconnection test. Writes eval/diag/cache/cb2/*.npz.
    python prep.py [nproc]     (compute node)"""
import glob
import os
import sys
from multiprocessing import Pool

import netCDF4 as nc
import numpy as np

H = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, H)
import zonal_reduce as Z  # noqa: E402  (puts eval/diag on the path)
import eof_obs_maps  # noqa: E402
import le_maps  # noqa: E402
from collect import _get, _times  # noqa: E402

OUT, OBS, LE = Z.OUT, Z.OBS, Z.LE
MEM = le_maps.MEM
ENSO = {**{f"pi_rc3-m{k}": (f"pi-rc3-m{k}", "predictions", (0, 9999)) for k in range(1, 7)},
        **{f"pi_e3sm-m{k}": (f"pi-rc3-m{k}", "target", (0, 9999)) for k in range(1, 6)},
        **{f"hist_rc3-m{k}": (f"roll-rc3-m{k}", "predictions", (1979, 2014)) for k in range(1, 9)},
        "hist_0101": ("roll-rc3-m1", "target", (1979, 2014))}


def blk(x, n):
    """block means (nan-aware), ... x ny x nx by n"""
    s = x.shape
    y = x.reshape(s[:-2] + (s[-2] // n, n, s[-1] // n, n))
    with np.errstate(invalid="ignore"):
        return np.nanmean(y, axis=(-3, -1))


def seasons(x, ym, name, out):
    """x (nm, 90, 180), ym = year*12 + month-1"""
    yr, mo = ym // 12, ym % 12 + 1
    for s in ("djf", "jja"):
        ys, m = [], []
        for y in np.unique(yr):
            sel = ((yr == y - 1) & (mo == 12)) | ((yr == y) & (mo <= 2)) if s == "djf" else (yr == y) & (mo >= 6) & (mo <= 8)
            if sel.sum() == 3:
                ys.append(y)
                m.append(x[sel].mean(0))
        out[f"{s}_{name}"], out[f"{s}_{name}_years"] = np.stack(m).astype(np.float32), np.array(ys)


def enso_model(tag):
    run, kind, (y0, y1) = ENSO[tag]
    with nc.Dataset(f"{H}/../../runs/{run}/atmosphere/monthly_mean_{kind}.nc") as d:
        yms, cnt = _times(d)
        keep = [i for i, (y, m) in enumerate(yms) if y0 <= y <= y1 and cnt[i] > 50]   # whole months only
        a, b = keep[0], keep[-1] + 1
        assert keep == list(range(a, b))
        lat, lon = d["lat"][:].filled(), d["lon"][:].filled()
        ts = np.asarray(d["TS"][0, a:b], np.float32)
        pr = np.asarray(d["surface_precipitation_rate"][0, a:b], np.float32) * 86400
    ym = np.array([yms[i][0] * 12 + yms[i][1] - 1 for i in keep])
    assert (np.diff(ym) == 1).all(), tag
    w = np.cos(np.deg2rad(lat))[:, None] * ((np.abs(lat) <= 5)[:, None] & ((lon >= 190) & (lon <= 240))[None])
    o = dict(ym=ym, n34=(ts * w).sum((1, 2)) / w.sum())
    seasons(blk(ts, 2), ym, "sst", o)
    seasons(blk(pr, 2), ym, "pr", o)
    np.savez(f"{OUT}/enso_{tag}.npz", **o)
    return tag, len(ym), float(o["n34"].mean())


def enso_obs(_):
    o = {}
    with nc.Dataset(f"{OBS}/HadISST/sst_187001_201712.nc") as d:
        v = "sst"
        lat, lon = (np.ma.filled(d[k][:].astype(float), np.nan) for k in ("latitude", "longitude"))
        i0, i1 = (1979 - 1870) * 12, (2015 - 1870) * 12
        x = np.ma.filled(np.ma.masked_invalid(d[v][i0:i1]).astype(float), np.nan)
        t = nc.num2date(d["time"][i0:i1], d["time"].units, getattr(d["time"], "calendar", "standard"))
    assert (t[0].year, t[-1].year) == (1979, 2014) and x.shape[1:] == (180, 360), (t[0], t[-1], x.shape)
    x[(x < -50) | (x > 400)] = np.nan
    x = x[:, np.argsort(lat)][:, :, np.argsort(lon % 360)]
    la, lo = np.sort(lat), np.sort(lon % 360)
    ym = np.array([q.year * 12 + q.month - 1 for q in t])
    box = (np.abs(la) <= 5)[:, None] & ((lo >= 190) & (lo <= 240))[None]
    w = np.cos(np.deg2rad(la))[:, None] * box * np.isfinite(x)
    o.update(ym=ym, n34=(np.nan_to_num(x) * w).sum((1, 2)) / w.sum((1, 2)))
    seasons(blk(x, 2), ym, "sst", o)
    with nc.Dataset(f"{OBS}/GPCP_v3.2/sat_gauge_precip_198301_202112.nc") as d:
        lat, lon = d["lat"][:].filled(), d["lon"][:].filled()
        x = np.ma.filled(np.ma.masked_invalid(d["sat_gauge_precip"][:384]).astype(float), np.nan)
    x = x[:, np.argsort(lat)][:, :, np.argsort(lon % 360)]
    assert x.shape[1:] == (360, 720), x.shape
    seasons(blk(x, 4), np.arange(1983 * 12, 2015 * 12), "pr", o)
    np.savez(f"{OUT}/enso_obs.npz", **o)
    return "enso obs", float(np.nanmean(o["n34"])), 0


def le_glb(m):
    g = f"{LE}/v3.LR.historical_{m}/post/atm"
    tot = 0
    for v in ("PRECC", "PRECL"):
        x = []
        for y in range(1940, 2025, 5):
            with nc.Dataset(f"{g}/glb/ts/monthly/5yr/{v}_{y}01_{y + 4}12.nc") as d:
                x.append(np.asarray(d[v][:, 0], float))
        tot = tot + np.concatenate(x) * 86400e3
    nh, sh = [], []
    for y in range(1950, 1990, 5):
        with nc.Dataset(f"{g}/180x360_aave/ts/monthly/5yr/TREFHT_{y}01_{y + 4}12.nc") as d:
            lat = np.asarray(d["lat"][:], float)
            x = np.asarray(d["TREFHT"][:], float).mean(-1)
        w = np.cos(np.deg2rad(lat))
        nh.append((x[:, lat > 0] * w[lat > 0]).sum(1) / w[lat > 0].sum())
        sh.append((x[:, lat < 0] * w[lat < 0]).sum(1) / w[lat < 0].sum())
    return tot, np.concatenate(nh), np.concatenate(sh)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 32
    with Pool(8) as p:          # these read several GB each
        a = p.starmap_async(Z.run_task, [(t, None) for t in Z.RUNTASKS if not os.path.exists(f"{OUT}/{t}.npz")], chunksize=1)
        b = p.map_async(enso_model, [t for t in ENSO if not os.path.exists(f"{OUT}/enso_{t}.npz")], chunksize=1)
        a.get()
        for r in b.get():
            print("enso", *r, flush=True)
    with Pool(n) as p:
        print(p.map(enso_obs, [0]), flush=True)
        Z.solin_task(p)
        Z.era5_task(p)
        r = p.map(le_glb, MEM, chunksize=1)
    np.savez(f"{OUT}/le_glb.npz", members=np.array(MEM), pr=np.stack([x[0] for x in r]), nh=np.stack([x[1] for x in r]), sh=np.stack([x[2] for x in r]))
    Z.obsglb_task()
    sys.argv = [sys.argv[0], str(n)]
    eof_obs_maps.main()
    le_maps.main()
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
