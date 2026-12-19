#!/usr/bin/env python3
"""Zonal-mean monthly fluxes and global-mean observational series for the ClimateBench-v2 (arXiv 2610.04558) checks.

Tasks (each writes eval/diag/cache/cb2/<name>.npz):
  emulator / E3SM runs (monthly_mean_{predictions,target}.nc, segments merged count-weighted by (year, month), as in
  scripts/rollouts_deep/collect.py):
      zon_pi-m1, zon_pi-m2          release piControl 70 yr (predictions)      zon_piT-m1, zon_piT-m2  E3SM piControl target
      zon_hist-m1..m4                release uninterrupted runs 1980-2014      zon_histT-<decade>      E3SM 0101 target (decadal runs)
    keys: ym (nm,2), lat (180,), up (nm,180) = FSUTOA + FLUT, sfc (nm,180) net surface flux into the surface
          (FSNS + FLDS - FLUS - LHFLX - SHFLX - Lf Pfrozen), pr (nm,180) mm/day, land (180,) zonal land fraction
  solin    zonal-mean SOLIN monthly climatology 2005-2014 from E3SM LE member 0101 (180x360_aave post-processing);
           the emulator does not write incoming solar, and emulator and E3SM share the forcing.
  era5     ERA5 1979-2025 zonal monthly means of rsdt rsut rlut rsds rsus rlds rlus hfls hfss pr, plus global means of
           tas, pr, rsdt, rsut, rlut (area weights cos lat).
  obsglb   GPCP v3.2 (1983-2021) global monthly precipitation; CERES-EBAF v4.1 (2001-2018) global rsdt, rsut, rlut.
    python eval/diag/cb2/zonal_reduce.py [nproc] [task ...]
"""
import glob
import os
import sys
from multiprocessing import Pool

import netCDF4 as nc
import numpy as np

EXP = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, f"{EXP}/diag")
from collect import Acc, _get, _segments, _times  # noqa: E402

OUT = f"{EXP}/diag/cache/cb2"
LF = 3.34e5
TAG = "Scft-B4-e3"
SEA_FRAC_FILE = "/pscratch/sd/m/mahf708/e3sm-hist-inputs/landfrac5d/landfrac5d.1990.nc"
OBS = "/global/cfs/cdirs/e3sm/diagnostics/observations/Atm/time-series"
LE = "/global/cfs/cdirs/e3smdata/simulations/v3.XLE"

RUNTASKS = {f"zon_pi-m{k}": (f"pi-rc3-m{k}", "predictions", (0, 9999)) for k in range(1, 7)}
RUNTASKS.update({f"zon_piT-m{k}": (f"pi-rc3-m{k}", "target", (0, 9999)) for k in range(1, 6)})   # m6 has m5's target
RUNTASKS.update({f"zon_hist-m{k}": (f"roll-rc3-m{k}", "predictions", (1979, 2014)) for k in range(1, 9)})
RUNTASKS["zon_histT"] = ("roll-rc3-m1", "target", (1979, 2014))


def _run_file(args):
    path, ylim = args
    d = nc.Dataset(path)
    yms, cnt = _times(d)
    keep = [i for i, (y, m) in enumerate(yms) if ylim[0] <= y <= ylim[1] and cnt[i] > 0]
    if not keep:
        return []
    F = {v: _get(d, v)[keep] for v in ("FSUTOA", "FLUT", "FSNS", "FLDS", "FLUS", "LHFLX", "SHFLX",
                                        "frozen_precipitation_rate", "surface_precipitation_rate")}
    up = (F["FSUTOA"] + F["FLUT"]).mean(-1)
    sfc = (F["FSNS"] + F["FLDS"] - F["FLUS"] - F["LHFLX"] - F["SHFLX"] - LF * F["frozen_precipitation_rate"]).mean(-1)
    pr = (F["surface_precipitation_rate"] * 86400.0).mean(-1)
    lat = np.asarray(d["lat"][:], np.float64)
    return [(yms[i], float(cnt[i]), {"up": up[j], "sfc": sfc[j], "pr": pr[j]}, lat) for j, i in enumerate(keep)]


def run_task(name, pool):
    run, kind, ylim = RUNTASKS[name]
    files = [f"{s}/atmosphere/monthly_mean_{kind}.nc" for s in _segments(run)]
    files = [f for f in files if os.path.exists(f)]
    acc = Acc()
    lat = None
    for res in map(_run_file, [(f, ylim) for f in files]):
        for ym, c, vals, la in res:
            acc.add(ym, c, vals)
            lat = la
    keys = sorted(acc.v)
    lf = nc.Dataset(SEA_FRAC_FILE)
    land = np.clip(np.asarray(lf["LANDFRAC"][0], np.float64), 0, 1).mean(-1)
    z = dict(ym=np.array(keys), lat=lat, land=land, src=np.array(f"{run}:{kind}"))
    for k in ("up", "sfc", "pr"):
        z[k] = np.stack([acc.v[ym][k] for ym in keys])
    np.savez_compressed(f"{OUT}/{name}.npz", **z)
    print(name, len(keys), keys[0], keys[-1], flush=True)


def _le_solin(f):
    with nc.Dataset(f) as d:
        return np.asarray(d["SOLIN"][:], np.float64).mean(-1), np.asarray(d["lat"][:], np.float64)


def solin_task(pool):
    fs = [f"{LE}/v3.LR.historical_0101/post/atm/180x360_aave/ts/monthly/5yr/SOLIN_{y}01_{y + 4}12.nc"
          for y in range(2005, 2011, 5)]
    res = pool.map(_le_solin, fs)
    x = np.concatenate([r[0] for r in res])
    clim = x.reshape(-1, 12, x.shape[-1]).mean(0)
    np.savez_compressed(f"{OUT}/solin.npz", clim=clim, lat=res[0][1], years=np.array([2005, 2014]))
    print("solin", clim.shape, flush=True)


ERA_Z = ["rsdt", "rsut", "rlut", "rsds", "rsus", "rlds", "rlus", "hfls", "hfss", "pr"]
ERA_G = ["tas", "pr", "rsdt", "rsut", "rlut"]


def _era_var(v):
    f = f"{OBS}/ERA5_1979-2025/{v}_197901_202512.nc"
    with nc.Dataset(f) as d:
        lat = np.asarray(d["lat"][:], np.float64)
        w = np.cos(np.deg2rad(lat))
        w = w / w.sum()
        nt = d.dimensions["time"].size
        zon = np.empty((nt, len(lat)))
        for i0 in range(0, nt, 24):
            x = np.asarray(d[v][i0:i0 + 24], np.float64)
            zon[i0:i0 + 24] = x.mean(-1)
        t = nc.num2date(np.asarray(d["time"][:]), d["time"].units, getattr(d["time"], "calendar", "standard"))
    ym = np.array([(x.year, x.month) for x in t])
    return v, zon, (zon * w).sum(1), lat, ym


def era5_task(pool):
    res = pool.map(_era_var, sorted(set(ERA_Z + ERA_G)))
    z = {}
    for v, zon, glb, lat, ym in res:
        if v in ERA_Z:
            z[f"zon_{v}"] = zon
        if v in ERA_G:
            z[f"glb_{v}"] = glb
        z["lat"], z["ym"] = lat, ym
    np.savez_compressed(f"{OUT}/era5.npz", **z)
    print("era5", {k: v.shape for k, v in z.items()}, flush=True)


def _glb(f, v, scale=1.0):
    with nc.Dataset(f) as d:
        x = np.ma.filled(np.ma.masked_invalid(d[v][:]).astype(np.float64), np.nan)
        lat = np.asarray(d["lat"][:], np.float64)
        t = nc.num2date(np.asarray(d["time"][:]), d["time"].units, getattr(d["time"], "calendar", "standard"))
    w = np.cos(np.deg2rad(lat))[:, None] * np.ones(x.shape[-1])
    g = np.array([np.nansum(xi * w) / np.sum(w * np.isfinite(xi)) for xi in x]) * scale
    return g, np.array([(q.year, q.month) for q in t])


def obsglb_task():
    z = {}
    g, ym = _glb(f"{OBS}/GPCP_v3.2/sat_gauge_precip_198301_202112.nc", "sat_gauge_precip")
    z["gpcp_pr"], z["gpcp_ym"] = g, ym
    for v in ("rsdt", "rsut", "rlut"):
        g, ym = _glb(f"{OBS}/ceres_ebaf_toa_v4.1/{v}_200101_201812.nc", v)
        z[f"ceres_{v}"], z["ceres_ym"] = g, ym
    np.savez_compressed(f"{OUT}/obsglb.npz", **z)
    print("obsglb", {k: v.shape for k, v in z.items()}, z["gpcp_pr"][:3], flush=True)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 32
    tasks = sys.argv[2:] or (list(RUNTASKS) + ["solin", "era5", "obsglb"])
    with Pool(n) as pool:
        for t in tasks:
            if t in RUNTASKS:
                run_task(t, pool)
            elif t == "solin":
                solin_task(pool)
            elif t == "era5":
                era5_task(pool)
            elif t == "obsglb":
                obsglb_task()


if __name__ == "__main__":
    main()
