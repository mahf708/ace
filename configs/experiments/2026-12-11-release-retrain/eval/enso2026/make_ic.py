"""Anomaly starting states for the 2026 ENSO forecast and its 1980-2025 hindcasts (notes/ENSO2026.md).

    python -I make_ic.py clim            E3SM and observed 1980-2018 climates of the two start dates
    python -I make_ic.py build [YYYYMM]  state = E3SM climate + (observed - observed climate), then bounds
VARIANT=full (default), nouv (no observed current anomalies) or early (May starts: ocean of 11-15 April), as an
environment variable; the last two write to <D>/ic-<variant>.

Writes <D>/clim/{model,obs}_{05,11}.nc, <D>/ic/<YYYYMM>/{atmosphere,ocean}_ic.nc (10 identical samples) and
<D>/ic/<YYYYMM>/diag.json.
"""
import datetime
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import cftime
import netCDF4
import numpy as np

D = "/pscratch/sd/m/mahf708/enso2026"
CASE = "v3.LR.historical_0101.aigo"
RD = f"/pscratch/sd/m/mahf708/e3sm-members/{CASE}/run"
CLIM_YEARS = range(1980, 2019)
STARTS = [f"{y}{m}" for y in range(1980, 2027) for m in ("05", "11")]
NMEM = 10
VARIANT = os.environ.get("VARIANT", "full")
assert VARIANT in ("full", "nouv", "early")
IC = f"{D}/ic" + ("" if VARIANT == "full" else f"-{VARIANT}")
EARLY = "_0415" if VARIANT == "early" else ""
NPROC = int(os.environ.get("NPROC", "16"))
ATM = ["PS", "TS"] + [f"{v}_{k}" for v in ("T", "STW", "U", "V") for k in range(8)] + ["Qat2m", "Uat10m", "Vat10m",
                                                                                      "Tat2m"]
FOUR = ("temperatureCoarsened", "salinityCoarsened", "velocityZonalCoarsened", "velocityMeridionalCoarsened")
OCN = [f"{v}_{k}" for v in FOUR for k in range(19)] + ["sst", "ssh", "ocean_sea_ice_fraction", "iceVolumeTotal"]
# observed anomalies are used down to 1080 m; below that the state is the E3SM climate
DEPTH_W = np.array([1.0] * 12 + [0.5] + [0.0] * 6)


def nan(v):
    return np.ma.filled(np.ma.asarray(v).astype(np.float64), np.nan)


def grid():
    with netCDF4.Dataset(f"{RD}/{CASE}.eam.h0.1990-05.nc") as d:
        return np.asarray(d["lat"][:], float), np.asarray(d["lon"][:], float)


def rec(path, name, t):
    with netCDF4.Dataset(path) as d:
        tt = np.asarray(d["time"][:], float)
        i = int(np.argmin(np.abs(tt - t)))
        return nan(d[name][i]) if abs(tt[i] - t) < 1e-6 else None


def model_state(ym):
    """E3SM 0101 at the start: 6-hourly atmosphere record; five-day ocean records (1 Nov: 0.2 x 28 Oct + 0.8 x 2 Nov)."""
    y, m = int(ym[:4]), int(ym[4:])
    s = cftime.DatetimeNoLeap(y, m, 1)
    ta, to = (s - cftime.DatetimeNoLeap(1850, 1, 1)).days, (s - cftime.DatetimeNoLeap(1940, 1, 1)).days
    out = {}
    for n in ATM:
        out[n] = rec(f"{RD}/{CASE}.eam.h0.{y:04d}-{m:02d}.nc", n, ta)
        assert out[n] is not None, (ym, n)
    lo = (to // 5) * 5
    ws = {to: 1.0} if lo == to else {lo: 1 - (to - lo) / 5, lo + 5: (to - lo) / 5}
    for n in OCN:
        f, v = (("mpaso.hist.am.fmeDepthCoarsening5D", n) if "Coarsened" in n else
                ("mpaso.hist.am.fmeDerivedFields5D", n) if n in ("sst", "ssh") else
                ("mpassi.hist.am.fmeSeaiceDerivedFields5D", "iceAreaTotal" if "fraction" in n else n))
        acc = 0.0
        for t, w in ws.items():
            c = cftime.DatetimeNoLeap(1940, 1, 1) + datetime.timedelta(days=int(t))
            for k in (0, -1, 1):
                mm = c.year * 12 + c.month - 1 + k
                p = f"{RD}/{CASE}.{f}.{mm // 12:04d}-{mm % 12 + 1:02d}.remapped.nc"
                a = rec(p, v, t) if os.path.exists(p) else None
                if a is not None:
                    break
            assert a is not None, (ym, n, t)
            acc = acc + w * a
        out[n] = acc + (273.15 if n == "sst" else 0.0)
    return out


def obs_state(ym):
    o = {}
    with netCDF4.Dataset(f"{D}/obs/era5_{ym}.nc") as d:
        for n in ATM + ["sst", "ice"]:
            o["era5_sst" if n == "sst" else n] = nan(d[n][:])
    with netCDF4.Dataset(f"{D}/obs/godas{EARLY}_{ym}.nc") as d:
        for n in d.variables:
            if n not in ("lat", "lon"):
                o[n] = nan(d[n][:]) * (1000.0 if n.startswith("salinity") else 1.0)
    return o


def save(path, f):
    lat, lon = grid()
    with netCDF4.Dataset(path + ".tmp", "w") as d:
        for n, c in (("lat", lat), ("lon", lon)):
            d.createDimension(n, c.size)
            d.createVariable(n, "f8", (n,))[:] = c
        for k, v in f.items():
            d.createVariable(k, "f8", ("lat", "lon"), zlib=True, complevel=1)[:] = v
        d.years = f"{CLIM_YEARS.start}-{CLIM_YEARS.stop - 1}"
    os.replace(path + ".tmp", path)


def clim():
    os.makedirs(f"{D}/clim", exist_ok=True)
    with ProcessPoolExecutor(NPROC) as ex:
        for m in ("05", "11") if not EARLY else ("05",):
            for kind, fn in (("model", model_state), ("obs", obs_state)):
                path = f"{D}/clim/{kind}{EARLY if kind == 'obs' else ''}_{m}"
                if os.path.exists(f"{path}.nc"):
                    continue
                tot, cnt, low = {}, {}, {}
                for s in ex.map(fn, [f"{y}{m}" for y in CLIM_YEARS]):
                    for k, v in s.items():
                        g = np.isfinite(v)
                        tot[k] = tot.get(k, 0.0) + np.where(g, v, 0.0)
                        cnt[k] = cnt.get(k, 0) + g
                        low[k] = min(low.get(k, np.inf), float(np.nanmin(v)))
                # a cell needs every year (a partly missing cell would bias the mean)
                with np.errstate(invalid="ignore", divide="ignore"):
                    f = {k: np.where(cnt[k] == len(CLIM_YEARS), tot[k] / cnt[k], np.nan) for k in tot}
                with open(f"{path}_min.json", "w") as fh:
                    json.dump(low, fh, indent=1)
                save(f"{path}.nc", f)
                print(m, kind, len(f), flush=True)


def spread_in(a, mask, n=2):
    """Extend an anomaly into ocean cells without data next to cells with data (n rings); the rest stays missing.
    Only through ocean cells, so nothing crosses an isthmus."""
    a = np.where(mask, a, np.nan)
    for _ in range(n):
        s, c = np.zeros_like(a), np.zeros_like(a)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                b = np.roll(a, (dy, dx), (0, 1))
                if dy:
                    b[0 if dy == 1 else -1] = np.nan
                g = np.isfinite(b)
                s += np.where(g, b, 0.0)
                c += g
        new = np.isnan(a) & mask & (c > 0)
        a[new] = s[new] / c[new]
    return a


def box(x, lat, lon, la=5.0, lo=(190.0, 240.0)):
    w = np.cos(np.deg2rad(lat))[:, None] * ((np.abs(lat) <= la)[:, None] & ((lon >= lo[0]) & (lon <= lo[1]))[None])
    g = np.isfinite(x) & (w > 0)
    return float((np.where(g, x, 0.0) * w).sum() / (w * g).sum())


def build(ym):
    lat, lon = grid()
    m = ym[4:]
    load = lambda p: {k: nan(v[:]) for k, v in netCDF4.Dataset(p).variables.items() if k not in ("lat", "lon")}  # noqa: E731
    mc, oc, o = load(f"{D}/clim/model_{m}.nc"), load(f"{D}/clim/obs{EARLY}_{m}.nc"), obs_state(ym)
    with open(f"{D}/clim/model_{m}_min.json") as fh:
        low = json.load(fh)
    an = {k: o[k] - oc[k] for k in o}
    sea = np.isfinite(mc["sst"])
    clip, st = {}, {}
    # full GODAS anomaly between 65 S and 60 N, none beyond 70 S and 64 N
    wy = np.clip(np.minimum((lat + 70) / 5, (64 - lat) / 4), 0, 1)[:, None]
    for n in ATM:
        a = np.zeros_like(mc[n]) if n in ("STW_0", "STW_1") else an[n]
        st[n] = mc[n] + a
        if n == "Qat2m" or n.startswith("STW"):
            floor = 0.05 * mc[n]  # an additive moisture anomaly may not dry a cell below 5 % of the climate value
            clip[n] = int((st[n] < floor).sum())
            st[n] = np.maximum(st[n], floor)
    era = np.nan_to_num(spread_in(an["era5_sst"], sea))
    sst = np.where(np.isfinite(g := spread_in(an["sst"], sea)), wy * np.nan_to_num(g) + (1 - wy) * era, era)
    for n in OCN[:76]:
        v, k = n.rsplit("_", 1)
        wet = np.isfinite(mc[n])
        a = spread_in(an[n], wet)
        w = wy * DEPTH_W[int(k)]
        if VARIANT == "nouv" and v.startswith("velocity"):
            w = w * 0.0
        if n == "temperatureCoarsened_0":
            a = np.where(np.isfinite(a), w * np.nan_to_num(a) + (1 - w) * era, era)
        else:
            a = w * np.nan_to_num(a)
        st[n] = np.where(wet, mc[n] + a, np.nan)
    st["sst"] = np.where(sea, mc["sst"] + sst, np.nan)
    a = wy * np.nan_to_num(spread_in(an["ssh"], sea))
    area = np.cos(np.deg2rad(lat))[:, None] * sea
    st["ssh"] = np.where(sea, mc["ssh"] + a - (a * area).sum() / area.sum(), np.nan)  # no change of global-mean level
    for n in ["sst"] + [f"{v}_{k}" for v in FOUR[:2] for k in range(19)]:
        clip[n] = int((st[n] < low[n]).sum())
        st[n] = np.maximum(st[n], low[n])
    c0 = mc["ocean_sea_ice_fraction"]
    ice = c0 + np.nan_to_num(spread_in(an["ice"], np.isfinite(c0)))
    clip["ice_low"], clip["ice_high"] = int((ice < 0).sum()), int((ice > 1).sum())
    # no ice on warm water: the ocean model's own limiter, all ice kept to 2 K above freezing and none beyond 8 K
    excess = np.nan_to_num(st["sst"] - (273.15 - 0.054 * st["salinityCoarsened_0"]))
    ramp = np.clip((8.0 - excess) / 6.0, 0, 1)
    clip["ice_warm"] = int(((ramp < 1) & (ice > 0.01)).sum())
    ice = np.where(np.isfinite(c0), np.clip(ice, 0, 1) * ramp, np.nan)
    ice = np.where(ice < 0.01, np.where(np.isfinite(c0), 0.0, np.nan), ice)
    with np.errstate(invalid="ignore", divide="ignore"):
        h = np.where(c0 > 0.05, mc["iceVolumeTotal"] / c0, 0.5)  # E3SM mean thickness; 0.5 m where ice is normally absent
    st["ocean_sea_ice_fraction"] = ice
    st["iceVolumeTotal"] = np.where(np.isfinite(mc["iceVolumeTotal"]), ice * h, np.nan)
    for n in ATM + OCN:
        assert (np.isnan(st[n]) == np.isnan(mc[n])).all(), (ym, n)
    out = f"{IC}/{ym}"
    os.makedirs(out, exist_ok=True)
    t = cftime.DatetimeNoLeap(int(ym[:4]), int(m), 1)
    units = "days since 1940-01-01 00:00:00"
    for comp, names in (("atmosphere", ATM), ("ocean", OCN)):
        p = f"{out}/{comp}_ic.nc"
        with netCDF4.Dataset(p + ".tmp", "w") as d:
            d.createDimension("sample", NMEM)
            for n, c in (("lat", lat), ("lon", lon)):
                d.createDimension(n, c.size)
                d.createVariable(n, "f8", (n,))[:] = c
            v = d.createVariable("time", "f8", ("sample",))
            v.units, v.calendar = units, "noleap"
            v[:] = netCDF4.date2num([t] * NMEM, units, calendar="noleap")
            for n in names:
                d.createVariable(n, "f4", ("sample", "lat", "lon"), zlib=True, complevel=1)[:] = np.repeat(
                    st[n][None].astype(np.float32), NMEM, axis=0)
            d.source = "E3SM 0101 1980-2018 climate + (ERA5, GODAS anomaly about 1980-2018); eval/enso2026/make_ic.py"
        os.replace(p + ".tmp", p)
    diag = {"nino34_anom_godas": box(an["sst"], lat, lon), "nino34_anom_era5": box(an["era5_sst"], lat, lon),
            "nino34_abs_godas": box(o["sst"], lat, lon), "nino34_abs_era5": box(o["era5_sst"], lat, lon),
            "nino34_state": box(st["sst"], lat, lon), "nino34_e3sm_clim": box(mc["sst"], lat, lon),
            "t_50_110m_eq_anom": box(np.nanmean([an["temperatureCoarsened_4"], an["temperatureCoarsened_5"]], 0), lat,
                                     lon, 5.0, (140.0, 280.0)),
            "clipped": {k: v for k, v in clip.items() if v}}
    nb = [k for k in ("temperatureCoarsened", "salinityCoarsened")]
    dz = np.array([20, 10, 10, 10, 30, 30, 30, 30, 60, 70], float)  # 0-300 m
    for tag, f in (("obs", an), ("state", {f"{nb[0]}_{k}": st[f"{nb[0]}_{k}"] - mc[f"{nb[0]}_{k}"] for k in range(10)})):
        t300 = sum(d * f[f"{nb[0]}_{k}"] for k, d in enumerate(dz)) / dz.sum()
        diag[f"t300_eq_{tag}"] = box(t300, lat, lon, 5.0, (130.0, 280.0))
        diag[f"t300_west_{tag}"], diag[f"t300_east_{tag}"] = (box(t300, lat, lon, 5.0, b) for b in ((130., 190.), (210., 280.)))
    # density inversions in the upper 400 m of the tropical Pacific (linear equation of state), state and E3SM climate
    trop = (np.abs(lat) <= 20)[:, None] & ((lon >= 130) & (lon <= 280))[None]
    for tag, f in (("state", st), ("clim", mc)):
        rho = np.stack([-0.3 * f[f"{nb[0]}_{k}"] + 0.76 * f[f"{nb[1]}_{k}"] for k in range(10)])
        dr = np.diff(rho, axis=0)[:, trop]
        diag[f"inversions_{tag}"] = float((dr[np.isfinite(dr)] < -0.05).mean())
    with open(f"{out}/diag.json", "w") as fh:
        json.dump(diag, fh, indent=1)
    return ym, diag


def main():
    if sys.argv[1] == "clim":
        return clim()
    yms = sys.argv[2:] or STARTS
    with ProcessPoolExecutor(min(NPROC, len(yms))) as ex:
        for ym, g in ex.map(build, yms):
            print(ym, *(f"{k}={g[k]:.2f}" for k in list(g)[:7]), "clipped", sum(g["clipped"].values()), flush=True)


if __name__ == "__main__":
    main()
