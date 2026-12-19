"""Observed states for the 2026 ENSO forecast, on the emulator's 180 x 360 grid and layers (notes/ENSO2026.md).

    /pscratch/sd/m/mahf708/enso2026/env/gr/bin/python -I build_obs.py era5|godas [YYYYMM ...]

era5   one instant (1 May or 1 November, 00 UTC) of the public ARCO-ERA5 archive: eight pressure-weighted EAM layers of T,
       U, V and total water (vapour + cloud liquid + ice), surface pressure, skin temperature, 2 m T and q, 10 m wind,
       SST and sea-ice cover.
godas  the five-day mean ending 30 April or 1 November (CPC GRIB file): T, S, U, V on the 19 ocean layers, and SSH.
Output <D>/obs/<src>_<YYYYMM>.nc (skips existing files).
"""
import datetime
import functools
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import netCDF4
import numpy as np

D = "/pscratch/sd/m/mahf708/enso2026"
ZARR = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
H0 = ("/pscratch/sd/m/mahf708/e3sm-members/v3.LR.historical_0101.aigo/run/"
      "v3.LR.historical_0101.aigo.eam.h0.1990-05.nc")
ATM_BOUNDS = [0, 25, 38, 46, 52, 56, 61, 69, 80]
OCN_BOUNDS = np.array([0, 20, 30, 40, 50, 80, 110, 140, 170, 230, 410, 530, 1020, 1080, 1720, 1980, 2820, 3380, 4620,
                       6380], float)
STARTS = [f"{y}{m}" for y in range(1980, 2027) for m in ("05", "11")]


def grid():
    with netCDF4.Dataset(H0) as d:
        return np.asarray(d["lat"][:], float), np.asarray(d["lon"][:], float)


def edges(c, lo=-90.0, hi=90.0):
    e = np.empty(c.size + 1)
    e[1:-1] = 0.5 * (c[1:] + c[:-1])
    e[0], e[-1] = (lo, hi) if c[0] < c[-1] else (hi, lo)
    return e


def overlap(se, de, sin):
    f = (lambda x: np.sin(np.deg2rad(x))) if sin else (lambda x: x)
    s0, s1 = np.minimum(se[:-1], se[1:]), np.maximum(se[:-1], se[1:])
    d0, d1 = np.minimum(de[:-1], de[1:]), np.maximum(de[:-1], de[1:])
    lo, hi = np.maximum(s0[None], d0[:, None]), np.minimum(s1[None], d1[:, None])
    return np.where(hi > lo, f(hi) - f(lo), 0.0)


def regrid(x, wlat, wlon, minfrac=0.2):
    """Area-weighted, ignoring missing source cells; missing where less than minfrac of the target cell is covered."""
    m = np.isfinite(x)
    num = wlat @ np.where(m, x, 0.0) @ wlon.T
    den = wlat @ m.astype(float) @ wlon.T
    full = wlat.sum(1)[:, None] * wlon.sum(1)[None]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > minfrac * full, num / den, np.nan)


def layer_mean(p, f, pint):
    """Mean of f (linear in p between levels, constant outside them) over each layer. p (k,), f (k, y, x),
    pint (n + 1, y, x)."""
    df = np.diff(f, axis=0) / np.diff(p)[:, None, None]
    cum = np.concatenate([np.zeros((1,) + f.shape[1:]),
                          np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(p)[:, None, None], axis=0)])
    k = np.clip(np.searchsorted(p, pint, side="right") - 1, 0, p.size - 2)
    take = lambda a, i: np.take_along_axis(a, i, axis=0)  # noqa: E731
    pin = np.clip(pint, p[0], p[-1])
    dp = pin - p[k]
    F = take(cum, k) + take(f, k) * dp + 0.5 * take(df, k) * dp**2
    F = F + np.minimum(pint - p[0], 0) * f[:1] + np.maximum(pint - p[-1], 0) * f[-1:]
    return np.diff(F, axis=0) / np.diff(pint, axis=0)


def write(path, fields, attrs):
    lat, lon = grid()
    with netCDF4.Dataset(path + ".tmp", "w") as d:
        d.createDimension("lat", lat.size)
        d.createDimension("lon", lon.size)
        d.createVariable("lat", "f8", ("lat",))[:] = lat
        d.createVariable("lon", "f8", ("lon",))[:] = lon
        for k, v in fields.items():
            d.createVariable(k, "f4", ("lat", "lon"), zlib=True, complevel=1)[:] = v.astype(np.float32)
        d.setncatts(attrs)
    os.replace(path + ".tmp", path)


def era5(ym):
    out = f"{D}/obs/era5_{ym}.nc"
    if os.path.exists(out):
        return ym, "exists"
    import zarr
    g = zarr.open_group(ZARR, mode="r", storage_options={"token": "anon"})
    t = datetime.datetime(int(ym[:4]), int(ym[4:]), 1)
    i = int((t - datetime.datetime(1900, 1, 1)).total_seconds() // 3600)
    assert int(g["time"][i]) == i
    lat, lon = grid()
    slat, slon = np.asarray(g["latitude"][:], float), np.asarray(g["longitude"][:], float)
    wlat = overlap(edges(slat), edges(lat), True)
    # periodic longitude: the source cell centred on 0 E is split at the date line of the grid
    se = np.concatenate([slon - 0.125, [359.875, 360.125]])
    wlon = overlap(se, np.concatenate([lon - 0.5, [lon[-1] + 0.5]]), False)
    wlon[:, 0] += wlon[:, -1]
    wlon = wlon[:, :-1]
    rg = lambda x: regrid(np.asarray(x, float), wlat, wlon)  # noqa: E731
    r3 = lambda n: np.stack([rg(z) for z in g[n][i]])  # noqa: E731
    p = np.asarray(g["level"][:], float) * 100.0
    f = {"T": r3("temperature"), "U": r3("u_component_of_wind"), "V": r3("v_component_of_wind"),
         "STW": r3("specific_humidity") + r3("specific_cloud_liquid_water_content")
         + r3("specific_cloud_ice_water_content")}
    ps = rg(g["surface_pressure"][i])
    with netCDF4.Dataset(H0) as d:
        hyai, hybi, p0 = np.asarray(d["hyai"][:], float), np.asarray(d["hybi"][:], float), float(d["P0"][...])
    pint = hyai[ATM_BOUNDS][:, None, None] * p0 + hybi[ATM_BOUNDS][:, None, None] * ps[None]
    o = {"PS": ps, "TS": rg(g["skin_temperature"][i]), "Tat2m": rg(g["2m_temperature"][i]),
         "Uat10m": rg(g["10m_u_component_of_wind"][i]), "Vat10m": rg(g["10m_v_component_of_wind"][i]),
         "sst": rg(g["sea_surface_temperature"][i]), "ice": rg(g["sea_ice_cover"][i])}
    td = np.asarray(g["2m_dewpoint_temperature"][i], float)
    e = 611.21 * np.exp(17.502 * (td - 273.16) / (td - 32.19))
    o["Qat2m"] = rg(0.621981 * e / (np.asarray(g["surface_pressure"][i], float) - 0.378019 * e))
    for n, x in f.items():
        for k, z in enumerate(layer_mean(p, x, pint)):
            o[f"{n}_{k}"] = z
    for n in o:
        assert np.isfinite(o[n]).all() or n in ("sst", "ice"), (ym, n)
    write(out, o, {"source": f"ARCO-ERA5 {t} UTC", "created_by": "eval/enso2026/build_obs.py"})
    return ym, "ok"


def read_grib(path, date):
    import eccodes as ec
    want = {13: "temperature", 88: "salinity", 49: "u", 50: "v", 198: "ssh"}  # NCEP parameter table
    out = {}
    with open(path, "rb") as fh:
        while True:
            h = ec.codes_grib_new_from_file(fh)
            if h is None:
                break
            name = ec.codes_get(h, "indicatorOfParameter")
            if name in want:
                ni, nj = ec.codes_get(h, "Ni"), ec.codes_get(h, "Nj")
                assert ec.codes_get(h, "dataDate") == date, (path, ec.codes_get(h, "dataDate"))
                ec.codes_set(h, "missingValue", 1e20)
                v = ec.codes_get_values(h).reshape(nj, ni)
                a = np.where(np.abs(v) > 1e10, np.nan, v)
                la = (ec.codes_get(h, "latitudeOfFirstGridPointInDegrees"),
                      ec.codes_get(h, "latitudeOfLastGridPointInDegrees"),
                      ec.codes_get(h, "longitudeOfFirstGridPointInDegrees"))
                # T, S and SSH at cell centres; U and V at the north-east corners (half a cell to the east)
                assert la == ((-74.0, 64.999, 1.0) if name in (49, 50) else (-74.5, 64.499, 0.5)), la
                key = float(ec.codes_get(h, "level")) if name != 198 else -1.0
                out.setdefault(want[name], {})[key] = a
            ec.codes_release(h)
    return out


def godas(ym, day=None):
    """day: month and day the five-day mean ends on (default 0430 or 1101; 0415 is the early-ocean test)."""
    tag = "" if day is None else f"_{day}"
    day = day or ("0430" if ym[4:] == "05" else "1101")
    out = f"{D}/obs/godas{tag}_{ym}.nc"
    if os.path.exists(out):
        return ym, "exists"
    f = read_grib(f"{D}/pentad/godas.P.{ym[:4]}{day}.grb", int(ym[:4] + day))
    with netCDF4.Dataset(f"{D}/godas/pottmp.1980.nc") as d:  # the same 418 x 360 grid, uneven in latitude
        slat, slon = np.asarray(d["lat"][:], float), np.asarray(d["lon"][:], float)
        lev = np.asarray(d["level"][:], float)
    lat, lon = grid()
    assert np.allclose(slon, lon)
    se = edges(slat, slat[0] - 0.5, slat[-1] + 0.1665)
    wlat, wlon = overlap(se, edges(lat), True), np.eye(360)
    vlat = np.linspace(-74.0, 64.999, slat.size)  # velocity rows as labelled in the files (PSL's ucur files agree)
    ue = edges(vlat, vlat[0] - 1 / 6, vlat[-1] + 1 / 6)
    ulat, ulon = overlap(ue, edges(lat), True), 0.5 * (np.eye(360) + np.roll(np.eye(360), -1, axis=1))
    ze = np.concatenate([[0.0], 0.5 * (lev[1:] + lev[:-1]), [lev[-1] + 0.5 * (lev[-1] - lev[-2])]])
    wz = overlap(ze, OCN_BOUNDS, False)
    o = {"ssh": regrid(f["ssh"][-1.0], wlat, wlon)}
    for src, dst in (("temperature", "temperatureCoarsened"), ("salinity", "salinityCoarsened"),
                     ("u", "velocityZonalCoarsened"), ("v", "velocityMeridionalCoarsened")):
        assert np.allclose(sorted(f[src]), lev, atol=1.0), (ym, src)
        mid = np.nanmean(f[src][min(f[src])])
        assert {"temperature": 280 < mid < 300, "salinity": 0.03 < mid < 0.04}.get(src, abs(mid) < 0.2), (ym, src, mid)
        x = np.stack([f[src][z] for z in sorted(f[src])])
        m = np.isfinite(x)
        num, den = np.tensordot(wz, np.where(m, x, 0.0), 1), np.tensordot(wz, m.astype(float), 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            c = np.where(den > 0, num / den, np.nan)
        for k in range(19):
            o[f"{dst}_{k}"] = regrid(c[k], *((ulat, ulon) if src in "uv" else (wlat, wlon)))
        if src == "temperature":
            o["sst"] = regrid(x[0], wlat, wlon)
    write(out, o, {"source": f"GODAS five-day mean ending {ym[:4]}{day}", "created_by": "eval/enso2026/build_obs.py"})
    return ym, "ok"


def main():
    src, yms = sys.argv[1], sys.argv[2:] or STARTS
    os.makedirs(f"{D}/obs", exist_ok=True)
    bad = 0
    with ProcessPoolExecutor(int(os.environ.get("NPROC", "8"))) as ex:
        fn = {"era5": era5, "godas": godas, "godas0415": functools.partial(godas, day="0415")}[src]
        futs = {ym: ex.submit(fn, ym) for ym in yms if src != "godas0415" or ym.endswith("05")}
        for ym, fu in futs.items():
            try:
                print(*fu.result(), flush=True)
            except Exception as e:  # noqa: BLE001
                bad += 1
                print(ym, "FAILED", repr(e)[:300], flush=True)
    sys.exit(bad > 0)


if __name__ == "__main__":
    main()
