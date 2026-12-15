#!/usr/bin/env python3
"""Historical CO2 on the piControl time axis, for ACE runs over E3SM piControl SST/ice (manuscript fig05c, 12-15).

The like-for-like counterpart of E3SM piClim-histall/histGHG (preindustrial SST, evolving forcing): ACE alone on
v3.LR.piControl.aigo SST/ice, with global_mean_co2 following v3.LR.historical_0101.aigo co2vmr. piControl model year
Y is mapped to calendar year Y + OFFSET_YEARS (0440 -> 1940, ..., 0525 -> 2025); both calendars are noleap, so the
6-hourly CO2 record is copied time step for time step. Before 0440-01-01 the 1940-01-01 value is used, after 2025 the
last value (the runs only cover 0440-01-06 .. 0525-01-06).

Format as O/scripts/idealized_co2/make_forcing.py v2: one netCDF holding global_mean_co2(time) on exactly the 6-hourly
time axis of the piControl eam.h0 files the configs read, plus eam lat/lon and an unwritten time x lat x lon template
(fme infers the horizontal coordinates from a >= 3-D variable). The configs merge it after the eam.h0 member, whose
co2vmr is then not renamed, so global_mean_co2 comes from this file only.

    python -I eval/make_pichist_forcing.py [--write]     (refuses to overwrite)
"""
import glob
import os
import sys
from multiprocessing import Pool

import netCDF4
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import common as C  # noqa: E402

PIC_RUN = "/global/cfs/cdirs/e3smdata/simulations/v3.LR.piControl.aigo/run"
PIC_PATTERN = "v3.LR.piControl.aigo.eam.h0.0[45][0-9][0-9]-*.nc"  # 0401-01 .. 0531-01, as the configs read
HIST = f"{C.MEMBER_ROOT}/v3.LR.historical_0101.aigo/run/v3.LR.historical_0101.aigo.eam.h0"
OFFSET_YEARS = 1500
UNITS = "days since 0001-01-01 00:00:00"
OUT = f"{C.EVAL}/ref/co2/forcing/pichist-0101-offset1500/global_mean_co2.nc"


def read_pic(f):
    with netCDF4.Dataset(f) as d:
        assert d["time"].units == UNITS and d["time"].calendar == "noleap", f
        return d["time"][:].filled(), d["co2vmr"][:].filled()


def read_hist(f):
    with netCDF4.Dataset(f) as d:
        assert d["time"].calendar == "noleap", f
        t = netCDF4.date2num(netCDF4.num2date(d["time"][:], d["time"].units, "noleap"), UNITS, "noleap")
        return np.asarray(t, float), d["co2vmr"][:].filled()


def main():
    files = sorted(glob.glob(f"{PIC_RUN}/{PIC_PATTERN}"))
    hfiles = [f"{HIST}.{y}-{m:02d}.nc" for y in range(1940, 2026) for m in range(1, 13)]
    with Pool(32) as p:
        pic = p.map(read_pic, files)
        hist = p.map(read_hist, hfiles)
    t = np.concatenate([x[0] for x in pic])
    c_pic = np.concatenate([x[1] for x in pic])
    assert np.all(np.diff(t) == 0.25), "piControl time axis not uniform 6-hourly"
    assert np.all(c_pic == c_pic[0]), "piControl co2vmr not constant"
    ht = np.concatenate([x[0] for x in hist])
    hc = np.concatenate([x[1] for x in hist])
    assert np.all(np.diff(ht) > 0)
    shifted = ht - OFFSET_YEARS * 365.0
    co2 = np.interp(t, shifted, hc)  # identical 6-h stamps where covered; ends held constant
    on_grid = np.isin(t, shifted).mean()
    with netCDF4.Dataset(files[0]) as d:
        lat, lon = d["lat"][:].filled(), d["lon"][:].filled()
        la = {k: d["lat"].getncattr(k) for k in d["lat"].ncattrs()}
        lo = {k: d["lon"].getncattr(k) for k in d["lon"].ncattrs()}
    yr = t / 365.0 + 1 + OFFSET_YEARS
    for y in (1940, 1960, 1990, 2014, 2024):
        s = (yr >= y) & (yr < y + 1)
        print(f"  {y}: {co2[s].mean() * 1e6:.2f} ppm")
    print(f"{len(files)} pic files, {t.size} times; {len(hfiles)} hist files; {on_grid:.4f} of pic stamps on the shifted"
          f" hist axis; piControl {c_pic[0] * 1e6:.3f} ppm; 1940-01-06 value {co2[np.searchsorted(t, (440 - 1) * 365 + 5)] * 1e6:.3f}")
    if "--write" not in sys.argv:
        return
    if os.path.exists(OUT):
        sys.exit(f"refusing to overwrite {OUT}")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with netCDF4.Dataset(OUT + ".tmp", "w", format="NETCDF4") as o:
        o.createDimension("time", t.size)
        o.createDimension("lat", lat.size)
        o.createDimension("lon", lon.size)
        vt = o.createVariable("time", "f8", ("time",))
        vt.units, vt.calendar, vt.long_name = UNITS, "noleap", "time"
        vt[:] = t
        for nm, arr, at in (("lat", lat, la), ("lon", lon, lo)):
            vv = o.createVariable(nm, "f8", (nm,))
            vv.setncatts(at)
            vv[:] = arr
        tv = o.createVariable("co2_grid_template", "f4", ("time", "lat", "lon"), fill_value=0.0,
                              chunksizes=(1024, lat.size, lon.size))
        tv.long_name = "never written (fill 0); only lets fme infer the lat/lon coordinates of this file"
        vc = o.createVariable("global_mean_co2", "f8", ("time",))
        vc.long_name = "co2 volume mixing ratio: v3.LR.historical_0101 co2vmr shifted by -1500 years"
        vc.units = "mol/mol"
        vc[:] = co2
        o.description = __doc__.split("\n")[0]
        o.offset_years = OFFSET_YEARS
        o.source_files = f"time axis: {PIC_RUN}/{PIC_PATTERN}; co2: {HIST}.1940-01..2025-12"
    os.replace(OUT + ".tmp", OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
