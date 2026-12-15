#!/usr/bin/env python3
"""Historical CO2 on the piControl time axis, for ACE runs over E3SM piControl SST/ice (manuscript fig05c, 12-15).

v2 (12-15 08:30, user): CO2 from the E3SM inputdata GHG files (GHG_CMIP-1-2-0_Annual_Global_0000-2014_c20180105 and
GHG_CMIP_SSP245-1-2-1_Annual_Global_2015-2500_c20200807), each annual value placed at 01-01 00Z of its year and
linearly interpolated to the 6-hourly axis, which is how EAM uses them (checked against v3.LR.historical_0101.aigo
co2vmr, printed). Two files: start 1940 (piControl 0440 = 1940, OFFSET 1500) and start 1850 (0401 = 1850, OFFSET 1449);
the piControl SST/ice on disk (0401-0531) limits the 1850 start to 1850-1978.
(v1 used the 0101 output co2vmr directly, 1940-2025 only: ref/co2/forcing/pichist-0101-offset1500, superseded.)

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
GG = "/global/cfs/cdirs/e3sm/inputdata/atm/cam/ggas"
GHG_FILES = [f"{GG}/GHG_CMIP-1-2-0_Annual_Global_0000-2014_c20180105.nc", f"{GG}/GHG_CMIP_SSP245-1-2-1_Annual_Global_2015-2500_c20200807.nc"]
OFFSETS = {"1940": 1500, "1850": 1449}
UNITS = "days since 0001-01-01 00:00:00"
OUT = f"{C.EVAL}/ref/co2/forcing/pichist-inputdata-start{{start}}/global_mean_co2.nc"


def inputdata_co2():
    """{file: (years, mol/mol)} of the annual GHG file values (historical file incl. its 2015 point; SSP2-4.5)."""
    out = {}
    for f in GHG_FILES:
        with netCDF4.Dataset(f) as d:
            y = np.array([int(x) // 10000 for x in d["date"][:]])
            c = np.asarray(d["CO2"][:], float) * 1e-6
        k = (y >= 1800) & (y <= 2100)
        out[f] = (y[k], c[k])
    return out, None


SWITCH = (2015 - 1) * 365.0  # 2015-01-01 00Z: EAM uses the historical file before, the SSP2-4.5 file after (checked)


def co2_at(tcal, ys, _cs):
    """tcal: noleap days since 0001-01-01 of the calendar time; annual values anchored at 01-01 00Z of their year."""
    (hy, hc), (sy, sc) = ys[GHG_FILES[0]], ys[GHG_FILES[1]]
    tcal = np.asarray(tcal, float)
    return np.where(tcal < SWITCH, np.interp(tcal, (hy - 1) * 365.0, hc), np.interp(tcal, (sy - 1) * 365.0, sc))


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
    hfiles = [f"{HIST}.{y}-{m:02d}.nc" for y in (1940, 1960, 1990, 2014, 2015, 2024) for m in (1, 7, 12)]
    with Pool(32) as p:
        pic = p.map(read_pic, files)
        hist = p.map(read_hist, hfiles)
    t = np.concatenate([x[0] for x in pic])
    c_pic = np.concatenate([x[1] for x in pic])
    assert np.all(np.diff(t) == 0.25), "piControl time axis not uniform 6-hourly"
    assert np.all(c_pic == c_pic[0]), "piControl co2vmr not constant"
    ht = np.concatenate([x[0] for x in hist])
    hc = np.concatenate([x[1] for x in hist])
    ys, cs = inputdata_co2()
    ok = np.abs(ht - SWITCH) > 31  # the first days of 2015 (model restart at the scenario switch) excepted
    err = np.abs(co2_at(ht, ys, cs) - hc)[ok].max() * 1e6
    print(f"check vs 0101 co2vmr ({len(hfiles)} files, {ht.size} stamps): max |inputdata interp - model| = {err:.4f} ppm")
    assert err < 0.01, err
    with netCDF4.Dataset(files[0]) as d:
        lat, lon = d["lat"][:].filled(), d["lon"][:].filled()
        la = {k: d["lat"].getncattr(k) for k in d["lat"].ncattrs()}
        lo = {k: d["lon"].getncattr(k) for k in d["lon"].ncattrs()}
    for start, off in OFFSETS.items():
        co2 = co2_at(t + off * 365.0, ys, cs)
        yr = t / 365.0 + 1 + off
        print(f"start {start} (offset {off}): " + ", ".join(f"{y} {co2[(yr >= y) & (yr < y + 1)].mean() * 1e6:.2f}"
                                                           for y in (1850, 1940, 1960, 1990, 2014, 2024) if ((yr >= y) & (yr < y + 1)).any()))
        out = OUT.format(start=start)
        if "--write" not in sys.argv:
            continue
        if os.path.exists(out):
            sys.exit(f"refusing to overwrite {out}")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with netCDF4.Dataset(out + ".tmp", "w", format="NETCDF4") as o:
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
            vc.long_name = f"E3SM inputdata CO2 (historical + SSP2-4.5), piControl year + {off} = calendar year"
            vc.units = "mol/mol"
            vc[:] = co2
            o.description = __doc__.split("\n")[0]
            o.offset_years = off
            o.source_files = f"time axis: {PIC_RUN}/{PIC_PATTERN}; co2: {', '.join(GHG_FILES)}"
        os.replace(out + ".tmp", out)
        print("wrote", out)


if __name__ == "__main__":
    main()
