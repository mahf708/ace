#!/usr/bin/env python3
"""Monthly means, 1979-2014, of six E3SMv3 simulations on the emulator grid (0101, 0201, 0051c, 0151c, 0251c, 0301c), written like
fme's monthly_mean_target.nc so that the code that scores rc3 reads them unchanged (fig02_mean_climate.py, e3sm_members.py).
    srun -N 6 --ntasks-per-node=1 -c 256 python -I eval/diag/manuscript/e3sm_monthly.py    (one member per task)
 -> eval/diag/cache/e3sm-monthly/<member>/{atmosphere,ocean}/monthly_mean_target.nc"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import netCDF4 as nc
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
from ohc_members import CASE  # noqa: E402

EV = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
OUT, ROOT, Y0, Y1 = f"{EV}/diag/cache/e3sm-monthly", "/pscratch/sd/m/mahf708/e3sm-members", 1979, 2014
ATM = {"surface_precipitation_rate": ("PRECT", 1000.), "frozen_precipitation_rate": ("PRECST", 1000.)}
ATM.update({v: (v, 1.) for v in ("Tat2m", "TS", "FLUT", "FSNS", "FLDS", "FLUS", "LHFLX", "SHFLX", "TAUX", "TAUY", "PS", "FSUTOA", "SOLIN")})


def fields(d, names):
    o, n = {}, len(d.dimensions["time"])
    for k, (v, s) in names.items():
        x = np.ma.filled(d[v][:].astype(float), np.nan)
        x[np.abs(x) > 1e19] = np.nan
        o[k] = (x.mean(0) * s).astype(np.float32)
    return o, n


def month(a):
    m, y, mo = a
    p = f"{ROOT}/{CASE[m]}/run/{CASE[m]}"
    with nc.Dataset(f"{p}.eam.h0.{y:04d}-{mo:02d}.nc") as d:
        A, na = fields(d, ATM)
        lat, lon = np.asarray(d["lat"][:], float), np.asarray(d["lon"][:], float)
    with nc.Dataset(f"{p}.mpaso.hist.am.fmeDerivedFields5D.{y:04d}-{mo:02d}.remapped.nc") as d:
        O, no = fields(d, {"sst": ("sst", 1.)})
    O["sst"] = O["sst"] + np.float32(273.15)
    with nc.Dataset(f"{p}.mpassi.hist.am.fmeSeaiceDerivedFields5D.{y:04d}-{mo:02d}.remapped.nc") as d:
        O.update(fields(d, {"ocean_sea_ice_fraction": ("iceAreaTotal", 1.)})[0])
    return A, na, O, no, lat, lon


def write(path, R, j, yms):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with nc.Dataset(path + ".tmp", "w") as d:
        for n, s in (("sample", 1), ("time", len(R)), ("lat", 180), ("lon", 360)):
            d.createDimension(n, s)
        d.createVariable("lat", "f8", ("lat",))[:] = R[0][4]
        d.createVariable("lon", "f8", ("lon",))[:] = R[0][5]
        t = d.createVariable("valid_time", "f8", ("sample", "time"))
        t.units, t.calendar = "days since 1940-01-01 00:00:00", "noleap"
        cum = np.r_[0, np.cumsum([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30])]
        t[0] = [(y - 1940) * 365 + cum[mo - 1] + 14 for y, mo in yms]
        d.createVariable("counts", "i8", ("sample", "time"))[0] = [r[j + 1] for r in R]
        for k in R[0][j]:
            d.createVariable(k, "f4", ("sample", "time", "lat", "lon"), fill_value=np.float32(1e20))[0] = np.ma.masked_invalid(np.stack([r[j][k] for r in R]))
    os.replace(path + ".tmp", path)


if __name__ == "__main__":
    m = list(CASE)[int(os.environ.get("SLURM_PROCID", 0))]
    yms = [(y, mo) for y in range(Y0, Y1 + 1) for mo in range(1, 13)]
    with ProcessPoolExecutor(64) as ex:
        R = list(ex.map(month, [(m, *q) for q in yms]))
    low = [(q, r[1], r[3]) for q, r in zip(yms, R) if r[3] < 5 or r[1] < 112]
    print(m, "months", len(R), "short months", low, flush=True)
    write(f"{OUT}/{m}/atmosphere/monthly_mean_target.nc", R, 0, yms)
    write(f"{OUT}/{m}/ocean/monthly_mean_target.nc", R, 2, yms)
    print(m, "written", flush=True)
