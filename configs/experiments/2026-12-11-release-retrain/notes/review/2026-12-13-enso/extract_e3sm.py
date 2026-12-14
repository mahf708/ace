"""E3SM raw members (read-only): monthly box series 1940-01..2065-01 from the MPAS-O fmeDerivedFields5D files
(5-day means on the 1-deg grid; monthly = mean of the records in each monthly file).

usage: python -I extract_e3sm.py MEMBER   (e.g. 0101)  -> data/e3sm-<MEMBER>.npz
Fields: sst, ssh, windStressZonal (wsz, N m-2, + eastward on the ocean), surfaceHeatFluxTotal (qnet, + into ocean),
shortWaveHeatFlux (sw), latentHeatFlux (lh, + into ocean) box means for BOXES; plus wsz meridional profile
averaged 160-210E (lat 20S-20N) and zonal profiles of wsz and sst averaged 5S-5N (lon 120-290E). Raw (not anomalies).
"""
import glob
import os
import sys

import netCDF4
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import BOXES, MAP, box_index, wmean  # noqa: E402

BASE = "/pscratch/sd/m/mahf708/e3sm-members"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
V = {"sst": "sst", "ssh": "ssh", "wsz": "windStressZonal", "qnet": "surfaceHeatFluxTotal",
     "sw": "shortWaveHeatFlux", "lh": "latentHeatFlux"}


def main(mem):
    d = [p for p in glob.glob(f"{BASE}/v3.LR.historical_{mem}.*/run")][0]
    fs = sorted(glob.glob(f"{d}/*fmeDerivedFields5D.*.remapped.nc"))
    with netCDF4.Dataset(fs[0]) as ds:
        lat, lon = ds["lat"][:].data, ds["lon"][:].data
    la, lo = box_index(lat, lon, MAP)
    mlat, mlon = lat[la], lon[lo]
    eq = (mlat >= -5) & (mlat <= 5)
    w160 = (mlon >= 160) & (mlon <= 210)
    out = {k: [] for k in [f"{v}_{b}" for v in V for b in BOXES] + ["wsz_mer", "wsz_zon", "sst_zon", "ym"]}
    for f in fs:
        ym = f.split("fmeDerivedFields5D.")[1][:7]
        with netCDF4.Dataset(f) as ds:
            for k, v in V.items():
                x = np.ma.filled(ds[v][:, la[0] : la[-1] + 1, lo[0] : lo[-1] + 1].astype(np.float64), np.nan).mean(0)
                for b, bb in BOXES.items():
                    bl, bo = box_index(mlat, mlon, bb)
                    out[f"{k}_{b}"].append(wmean(x[bl][:, bo], mlat[bl]))
                if k == "wsz":
                    out["wsz_mer"].append(np.nanmean(x[:, w160], 1))
                    out["wsz_zon"].append(np.nanmean(x[eq], 0))
                if k == "sst":
                    out["sst_zon"].append(np.nanmean(x[eq], 0))
        out["ym"].append(ym)
    o = {k: np.array(v) for k, v in out.items()}
    o["lat"], o["lon"] = mlat, mlon
    np.savez_compressed(os.path.join(OUT, f"e3sm-{mem}.npz"), **o)
    print("ok", mem, len(fs), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
