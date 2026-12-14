"""A7 inputs: emulator ensemble-mean surface pressure and ERA5 sea-level pressure on the 2-degree grid.

    python -I eval/diag/s2d_paper/extract_ps.py ps --set <set> [--nproc 4]   (~2-3 min per set on a login node)
    python -I eval/diag/s2d_paper/extract_ps.py era5psl                      (~2 min, < 3 GB)

Replaces the two A7 parts of O/scripts/s2d_paper/heavy_extract.py (12-13 port), whose caches
(O/runs/s2d_cand/paper/data/{hindcast_emu_ps.nc, obs_psl.nc}) no longer exist; same definitions:
  ps       the ensemble-mean PS (Pa) of each start, leads 1..24, monthly_mean_predictions.nc time 0..23 of
           N/eval/s2d/runs/<set>/<YYYYMM>/atmosphere, regridded with eval/s2d/assemble.py (_overlap/_regrid, the
           tas_em/pr_em regrid) -> eval/diag/out/s2d_paper/data/hindcast_emu_ps_<set>.nc. Only the A7 PS part of the
           old 'census' step (the A8a guard census is not ported here).
  era5psl  ERA5 1979-2021 monthly psl (Atm/time-series/ERA5_1979-2025) regridded with skillcommon.regrid_matrix_regular
           (as extract_obs.py) -> eval/diag/out/s2d_paper/data/obs_psl.nc. Done in 48-month chunks to bound memory.
"""
import argparse
import os
import sys
from multiprocessing import Pool

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
import numpy as np  # noqa: E402
import xarray as xr  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib_paper as L  # noqa: E402

sys.path.insert(0, f"{L.EVAL}/s2d")
import assemble as A  # noqa: E402

C = L.C
RUNS = f"{L.EVAL}/s2d/runs"


def _write(ds, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ds.to_netcdf(path + ".tmp", format="NETCDF4")
    os.replace(path + ".tmp", path)
    print("wrote", path, flush=True)


def _ps_one(run):
    a = xr.open_dataset(f"{run}/atmosphere/monthly_mean_predictions.nc")
    lat, lon = a.lat.values, a.lon.values
    Wlat = A._overlap(A._edges(lat), C.LAT_EDGES, sin=True)
    Wlon = A._overlap(np.concatenate([lon - 0.5, [lon[-1] + 0.5]]), C.LON_EDGES)
    nl = min(24, a.sizes["time"] - 1)
    ps = a.PS.isel(time=slice(0, nl)).values.astype(np.float64)
    em = A._regrid(ps, Wlat, Wlon).mean(0)
    if nl < 24:
        em = np.concatenate([em, np.full((24 - nl,) + em.shape[1:], np.nan)])
    return em.astype(np.float32)


def do_ps(name, nproc):
    ref = xr.open_dataset(L._set_files(name)[0])
    inits = [str(i) for i in ref.init.values]
    runs = [f"{RUNS}/{name}/{i}" for i in inits]
    missing = [r for r in runs if not os.path.exists(f"{r}/atmosphere/monthly_mean_predictions.nc")]
    assert not missing, f"missing raw runs for {name}: {missing[:3]}..."
    with Pool(nproc) as pool:
        res = pool.map(_ps_one, runs)
    ds = xr.Dataset({"ps_em": (("init", "lead", "lat", "lon"), np.stack(res))},
                    coords={c: ref[c] for c in ("init", "init_year", "init_month", "init_ym", "lead", "lat", "lon")},
                    attrs=dict(source=f"eval/s2d/runs/{name}", note="ensemble-mean PS (Pa), eval/s2d/assemble.py regrid"))
    _write(ds, f"{L.DATA}/hindcast_emu_ps_{name}.nc")


def do_era5psl():
    import pandas as pd

    p = f"{C.OBS}/ERA5_1979-2025/psl_197901_202512.nc"
    d = xr.open_dataset(p)
    t = pd.DatetimeIndex(d["time"].values)
    keep = np.nonzero((t.year >= 1979) & (t.year <= 2021))[0]
    latn = "lat" if "lat" in d.dims else "latitude"
    lonn = "lon" if "lon" in d.dims else "longitude"
    W = C.regrid_matrix_regular(d[latn].values, d[lonn].values)
    parts = []
    for c0 in range(0, keep.size, 48):
        ii = keep[c0: c0 + 48]
        x = d["psl"].isel(time=ii).values.astype(np.float64)
        parts.append(C.apply_regrid(W, x.reshape(len(ii), -1)).astype(np.float32))
    psl = np.concatenate(parts)
    yms = C.ym(t.year[keep].values, t.month[keep].values)
    ds = xr.Dataset({"psl": (("ym", "lat", "lon"), psl.reshape(len(yms), C.LAT2.size, C.LON2.size))},
                    coords=dict(ym=yms, lat=C.LAT2, lon=C.LON2),
                    attrs=dict(source="ERA5 monthly psl (E3SM diagnostics obs time series)",
                               regrid="eval/s2d/skillcommon.py regrid_matrix_regular"))
    _write(ds, f"{L.DATA}/obs_psl.nc")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["ps", "era5psl"])
    p.add_argument("--set", default=L.REF_SET)
    p.add_argument("--nproc", type=int, default=4)
    a = p.parse_args()
    if a.what == "ps":
        do_ps(a.set, a.nproc)
    else:
        do_era5psl()


if __name__ == "__main__":
    main()
