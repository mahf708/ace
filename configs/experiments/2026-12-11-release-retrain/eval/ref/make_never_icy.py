"""E3SM 0101 never-icy mask for the spurious open-ocean ice count (eval/metrics.py), from the re-staged member data.

Definition (old campaign: scripts/rollouts_deep/a3_seaice.py, scripts/fixes_ice/score.py, PREREG-ICE P1): a cell is
never-icy if E3SM 0101's monthly-mean sea-ice fraction stays below 0.01 in every month 1940-01..2063-12. Monthly mean =
mean of the 5-day records in the month's MPAS-Seaice file. Writes eval/ref/never_icy_0101.nc (never_icy, icemax, area
of the sea surface in 1e6 km2 per cell) and compares with the old campaign's mask if its cache is readable.

    python -I eval/ref/make_never_icy.py [nproc]        (CPU node: reads ~1490 files, ~24 GB)
"""
import glob
import os
import sys
from multiprocessing import Pool

import numpy as np
import xarray as xr

HERE = os.path.dirname(os.path.realpath(__file__))
RUN = "/pscratch/sd/m/mahf708/e3sm-members/v3.LR.historical_0101.aigo/run"
PAT = "v3.LR.historical_0101.aigo.mpassi.hist.am.fmeSeaiceDerivedFields5D.{}.remapped.nc"
LANDFRAC = "/pscratch/sd/m/mahf708/e3sm-hist-inputs/landfrac5d/landfrac5d.1990.nc"
OLD = "/global/cfs/cdirs/m5451/mahf708/hist-v2026.10/runs/paper-analyses/rollouts-deep/cache/E3SM-0101.npz"


def monthly_mean(path):
    with xr.open_dataset(path, mask_and_scale=True) as d:
        return np.nan_to_num(d["iceAreaTotal"].mean("time").values.astype(np.float64))


def main():
    files = [f"{RUN}/{PAT.format(f'{y}-{m:02d}')}" for y in range(1940, 2064) for m in range(1, 13)]
    missing = [f for f in files if not os.path.exists(f)]
    assert not missing, missing[:3]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 32) as p:
        icemax = np.max(p.map(monthly_mean, files, chunksize=8), axis=0)
    lf = xr.open_dataset(LANDFRAC, decode_times=False)
    lat, lon = lf["lat"].values.astype(float), lf["lon"].values.astype(float)
    sea = lf["sea_surface_fraction"].isel(time=0).values.astype(float)
    latb = np.concatenate([[-90.0], 0.5 * (lat[1:] + lat[:-1]), [90.0]])
    area = (6.371e6 ** 2 * np.deg2rad(360.0 / len(lon)) * np.diff(np.sin(np.deg2rad(latb))))[:, None] * np.ones(len(lon))
    never = icemax < 0.01
    ds = xr.Dataset({"never_icy": (("lat", "lon"), never.astype(np.int8)), "icemax": (("lat", "lon"), icemax),
                     "sea_area_mkm2": (("lat", "lon"), area * sea / 1e12)}, coords={"lat": lat, "lon": lon},
                    attrs={"source": f"{RUN} months 1940-01..2063-12 ({len(files)} files)",
                           "definition": "never_icy = max over months of the monthly-mean iceAreaTotal < 0.01"})
    ds.to_netcdf(f"{HERE}/never_icy_0101.nc")
    print(f"never-icy cells {never.sum()} of {never.size}; wrote {HERE}/never_icy_0101.nc")
    if os.path.exists(OLD):
        old = np.load(OLD)["icemax_dec"].max((0, 1)) < 1
        print(f"old campaign mask (E3SM-0101.npz icemax_dec < 1 %): {old.sum()} cells; "
              f"agree {np.mean(old == never) * 100:.3f} %, differ {int((old != never).sum())} cells")


if __name__ == "__main__":
    main()
