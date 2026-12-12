"""landfrac5d on member 0201's MPAS time axis (1940-01-06 .. 2056-03-27), for the coupled 0201 runs.

fme's merge needs identical sample start times in every merged stream, and a `subset` on the landfrac member does not
change them (checked 12-12), so the old campaign's subset (stop 2055-12-22 on its 1940-2055 copy) no longer works.
This writes eval/ref/landfrac5d-0201/: symlinks to landfrac5d.1940..2055.nc and a 2056 file cut after 2056-03-27.
    python -I eval/ref/make_landfrac_0201.py
"""
import os

import xarray as xr

SRC = "/pscratch/sd/m/mahf708/e3sm-hist-inputs/landfrac5d"
OUT = os.path.join(os.path.dirname(os.path.realpath(__file__)), "landfrac5d-0201")
os.makedirs(OUT, exist_ok=True)
for y in range(1940, 2056):
    dst = f"{OUT}/landfrac5d.{y}.nc"
    if not os.path.lexists(dst):
        os.symlink(f"{SRC}/landfrac5d.{y}.nc", dst)
with xr.open_dataset(f"{SRC}/landfrac5d.2056.nc", decode_times=True) as d:
    cut = d.sel(time=d.time <= d.time.values[0].__class__(2056, 3, 27)).load()
cut.to_netcdf(f"{OUT}/landfrac5d.2056.nc")
print(f"{OUT}: 1940-2055 linked, 2056 cut to {cut.time.values[-1]} ({cut.sizes['time']} records)")
