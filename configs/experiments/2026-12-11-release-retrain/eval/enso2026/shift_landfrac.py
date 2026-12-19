"""Static ocean forcing with every time stamp one day earlier, 1979-2029, so that the five-day grid contains 1 November
(same method as the hindcasts' landfrac5d-minus1d, which ends in 2022)."""
import os

import netCDF4

SRC, DST = "/pscratch/sd/m/mahf708/e3sm-hist-inputs/landfrac5d", "/pscratch/sd/m/mahf708/enso2026/landfrac5d-minus1d"
os.makedirs(DST, exist_ok=True)
for y in range(1979, 2030):
    with netCDF4.Dataset(f"{SRC}/landfrac5d.{y}.nc") as s, netCDF4.Dataset(f"{DST}/landfrac5d.{y}.nc", "w") as d:
        for n, dim in s.dimensions.items():
            d.createDimension(n, None if dim.isunlimited() else len(dim))
        d.setncatts({k: s.getncattr(k) for k in s.ncattrs()})
        for n, v in s.variables.items():
            o = d.createVariable(n, v.dtype, v.dimensions, zlib=True, complevel=1)
            o.setncatts({k: v.getncattr(k) for k in v.ncattrs() if k != "_FillValue"})
            o[:] = v[:] - 1 if n == "time" else v[:]
print("done")
