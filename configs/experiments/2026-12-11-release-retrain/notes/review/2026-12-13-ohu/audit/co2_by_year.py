"""Annual-mean co2vmr (EAM forcing, ACE input global_mean_co2) by year, from member 0101's eam.h0 (all 12 months).
Usage: python -I co2_by_year.py <out_json>"""
import json
import sys

import numpy as np
import xarray as xr

RUN = "/pscratch/sd/m/mahf708/e3sm-members/v3.LR.historical_0101.aigo/run/v3.LR.historical_0101.aigo.eam.h0"
out = {}
for y in range(1950, 2060):
    v = [float(xr.open_dataset(f"{RUN}.{y}-{m:02d}.nc", decode_times=False)["co2vmr"].values.mean()) for m in (1, 4, 7, 10)]
    out[y] = float(np.mean(v))
json.dump(out, open(sys.argv[1], "w"), indent=1)
print({y: round(out[y] * 1e6, 1) for y in (1950, 1970, 1990, 2010, 2030, 2040, 2059)})
