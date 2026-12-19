#!/usr/bin/env python3
"""Annual-mean TREFHT maps (PRECC/PRECL 180x360 files are absent for 1990-2024 in most members, so no precipitation) of the 25 E3SMv3 LE members, 1990-2024, from the 180x360
post-processing (read-only on CFS), for the ClimateBench-v2 large-ensemble spread test (Tier III, Sec. 6.2).
    python eval/diag/cb2/le_maps.py [nproc]   -> eval/diag/cache/cb2/le_ann_maps.npz
"""
import glob
import os
import sys
from multiprocessing import Pool

import netCDF4 as nc
import numpy as np

EXP = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LE = "/global/cfs/cdirs/e3smdata/simulations/v3.XLE"
MEM = sorted(os.path.basename(d).split("_")[-1] for d in glob.glob(f"{LE}/v3.LR.historical_0*"))[:25]
Y0, Y1 = 1975, 2024


def one(a):
    m, y5 = a
    d5 = f"{LE}/v3.LR.historical_{m}/post/atm/180x360_aave/ts/monthly/5yr"
    out = {}
    for v in ("TREFHT",):
        with nc.Dataset(f"{d5}/{v}_{y5}01_{y5 + 4}12.nc") as d:
            x = np.asarray(d[v][:], np.float32)
            lat = np.asarray(d["lat"][:], np.float64)
        out[v] = x.reshape(5, 12, *x.shape[1:]).mean(1)
    return a, dict(t2m=out["TREFHT"], lat=lat)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 25
    tasks = [(m, y) for m in MEM for y in range(Y0, Y1, 5)]
    with Pool(n) as p:
        res = dict(p.map(one, tasks, chunksize=1))
    z = {"years": np.arange(Y0, Y1 + 1), "members": np.array(MEM), "lat": res[tasks[0]]["lat"]}
    for k in ("t2m",):
        z[k] = np.stack([np.concatenate([res[(m, y)][k] for y in range(Y0, Y1, 5)]) for m in MEM]).astype(np.float32)
    np.savez(f"{EXP}/diag/cache/cb2/le_ann_maps.npz", **z)
    print({k: v.shape for k, v in z.items()}, flush=True)


if __name__ == "__main__":
    main()
