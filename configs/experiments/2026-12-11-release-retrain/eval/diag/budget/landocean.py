"""EB4 (Clark / ACE2-SOM Fig 3 analog, old paper_analyses/v2/clark.py som3): land/ocean warming ratio of surface
temperature TS, (2040-2063 mean of the 2040 start) minus (1950-1989 mean of the 1950 start), from the monthly TS maps.
Land = LANDFRAC > 0.5, ocean = LANDFRAC < 0.01 (landfrac5d 1990), cos-lat weights. Member k of the 2040 start is paired
with member k of the 1950 start (independent initializations, so the pairing is arbitrary; spread is indicative).
E3SM = the 0101 target of the same runs. Reads about 3 GB in total; about 1 min on a login node.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import bcommon as C  # noqa: E402

LF = "/pscratch/sd/m/mahf708/e3sm-hist-inputs/landfrac5d/landfrac5d.1990.nc"


def tmean(run, src):
    import xarray as xr

    f = f"{run}/atmosphere/monthly_mean_{'predictions' if src == 'p' else 'target'}.nc"
    with xr.open_dataset(f, decode_times=False) as d:
        n = int((d["counts"].values[0] > 0).sum())
        n = n // 12 * 12
        return d["TS"].isel(time=slice(0, n)).mean("time").values[0].astype(np.float64)


def maps(s, st):
    cache = f"{C.CACHE}/ts_mean_{s}_{st}.npz"
    if os.path.exists(cache):
        z = np.load(cache)
        return z["p"], z["t"]
    runs = C.run_dirs(s, st)
    p = np.array([tmean(r, "p") for r in runs])
    t = tmean(runs[0], "t")
    np.savez(cache, p=p, t=t)
    return p, t


def main():
    import xarray as xr

    ds = xr.open_dataset(LF)
    lf = ds["LANDFRAC"].values[0].astype(np.float64)
    lat = ds["lat"].values.astype(np.float64)
    w = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, 360))
    land, ocean = lf > 0.5, lf < 0.01

    def wm(x, m=None):
        ww = w if m is None else w * m
        return float((x * ww).sum() / ww.sum())

    out = {}
    for s in C.SYSTEMS:
        p50, t50 = maps(s, "1950")
        p40, t40 = maps(s, "2040")
        d = p40 - p50
        dt = t40 - t50
        r = [wm(x, land) / wm(x, ocean) for x in d]
        out[s] = {"ratio": C.stats(r), "ratio_ensmean_maps": wm(d.mean(0), land) / wm(d.mean(0), ocean),
                  "dTs_global": C.stats([wm(x) for x in d]), "ratio_E3SM": wm(dt, land) / wm(dt, ocean),
                  "dTs_global_E3SM": wm(dt),
                  "pattern_corr": float(np.corrcoef((d.mean(0) * np.sqrt(w)).ravel(), (dt * np.sqrt(w)).ravel())[0, 1])}
    C.dump(out, f"{C.CACHE}/landocean.json")
    return out


if __name__ == "__main__":
    print(main())
