#!/usr/bin/env python3
"""Annual-mean observed maps on the emulator grid for the ClimateBench-v2 EOF pattern score (read-only on CFS).
ERA5 tas (monthly 0.25 deg, 1979-2024) and GPCP v3.2 sat_gauge_precip (monthly 0.5 deg, 1983-2021) are
area-conservatively averaged onto a regular 1-degree grid (cell overlap x cos(lat) weights), then linearly interpolated
in latitude onto the emulator's 180 latitudes (same longitudes 0.5..359.5), as tier3.py does for the LE.
    python eval/diag/cb2/eof_obs_maps.py [nproc]   -> eval/diag/cache/cb2/eof_obs_maps.npz
"""
import os
import sys
from multiprocessing import Pool

import netCDF4 as nc
import numpy as np

EXP = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = f"{EXP}/diag/cache/cb2"
OBS = "/global/cfs/cdirs/e3sm/diagnostics/observations/Atm/time-series"
SRC = {"t2m": (f"{OBS}/ERA5_1979-2025/tas_197901_202512.nc", "tas", 1979, 2024, 1.0),
       "pr": (f"{OBS}/GPCP_v3.2/sat_gauge_precip_198301_202112.nc", "sat_gauge_precip", 1983, 2021, 1.0)}
EMU_LAT = f"{EXP}/diag/cache/le-rc3-m1.target.npz"


def overlap(src_c, dst_edges, period=None):
    """Matrix (n_dst, n_src) of overlap lengths between source cells (centres src_c, uniform spacing) and
    destination cells [dst_edges[i], dst_edges[i+1]]; period wraps longitudes."""
    h = abs(src_c[1] - src_c[0]) / 2
    lo, hi = src_c - h, src_c + h
    M = np.zeros((len(dst_edges) - 1, len(src_c)))
    shifts = (0.0,) if period is None else (-period, 0.0, period)
    for s in shifts:
        a = np.maximum(lo[None] + s, dst_edges[:-1, None])
        b = np.minimum(hi[None] + s, dst_edges[1:, None])
        M += np.clip(b - a, 0, None)
    return M


def weights(path):
    with nc.Dataset(path) as d:
        lat = np.asarray(d["lat"][:], np.float64)
        lon = np.asarray(d["lon"][:], np.float64) % 360
    Wy = overlap(lat, np.arange(-90, 91, 1.0)) * np.cos(np.deg2rad(np.clip(lat, -89.999, 89.999)))[None]
    Wx = overlap(lon, np.arange(0, 361, 1.0), period=360.0)
    return Wy, Wx


def one(a):
    v, y = a
    path, name, y0, _, _ = SRC[v]
    Wy, Wx = weights(path)
    i0 = (y - y0) * 12
    with nc.Dataset(path) as d:
        d.set_auto_mask(True)
        x = d[name][i0:i0 + 12]
        x = np.ma.filled(x.astype(np.float64), np.nan)
    m = np.isfinite(x)
    x = np.where(m, x, 0.0)
    num = np.matmul(np.matmul(Wy, x), Wx.T)                      # (12, 180, 360)
    den = np.matmul(np.matmul(Wy, m.astype(np.float64)), Wx.T)
    g = num / np.where(den > 0, den, np.nan)
    return a, np.nanmean(g, 0).astype(np.float32)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 32
    tasks = [(v, y) for v in SRC for y in range(SRC[v][2], SRC[v][3] + 1)]
    with Pool(n) as p:
        res = dict(p.map(one, tasks, chunksize=1))
    elat = np.load(EMU_LAT)["lat"]
    rl = np.arange(-89.5, 90, 1.0)
    idx = np.searchsorted(rl, elat).clip(1, len(rl) - 1)
    f = ((elat - rl[idx - 1]) / (rl[idx] - rl[idx - 1]))[:, None]
    z = {"lat": elat}
    for v in SRC:
        ys = np.arange(SRC[v][2], SRC[v][3] + 1)
        a = np.stack([res[(v, y)] for y in ys])
        z[v] = (a[:, idx - 1, :] * (1 - f) + a[:, idx, :] * f).astype(np.float32)
        z[f"{v}_years"] = ys
        w = np.cos(np.deg2rad(elat))[:, None]
        print(v, ys[0], ys[-1], z[v].shape, "global mean first/last", float((z[v][0] * w).sum() / (w.sum() * 360)),
              float((z[v][-1] * w).sum() / (w.sum() * 360)), "nan", int(np.isnan(z[v]).sum()), flush=True)
    np.savez_compressed(f"{OUT}/eof_obs_maps.npz", **z)


if __name__ == "__main__":
    main()
