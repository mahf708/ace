"""Extract tropical-Pacific box series + regression maps from existing eval runs (read-only).

usage: python -I extract_emu.py RUN [RUN ...]     (RUN = dir name under eval/runs)
writes data/<RUN>.npz with, per source in (p = prediction, t = target):
  <src>_<var>_<box>  monthly anomaly series (var in sst, TS, TAUX, LHFLX, FSUTOA, FSNS, FLDS, FLUS, SHFLX if saved)
  <src>_<var>_map    regression map on own Nino3.4 (MAP box, units per K), for TAUX, sst, LHFLX, FSUTOA, FSNS
Coupled runs: ocean/monthly_mean_*.nc (sst) + atmosphere/monthly_mean_*.nc.
Atmosphere-alone gate runs: <run>/monthly_mean_*.nc (TS as SST; SST = E3SM prescribed, identical in p and t).
"""
import os
import sys

import netCDF4
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import BOXES, MAP, anom, box_index, reg, wmean  # noqa: E402

RUNS = "/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/runs"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
AVARS = ["TS", "TAUX", "LHFLX", "FSUTOA", "FSNS", "FLDS", "FLUS", "SHFLX"]
MAPVARS = ["TAUX", "sst", "LHFLX", "FSUTOA", "FSNS"]


def read(path, var, la, lo):
    with netCDF4.Dataset(path) as d:
        if var not in d.variables:
            return None
        x = d[var][0, :, la[0] : la[-1] + 1, lo[0] : lo[-1] + 1]
        cnt = d["counts"][0, :] if "counts" in d.variables else None
    x = np.ma.filled(x.astype(np.float64), np.nan)
    return x, cnt


def one(run, sources=("p", "t")):
    rd = os.path.join(RUNS, run)
    alone = os.path.exists(os.path.join(rd, "monthly_mean_predictions.nc"))
    out = {}
    for src in sources:
        fn = "monthly_mean_predictions.nc" if src == "p" else "monthly_mean_target.nc"
        apath = os.path.join(rd, fn) if alone else os.path.join(rd, "atmosphere", fn)
        opath = None if alone else os.path.join(rd, "ocean", fn)
        with netCDF4.Dataset(apath) as d:
            lat, lon = d["lat"][:].data, d["lon"][:].data
            cnt = d["counts"][0, :].data
        la, lo = box_index(lat, lon, MAP)
        mlat, mlon = lat[la], lon[lo]
        # drop a trailing partial month (counts much smaller than the median)
        nt = len(cnt)
        if cnt[-1] < 0.5 * np.median(cnt):
            nt -= 1
        fields = {}
        if opath:
            fields["sst"] = read(opath, "sst", la, lo)[0][:nt]
        for v in AVARS:
            r = read(apath, v, la, lo)
            if r is not None:
                fields[v] = r[0][:nt]
        if "sst" not in fields:  # alone run: TS over ocean = prescribed SST; mask land with the coupled-run land mask proxy
            ts = fields["TS"].copy()
            fields["sst"] = ts
        A = {v: anom(x) for v, x in fields.items()}
        n34 = None
        for v, a in A.items():
            for b, bb in BOXES.items():
                bl, bo = box_index(mlat, mlon, bb)
                s = wmean(a[:, bl][:, :, bo], mlat[bl])
                out[f"{src}_{v}_{b}"] = s.astype(np.float32)
                if v == "sst" and b == "n34":
                    n34 = s
        for v in MAPVARS:
            if v in A:
                out[f"{src}_{v}_map"] = reg(A[v], n34).astype(np.float32)
        out["lat"], out["lon"] = mlat, mlon
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, run + ".npz"), **out)


if __name__ == "__main__":
    args = sys.argv[1:]
    src = ("p", "t")
    if args and args[0] == "--pred-only":
        src, args = ("p",), args[1:]
    for r in args:
        if os.path.exists(os.path.join(OUT, r + ".npz")):
            continue
        try:
            one(r, src)
            print("ok", r, flush=True)
        except Exception as e:  # noqa: BLE001
            print("FAIL", r, repr(e), flush=True)
