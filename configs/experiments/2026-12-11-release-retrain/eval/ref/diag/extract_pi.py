"""E3SM piControl reference series for the ENSO / drift diagnostics (notes/DIAG-PORT-PLAN.md Phase 0 references; E1, E3,
B7). Source: the CFS piControl v3.LR.piControl.aigo (crux run, 0401-01 .. 0531-01, daily MPAS fmeDerivedFields on the
1-degree grid). That run's EAM remap differs from the training one (so it does not drive the emulator: eval/common.py
MEMBERS["pi"] uses the take-2 run), but its ENSO and drift statistics are a valid E3SM piControl reference: 130 yr.

Per month (daily values averaged): nino34 (cos-lat mean of SST over 5S-5N, 190-240E, finite cells), sst_glob
(cos-lat mean over finite cells). Writes eval/ref/diag/pi_nino34.npz with ym (n, 2), nino34 (n,), sst_glob (n,).

    python -I eval/ref/diag/extract_pi.py [nproc]      (compute node; ~12 GB read from CFS)
"""
import glob
import os
import sys
from multiprocessing import Pool

import netCDF4 as nc
import numpy as np

RUN = "/global/cfs/cdirs/e3smdata/simulations/v3.LR.piControl.aigo/run"
OUT = os.path.join(os.path.dirname(os.path.realpath(__file__)), "pi_nino34.npz")


def one(path):
    ym = os.path.basename(path).split(".")[-3]
    with nc.Dataset(path) as d:
        lat, lon = d["lat"][:], d["lon"][:]
        with np.errstate(all="ignore"):
            x = np.nanmean(np.ma.filled(d["sst"][:].astype(np.float64), np.nan), 0)  # some daily records are fill
    w = np.cos(np.deg2rad(lat))[:, None] * np.ones(len(lon))
    ok = np.isfinite(x)
    g = np.nansum(x * w) / (w * ok).sum()
    b = ((lat >= -5) & (lat <= 5))[:, None] & ((lon >= 190) & (lon <= 240))[None, :]
    n = np.nansum(np.where(b, x * w, 0)) / (w * ok * b).sum()
    return int(ym[:4]), int(ym[5:7]), n, g


def main():
    files = sorted(glob.glob(f"{RUN}/v3.LR.piControl.aigo.mpaso.hist.am.fmeDerivedFields.[0-9]*-[0-9]*.remapped.nc"))
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 32) as p:
        r = p.map(one, files, chunksize=8)
    r.sort()
    ym = np.array([(a, b) for a, b, _, _ in r])
    # keep complete calendar years only (the run ends with 0531-01)
    full = [y for y in np.unique(ym[:, 0]) if (ym[:, 0] == y).sum() == 12]
    k = np.isin(ym[:, 0], full)
    np.savez(OUT, ym=ym[k], nino34=np.array([x[2] for x in r])[k], sst_glob=np.array([x[3] for x in r])[k])
    print("wrote", OUT, int(k.sum()), "months", full[0], "-", full[-1])


if __name__ == "__main__":
    main()
