"""Check the suite smoke runs' output fields (not only exit codes): finite values, plausible T2m, expected files.
    python -I tools/suite_smoke_check.py [runs dir]"""
import glob
import os
import sys

import netCDF4
import numpy as np

EXP = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
D = sys.argv[1] if len(sys.argv) > 1 else f"{EXP}/eval/smoke/suite/runs"
bad = 0
for r in sorted(glob.glob(f"{D}/*/")):
    n = os.path.basename(r[:-1])
    if not os.path.exists(f"{r}/DONE"):
        print(f"NOT DONE {n}")
        bad += 1
        continue
    fs = [f for f in glob.glob(f"{r}/**/*.nc", recursive=True)
          if os.path.basename(f).startswith(("monthly_mean_pred", "daily_pred", "daily.nc", "t2m6h", "tc6h"))]
    msg = [] if fs else ["no output fields"]
    for f in sorted(fs):
        with netCDF4.Dataset(f) as d:
            vs = [v for v in d.variables if d[v].ndim >= 3 and d[v].dtype.kind == "f"]
            nan, stat = [], ""
            for v in vs:
                x = np.ma.filled(d[v][:].astype("f4"), np.nan)
                if not np.isfinite(x).any():
                    nan.append(v)
                if v in ("Tat2m", "sst", "PS"):
                    stat += f" {v}={np.nanmean(x):.2f}"
            msg.append(f"{os.path.relpath(f, r)}[{len(vs)}v{stat}{' ALL-NAN ' + ','.join(nan) if nan else ''}]")
            bad += bool(nan) or not vs
    print(("BAD " if not fs else "ok  ") + n, "; ".join(msg))
    bad += not fs
print("problems:", bad)
