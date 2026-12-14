"""Phase 0 smoke check (notes/DIAG-PORT-PLAN.md open point 1): fields written, step-time overhead and bit-identity of
the paper-output (-po) runs against the criteria runs with the same seed.

    python -I eval/diag/smoke_check.py [SMOKE_RUNS_DIR]     (default eval/smoketest/diag/runs)
Compares, over the smoke's first year:
  smoke ens-rc3-1990-po-m1 / -po3-m1  vs  the 40-yr criteria run eval/runs/ens-rc3-1990-m1 and the 1-yr criteria smoke
  (monthly sst/ice/Tat2m/FSUTOA/TS/TAUX/TAUY/LHFLX maps, ocean+atmosphere annual_diagnostics of year 1990).
Writes <SMOKE_RUNS_DIR>/../smoke_check.json and prints a summary.
"""
import json
import os
import re
import sys

import netCDF4 as nc
import numpy as np

EVAL = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.insert(0, EVAL)
import outputs as PO  # noqa: E402

S = sys.argv[1] if len(sys.argv) > 1 else f"{EVAL}/smoketest/diag/runs"
CRIT = ["sst", "ocean_sea_ice_fraction", "Tat2m", "FSUTOA", "TS", "TAUX", "TAUY", "LHFLX"]


def mvars(run, realm, src="predictions"):
    p = f"{run}/{realm}/monthly_mean_{src}.nc"
    if not os.path.exists(p):
        return set()
    with nc.Dataset(p) as d:
        return {v for v in d.variables if d[v].ndim == 4}


def maxdiff(a, b, realm, v, n=12):
    with nc.Dataset(f"{a}/{realm}/monthly_mean_predictions.nc") as da, \
            nc.Dataset(f"{b}/{realm}/monthly_mean_predictions.nc") as db:
        x = np.ma.filled(da[v][0, :n].astype(np.float64), np.nan)
        y = np.ma.filled(db[v][0, :n].astype(np.float64), np.nan)
    m = np.isfinite(x) & np.isfinite(y)
    return float(np.abs(x[m] - y[m]).max()), int((np.isfinite(x) != np.isfinite(y)).sum())


def annual(a, b):
    out = {}
    for realm in ("ocean", "atmosphere"):
        if not (os.path.exists(f"{a}/{realm}/annual_diagnostics.nc") and os.path.exists(f"{b}/{realm}/annual_diagnostics.nc")):
            continue
        with nc.Dataset(f"{a}/{realm}/annual_diagnostics.nc") as da, \
                nc.Dataset(f"{b}/{realm}/annual_diagnostics.nc") as db:
            ia = list(da["source"][:]).index("prediction") if "source" in da.variables else 1
            ib = list(db["source"][:]).index("prediction") if "source" in db.variables else 1
            ya, yb = list(da["year"][:]), list(db["year"][:])
            y = ya[0]
            if y not in yb:
                continue
            md = 0.0
            for v in da.variables:
                if v in ("source", "year", "counts") or da[v].ndim != 3 or v not in db.variables:
                    continue
                d = abs(float(da[v][ia, 0, ya.index(y)]) - float(db[v][ib, 0, yb.index(y)]))
                if np.isfinite(d):
                    md = max(md, d)
            out[realm] = md
    return out


def seconds(run):
    t = open(f"{run}/timing.txt").read()
    return int(re.findall(r"seconds=(\d+)", t)[-1])


def steptime(run):
    """median wall time between consecutive 'processing output from window' log lines (s per coupled step)."""
    import datetime as dt
    ts = []
    for line in open(f"{run}/launch.log"):
        if "processing output from window" in line:
            ts.append(dt.datetime.strptime(line[:23], "%Y-%m-%d %H:%M:%S,%f"))
    d = np.diff([t.timestamp() for t in ts])
    return float(np.median(d)) if len(d) else float("nan")


def main():
    res = {}
    ref40 = f"{EVAL}/runs/ens-rc3-1990-m1"
    ctl = f"{S}/ens-rc3-1990-m1"
    for name in sorted(os.listdir(S)):
        run = f"{S}/{name}"
        r = {"done": os.path.exists(f"{run}/DONE")}
        if not r["done"]:
            res[name] = r
            continue
        r["seconds"] = seconds(run)
        r["step_s_median"] = steptime(run)
        want = PO.PAPER3D if "-po3-" in name or name.startswith("pi-") else PO.PAPER if "-po-" in name else None
        if want:
            for realm in ("ocean", "atmosphere"):
                have = mvars(run, realm)
                r[f"missing_{realm}"] = sorted(set(want[realm]) - have)
                r[f"n_{realm}"] = len(have)
            daily = [f for f in ("daily_predictions.nc", "daily_target.nc") if os.path.exists(f"{run}/atmosphere/{f}")]
            r["daily_files"] = daily
            if daily:
                with nc.Dataset(f"{run}/atmosphere/{daily[0]}") as d:
                    r["daily_vars"] = sorted(v for v in d.variables if d[v].ndim >= 3)
                    r["daily_ntime"] = int(d.dimensions["time"].size)
        r["bytes"] = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(run) for f in fs)
        if name.startswith("ens-rc3-1990-"):
            for lab, other in (("vs_criteria40", ref40), ("vs_criteria1y", ctl)):
                if other == run or not os.path.exists(f"{other}/DONE"):
                    continue
                r[lab] = {"monthly": {}, "annual": annual(run, other)}
                for v in CRIT:
                    realm = "ocean" if v in ("sst", "ocean_sea_ice_fraction") else "atmosphere"
                    r[lab]["monthly"][v] = maxdiff(run, other, realm, v)
        res[name] = r
    out = os.path.join(os.path.dirname(S), "smoke_check.json")
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1)[:6000])


if __name__ == "__main__":
    main()
