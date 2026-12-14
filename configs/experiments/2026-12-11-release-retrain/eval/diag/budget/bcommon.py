"""Shared loaders for the global energy-budget / ocean-heat diagnostics (DIAG-PORT-PLAN rows B2-global, B4, B8, C11,
C13). Port of the old campaign's rollouts_deep/{a2_ocean,a5_energy}.py, paper_compare/{le_collect,refs_2_volcanic,
refs_4_toa}.py and paper_analyses/v2/clark.py. The old per-run caches (runs/rollouts-deep, le_series.npz) are gone, so
everything is rebuilt from the small files the evaluator writes:

  <run>/ocean/annual_diagnostics.nc       annual global means (source = target | prediction) of sst, ice and the 19
                                          temperatureCoarsened_k levels
  <run>/atmosphere/annual_diagnostics.nc  annual global means of every atmosphere output incl. net TOA, surface fluxes,
                                          total_energy_ace2_path_tendency, precipitation, T_0
  <run>/atmosphere/monthly_mean_{predictions,target}.nc   monthly maps (Tat2m, FSUTOA, TS ...); only the Pinatubo
                                          window (1990-1995) and the TS time means are read
  LE glb series (25-member E3SMv3 LE, CFS)  monthly global means FSNTOA, FLUT, TREFHT (region 0 = global)

The E3SM reference is the `target` source of the same runs (member 0101 for the 1950/1990/2040 starts, 0201 for the
0201 start).

OHC definition = eval/metrics.py (the scorer's): OHC = rho cp sum_k mean_k(T) A_k dz_k, A_k = area of the finite cells
of level k (from the run's ocean/initial_condition.nc); per m2 of Earth. A level that straddles a band edge is split by
thickness. This differs from the corrector-metric integral by +0.5..5 % (notes/review/2026-12-13-ohu/audit/README.md (b));
E3SM is scored in the same metric, so ratios move by about 1 %.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
EVAL = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, EVAL)
import metrics as M  # noqa: E402  (eval/metrics.py: constants, level areas, depth bands)

RUNS = f"{EVAL}/runs"
OUT = f"{EVAL}/diag/out/budget"
CACHE = f"{OUT}/cache"
os.makedirs(CACHE, exist_ok=True)

SYSTEMS = ["rc3", "a3e6-orc3", "a3e6-o1e50"]
STARTS = {"1950": 8, "1990": 8, "2040": 8, "0201": 4}
COL = {"rc3": "#257de0", "a3e6-orc3": "#f47230", "a3e6-o1e50": "#00b894"}
E3SM_COL, LE_COL = "#000000", "#8c8c8c"

RHO_CP, IDEPTH, DZ, A_EARTH, SEC_YR = M.RHO_CP, M.IDEPTH, M.DZ, M.A_EARTH, M.SEC_YR
DAY = 86400.0
LV, LF = 2.501e6, 3.34e5
# depth bands: the scorer's (eval/metrics.py BANDS) and the old campaign's level split (rollouts_deep/common.py LAYERS)
BANDS = {"0-700": (0.0, 700.0), "700-2000": (700.0, 2000.0), ">2000": (2000.0, np.inf),
         "0-230": (0.0, 230.0), "230-1020": (230.0, 1020.0), "1020-bottom": (1020.0, np.inf), "total": (0.0, np.inf)}

LE_ROOT = "/global/cfs/cdirs/e3smdata/simulations/v3.XLE"
ATM_VARS = ["net_energy_flux_toa_into_atmosphere", "FSUTOA", "FLUT", "FSNS", "FLDS", "FLUS", "LHFLX", "SHFLX",
            "frozen_precipitation_rate", "surface_precipitation_rate", "total_energy_ace2_path_tendency", "T_0", "TS",
            "Tat2m"]


def run_dirs(sysname, start):
    return [f"{RUNS}/ens-{sysname}-{start}-m{k}" for k in range(1, STARTS[start] + 1)]


def _member(run):
    """dict of annual series (2, n_year) [0 = prediction, 1 = target] for one finished run."""
    import xarray as xr

    o = xr.open_dataset(f"{run}/ocean/annual_diagnostics.nc")
    a = xr.open_dataset(f"{run}/atmosphere/annual_diagnostics.nc")
    area = M._level_areas(run)
    r = {"year": o["year"].values.astype(int)}

    def s(ds, v):
        return np.stack([ds[v].sel(source=src).values[0].astype(np.float64) for src in ("prediction", "target")])

    lev = np.stack([s(o, f"temperatureCoarsened_{k}") * area[k] * DZ[k] * RHO_CP for k in range(19)], -1)
    r["ohc_lev"] = lev  # J, (2, year, 19)
    r["sst"] = s(o, "sst")
    for v in ATM_VARS:
        r[v] = s(a, v)
    return r


def load(sysname, start):
    """Stacked annual series of every member: dict of (n_member, 2, n_year) arrays + 'year'. Cached."""
    runs = run_dirs(sysname, start)
    cache = f"{CACHE}/annual_{sysname}_{start}.npz"
    newest = max(os.path.getmtime(f"{r}/atmosphere/annual_diagnostics.nc") for r in runs)
    if os.path.exists(cache) and os.path.getmtime(cache) > newest:
        return dict(np.load(cache))
    recs = [_member(r) for r in runs]
    n = min(len(x["year"]) for x in recs)
    z = {k: np.stack([x[k][..., :n] if k != "ohc_lev" else x[k][:, :n] for x in recs]) for k in recs[0] if k != "year"}
    z["year"] = recs[0]["year"][:n]
    np.savez(cache, **z)
    return z


def band_ohc(z, band):
    """OHC (J) of a depth band, (n_member, 2, n_year)."""
    w = M.band_weights(*BANDS[band])
    return (z["ohc_lev"] * w).sum(-1)


def ohu_endpoints(ohc):
    """W m-2 Earth, (last-first)/(n-1) of annual means along the last axis (eval/metrics.py ohu)."""
    return (ohc[..., -1] - ohc[..., 0]) / ((ohc.shape[-1] - 1) * SEC_YR * A_EARTH)


def sfc_net_atm(z):
    """Net downward surface energy flux seen by the atmosphere-side budget (W m-2, full sphere):
    FSNS + FLDS - FLUS - LHFLX - SHFLX - Lf * frozen precip (Clark et al. 2026 eq. A5 sign convention)."""
    return (z["FSNS"] + z["FLDS"] - z["FLUS"] - z["LHFLX"] - z["SHFLX"] - LF * z["frozen_precipitation_rate"])


def stats(v):
    """ensemble mean, member sd, n (NaN-safe)."""
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else float("nan"), "n": int(len(v))}


# ------------------------------------------------------------------ LE (25-member E3SMv3 LE, glb monthly series)
def le_glb(var, y0=1940, y1=2024):
    """(n_member, n_month) global monthly means, 1940-01 .. 2024-12, cached. Reads only the small glb files."""
    cache = f"{CACHE}/le_{var}.npz"
    if os.path.exists(cache):
        z = np.load(cache)
        return z["x"], z["members"]
    import glob

    import xarray as xr

    mems = sorted(os.path.basename(d).split("_")[-1] for d in glob.glob(f"{LE_ROOT}/v3.LR.historical_0*"))
    X = []
    for m in mems:
        d = f"{LE_ROOT}/v3.LR.historical_{m}/post/atm/glb/ts/monthly/5yr"
        x = []
        for a in range(y0, y1 + 1, 5):
            with xr.open_dataset(f"{d}/{var}_{a}01_{a + 4}12.nc", decode_times=False) as ds:
                x += list(ds[var].values[:, 0].astype(np.float64))
        X.append(x)
    X = np.array(X)
    np.savez(cache, x=X, members=np.array(mems))
    return X, np.array(mems)


LE_Y0 = 1940


def le_annual(var):
    x, mems = le_glb(var)
    return x.reshape(x.shape[0], -1, 12).mean(-1), np.arange(LE_Y0, LE_Y0 + x.shape[1] // 12)


def dump(obj, path):
    def conv(o):
        if isinstance(o, dict):
            return {str(k): conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [conv(v) for v in o]
        if isinstance(o, np.ndarray):
            return conv(o.tolist())
        if isinstance(o, (np.floating, float)):
            return None if not np.isfinite(o) else round(float(o), 5)
        if isinstance(o, np.integer):
            return int(o)
        return o
    with open(path, "w") as f:
        json.dump(conv(obj), f, indent=1)


def plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as p

    p.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
                       "font.size": 9, "lines.linewidth": 1.6, "savefig.dpi": 130})
    return p
