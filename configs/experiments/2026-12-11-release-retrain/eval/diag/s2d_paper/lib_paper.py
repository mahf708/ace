"""Shared loaders and scores for the S2D paper analyses (eval/diag/s2d_paper/a*.py).

Port (12-13) of O/scripts/s2d_paper/lib_paper.py (O = configs/experiments/2026-10-30-e3sm-hist-v2026.10.0). Port changes
are paths and the system list only; every score definition below is unchanged:
  - O/scripts/s2d_skill/{common,metrics}.py -> N/eval/s2d/{skillcommon,skillmetrics}.py (imported as C, M as before);
    compute_skill_extra.with_pdo from N/eval/s2d.
  - E3SM baseline and observations: N/eval/ref/s2d-baseline/data.
  - Systems: every emulator hindcast set is selected with --set (rc3, a3e6-orc3, a3e6-o1e50 from
    N/eval/s2d/skill/<set>/hindcast_emu{,_extra}.nc; old-A-B4e3-S = the old campaign's A-B4e3-S set, kept in
    N/eval/ref/s2d-baseline/old-sets/A-B4e3-S, for known-answer checks). In the scripts the selected set plays the old
    'emu' role; rc3 is loaded as a second emulator system ('rc3') for a paired bootstrap of set - rc3 on the same draws.
  - Output: N/eval/diag/out/s2d_paper/<set>/ (OUT is set by set_system()); derived data caches in
    N/eval/diag/out/s2d_paper/data/ (DATA).

Conventions are those of N/eval/s2d/skillmetrics.py (the scorer of every existing skill table):
  init set      'max': starts whose 24 verification months and pre-start month are covered by the index's reference
                (metrics.valid_inits); optional exclusion of start years (A8b)
  anomalies     lead-dependent climatology: forecast x(i, L) minus its mean over the starts used; reference at the
                verification month minus its mean over the same verification months; lead windows are averaged from raw
                values first (identical result)
  persistence   reference anomaly of the month before the start (April / October), held for every lead
  detrended     least-squares linear trend in start year removed from forecast and reference anomalies (per lead)
  bootstrap     paired: the same resampled start years for every system (10,000 draws unless stated), correlations
                recomputed on each draw from the full-sample anomalies (detrended on the full sample)
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import xarray as xr

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL = os.path.dirname(os.path.dirname(HERE))  # N/eval
sys.path.insert(0, f"{EVAL}/s2d")
import skillcommon as C  # noqa: E402
import skillmetrics as M  # noqa: E402

B = f"{EVAL}/ref/s2d-baseline/data"
SKILL = f"{EVAL}/s2d/skill"
OUT_ROOT = f"{EVAL}/diag/out/s2d_paper"
DATA = f"{OUT_ROOT}/data"
OUT = None  # set by set_system()
SETS = ("rc3", "a3e6-orc3", "a3e6-o1e50")
REF_SET = "rc3"
OLD = f"{EVAL}/ref/s2d-baseline/old-sets"


def _set_files(name):
    if name.startswith("old-"):
        d = f"{OLD}/{name[4:]}"
    else:
        d = f"{SKILL}/{name}"
    return (f"{d}/hindcast_emu.nc", f"{d}/hindcast_emu_extra.nc")


SYSTEM_FILES = {
    "e3sm": (f"{B}/hindcast_e3sm.nc", f"{B}/hindcast_e3sm_extra.nc"),
    "rc3": _set_files(REF_SET),
}
SET_NAME = None


def set_system(name):
    """Point the 'emu' system at hindcast set `name` and OUT at out/s2d_paper/<name>."""
    global OUT, SET_NAME
    SET_NAME = name
    SYSTEM_FILES["emu"] = _set_files(name)
    OUT = f"{OUT_ROOT}/{name}"
    os.makedirs(OUT, exist_ok=True)
    for k in [k for k in _cache if isinstance(k, tuple) and k[0] == "emu"]:
        del _cache[k]
    return OUT


def has_ref():
    """True when a paired comparison with rc3 is meaningful (the selected set is not rc3 itself)."""
    return SET_NAME != REF_SET


def parser(doc):
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default=REF_SET, help="hindcast set (rc3, a3e6-orc3, a3e6-o1e50, old-A-B4e3-S)")
    return ap


SM = {5: "May", 11: "Nov"}
WINDOWS = {"1-3": (1, 3), "4-9": (4, 9), "10-12": (10, 12), "13-24": (13, 24)}
NBOOT, SEED = 10000, 20261129
VOLCANIC = (1982, 1983, 1991, 1992, 1993)

# index -> (file part, obs file, obs variable, reference label)
INDICES = {
    "nino34": ("main", "obs", "nino34_hadisst", "HadISST"),
    "gmt": ("main", "obs", "gmt", "ERA5"),
    "lmt": ("main", "obs", "lmt", "ERA5"),
    "tpr": ("main", "obs", "tpr", "GPCP v3.2"),
    "pdo": ("extra", "obs_extra", "pdo", "HadISST"),
    "iod": ("extra", "obs_extra", "iod", "HadISST"),
    "sst_spg": ("extra", "obs_extra", "sst_spg", "HadISST"),
    "t300_glob": ("extra", "obs_extra", "t300_glob", "FOSIRL analysis"),
    "t300_spg": ("extra", "obs_extra", "t300_spg", "FOSIRL analysis"),
    "nh_extent": ("extra", "obs_extra", "nh_extent", "NSIDC SII v4"),
    "sh_extent": ("extra", "obs_extra", "sh_extent", "NSIDC SII v4"),
}
LABEL = {"nino34": "Niño3.4", "gmt": "global T2m", "lmt": "land T2m", "tpr": "trop. precip", "pdo": "PDO",
         "iod": "IOD", "sst_spg": "SPG SST", "t300_glob": "T300 global", "t300_spg": "T300 SPG",
         "nh_extent": "NH ice extent", "sh_extent": "SH ice extent"}

_cache: dict = {}


def obs_ds(which):
    if which not in _cache:
        _cache[which] = xr.open_dataset(f"{B}/{which}.nc")
    return _cache[which]


def system_ds(system, part):
    key = (system, part)
    if key not in _cache:
        path = SYSTEM_FILES[system][0 if part == "main" else 1]
        ds = xr.open_dataset(path)
        if part == "extra":
            import compute_skill_extra as CSE  # same PDO projection for every system

            ds = CSE.with_pdo(ds, obs_ds("obs_extra"))
        _cache[key] = ds
    return _cache[key]


def hindcast(system, name) -> xr.DataArray:
    part = INDICES[name][0]
    return system_ds(system, part)[name].astype(np.float64)


def obs_index(name) -> xr.DataArray:
    _, f, v, _ = INDICES[name]
    return obs_ds(f)[v].astype(np.float64)


def select(h: xr.DataArray, sm, obs: xr.DataArray, exclude_years=()):
    """start-month selection and the 'max' init set (optionally without some start years)."""
    h = h.isel(init=np.nonzero(h["init_month"].values == sm)[0])
    ok = M.valid_inits(obs, h["init_ym"].values, h["lead"].values)
    if exclude_years:
        ok &= ~np.isin(h["init_year"].values, exclude_years)
    return h.isel(init=np.nonzero(ok)[0])


def window_values(x: np.ndarray, leads, windows=WINDOWS):
    """x (init, lead, ...) raw -> (init, nwin, ...) window means (leads are 1-based)."""
    leads = np.asarray(leads)
    return np.stack([np.nanmean(x[:, (leads >= a) & (leads <= b)], 1) for a, b in windows.values()], 1)


def aligned_obs(obs, h):
    return M.align(obs, h["init_ym"].values, h["lead"].values).values.astype(np.float64)


def persistence(obs, h):
    return obs.reindex(ym=h["init_ym"].values - 1).values.astype(np.float64)


def anom(x, axis=0):
    return x - np.nanmean(x, axis, keepdims=True)


def detrend(x, yrs):
    """remove a least-squares linear trend in yrs along axis 0 (x already anomalies or not)."""
    t = np.asarray(yrs, float)
    t = (t - t.mean()).reshape((-1,) + (1,) * (x.ndim - 1))
    xc = x - x.mean(0, keepdims=True)
    return xc - (xc * t).sum(0, keepdims=True) / (t ** 2).sum() * t


def corr(f, o, axis=0):
    fc = f - f.mean(axis, keepdims=True)
    oc = o - o.mean(axis, keepdims=True)
    return (fc * oc).sum(axis) / np.sqrt((fc ** 2).sum(axis) * (oc ** 2).sum(axis))


def boot_idx(n, nboot=NBOOT, seed=SEED):
    return np.random.default_rng(seed).integers(0, n, size=(nboot, n))


def boot_corr(f, o, idx):
    """f, o (n, k) -> (nboot, k) correlations on resampled rows."""
    return corr(f[idx], o[idx], axis=1)


def ci(d, lo=2.5, hi=97.5):
    return float(np.nanpercentile(d, lo)), float(np.nanpercentile(d, hi))


def r4(x):
    if x is None:
        return None
    a = np.asarray(x, float)
    if a.ndim == 0:
        return None if not np.isfinite(a) else round(float(a), 4)
    return [r4(v) for v in a]


def _np_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if not np.isfinite(o) else round(float(o), 4)
    if isinstance(o, np.ndarray):
        return r4(o)
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


def write_json(obj, path):
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1, default=_np_default)
    os.replace(path + ".tmp", path)


def write_tsv(rows, path):
    import csv

    keys = list(rows[0].keys())
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path + ".tmp", "w", newline="") as f:
        w = csv.DictWriter(f, keys, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    os.replace(path + ".tmp", path)


def bh_fdr(p, alpha=0.10):
    """Benjamini-Hochberg: bool array of rejected hypotheses (NaN p never rejected)."""
    p = np.asarray(p, float)
    flat = p.ravel()
    ok = np.isfinite(flat)
    pv = flat[ok]
    out = np.zeros(flat.shape, bool)
    if pv.size:
        order = np.argsort(pv)
        thr = alpha * np.arange(1, pv.size + 1) / pv.size
        below = pv[order] <= thr
        if below.any():
            kmax = np.nonzero(below)[0].max()
            rej = np.zeros(pv.size, bool)
            rej[order[: kmax + 1]] = True
            out[np.nonzero(ok)[0]] = rej
    return out.reshape(p.shape)
