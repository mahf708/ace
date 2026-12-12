"""Shared W4 helpers: loaders, anomaly conventions (in-sample and leave-3-years-out cross-validated), deterministic and
probabilistic scores, moving-block bootstrap. Independent of scripts/s2d_skill and scripts/s2d_paper (re-implemented)."""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import xarray as xr

# Port (12-12) of the old campaign's runs/deep/w4-verification/scripts/lib_w4.py (CFS copy): paths only. obs_products.nc
# (ERSST/OISST Nino3.4, EN4 T300) and the E3SM baseline files are copies in eval/ref/s2d-baseline/data. SYSTEMS holds
# the E3SM hindcasts; emulator sets are passed as file pairs by eval/s2d/scorecard.py.
_S2D = os.path.dirname(os.path.realpath(__file__))
BASE = f"{os.path.dirname(_S2D)}/ref/s2d-baseline/data"
DATA = BASE

SYSTEMS = {  # name -> (main file, extra file)
    "E3SM": (f"{BASE}/hindcast_e3sm.nc", f"{BASE}/hindcast_e3sm_extra.nc"),
}
NBOOT = 10000
SEED = 20261130
BLOCK = 5  # moving-block length in start years


def ym_of(year, month):
    return np.asarray(year) * 12 + np.asarray(month) - 1


def load_system(name: str, var: str = "nino34") -> xr.DataArray:
    """(init, lead, member) with init_year / init_month coords; extra-file variables come from the _extra file."""
    main, extra = SYSTEMS[name] if name in SYSTEMS else (name, None)
    with xr.open_dataset(main) as ds:
        if var in ds:
            da = ds[var].load()
        else:
            ds2 = xr.open_dataset(extra)
            da = ds2[var].load()
            ds2.close()
    return da


def load_bench(path: str, var: str = "nino34") -> xr.DataArray:
    with xr.open_dataset(path) as ds:
        return ds[var].load()


def obs_series(name: str) -> pd.Series:
    """Monthly obs index on ym = year*12 + month-1."""
    if name in ("hadisst", "era5skin"):
        ds = xr.open_dataset(f"{BASE}/obs.nc")
        v = ds["nino34_hadisst" if name == "hadisst" else "nino34_era5"]
    elif name in ("gmt", "lmt"):
        v = xr.open_dataset(f"{BASE}/obs.nc")[name]
    elif name.startswith("fosirl_"):
        v = xr.open_dataset(f"{BASE}/obs_extra.nc")[name[len("fosirl_"):]]
    elif name.startswith("hadisst_"):  # sst_spg, iod, pdo
        v = xr.open_dataset(f"{BASE}/obs_extra.nc")[name[len("hadisst_"):]]
    else:  # products made by obs_products.py: nino34_ersst, nino34_oisst, en4_t300_spg, ...
        v = xr.open_dataset(f"{DATA}/obs_products.nc")[name]
    s = pd.Series(v.values.astype(float), index=v.ym.values.astype(int))
    return s.dropna()


def select_inits(h: xr.DataArray, month: int, years=None) -> xr.DataArray:
    sel = h.init_month.values == month
    if years is not None:
        sel &= np.isin(h.init_year.values, np.asarray(list(years)))
    return h.isel(init=np.where(sel)[0])


def complete_years(h: xr.DataArray, obs: pd.Series, leads, need_pre=True):
    """Start years whose verification months at all `leads` (and the month before the start) are observed."""
    yrs = []
    for y, m in zip(h.init_year.values, h.init_month.values):
        i0 = ym_of(y, m)
        need = [i0 + L - 1 for L in leads] + ([i0 - 1] if need_pre else [])
        if all(t in obs.index for t in need):
            yrs.append(int(y))
    return yrs


def verif(h: xr.DataArray, obs: pd.Series, leads) -> np.ndarray:
    i0 = ym_of(h.init_year.values, h.init_month.values)
    return np.array([[obs.get(i + L - 1, np.nan) for L in leads] for i in i0])


def persistence(h, obs, leads):
    i0 = ym_of(h.init_year.values, h.init_month.values)
    p = np.array([obs.get(i - 1, np.nan) for i in i0])
    return np.repeat(p[:, None], len(leads), 1)


# ----------------------------------------------------------------------------------------------- anomalies
def _clim_cv(x: np.ndarray, years: np.ndarray, window: int = 3, trend: bool = False) -> np.ndarray:
    """Leave-`window`-years-out climatology along axis 0 (starts): for start i, mean (or linear fit in start year,
    evaluated at year i) over starts with |year - year_i| > window//2. Works for any trailing dims; NaN-aware."""
    years = np.asarray(years, float)
    out = np.empty_like(x, dtype=float)
    half = window // 2
    for i, y in enumerate(years):
        keep = np.abs(years - y) > half
        xs = x[keep]
        if not trend:
            out[i] = np.nanmean(xs, 0)
        else:
            yk = years[keep] - years[keep].mean()
            flat = xs.reshape(xs.shape[0], -1)
            mu = np.nanmean(flat, 0)
            dev = flat - mu
            ok = np.isfinite(dev)
            yy = np.where(ok, yk[:, None], 0.0)
            b = np.nansum(dev * yy, 0) / np.maximum((yy**2).sum(0), 1e-30)
            out[i] = (mu + b * (y - years[keep].mean())).reshape(x.shape[1:])
    return out


def _clim_in(x, years, trend=False):
    if not trend:
        return np.broadcast_to(np.nanmean(x, 0), x.shape)
    years = np.asarray(years, float)
    yk = years - years.mean()
    flat = x.reshape(x.shape[0], -1)
    mu = np.nanmean(flat, 0)
    b = np.nansum((flat - mu) * yk[:, None], 0) / (yk**2).sum()
    return (mu[None] + yk[:, None] * b[None]).reshape(x.shape)


def anomalies(fc: np.ndarray, ob: np.ndarray, years, mode: str = "in", trend: bool = False):
    """fc (n, L, M) members, ob (n, L). mode 'in' = in-sample lead-dependent climatology (campaign convention);
    'cv' = leave-3-years-out. Forecast climatology is the ensemble-mean climatology per lead (removes drift)."""
    em = np.nanmean(fc, -1)
    if mode == "in":
        cf, co = _clim_in(em, years, trend), _clim_in(ob, years, trend)
    else:
        cf, co = _clim_cv(em, years, 3, trend), _clim_cv(ob, years, 3, trend)
    return fc - cf[..., None], ob - co


# ----------------------------------------------------------------------------------------------- scores
def corr(a, b, axis=0):
    a = a - np.nanmean(a, axis, keepdims=True)
    b = b - np.nanmean(b, axis, keepdims=True)
    return np.nansum(a * b, axis) / np.sqrt(np.nansum(a * a, axis) * np.nansum(b * b, axis))


def rmse(a, b, axis=0):
    return np.sqrt(np.nanmean((a - b) ** 2, axis))


def fair_crps(ens: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fair CRPS (Ferro 2014) of ensembles ens (..., M) for obs y (...); NaN members dropped per case."""
    ens = np.asarray(ens, float)
    out = np.full(y.shape, np.nan)
    flat_e = ens.reshape(-1, ens.shape[-1])
    flat_y = y.reshape(-1)
    o = out.reshape(-1)
    for k in range(flat_y.size):
        e = flat_e[k][np.isfinite(flat_e[k])]
        if e.size < 2 or not np.isfinite(flat_y[k]):
            continue
        m = e.size
        t1 = np.abs(e - flat_y[k]).mean()
        t2 = np.abs(e[:, None] - e[None, :]).sum() / (2 * m * (m - 1))
        o[k] = t1 - t2
    return out


def tercile_probs(fa: np.ndarray, years, cv=True):
    """Model-climatology tercile probabilities. fa (n, L, M) member anomalies. Thresholds per lead from all members of
    the other starts (leave-3-out) -> P(below), P(above) of (n, L)."""
    n = fa.shape[0]
    years = np.asarray(years)
    pb = np.full(fa.shape[:2], np.nan)
    pa = np.full(fa.shape[:2], np.nan)
    for i in range(n):
        keep = np.abs(years - years[i]) > 1 if cv else np.ones(n, bool)
        pool = fa[keep].transpose(1, 0, 2).reshape(fa.shape[1], -1)  # (L, k*M)
        lo = np.nanquantile(pool, 1 / 3, axis=1)
        hi = np.nanquantile(pool, 2 / 3, axis=1)
        e = fa[i]
        ok = np.isfinite(e)
        pb[i] = (np.where(ok, e < lo[:, None], False)).sum(1) / ok.sum(1)
        pa[i] = (np.where(ok, e > hi[:, None], False)).sum(1) / ok.sum(1)
    return pb, pa


def obs_terciles(oa: np.ndarray, years, cv=True):
    n = oa.shape[0]
    years = np.asarray(years)
    ob = np.zeros(oa.shape, bool)
    oab = np.zeros(oa.shape, bool)
    for i in range(n):
        keep = np.abs(years - years[i]) > 1 if cv else np.ones(n, bool)
        lo = np.nanquantile(oa[keep], 1 / 3, axis=0)
        hi = np.nanquantile(oa[keep], 2 / 3, axis=0)
        ob[i] = oa[i] < lo
        oab[i] = oa[i] > hi
    return ob, oab


def rps(pb, pa, ob, oa):
    """3-category RPS (cumulative), and the climatological (1/3,1/3,1/3) reference."""
    c1, c2 = pb, 1 - pa
    o1, o2 = ob.astype(float), 1 - oa.astype(float)
    r = (c1 - o1) ** 2 + (c2 - o2) ** 2
    rc = (1 / 3 - o1) ** 2 + (2 / 3 - o2) ** 2
    return r, rc


def reliability(p: np.ndarray, o: np.ndarray, edges=(0, 0.15, 0.35, 0.65, 0.85, 1.0001)):
    """Binned reliability: mean forecast prob, observed freq, count per bin; weighted-LS slope (Weisheimer & Palmer
    2014 style)."""
    p, o = p.ravel(), o.ravel().astype(float)
    ok = np.isfinite(p)
    p, o = p[ok], o[ok]
    idx = np.digitize(p, edges) - 1
    mp, of, n = [], [], []
    for b in range(len(edges) - 1):
        s = idx == b
        n.append(int(s.sum()))
        mp.append(p[s].mean() if s.any() else np.nan)
        of.append(o[s].mean() if s.any() else np.nan)
    mp, of, n = np.array(mp), np.array(of), np.array(n)
    good = n > 0
    w = n[good]
    x, y = mp[good], of[good]
    xm, ym_ = np.average(x, weights=w), np.average(y, weights=w)
    slope = np.sum(w * (x - xm) * (y - ym_)) / np.sum(w * (x - xm) ** 2)
    return dict(mean_p=mp, obs_freq=of, count=n, slope=float(slope))


def roc_area(p: np.ndarray, o: np.ndarray) -> float:
    """ROC area via the Mann-Whitney statistic (ties count 1/2)."""
    p, o = p.ravel(), o.ravel().astype(bool)
    ok = np.isfinite(p)
    p, o = p[ok], o[ok]
    pos, neg = p[o], p[~o]
    if pos.size == 0 or neg.size == 0:
        return np.nan
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(gt / (pos.size * neg.size))


# ----------------------------------------------------------------------------------------------- bootstrap
def block_boot_idx(n: int, nboot: int = NBOOT, block: int = BLOCK, seed: int = SEED) -> np.ndarray:
    """Moving-block bootstrap (non-circular) over n consecutive start years: (nboot, n) indices."""
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(nboot, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(nboot, -1)[:, :n]
    return idx


def ci(x, lo=2.5, hi=97.5):
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    return [float(np.percentile(x, lo)), float(np.percentile(x, hi))]


def r4(x):
    if isinstance(x, (list, tuple)):
        return [r4(v) for v in x]
    if isinstance(x, dict):
        return {k: r4(v) for k, v in x.items()}
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else round(float(x), 4)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.ndarray):
        return r4(x.tolist())
    return x


def write_json(obj, path):
    with open(path, "w") as f:
        json.dump(r4(obj), f, indent=1)


def write_tsv(rows, path):
    pd.DataFrame(rows).to_csv(path, sep="\t", index=False, float_format="%.4f")


def months_name(m):
    return {5: "May", 11: "Nov"}[m]


