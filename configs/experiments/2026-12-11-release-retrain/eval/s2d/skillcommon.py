"""(Port of O/scripts/s2d_skill/common.py, 12-12: paths only.)
Shared paths, the common 2-degree grid, regridding and box-mean helpers.

Time is handled as an integer month index ``ym = year * 12 + (month - 1)`` everywhere,
so noleap model output and gregorian observations line up without calendar decoding.

Regridding ("supersampled area-weighted binning"): a fine 0.125-degree sample grid
(1440 x 2880 points, centres at odd multiples of 1/16 degree) is laid over the sphere;
each fine point takes the value of the source cell that contains it (unstructured pg2
grid: nearest cell centre on the sphere, i.e. a Voronoi approximation of the pg2 cell
polygons; regular lat-lon grids: the containing cell, exact), and each 2-degree target
cell is the cos(lat)-weighted mean over the fine points inside it. Each fine point lies
wholly inside one target cell, so this is first-order conservative and never leaves a
target cell empty (plain centre-binning of ~1.4-degree pg2 cells into 2-degree boxes
leaves holes at high latitude). Missing source values (NaN) are excluded and the
weights renormalised.
"""

from __future__ import annotations

import os

import numpy as np
import scipy.sparse as sp

SIMS = "/global/cfs/cdirs/e3smdata/simulations"
S2D_ROOT = f"{SIMS}/S2S2D"
S2D_CASE = "WCYCL20TR_ne30pg2_r05_IcoswISC30E3r5_JRA55_FOSIRL_{init}0100"
OBS = "/global/cfs/cdirs/e3sm/diagnostics/observations/Atm/time-series"
UNINIT_MEMBERS = ["0051", "0101", "0151", "0201", "0251"]

# Port (12-12): the E3SM baseline data are a copy of the old campaign's runs/s2d/e3sm_baseline/data (CFS
# /global/cfs/cdirs/m5451/mahf708/hist-v2026.10/runs/s2d/e3sm_baseline/data) in eval/ref/s2d-baseline/data; skill
# tables go to eval/s2d/skill/<set>/ (OUT is set per set by the callers), not into the baseline directory.
S2D = os.path.dirname(os.path.realpath(__file__))
EVAL = os.path.dirname(S2D)
REF = f"{EVAL}/ref/s2d-baseline"
DATA = f"{REF}/data"
OUT = f"{S2D}/skill"

DLAT = 2.0
LAT_EDGES = np.arange(-90.0, 90.0 + DLAT / 2, DLAT)
LON_EDGES = np.arange(0.0, 360.0 + DLAT / 2, DLAT)
LAT2 = 0.5 * (LAT_EDGES[:-1] + LAT_EDGES[1:])
LON2 = 0.5 * (LON_EDGES[:-1] + LON_EDGES[1:])
NLAT2, NLON2 = LAT2.size, LON2.size
FINE = 0.125

NINO34 = dict(lat=(-5.0, 5.0), lon=(190.0, 240.0))  # 5S-5N, 170W-120W
TROPICS = (-30.0, 30.0)


def ym(year, month):
    return np.asarray(year) * 12 + np.asarray(month) - 1


def ym_str(v: int) -> str:
    return f"{v // 12:04d}-{v % 12 + 1:02d}"


def area2() -> np.ndarray:
    """Relative area of the 2-degree cells, shape (NLAT2, NLON2)."""
    a = np.sin(np.deg2rad(LAT_EDGES[1:])) - np.sin(np.deg2rad(LAT_EDGES[:-1]))
    return np.repeat(a[:, None], NLON2, axis=1)


def _fine_grid():
    flat = -90.0 + FINE * (np.arange(int(180 / FINE)) + 0.5)
    flon = FINE * (np.arange(int(360 / FINE)) + 0.5)
    return flat, flon


def _assemble(src_index: np.ndarray, flat: np.ndarray, flon: np.ndarray, nsrc: int) -> sp.csr_matrix:
    """src_index: (nflat, nflon) source cell of each fine point -> W (ntarget, nsrc)."""
    w = np.cos(np.deg2rad(flat))[:, None] * np.ones((1, flon.size))
    ti = np.floor((flat + 90.0) / DLAT).astype(int)[:, None]
    tj = np.floor(flon / DLAT).astype(int)[None, :]
    tgt = (ti * NLON2 + tj) * np.ones_like(src_index)
    m = sp.coo_matrix((w.ravel(), (tgt.ravel(), src_index.ravel())), shape=(NLAT2 * NLON2, nsrc))
    return m.tocsr()


def regrid_matrix_unstructured(lat: np.ndarray, lon: np.ndarray) -> sp.csr_matrix:
    """Unstructured cell centres (deg) -> W mapping onto the 2-degree grid."""
    from scipy.spatial import cKDTree

    def xyz(la, lo):
        la, lo = np.deg2rad(la), np.deg2rad(lo)
        return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)

    flat, flon = _fine_grid()
    tree = cKDTree(xyz(np.asarray(lat, float), np.asarray(lon, float)))
    idx = np.empty((flat.size, flon.size), dtype=np.int64)
    for i0 in range(0, flat.size, 120):
        la, lo = np.meshgrid(flat[i0 : i0 + 120], flon, indexing="ij")
        idx[i0 : i0 + 120] = tree.query(xyz(la, lo), workers=-1)[1]
    return _assemble(idx, flat, flon, lat.size)


def regrid_matrix_regular(lat: np.ndarray, lon: np.ndarray) -> sp.csr_matrix:
    """Regular (possibly descending / -180..180) lat-lon centres -> W; source is the
    C-order flattening of (lat, lon)."""
    lat = np.asarray(lat, float)
    lon = np.mod(np.asarray(lon, float), 360.0)
    flat, flon = _fine_grid()
    li = np.argsort(lat)
    ls = lat[li]
    # nearest centre in 1-D (regular grids: nearest centre == containing cell)
    def nearest(sorted_c, x, periodic):
        k = np.searchsorted(sorted_c, x)
        if periodic:
            ext = np.concatenate([sorted_c[-1:] - 360.0, sorted_c, sorted_c[:1] + 360.0])
            k = np.searchsorted(ext, x)
            lo_, hi_ = ext[k - 1], ext[k]
            pick = np.where(x - lo_ <= hi_ - x, k - 1, k)
            return np.mod(pick - 1, sorted_c.size)
        k = np.clip(k, 1, sorted_c.size - 1)
        lo_, hi_ = sorted_c[k - 1], sorted_c[k]
        return np.where(x - lo_ <= hi_ - x, k - 1, k)

    oi = np.argsort(lon)
    os_ = lon[oi]
    ii = li[nearest(ls, flat, False)]
    jj = oi[nearest(os_, flon, True)]
    idx = ii[:, None] * lon.size + jj[None, :]
    return _assemble(idx, flat, flon, lat.size * lon.size)


def apply_regrid(W: sp.csr_matrix, x: np.ndarray) -> np.ndarray:
    """x (..., nsrc) with NaNs -> (..., NLAT2, NLON2). NaN where no valid source."""
    lead = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1]).T.astype(np.float64)  # (nsrc, k)
    ok = np.isfinite(x2)
    num = W @ np.where(ok, x2, 0.0)
    den = W @ ok.astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
    return out.T.reshape(*lead, NLAT2, NLON2)


def box_weights(lat, lon, area, box_lat, box_lon) -> np.ndarray:
    """Area weights restricted to a lat/lon box (cell centres inside), same shape as area."""
    lat = np.asarray(lat, float)
    lon = np.mod(np.asarray(lon, float), 360.0)
    inside = (lat >= box_lat[0]) & (lat <= box_lat[1]) & (lon >= box_lon[0]) & (lon <= box_lon[1])
    return np.where(inside, area, 0.0)


def wmean(x: np.ndarray, w: np.ndarray, axes) -> np.ndarray:
    """Weighted mean over trailing axes ignoring NaN in x."""
    ok = np.isfinite(x)
    num = np.where(ok, x * w, 0.0).sum(axis=axes)
    den = np.where(ok, w * np.ones_like(x), 0.0).sum(axis=axes)
    return num / den


def indices_from_2deg(fields: dict, landfrac2: np.ndarray) -> dict:
    """Global / land / tropical means from 2-degree fields (..., NLAT2, NLON2).
    fields: {'tas': arr, 'pr': arr}. Land mean uses the model's 2-degree land fraction
    (from the hindcast LANDFRAC) as the weight for every dataset."""
    a = area2()
    trop = ((LAT2 >= TROPICS[0]) & (LAT2 <= TROPICS[1]))[:, None] * a
    out = {}
    if "tas" in fields:
        out["gmt"] = wmean(fields["tas"], a, (-2, -1))
        out["lmt"] = wmean(fields["tas"], a * landfrac2, (-2, -1))
    if "pr" in fields:
        out["tpr"] = wmean(fields["pr"], trop, (-2, -1))
    return out
