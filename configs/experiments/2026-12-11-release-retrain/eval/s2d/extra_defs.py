"""(Copied unchanged from O/scripts/s2d_skill/extra_defs.py, 12-12.)
Definitions shared by the ocean / sea-ice extension of the S2D skill comparison (11-24).

Quantities (every system: E3SM hindcasts, emulator hindcasts, references), per init x lead x member:
  nh_extent, sh_extent   sea-ice extent [km2]: total area of ocean cells whose monthly-mean ice concentration
                         (fraction of the cell's sea surface) is >= 0.15, north / south of the equator
  nh_area, sh_area       sea-ice area [km2]: sum of concentration x sea-surface area
  t300_glob, t300_spg    volume-mean potential temperature of the 0-300 m layer [degC], over the global ocean
                         (ice-shelf cavities excluded) / the North Atlantic subpolar box (SPG below). Upper-ocean
                         heat content anomaly = RHO_CP * (volume / area) * T300 anomaly; the per-unit-area factor
                         for a 300 m column is RHO_CP * 300 m = 1.23e9 J m-2 K-1 (shelves < 300 m count with
                         their actual depth, so the volume-mean is the exact heat content / volume).
  t700_glob              the same for 0-700 m, global
  sst_spg                SPG-box area-mean SST [degC]
  iod                    Dipole Mode Index: SST(10S-10N, 50-70E) - SST(10S-0, 90-110E) [K]
  pdo                    PDO index: projection of 2-degree North Pacific SST (20-70N, 110E-100W) minus the
                         60S-60N area-mean SST onto the leading EOF of HadISST 1950-2017 monthly anomalies
                         (same preprocessing; sqrt(cos lat) weighting), scaled so the HadISST 1950-2017 PC has unit
                         s.d.; positive = warm eastern rim / cold central North Pacific (Mantua et al. 1997 sign).
                         Seasonal climatology is NOT removed before the projection: the lead-dependent anomaly step
                         of metrics.py removes it (each lead is one calendar month), so raw projections suffice.
Box means use each dataset's native grid (cell centres in the box, area weights, valid ocean cells only).
"""

from __future__ import annotations

import numpy as np

RHO_CP = 1026.0 * 3996.0
R_EARTH = 6371220.0  # m (MPAS sphere_radius)
ICE_EXTENT_THRESHOLD = 0.15

SPG = dict(lat=(45.0, 65.0), lon=(300.0, 350.0))  # 60W-10W
IOD_W = dict(lat=(-10.0, 10.0), lon=(50.0, 70.0))
IOD_E = dict(lat=(-10.0, 0.0), lon=(90.0, 110.0))
GM_LAT = (-60.0, 60.0)
PDO = dict(lat=(20.0, 70.0), lon=(110.0, 260.0))
PDO_EOF_YEARS = (1950, 2017)
DEPTHS = {"t300": 300.0, "t700": 700.0}

# emulator vertical bins (MPAS fmeDepthCoarsening config_am_fmedepthcoarsening_depth_bounds, verified in
# v3.LR.historical_0101.aigo/run/mpaso_in): temperatureCoarsened_k is the mean over [EMU_BOUNDS[k], EMU_BOUNDS[k+1]]
EMU_BOUNDS = np.array([0, 20, 30, 40, 50, 80, 110, 140, 170, 230, 410, 530, 1020, 1080, 1720, 1980, 2820, 3380, 4620,
                       6380.0])

INDEX_VARS = ["nh_extent", "sh_extent", "nh_area", "sh_area", "t300_glob", "t300_spg", "t700_glob", "sst_spg",
              "iod", "pdo"]
UNITS = dict(nh_extent="km2", sh_extent="km2", nh_area="km2", sh_area="km2", t300_glob="degC", t300_spg="degC",
             t700_glob="degC", sst_spg="degC", iod="K", pdo="1 (HadISST 1950-2017 PC s.d.)")


def in_box(lat, lon, box) -> np.ndarray:
    lat = np.asarray(lat, float)
    lon = np.mod(np.asarray(lon, float), 360.0)
    return (lat >= box["lat"][0]) & (lat <= box["lat"][1]) & (lon >= box["lon"][0]) & (lon <= box["lon"][1])


def layer_weights(top: np.ndarray, bot: np.ndarray, depth: float) -> np.ndarray:
    """Thickness of each layer [top, bot] lying above `depth` (broadcasting)."""
    return np.clip(np.minimum(bot, depth) - top, 0.0, None)


def emu_layer_weights(depth: float) -> np.ndarray:
    return layer_weights(EMU_BOUNDS[:-1], EMU_BOUNDS[1:], depth)


def gaussian_cell_area(lat: np.ndarray, nlon: int) -> np.ndarray:
    """Cell areas [m2] of a regular-longitude Gaussian grid with latitudes `lat` (any order), shape (nlat,)."""
    x, w = np.polynomial.legendre.leggauss(lat.size)
    glat = np.rad2deg(np.arcsin(x))
    order = np.argsort(lat)
    assert np.max(np.abs(np.sort(lat) - glat)) < 1e-3, "not a Gaussian grid"
    out = np.empty(lat.size)
    out[order] = w * R_EARTH**2 * 2 * np.pi / nlon
    return out


def pdo_domain_2deg(lat2: np.ndarray, lon2: np.ndarray):
    """Index slices of the 2-degree grid covering the PDO domain."""
    la = np.nonzero((lat2 >= PDO["lat"][0]) & (lat2 <= PDO["lat"][1]))[0]
    lo = np.nonzero((lon2 >= PDO["lon"][0]) & (lon2 <= PDO["lon"][1]))[0]
    return slice(la[0], la[-1] + 1), slice(lo[0], lo[-1] + 1)


def pdo_project(sst_np: np.ndarray, sst_gm: np.ndarray, weights: np.ndarray, scale: float) -> np.ndarray:
    """sst_np (..., nlat_d, nlon_d), sst_gm (...) -> PDO index (...). weights: (nlat_d, nlon_d), 0 outside the mask.
    Cells where sst_np is NaN contribute nothing (a static mask difference only shifts the mean, which the
    lead-dependent anomalies remove)."""
    x = sst_np - sst_gm[..., None, None]
    return np.where(np.isfinite(x), x * weights, 0.0).sum((-2, -1)) / scale
