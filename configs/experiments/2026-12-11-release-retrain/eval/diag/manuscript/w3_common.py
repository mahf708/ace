"""W3 (ENSO mechanism) shared definitions. Read-only on all inputs; CPU only.

Regions (lon 0-360 E; Planton et al. 2021, BAMS 102, E193-E217, "Evaluating climate models with the CLIVAR 2020 ENSO
metrics package"; Meinen & McPhaden 2000, J. Climate 13, 3551 for WWV):
  nino3 5S-5N 210-270E, nino34 5S-5N 190-240E, nino4 5S-5N 160-210E,
  WWV 5S-5N 120-280E (volume above the 20 C isotherm), west 120-205E, east 205-280E.
Hovmoeller: 5S-5N mean binned to 1-degree longitude bins 100-290E (HOV_LON = bin centres).
Maps for teleconnections: 2-degree bins (lat -89..89, lon 1..359), cos-lat weighted means of finite cells.
Ocean layers: the emulator / fme coarsened MPAS layers with interfaces IDEPTH (scripts/rollouts_deep/collect.py);
  Z20 = linear interpolation in depth between layer-centre temperatures (0 if the top layer is < 20 C, NaN if no
  layer of the first 12 is < 20 C); T300 = thickness-weighted mean temperature 0-300 m.
Sign conventions used everywhere downstream: tauu = eastward stress on the ocean (N m-2; EAM TAUX is the stress on the
  atmosphere, so tauu = -TAUX; MPAS windStressZonal and CMIP/ERA5 tauu are already ocean-side);
  heat fluxes positive INTO the ocean (W m-2).
"""
import numpy as np

R_E = 6.371e6
IDEPTH = np.array([0, 20, 30, 40, 50, 80, 110, 140, 170, 230, 410, 530, 1020, 1080, 1720, 1980, 2820, 3380, 4620,
                   6380.0])
ZC = 0.5 * (IDEPTH[1:] + IDEPTH[:-1])
NLEV = 12  # layers used for Z20/T300 (to 1020 m)
BOX = {"nino3": (-5, 5, 210, 270), "nino34": (-5, 5, 190, 240), "nino4": (-5, 5, 160, 210),
       "wwv": (-5, 5, 120, 280), "wwvW": (-5, 5, 120, 205), "wwvE": (-5, 5, 205, 280)}
HOV_LON = np.arange(100.5, 290.0, 1.0)
TROP = (-15.5, 15.5, 99.0, 291.0)  # subset read from big grids


def to360(lon):
    return np.mod(np.asarray(lon, np.float64), 360.0)


def cell_area(lat, nlon):
    lat = np.asarray(lat, np.float64)
    if len(lat) > 1:
        latb = np.concatenate([[max(-90.0, lat[0] - 0.5 * (lat[1] - lat[0]))], 0.5 * (lat[1:] + lat[:-1]),
                               [min(90.0, lat[-1] + 0.5 * (lat[-1] - lat[-2]))]])
    else:
        latb = np.array([lat[0] - 0.5, lat[0] + 0.5])
    lo, hi = np.minimum(latb[:-1], latb[1:]), np.maximum(latb[:-1], latb[1:])
    return R_E ** 2 * np.deg2rad(360.0 / nlon) * np.abs(np.sin(np.deg2rad(hi)) - np.sin(np.deg2rad(lo)))


class Grid:
    """weights for the boxes / Hovmoeller / 2-degree maps on a given (lat, lon) grid (lon any convention)."""

    def __init__(self, lat, lon):
        self.lat = np.asarray(lat, np.float64)
        self.lon = to360(lon)
        a = cell_area(self.lat, len(self.lon))
        self.area = a[:, None] * np.ones(len(self.lon))
        LON, LAT = np.meshgrid(self.lon, self.lat)
        self.masks = {k: (LAT >= b[0]) & (LAT <= b[1]) & (LON >= b[2]) & (LON <= b[3]) for k, b in BOX.items()}
        eq = (LAT >= -5) & (LAT <= 5)
        self.hov_bin = np.where(eq & (LON >= 100) & (LON < 290), np.floor(LON - 100).astype(int), -1)
        self.map_j = np.clip(np.floor((LAT + 90) / 2).astype(int), 0, 89)
        self.map_i = np.clip(np.floor(LON / 2).astype(int), 0, 179)

    def boxmean(self, x, key):
        """x (..., nlat, nlon) -> (...) area mean over finite cells of BOX[key]."""
        m = self.masks[key]
        xs = x[..., m]
        w = self.area[m]
        ok = np.isfinite(xs)
        return np.where(ok, xs, 0).dot(w) / np.maximum(ok.dot(w), 1e-30) if xs.ndim == 1 else \
            (np.where(ok, xs, 0) * w).sum(-1) / np.maximum((ok * w).sum(-1), 1e-30)

    def boxint(self, x, key):
        """area integral over finite cells (m2 x units)."""
        m = self.masks[key]
        xs = x[..., m]
        return (np.where(np.isfinite(xs), xs, 0) * self.area[m]).sum(-1)

    def hov(self, x):
        """x (nt, nlat, nlon) -> (nt, 190) 5S-5N area-weighted mean per 1-degree lon bin (NaN if none)."""
        sel = self.hov_bin >= 0
        b = self.hov_bin[sel]
        w = self.area[sel]
        out = np.full((x.shape[0], len(HOV_LON)), np.nan)
        xs = x[:, sel]
        for t in range(x.shape[0]):
            v = xs[t]
            ok = np.isfinite(v)
            num = np.bincount(b[ok], weights=(v * w)[ok], minlength=len(HOV_LON))
            den = np.bincount(b[ok], weights=w[ok], minlength=len(HOV_LON))
            out[t] = np.where(den > 0, num / np.maximum(den, 1e-30), np.nan)
        return out

    def map2(self, x):
        """x (nt, nlat, nlon) -> (nt, 90, 180) 2-degree area-weighted means of finite cells."""
        k = (self.map_j * 180 + self.map_i).ravel()
        w = self.area.ravel()
        out = np.full((x.shape[0], 90 * 180), np.nan)
        for t in range(x.shape[0]):
            v = x[t].ravel()
            ok = np.isfinite(v)
            num = np.bincount(k[ok], weights=(v * w)[ok], minlength=90 * 180)
            den = np.bincount(k[ok], weights=w[ok], minlength=90 * 180)
            out[t] = np.where(den > 0, num / np.maximum(den, 1e-30), np.nan)
        return out.reshape(-1, 90, 180)


def z20_t300(T):
    """T (nlev>=12, ...) layer-mean temperature (C) at layer centres ZC -> (Z20 m, T300 C)."""
    T = np.asarray(T, np.float64)[:NLEV]
    z = ZC[:NLEV].reshape((-1,) + (1,) * (T.ndim - 1))
    below = T < 20.0
    anyb = below.any(0)
    k = np.argmax(below, axis=0)  # first layer colder than 20 C
    km1 = np.maximum(k - 1, 0)
    Tk = np.take_along_axis(T, k[None], 0)[0]
    Tm = np.take_along_axis(T, km1[None], 0)[0]
    zk = np.take_along_axis(np.broadcast_to(z, T.shape), k[None], 0)[0]
    zm = np.take_along_axis(np.broadcast_to(z, T.shape), km1[None], 0)[0]
    frac = np.where(Tm - Tk != 0, (Tm - 20.0) / np.where(Tm - Tk != 0, Tm - Tk, 1), 0)
    z20 = np.where(k == 0, 0.0, zm + frac * (zk - zm))
    z20 = np.where(anyb & np.isfinite(T).all(0), z20, np.nan)
    dz = np.diff(IDEPTH)[:NLEV].copy()
    w = np.clip(np.minimum(IDEPTH[1:NLEV + 1], 300.0) - IDEPTH[:NLEV], 0, None)
    w = w.reshape((-1,) + (1,) * (T.ndim - 1))
    t300 = (T * w).sum(0) / w.sum()
    del dz
    return z20, t300


def z20_profile(T, zc):
    """generic Z20 for observations on arbitrary depth levels zc (nz,), T (nz, ...)."""
    T = np.asarray(T, np.float64)
    z = np.asarray(zc, np.float64).reshape((-1,) + (1,) * (T.ndim - 1))
    below = T < 20.0
    anyb = below.any(0)
    k = np.argmax(below, axis=0)
    km1 = np.maximum(k - 1, 0)
    Tk = np.take_along_axis(T, k[None], 0)[0]
    Tm = np.take_along_axis(T, km1[None], 0)[0]
    zb = np.broadcast_to(z, T.shape)
    zk = np.take_along_axis(zb, k[None], 0)[0]
    zm = np.take_along_axis(zb, km1[None], 0)[0]
    frac = np.where(Tm - Tk != 0, (Tm - 20.0) / np.where(Tm - Tk != 0, Tm - Tk, 1), 0)
    z20 = np.where(k == 0, 0.0, zm + frac * (zk - zm))
    return np.where(anyb & np.isfinite(T[0]), z20, np.nan)


class Acc:
    """count-weighted merge by (year, month) of dicts of arrays (as scripts/rollouts_deep/collect.py)."""

    def __init__(self):
        self.c, self.v = {}, {}

    def add(self, ym, c, vals):
        if c <= 0:
            return
        if ym in self.c:
            c0 = self.c[ym]
            c1 = c0 + c
            old = self.v[ym]
            for k, x in vals.items():
                old[k] = (old[k] * c0 + x * c) / c1 if k in old else x
            self.c[ym] = c1
        else:
            self.c[ym] = float(c)
            self.v[ym] = dict(vals)


SCALARS_OCN = ["nino3", "nino34", "nino4", "ssh3", "ssh4", "sshW", "sshE", "ssh_eq", "z20_3", "z20_eq", "z20W", "z20E",
               "t300_3", "wwv", "wwvW", "wwvE"]
SCALARS_ATM = ["tauu4", "tauu3", "sw3", "lh3", "sh3", "lw3", "thf3", "ts3", "ts34", "ts4"]
HOV_VARS = ["sst", "tauu", "ssh", "z20"]


def ocean_reduce(g, sst, ssh, T):
    """sst, ssh (nt, nlat, nlon); T (12, nt, nlat, nlon) or None -> dict of (nt,) scalars and (nt, 190) hov."""
    out = {"nino3": g.boxmean(sst, "nino3"), "nino34": g.boxmean(sst, "nino34"), "nino4": g.boxmean(sst, "nino4"),
           "hov_sst": g.hov(sst)}
    if ssh is not None:
        out.update(ssh3=g.boxmean(ssh, "nino3"), ssh4=g.boxmean(ssh, "nino4"), sshW=g.boxmean(ssh, "wwvW"),
                   sshE=g.boxmean(ssh, "wwvE"), ssh_eq=g.boxmean(ssh, "wwv"), hov_ssh=g.hov(ssh))
    if T is not None:
        z20, t300 = z20_t300(T)
        out.update(z20_3=g.boxmean(z20, "nino3"), z20_eq=g.boxmean(z20, "wwv"), z20W=g.boxmean(z20, "wwvW"),
                   z20E=g.boxmean(z20, "wwvE"), t300_3=g.boxmean(t300, "nino3"), wwv=g.boxint(z20, "wwv"),
                   wwvW=g.boxint(z20, "wwvW"), wwvE=g.boxint(z20, "wwvE"), hov_z20=g.hov(z20))
    return out


def atm_reduce(g, tauu, sw=None, lh=None, sh=None, lw=None, ts=None):
    """all (nt, nlat, nlon), ocean-side sign (into ocean positive) -> dict."""
    out = {"tauu4": g.boxmean(tauu, "nino4"), "tauu3": g.boxmean(tauu, "nino3"), "hov_tauu": g.hov(tauu)}
    if sw is not None:
        out.update(sw3=g.boxmean(sw, "nino3"), lh3=g.boxmean(lh, "nino3"), sh3=g.boxmean(sh, "nino3"),
                   lw3=g.boxmean(lw, "nino3"))
        out["thf3"] = out["sw3"] + out["lh3"] + out["sh3"] + out["lw3"]
    if ts is not None:
        out.update(ts3=g.boxmean(ts, "nino3"), ts34=g.boxmean(ts, "nino34"), ts4=g.boxmean(ts, "nino4"))
    return out
