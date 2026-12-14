#!/usr/bin/env python3
"""Per-run reductions of the paper-output runs (notes/DIAG-PORT-PLAN.md Phase 0): port of
O/scripts/rollouts_deep/collect.py (11-29). The reduction code and the cache layout are unchanged, so the old
a1-a7 analyses port with path edits only; what changed: run discovery (N run dirs instead of the old member table),
the output dir, the Atlantic mask (copied from O/scripts/paper_analyses/v2/daily/monthly_reduce.py), missing fields
tolerated (the criteria runs carry only a few fields), and a --janitor step.

Input: eval/runs/<run>/{atmosphere,ocean}/monthly_mean_{predictions,target}.nc and atmosphere/mean_diagnostics.nc
(segment_* subdirs merged by (year, month), count-weighted, as before).
Output: eval/diag/cache/<run>.npz (predictions) and eval/diag/cache/<run>.target.npz (the E3SM target of the run;
written with --target, normally for member 1 of a start only, since every member of a start has the same target).
Cache contents (per month, ym = [[year, month], ...]):
  A_<v>     (nm, nreg, 3) atmosphere means over REG (all / land / ocean, cos-lat x LANDFRAC weights) of t2m, ts,
            precip and evap (mm/d; evap = LHFLX/Lv), fsutoa, flut, fsns, flds, flus, lhflx, shflx, pfrozen (mm/d), ps,
            sfcnet (= FSNS + FLDS - FLUS - LHFLX - SHFLX - Lf Pfrozen, W m-2, net into the surface)
  Z_<v>     (nm, 180) zonal means: t2m, precip, evap, ps, sst (finite ocean cells), ice (fraction of sea surface)
  O_sst     (nm, nreg) SST means over REG (finite ocean cells); nino34/nino3/nino4 (nm,)
  npac      (nm, 50, 150) SST 20-70N x 110-260E (PDO)
  ice_area_nh/sh (nm,) 1e6 km2; ice_ext_nh/sh (ice >= 0.15); ice_vol_nh/sh (1e3 km3); ice_lowlat_n/s (1e6 km2 of
            ice >= 0.15 equatorward of 50N / 50S: spurious open-ocean ice)
  ohc_lev   (nm, 19, nbox) sum over finite cells of T_k x cell area (K m2; x rho cp dz_k for J), ohc_area (19, nbox)
  drake_u0  (nm,); drake_T (nm,) Sv where 19-level u exists; atl_tr / atl_ar (nm, 180, 19) Atlantic zonal sums of
            v dx dz and wet dx dz (AMOC) where 19-level v exists
  toa_net, dEdt (nm,) global means from mean_diagnostics (6-hourly gen or target, averaged per month)
  ann_<v>   (ny, 180, 360) annual-mean maps: sst, t2m, precip, evap, ice
  txm, tnm  (ny, 180, 360) warmest / coldest monthly-mean T2m of each year; sep_ice / mar_ice (ny, 180, 360) uint8 %
  icemax_dec (ndec, 12, 180, 360) uint8 %; t2m_gmax / t2m_gmin (nm,)

    python -I eval/diag/collect.py [--nproc N] [--target] [--janitor] RUN [RUN ...]   (compute node)
RUN = a run name under eval/runs (or a path). --janitor: after a successful reduction of a run with DONE, delete its
monthly files except for members m1-m2 (and the daily files except m1), keeping DONE, logs, configs, annual/mean
diagnostics, enso_index_diagnostics and restart.nc (the mini-S2D janitor pattern; plan section 2 item 5).
"""
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import cftime
import netCDF4 as nc
import numpy as np

from scipy import ndimage

EVAL = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
RUNS = f"{EVAL}/runs"
OUT = f"{EVAL}/diag/cache"
SEA_FRAC_FILE = "/pscratch/sd/m/mahf708/e3sm-hist-inputs/landfrac5d/landfrac5d.1990.nc"
R_E = 6.371e6
LV, LF = 2.501e6, 3.34e5
IDEPTH = np.array([0, 20, 30, 40, 50, 80, 110, 140, 170, 230, 410, 530, 1020, 1080, 1720, 1980, 2820, 3380, 4620,
                   6380.0])
DZ = np.diff(IDEPTH)
REG = {"global": (-90, 90), "NH": (0, 90), "SH": (-90, 0), "trop": (-30, 30), "NHext": (30, 90), "SHext": (-90, -30),
       "arctic": (60, 90), "s65": (-90, -65)}
# ocean heat-content boxes (lat0, lat1, lon0, lon1); lon in [0, 360), lon0 > lon1 wraps
BOX = {"global": (-90, 90, 0, 360), "nordic": (62, 80, 340, 20), "subpolarNA": (45, 62, 300, 350),
       "SO": (-90, -35, 0, 360), "SO55": (-90, -55, 0, 360), "trop": (-20, 20, 0, 360), "arctic": (66, 90, 0, 360),
       "NPac": (20, 60, 120, 240)}
AVARS = ["t2m", "ts", "precip", "evap", "fsutoa", "flut", "fsns", "flds", "flus", "lhflx", "shflx", "pfrozen", "ps",
         "sfcnet"]
ANN = ["sst", "t2m", "precip", "evap", "ice"]


def _rundir(run):
    return run if os.path.isabs(run) else f"{RUNS}/{run}"


def _segments(run):
    segs = sorted(glob.glob(f"{_rundir(run)}/segment_*"))
    return segs if segs else [_rundir(run)]


def atlantic_mask(wet, lat, lon):
    """Atlantic (34S-66N, incl. Gulf of Mexico, Caribbean, Mediterranean): flood fill from 30N 320E on the surface wet
    mask, 4-connectivity, wall at 20E south of 25S. Central America is porous at 1 deg, so cells west of a divide are
    removed for 5S-22N. (verbatim from O/scripts/paper_analyses/v2/daily/monthly_reduce.py)"""
    m = wet & ((lat >= -34) & (lat <= 66))[:, None]
    div = [(-5, 10, 285.0), (10, 14, 276.5), (14, 18, 270.0), (18, 22, 260.0)]
    for la0, la1, lo in div:
        rows = (lat > la0) & (lat <= la1)
        m[np.ix_(rows, lon < lo)] = False
    m[np.ix_(lat < -25, (lon > 19) & (lon < 21))] = False    # Atlantic / Indian boundary at 20E (Agulhas)
    lab, _ = ndimage.label(m)   # 4-connectivity
    i = np.argmin(np.abs(lat - 30))
    j = np.argmin(np.abs(lon - 320))
    atl = lab == lab[i, j]
    for la, lo in [(0, 200), (-20, 270), (20, 250), (-30, 60), (10, 90)]:
        assert not atl[np.argmin(np.abs(lat - la)), np.argmin(np.abs(lon - lo))], (la, lo)
    return atl


_G = {}


def grid(lat, lon):
    if "lat" not in _G:
        lf = nc.Dataset(SEA_FRAC_FILE)
        assert np.allclose(lf["lat"][:], lat, atol=1e-4) and np.allclose(lf["lon"][:], lon, atol=1e-4)
        sea = np.asarray(lf["sea_surface_fraction"][0], np.float64)
        land = np.clip(np.asarray(lf["LANDFRAC"][0], np.float64), 0, 1)
        latb = np.concatenate([[-90.0], 0.5 * (lat[1:] + lat[:-1]), [90.0]])
        area = (R_E ** 2 * np.deg2rad(360.0 / len(lon)) * np.diff(np.sin(np.deg2rad(latb))))[:, None] * np.ones(len(lon))
        cos = np.cos(np.deg2rad(lat))[:, None] * np.ones(len(lon))
        LON, LAT = np.meshgrid(lon, lat)
        _G.update(lat=lat, lon=lon, sea=sea, land=land, area=area, cos=cos, LAT=LAT, LON=LON,
                  dy=R_E * np.deg2rad(np.diff(latb)), dx=R_E * np.cos(np.deg2rad(lat)) * np.deg2rad(lon[1] - lon[0]))
    return _G


def _box(g, b):
    la0, la1, lo0, lo1 = b
    ml = (g["LAT"] >= la0) & (g["LAT"] < la1)
    lo = g["LON"]
    mo = ((lo >= lo0) & (lo < lo1)) if lo0 < lo1 else ((lo >= lo0) | (lo < lo1))
    return ml & mo


def _times(d):
    vt = d["valid_time"]
    t = nc.num2date(np.asarray(vt[0, :]), vt.units, vt.calendar)
    cnt = np.asarray(d["counts"][0, :]) if "counts" in d.variables and d["counts"].ndim == 2 else np.ones(len(t))
    return [(x.year, x.month) for x in t], cnt


def _get(d, v):
    if v not in d.variables:  # field not saved by this run (criteria runs): all-NaN of the map shape
        ref = next(d[k] for k in ("sst", "Tat2m") if k in d.variables)
        return np.full(ref.shape[1:], np.nan, np.float32)
    x = d[v][0]
    return np.ma.filled(x.astype(np.float32), np.nan) if np.ma.isMaskedArray(x) else np.asarray(x, np.float32)


class Acc:
    """count-weighted merge by (year, month) of dicts of arrays."""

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


def _atm_file(path, accA, accM, accY, ylim):
    d = nc.Dataset(path)
    if "Tat2m" not in d.variables:
        return
    lat, lon = np.asarray(d["lat"][:], np.float64), np.asarray(d["lon"][:], np.float64)
    g = grid(lat, lon)
    yms, cnt = _times(d)
    keep = [i for i, (y, m) in enumerate(yms) if ylim[0] <= y <= ylim[1] and cnt[i] > 0]
    if not keep:
        return
    raw = {"t2m": "Tat2m", "ts": "TS", "precip": "surface_precipitation_rate", "fsutoa": "FSUTOA", "flut": "FLUT",
           "fsns": "FSNS", "flds": "FLDS", "flus": "FLUS", "lhflx": "LHFLX", "shflx": "SHFLX",
           "pfrozen": "frozen_precipitation_rate", "ps": "PS"}
    F = {k: _get(d, v)[keep] for k, v in raw.items()}
    F["precip"] *= 86400.0
    F["pfrozen"] *= 86400.0
    F["evap"] = F["lhflx"] / LV * 86400.0
    F["sfcnet"] = F["fsns"] + F["flds"] - F["flus"] - F["lhflx"] - F["shflx"] - LF * F["pfrozen"] / 86400.0
    W = [g["cos"], g["cos"] * g["land"], g["cos"] * (1 - g["land"])]
    regm = [((g["lat"] >= a) & (g["lat"] < b)) if b < 90 else (g["lat"] >= a) for a, b in REG.values()]
    out = {}
    for v in AVARS:
        x = np.nan_to_num(F[v])
        r = np.empty((len(keep), len(REG), 3))
        for j, sel in enumerate(regm):
            for q, w in enumerate(W):
                ww = w[sel]
                r[:, j, q] = (x[:, sel] * ww).sum((1, 2)) / ww.sum()
        out[f"A_{v}"] = r
    for v in ("t2m", "precip", "evap", "ps"):
        out[f"Z_{v}"] = np.nanmean(F[v], axis=2)
    out["t2m_gmax"] = np.nanmax(F["t2m"], axis=(1, 2))
    out["t2m_gmin"] = np.nanmin(F["t2m"], axis=(1, 2))
    out["nonfinite"] = (~np.isfinite(F["t2m"])).sum((1, 2)).astype(np.float64)
    for i, ii in enumerate(keep):
        ym = yms[ii]
        accA.add(ym, cnt[ii], {k: v[i] for k, v in out.items()})
        accM.add(ym, cnt[ii], {"t2m": F["t2m"][i]})
        y = ym[0]
        s = accY.setdefault(y, {})
        for v in ("t2m", "precip", "evap"):
            s[v] = s.get(v, 0) + F[v][i].astype(np.float64) * cnt[ii]
        s["c_atm"] = s.get("c_atm", 0) + cnt[ii]


def _ocn_file(path, accO, accM, accY, ylim):
    d = nc.Dataset(path)
    if "sst" not in d.variables:
        return
    lat, lon = np.asarray(d["lat"][:], np.float64), np.asarray(d["lon"][:], np.float64)
    g = grid(lat, lon)
    yms, cnt = _times(d)
    keep = [i for i, (y, m) in enumerate(yms) if ylim[0] <= y <= ylim[1] and cnt[i] > 0]
    if not keep:
        return
    sst = _get(d, "sst")[keep]
    ice = np.clip(np.nan_to_num(_get(d, "ocean_sea_ice_fraction")[keep]), 0, 1)
    ivol = np.nan_to_num(_get(d, "iceVolumeTotal")[keep])
    wet = np.isfinite(sst)
    ice = np.where(wet, ice, 0.0)
    ivol = np.where(wet, ivol, 0.0)
    out = {}
    w = g["cos"]
    r = np.empty((len(keep), len(REG)))
    s0 = np.nan_to_num(sst)
    for j, (a, b) in enumerate(REG.values()):
        sel = ((g["lat"] >= a) & (g["lat"] < b)) if b < 90 else (g["lat"] >= a)
        ww = w[sel][None] * wet[:, sel]
        r[:, j] = (s0[:, sel] * ww).sum((1, 2)) / np.maximum(ww.sum((1, 2)), 1e-12)
    out["O_sst"] = r
    for nm, (lo0, lo1, la0, la1) in {"nino34": (190, 240, -5, 5), "nino3": (210, 270, -5, 5),
                                     "nino4": (160, 210, -5, 5)}.items():
        m = (g["LON"] >= lo0) & (g["LON"] <= lo1) & (g["LAT"] >= la0) & (g["LAT"] <= la1)
        ww = w[m][None] * wet[:, m]
        out[nm] = (s0[:, m] * ww).sum(1) / np.maximum(ww.sum(1), 1e-12)
    jl = (lat >= 20) & (lat < 70)
    il = (lon >= 110) & (lon < 260)
    out["npac"] = sst[:, jl][:, :, il]
    out["Z_sst"] = np.nanmean(sst, axis=2)
    out["Z_ice"] = ice.mean(2)
    A = g["area"] * g["sea"]
    nh, sh = lat > 0, lat < 0
    out["ice_area_nh"] = (ice[:, nh] * A[nh]).sum((1, 2)) / 1e12
    out["ice_area_sh"] = (ice[:, sh] * A[sh]).sum((1, 2)) / 1e12
    out["ice_vol_nh"] = (ivol[:, nh] * A[nh]).sum((1, 2)) / 1e12
    out["ice_vol_sh"] = (ivol[:, sh] * A[sh]).sum((1, 2)) / 1e12
    # ocean heat content per level and box (sum T x area over finite cells; area sums kept for the volume check)
    boxes = [_box(g, b) for b in BOX.values()]
    ohc = np.zeros((len(keep), 19, len(BOX)))
    oar = np.zeros((len(keep), 19, len(BOX)))
    for k in range(19):
        v = f"temperatureCoarsened_{k}"
        if v not in d.variables:
            continue
        T = _get(d, v)[keep]
        ok = np.isfinite(T)
        T0 = np.where(ok, T, 0.0)
        for j, bm in enumerate(boxes):
            aa = g["area"] * bm
            ohc[:, k, j] = (T0 * aa).sum((1, 2))
            oar[:, k, j] = (ok * aa).sum((1, 2))
    out["ohc_lev"] = ohc
    out["ohc_area"] = oar
    # Drake Passage (lon 292.5, 66S-54S)
    jd = (lat >= -66) & (lat <= -54)
    idk = int(np.argmin(np.abs(lon - 292.5)))
    if "velocityZonalCoarsened_0" in d.variables:
        u0 = _get(d, "velocityZonalCoarsened_0")[keep][:, jd, idk]
        out["drake_u0"] = np.nanmean(u0, axis=1)
    if "velocityZonalCoarsened_18" in d.variables:
        tr = np.zeros(len(keep))
        for k in range(19):
            u = _get(d, f"velocityZonalCoarsened_{k}")[keep][:, jd, idk]
            tr += np.nansum(u * g["dy"][jd][None] * DZ[k], axis=1)
        out["drake_T"] = tr / 1e6
    if "velocityMeridionalCoarsened_18" in d.variables:
        atl = atlantic_mask(np.isfinite(sst[0]), lat, lon)
        trn = np.zeros((len(keep), len(lat), 19))
        are = np.zeros((len(keep), len(lat), 19))
        for k in range(19):
            v = _get(d, f"velocityMeridionalCoarsened_{k}")[keep]
            ok = np.isfinite(v) & atl[None]
            ww = (g["dx"][:, None] * DZ[k])[None]
            trn[:, :, k] = (np.where(ok, v, 0.0) * ww).sum(2)
            are[:, :, k] = (ok * ww).sum(2)
        out["atl_tr"] = trn
        out["atl_ar"] = are
    for i, ii in enumerate(keep):
        ym = yms[ii]
        accO.add(ym, cnt[ii], {k: v[i] for k, v in out.items()})
        accM.add(ym, cnt[ii], {"ice": ice[i].astype(np.float32)})
        y = ym[0]
        s = accY.setdefault(y, {})
        s["sst"] = s.get("sst", 0) + np.nan_to_num(sst[i]).astype(np.float64) * cnt[ii]
        s["wet"] = s.get("wet", 0) + wet[i] * cnt[ii]
        s["ice"] = s.get("ice", 0) + ice[i].astype(np.float64) * cnt[ii]
        s["c_ocn"] = s.get("c_ocn", 0) + cnt[ii]


def _meandiag(run_dir, source, ylim, acc):
    """6-hourly global means of net TOA and total-energy tendency -> per-month sums."""
    p = f"{run_dir}/atmosphere/mean_diagnostics.nc"
    if not os.path.exists(p):
        return
    d = nc.Dataset(p)
    key = "gen" if source == "predictions" else "target"
    vt, ve = f"weighted_mean_{key}-net_energy_flux_toa_into_atmosphere", f"weighted_mean_{key}-total_energy_ace2_path_tendency"
    if vt not in d.variables:
        return
    toa = np.ma.filled(d[vt][:].astype(np.float64), np.nan)
    ded = np.ma.filled(d[ve][:].astype(np.float64), np.nan) if ve in d.variables else np.full_like(toa, np.nan)
    m = nc.Dataset(f"{run_dir}/atmosphere/monthly_mean_predictions.nc")
    it = m["init_time"]
    t0 = nc.num2date(np.asarray(it[:])[0], it.units, getattr(it, "calendar", "noleap"))
    t0 = cftime.DatetimeNoLeap(t0.year, t0.month, t0.day, t0.hour)
    n = len(toa)
    days = np.arange(n) * 0.25
    tt = cftime.num2date(days, f"days since {t0.strftime('%Y-%m-%d %H:%M:%S')}", "noleap")
    ym = np.array([(x.year, x.month) for x in tt])
    for (y, mo) in sorted(set(map(tuple, ym))):
        if not (ylim[0] <= y <= ylim[1]):
            continue
        sel = (ym[:, 0] == y) & (ym[:, 1] == mo) & np.isfinite(toa)
        if sel.sum() == 0:
            continue
        a = acc.setdefault((y, mo), [0.0, 0.0, 0.0, 0])
        if a[3] and source == "target":
            continue   # target overlap: keep first
        a[0] += toa[sel].sum()
        a[1] += np.nan_to_num(ded[sel]).sum()
        a[3] += int(sel.sum())


def reduce_member(name, spec):
    dirs, source = spec
    accA, accO, accMa, accMo, accY, md = Acc(), Acc(), Acc(), Acc(), {}, {}
    for run, y0, y1 in dirs:
        if not os.path.isdir(_rundir(run)):
            print(name, "missing", run, flush=True)
            continue
        for seg in _segments(run):
            fa, fo = f"{seg}/atmosphere/monthly_mean_{source}.nc", f"{seg}/ocean/monthly_mean_{source}.nc"
            if os.path.exists(fa):
                _atm_file(fa, accA, accMa, accY, (y0, y1))
            if os.path.exists(fo):
                _ocn_file(fo, accO, accMo, accY, (y0, y1))
            _meandiag(seg, source, (y0, y1), md)
    keys = sorted(set(accA.c) & set(accO.c))
    g = _G
    out = {"ym": np.array(keys, np.int64), "lat": g["lat"], "lon": g["lon"]}
    for acc in (accA, accO):
        ks = sorted(acc.v[keys[0]])
        for k in ks:
            out[k] = np.stack([acc.v[ym][k] for ym in keys]).astype(np.float32)
    out["toa_net"] = np.array([md[k][0] / md[k][3] if k in md and md[k][3] else np.nan for k in keys])
    out["dEdt"] = np.array([md[k][1] / md[k][3] if k in md and md[k][3] else np.nan for k in keys])
    # ice extent / spurious ice / yearly and decadal maps from merged monthly maps
    ICE = np.stack([accMo.v[k]["ice"] for k in keys]).astype(np.float32)
    T2 = np.stack([accMa.v[k]["t2m"] for k in keys]).astype(np.float32)
    A = g["area"] * g["sea"]
    lat = g["lat"]
    nh, sh = lat > 0, lat < 0
    e = ICE >= 0.15
    out["ice_ext_nh"] = (e[:, nh] * A[nh]).sum((1, 2)) / 1e12
    out["ice_ext_sh"] = (e[:, sh] * A[sh]).sum((1, 2)) / 1e12
    idx0 = set(keys)
    ln, ls = (lat > 0) & (lat < 50), (lat < 0) & (lat > -50)
    out["ice_lowlat_n"] = (e[:, ln] * A[ln]).sum((1, 2)) / 1e12
    out["ice_lowlat_s"] = (e[:, ls] * A[ls]).sum((1, 2)) / 1e12
    yrs = sorted({y for y, m in keys if all((y, mm) in idx0 for mm in range(1, 13))})
    idx = {k: i for i, k in enumerate(keys)}
    out["year"] = np.array(yrs, np.int64)
    out["txm"] = np.stack([T2[[idx[(y, m)] for m in range(1, 13)]].max(0) for y in yrs]).astype(np.float32)
    out["tnm"] = np.stack([T2[[idx[(y, m)] for m in range(1, 13)]].min(0) for y in yrs]).astype(np.float32)
    out["sep_ice"] = np.stack([np.round(ICE[idx[(y, 9)]] * 100) for y in yrs]).astype(np.uint8)
    out["mar_ice"] = np.stack([np.round(ICE[idx[(y, 3)]] * 100) for y in yrs]).astype(np.uint8)
    decs = sorted({y // 10 * 10 for y in yrs})
    out["decades"] = np.array(decs)
    out["icemax_dec"] = np.stack([np.stack([ICE[[idx[(y, m)] for y in yrs if y // 10 * 10 == dd]].max(0)
                                            for m in range(1, 13)]) for dd in decs])
    out["icemax_dec"] = np.round(out["icemax_dec"] * 100).astype(np.uint8)
    for v in ANN:
        rows = []
        for y in yrs:
            s = accY[y]
            if v in ("sst",):
                rows.append(np.where(s["wet"] > 0, s["sst"] / np.maximum(s["wet"], 1e-9), np.nan))
            elif v == "ice":
                rows.append(s["ice"] / s["c_ocn"])
            else:
                rows.append(s[v] / s["c_atm"])
        out[f"ann_{v}"] = np.stack(rows).astype(np.float32)
    np.savez_compressed(f"{OUT}/{name}.npz", **out)
    return name, len(keys), (keys[0], keys[-1])


def job(a):
    name, spec = a
    try:
        return reduce_member(name, spec)
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        return name, -1, repr(e)


KEEP_RAW_MEMBERS = (1, 2)


def janitor(run):
    """Delete the bulky raw outputs of a reduced run (plan section 2 item 5). Keeps m1-m2 monthly files, m1 daily."""
    import re
    d = _rundir(run)
    m = re.search(r"-m(\d+)$", d)
    k = int(m.group(1)) if m else 0
    if not os.path.exists(f"{d}/DONE") or not os.path.exists(f"{OUT}/{os.path.basename(d)}.npz"):
        return f"{run}: not done or not reduced, kept"
    gone = []
    for realm in ("atmosphere", "ocean"):
        pats = []
        if k not in KEEP_RAW_MEMBERS:
            pats += ["monthly_mean_predictions.nc", "monthly_mean_target.nc"]
        if k != 1:
            pats += ["daily_predictions.nc", "daily_target.nc", "daily.nc", "tc6h_predictions.nc", "tc6h_target.nc"]
        for f in pats:
            p = f"{d}/{realm}/{f}"
            if os.path.exists(p):
                os.remove(p)
                gone.append(f"{realm}/{f}")
    return f"{run}: removed {gone}"


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--nproc", type=int, default=16)
    ap.add_argument("--target", action="store_true", help="also reduce the run's E3SM target")
    ap.add_argument("--janitor", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    jobs = []
    for r in a.runs:
        n = os.path.basename(r.rstrip("/"))
        jobs.append((n, ([(r, 0, 9999)], "predictions")))
        if a.target:
            jobs.append((f"{n}.target", ([(r, 0, 9999)], "target")))
    ok = set()
    with ProcessPoolExecutor(a.nproc) as ex:
        for r in ex.map(job, jobs):
            print(*r, flush=True)
            if r[1] > 0:
                ok.add(r[0])
    if a.janitor:
        for r in a.runs:
            if os.path.basename(r.rstrip("/")) in ok:
                print(janitor(r), flush=True)


if __name__ == "__main__":
    main()
