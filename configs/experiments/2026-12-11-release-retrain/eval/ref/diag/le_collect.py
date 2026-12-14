"""Collect per-member series from the 25-member E3SMv3 LE (v3.XLE on CFS) for the diagnostics port
(notes/DIAG-PORT-PLAN.md Phase 0 reference extraction). Port of O/scripts/paper_compare/le_collect.py: only the output
path changed (eval/ref/diag/le_series.npz).

Readers follow scripts/underwarm/le_reconcile.py (same files, same open / ice-inclusive / 50S-50N SST measures).
Per member, 1940-2024:
  annual   sst_open, sst_all (all~: TS under open water, 271.35 K under ice, over all ocean = 1-LANDFRAC),
           sst_l50 (open water 50S-50N), ts_glob (all-surface TS), gmst (glb TREFHT), fsntoa, flut, ntoa (glb)
  monthly  nino34 (TS area mean 5S-5N, 190-240E, no anomaly), nh/sh sea-ice area and extent (ice = 1-LANDFRAC-OCNFRAC,
           extent = ocean area of cells with ice/(1-LANDFRAC) >= 0.15), global sst_all
Per member, 2031-2050 (cmip_ts): annual rtmt global mean; ts_l50 / ts_glob with the member's 2015-2024 monthly
OCNFRAC climatology as a fixed mask (as notes/papers/lin2026-e3smv3-3-LE.md section 5).
Check: ICEFRAC (2005-2014 only on CFS) against 1-LANDFRAC-OCNFRAC, member 0101.

    python -I eval/ref/diag/le_collect.py      (compute node, Pool(25); ~15 GB read)
Writes eval/ref/diag/le_series.npz.
"""
import glob
import os
from multiprocessing import Pool

import numpy as np
import xarray as xr

LE = "/global/cfs/cdirs/e3smdata/simulations/v3.XLE"
OUT = os.path.join(os.path.dirname(os.path.realpath(__file__)), "le_series.npz")
MEMBERS = sorted(os.path.basename(d).split("_")[-1] for d in glob.glob(f"{LE}/v3.LR.historical_0*"))
Y0, Y1 = 1940, 2024
R_EARTH = 6.371e6


def _invariant():
    lf = xr.open_dataset(f"{LE}/invariant/E3SMv3_landfrac.nc")
    return lf.LANDFRAC.values.astype(np.float64), lf.area.values.astype(np.float64), lf.lat.values, lf.lon.values


def series(m):
    d = f"{LE}/v3.LR.historical_{m}/post/atm"
    lf, area, lat, lon = _invariant()
    ocn_all = 1 - lf
    nh = (lat > 0)[:, None]
    sh = (lat < 0)[:, None]
    l50 = (np.abs(lat) <= 50)[:, None]
    nino = ((lat >= -5) & (lat <= 5))[:, None] & ((lon >= 190) & (lon <= 240))[None, :]
    mon = {k: [] for k in ("nino34", "nh_area", "nh_ext", "sh_area", "sh_ext", "sst_all_m", "sst_open_m")}
    ann = {k: [] for k in ("sst_open", "sst_all", "sst_l50", "ts_glob")}
    for y0 in range(Y0, Y1 + 1, 5):
        ts = xr.open_dataset(f"{d}/180x360_aave/ts/monthly/5yr/TS_{y0}01_{y0 + 4}12.nc").TS.values.astype(np.float64)
        oc = xr.open_dataset(f"{d}/180x360_aave/ts/monthly/5yr/OCNFRAC_{y0}01_{y0 + 4}12.nc").OCNFRAC.values
        oc = oc.astype(np.float64)
        ice = np.clip(ocn_all[None] - oc, 0, 1)
        w = area[None] * np.ones_like(ts)
        op = (ts * oc * w).sum((1, 2)) / (oc * w).sum((1, 2))
        al = ((oc * ts + ice * 271.35) * w).sum((1, 2)) / (ocn_all[None] * w).sum((1, 2))
        l5 = (ts * oc * w * l50).sum((1, 2)) / (oc * w * l50).sum((1, 2))
        tg = (ts * w).sum((1, 2)) / w.sum((1, 2))
        conc = np.where(ocn_all[None] > 0.01, ice / np.maximum(ocn_all[None], 1e-6), 0)
        ext = (conc >= 0.15) * ocn_all[None] * w
        s2 = R_EARTH**2 / 1e12  # sr -> 1e6 km2
        mon["nino34"] += list((ts * w * nino).sum((1, 2)) / (w * nino).sum((1, 2)))
        mon["nh_area"] += list((ice * w * nh).sum((1, 2)) * s2)
        mon["sh_area"] += list((ice * w * sh).sum((1, 2)) * s2)
        mon["nh_ext"] += list((ext * nh).sum((1, 2)) * s2)
        mon["sh_ext"] += list((ext * sh).sum((1, 2)) * s2)
        mon["sst_all_m"] += list(al)
        mon["sst_open_m"] += list(op)
        for k, v in (("sst_open", op), ("sst_all", al), ("sst_l50", l5), ("ts_glob", tg)):
            ann[k] += list(v.reshape(-1, 12).mean(1))
        if y0 == 2015:
            oc_clim = oc.reshape(-1, 12, *oc.shape[1:])
        elif y0 == 2020:
            oc_clim = np.concatenate([oc_clim, oc.reshape(-1, 12, *oc.shape[1:])]).mean(0)
    glb = {}
    for v in ("TREFHT", "FSNTOA", "FLUT"):
        x = []
        for y0 in range(Y0, Y1 + 1, 5):
            x += list(xr.open_dataset(f"{d}/glb/ts/monthly/5yr/{v}_{y0}01_{y0 + 4}12.nc")[v].values[:, 0])
        glb[v] = np.array(x, dtype=np.float64).reshape(-1, 12).mean(1)
    out = {k: np.array(v) for k, v in ann.items()} | {k: np.array(v) for k, v in mon.items()}
    out["gmst"] = glb["TREFHT"]
    out["fsntoa"] = glb["FSNTOA"]
    out["flut"] = glb["FLUT"]
    out["ntoa"] = glb["FSNTOA"] - glb["FLUT"]
    # 2031-2050 from cmip_ts
    c = f"{d}/180x360_aave/cmip_ts/monthly"
    rt, t5, tgl = [], [], []
    for y0 in (2031, 2036, 2041, 2046):
        r = xr.open_dataset(glob.glob(f"{c}/rtmt_Amon_*_{y0}01-*.nc")[0]).rtmt.values.astype(np.float64)
        t = xr.open_dataset(glob.glob(f"{c}/ts_Amon_*_{y0}01-*.nc")[0]).ts.values.astype(np.float64)
        w = area[None] * np.ones_like(t)
        ocm = np.tile(oc_clim, (t.shape[0] // 12, 1, 1))
        rt += list(((r * w).sum((1, 2)) / w.sum((1, 2))).reshape(-1, 12).mean(1))
        t5 += list(((t * ocm * w * l50).sum((1, 2)) / (ocm * w * l50).sum((1, 2))).reshape(-1, 12).mean(1))
        tgl += list(((t * w).sum((1, 2)) / w.sum((1, 2))).reshape(-1, 12).mean(1))
    out["rtmt_2031"] = np.array(rt)
    out["sst_l50_2031"] = np.array(t5)
    out["ts_glob_2031"] = np.array(tgl)
    # ICEFRAC check (2005-2014)
    if m == "0101":
        chk = []
        for y0 in (2005, 2010):
            ic = xr.open_dataset(f"{d}/180x360_aave/ts/monthly/5yr/ICEFRAC_{y0}01_{y0 + 4}12.nc").ICEFRAC.values
            oc = xr.open_dataset(f"{d}/180x360_aave/ts/monthly/5yr/OCNFRAC_{y0}01_{y0 + 4}12.nc").OCNFRAC.values
            ice = np.clip(ocn_all[None] - oc, 0, 1)
            chk += list(zip((ic * area * nh).sum((1, 2)) * R_EARTH**2 / 1e12, (ice * area * nh).sum((1, 2)) * R_EARTH**2 / 1e12))
        out["icefrac_check_nh"] = np.array(chk)
    print(m, "done", flush=True)
    return m, out


def main():
    with Pool(25) as p:
        res = p.map(series, MEMBERS)
    keys = [k for k in res[0][1] if k != "icefrac_check_nh"]
    z = {k: np.stack([o[k] for _, o in res]) for k in keys}
    z["icefrac_check_nh"] = dict(res)["0101"]["icefrac_check_nh"]
    z["members"] = np.array(MEMBERS)
    z["years"] = np.arange(Y0, Y1 + 1)
    z["years_2031"] = np.arange(2031, 2051)
    np.savez(OUT, **z)
    print("wrote", OUT, {k: v.shape for k, v in z.items()})


if __name__ == "__main__":
    main()
