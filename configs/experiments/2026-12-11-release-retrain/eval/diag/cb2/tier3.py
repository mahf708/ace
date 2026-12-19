#!/usr/bin/env python3
"""ClimateBench-v2 (arXiv 2610.04558) Tier III analogues for the released emulator B4e3+Se50.

A. Perfect-model test (Sec. 6.2): E3SM is the 'ESM', its never-trained aigo members 0051c, 0151c, 0251c and 0301c are
   pseudo-observations. Fair CRPS of annual regional means (absolute values: mean bias counts) of the 50-member
   emulator ensemble, averaged over the four pseudo-observations, in two windows: 2015-2039 (inside the training years,
   trajectories never trained on) and 2040-2063 (after the last training year 2039; the only out-of-time window).
   Reference: the leave-one-out E3SM ensemble (the other aigo members: 0101, 0201 to 2055, and the other three CFS
   members), i.e. S = 0 means 'as good as E3SM at predicting an E3SM member'. Climatology baseline: E3SM 0101 1995-2014
   mean. Also a map score: area mean of the per-cell fair CRPS of the window-mean T2m and precipitation fields.
   This does NOT meet the paper's design (training restricted to the historical period); see the report.
B. Large-ensemble spread (Sec. 6.2, Table 3, extended): inter-member variance of annual-mean T2m and precipitation
   about the ensemble mean, averaged over 1990-2024, emulator members 1-25 against the 25 E3SMv3 LE members:
   area-weighted variance ratio and spatial correlation of the s.d. maps (also 1990-2004 and 2010-2024).
    python eval/diag/cb2/tier3.py [nproc]   -> eval/diag/out/cb2/tier3.json, fig/tier3_*.png
"""
import json
import os
import sys
from multiprocessing import Pool

import netCDF4 as nc
import numpy as np

EXP = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = f"{EXP}/runs"
C = f"{EXP}/diag/cache/cb2"
RC = f"{EXP}/diag/cache"
NM = 25
MEMF = {"0051c": "0051", "0151c": "0151", "0251c": "0251", "0301c": "0301", "0201": "0201"}
SEA_FRAC_FILE = "/pscratch/sd/m/mahf708/e3sm-hist-inputs/landfrac5d/landfrac5d.1990.nc"
RNG = np.random.default_rng(20261205)
YE = np.arange(2015, 2064)
HELD = ["0051c", "0151c", "0251c", "0301c"]


def crps_fair(x, y):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    M = len(x)
    return np.abs(x - y).mean() - np.abs(x[:, None] - x[None, :]).sum() / (2.0 * M * (M - 1))


def crps_fair_field(x, y):
    """x (M, ...) ensemble, y (...) -> per-cell fair CRPS."""
    M = x.shape[0]
    a = np.abs(x - y[None]).mean(0)
    b = np.zeros_like(a)
    for i in range(M):
        b += np.abs(x[i][None] - x).sum(0)
    return a - b / (2.0 * M * (M - 1))


def grid():
    with nc.Dataset(SEA_FRAC_FILE) as d:
        land = np.clip(np.asarray(d["LANDFRAC"][0], np.float64), 0, 1)
        lat = np.asarray(d["lat"][:], np.float64)
    w = np.cos(np.deg2rad(lat))[:, None] * np.ones(land.shape[1])
    LAT = lat[:, None] * np.ones(land.shape[1])
    regs = {"global": w, "land": w * land, "ocean": w * (1 - land), "tropics": w * (np.abs(LAT) < 30),
            "NH30-90": w * (LAT >= 30), "SH30-90": w * (LAT <= -30), "arctic60-90": w * (LAT >= 60),
            "land_tropics": w * land * (np.abs(LAT) < 30), "land_NH30-90": w * land * (LAT >= 30)}
    return lat, w, regs


def regmeans(maps, regs):
    """maps (..., 180, 360) -> dict reg -> (...)"""
    return {k: np.tensordot(maps, v, axes=([-2, -1], [0, 1])) / v.sum() for k, v in regs.items()}


def _emu(k):
    d = np.load(f"{RC}/le-rc3-m{k}.npz")
    yrs = d["year"]
    out = {}
    for v, key in (("t2m", "ann_t2m"), ("pr", "ann_precip")):
        x = d[key]
        out[v] = np.stack([x[yrs == y][0] for y in YE]).astype(np.float32)
        out[f"{v}_hist"] = np.stack([x[yrs == y][0] for y in range(1979, 2015)]).astype(np.float32)
    return k, out


def e3sm_series():
    """name -> {var: (ny_YE, 180, 360)} absolute annual maps on YE (nan where missing); climatology of 0101, 1995-2014."""
    E, clim = {}, {}
    for m in ["0101"] + HELD + ["0201"]:
        d = np.load(f"{RC}/le-rc3-m1.target.npz" if m == "0101" else f"{C}/mem_{MEMF[m]}.npz")
        yrs = d["year"]
        E[m] = {}
        for v, k in (("t2m", "ann_t2m"), ("pr", "ann_precip")):
            x = d[k]
            a = np.full((len(YE),) + x.shape[1:], np.nan, np.float32)
            for i, y in enumerate(YE):
                if (yrs == y).any():
                    a[i] = x[yrs == y][0]
            E[m][v] = a
            if m == "0101":
                clim[v] = np.mean([x[yrs == y][0] for y in range(1995, 2015)], 0)
    return E, clim


def boot_ci(e_emu, e_ref, n=2000):
    """e_* (n_obs, n_years) per-year CRPS -> 5-95% of S over years (2-yr blocks) x pseudo-obs."""
    no, T = e_emu.shape
    s = []
    for _ in range(n):
        st = RNG.integers(0, T, int(np.ceil(T / 2)))
        ti = np.concatenate([(x + np.arange(2)) % T for x in st])[:T]
        oi = RNG.integers(0, no, no)
        s.append(1 - np.nanmean(e_emu[oi][:, ti]) / np.nanmean(e_ref[oi][:, ti]))
    return np.percentile(s, [5, 95]).tolist()


def perfect(emu, E, clim, regs, w):
    out = {}
    for v in ("t2m", "pr"):
        er = regmeans(emu[v], regs)                         # reg -> (50, ny)
        Er = {m: regmeans(E[m][v], regs) for m in E}        # m -> reg -> (ny,)
        cr = regmeans(clim[v], regs)
        for win, (y0, y1) in (("2015-2039", (2015, 2039)), ("2040-2063", (2040, 2063))):
            ti = np.where((YE >= y0) & (YE <= y1))[0]
            for reg in regs:
                ee, eref, ecl, bias = [], [], [], []
                for o in HELD:
                    y = Er[o][reg][ti]
                    others = [m for m in E if m != o]
                    ee.append([crps_fair(er[reg][:, t], y[i]) for i, t in enumerate(ti)])
                    eref.append([crps_fair(np.array([Er[m][reg][t] for m in others]), y[i]) for i, t in enumerate(ti)])
                    ecl.append(np.abs(cr[reg] - y))
                    bias.append(np.nanmean(er[reg][:, ti].mean(0) - y))
                ee, eref, ecl = np.array(ee), np.array(eref), np.array(ecl)
                key = f"{v}|{reg}|{win}"
                out[key] = dict(E_emu=float(np.nanmean(ee)), E_E3SM_loo=float(np.nanmean(eref)), E_clim=float(np.nanmean(ecl)),
                                S_vs_E3SM=float(1 - np.nanmean(ee) / np.nanmean(eref)),
                                S_vs_clim=float(1 - np.nanmean(ee) / np.nanmean(ecl)),
                                S_vs_E3SM_ci90=boot_ci(ee, eref), emu_minus_obs_mean=float(np.mean(bias)))
            # map score on the window-mean field
            em = np.nanmean(emu[v][:, ti], 1)
            ee_m, er_m = [], []
            for o in HELD:
                y = np.nanmean(E[o][v][ti], 0)
                others = [m for m in E if m != o]
                ens = np.stack([np.nanmean(E[m][v][ti], 0) for m in others])
                ee_m.append(np.sum(crps_fair_field(em, y) * w) / w.sum())
                er_m.append(np.sum(crps_fair_field(ens, y) * w) / w.sum())
            out[f"{v}|map|{win}"] = dict(E_emu=float(np.mean(ee_m)), E_E3SM_loo=float(np.mean(er_m)),
                                         S_vs_E3SM=float(1 - np.mean(ee_m) / np.mean(er_m)))
    return out


def spread(emu25, le, lat_e, w):
    out = {}
    for v in ("t2m",):
        a = emu25[v]                                         # (25, 35, 180, 360) 1990-2024
        b = le[v]
        for lab, (y0, y1) in (("1979-2014", (0, 36)),):
            va = np.var(a[:, y0:y1], axis=0, ddof=1).mean(0)
            vb = np.var(b[:, y0:y1], axis=0, ddof=1).mean(0)
            ratio = float(np.sum(va * w) / np.sum(vb * w))
            sa, sb = np.sqrt(va), np.sqrt(vb)
            ma = sa - np.sum(sa * w) / w.sum()
            mb = sb - np.sum(sb * w) / w.sum()
            r = float(np.sum(w * ma * mb) / np.sqrt(np.sum(w * ma * ma) * np.sum(w * mb * mb)))
            # land and tropical-ocean ratios
            out[f"{v}|{lab}"] = dict(variance_ratio=ratio, sd_pattern_r=r)
        out[f"{v}|maps"] = (np.sqrt(np.var(a, axis=0, ddof=1).mean(0)), np.sqrt(np.var(b, axis=0, ddof=1).mean(0)))
    return out


def main():
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 25
    lat, w, regs = grid()
    with Pool(nproc) as p:
        res = dict(p.map(_emu, range(1, NM + 1)))
    emu = {v: np.stack([res[k][v] for k in range(1, NM + 1)]) for v in ("t2m", "pr")}
    E, clim = e3sm_series()
    out = {"perfect_model": perfect(emu, E, clim, regs, w)}
    for k, v in out["perfect_model"].items():
        if "|global|" in k or "|land|" in k or "|map|" in k or "arctic" in k:
            print(k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()}, flush=True)
    # spread test
    le = np.load(f"{C}/le_ann_maps.npz")
    lel = le["lat"]
    lei = {}
    for v in ("t2m",):
        x = le[v][:, (le['years'] >= 1979) & (le['years'] <= 2014)]
        # interpolate the regular 1-degree LE grid to the emulator's latitudes (same longitudes)
        idx = np.searchsorted(lel, lat).clip(1, len(lel) - 1)
        f = ((lat - lel[idx - 1]) / (lel[idx] - lel[idx - 1]))[:, None]
        lei[v] = x[..., idx - 1, :] * (1 - f) + x[..., idx, :] * f
    emu25 = {"t2m": np.stack([res[k]["t2m_hist"] for k in range(1, NM + 1)]),
             "pr": np.stack([res[k]["pr_hist"] for k in range(1, NM + 1)])}
    sp = spread(emu25, lei, lat, w)
    maps = {k: sp.pop(k) for k in list(sp) if k.endswith("|maps")}
    out["spread"] = sp
    print(json.dumps(sp), flush=True)
    with open(f"{EXP}/diag/out/cb2/tier3.json", "w") as f:
        json.dump(out, f, indent=1)

    print("done", flush=True)


if __name__ == "__main__":
    main()
