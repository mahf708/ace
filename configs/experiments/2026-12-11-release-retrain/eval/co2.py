"""Score the CO2-response battery written by eval/make_co2.py (port of the old campaign's CO2 scorers).

    python -I eval/co2.py <tok> [...]      -> eval/results/co2-a<tok>.{json,md}
    python -I eval/co2.py --known-answer   -> eval/results/co2-known-answer.{json,txt}: the same scorers on the old
                                              runs that survive on CFS (read-only), against the old numbers
    python -I eval/co2.py --make-ref       -> eval/ref/co2/piclim_land.npz (E3SM piClim-histGHG / control land T2m,
                                              CFS; compute node)
    flags: --runs-dir D, --results-dir D, --short (score runs shorter than the design: smoke tests), --no-write
Run on a compute node the first time (one netCDF pass per run, cached in <run>/co2_reduce.npz).

Old sources (O = common.OLD_EXP), same formulas unless stated:
  aimip  O/scripts/aimip/{reduce,reduce2,calib_d8,analyze}.py (PREREG-AIMIP-CONSISTENCY-20261208 + addendum A1):
         land = LANDFRAC >= 0.5 north of 60S, ocean = 1 - LANDFRAC >= 0.5, cos-lat weights, annual means of the 12
         monthly means; trends OLS per decade, SE inflated by sqrt((1+r1)/(1-r1)); seed means first.
         W40 = 1990-2029 (main), W35 = 1990-2024 (R_fast), W20 = 1990-2009 (O/scripts/co2_clock/analyze.py hold():
         LANDFRAC-weighted land, plain OLS: the 11-30 co2-clock table). [hist-held] = the CO2-input effect.
         Radiative vs shortcut (analyze.py M1): S_X = [hist-held](net) - [hist-held](RR1e2); RR1e2 (CO2 input pinned,
         fixed RRTMG pathway) cannot be re-run (checkpoint and reroute code are not in this repo), so its measured W40
         land value enters as a constant, R_RAD_RR1 = 0.087 K/dec (0.162 - 0.075, LOG 12-08 07:14/07:30). The
         S_X and the radiative share are therefore NOT measured for a new checkpoint (labelled so in the md); added
         12-12: [hist-held] itself, and S_X' = [hist-held] - 0.087 x ERF355(this) / ERF355(B4e3 = 1.33), the RR1
         constant scaled by this checkpoint's measured x1.25 ERF (still an assumption, not a measurement). The
         stratospheric marker is the registered K2 test (M5): T_0 cooling C = -trend of global annual T_0; RIGHT
         PATHWAY if |C_held| <= 0.25 C_truth and C_hist >= 0.5 C_truth (the radiative pathway of the CO2 input is
         active and carries the cooling). R_fast (WR iii) = W35 land [hist-held] / E3SM piClim-histGHG fast trend
         1990-2024 (EXCESS if >= 2 with 90% bootstrap lower bound > 1). Tropical amplification (P1/M2): A2 =
         trend(T_2)/trend(T_6), 20S-20N zonal means, W40, ratio to E3SM with a 4-yr moving-block bootstrap.
         Also K3 (QBO: U_0 10S-10N deseasonalised monthly SD) and the W40 part of M4 (DJF jet J and gradient G).
  step   O/scripts/lit1206/grad_co2_sst.py report(): land = LANDFRAC > 0.5, |lat| < 60; ocean cells LANDFRAC <
         0.01; per 100 ppm = (k - 1) x the IC month's co2vmr; windows day 1 (steps 1-4), days 1-3, 8-14, 46-60.
  erf    O/scripts/idealized_co2/analyze2.py alone_series/diff + O/scripts/co2fix/analyze_probes.erf: arm minus x1
         (same seed), annual means years 2-10, seed mean; ERF = d net_energy_flux_toa_into_atmosphere; land T2m
         LANDFRAC-weighted; marine air = (1 - LANDFRAC) weighted, |lat| <= 50. ERF355 = x1.25, ERF426 = x1.5
         (O/scripts/co2fix/retrain_score.py GATES: F1 1.46-2.18 and 2.47-3.70 W m-2).
  p4k    O/scripts/lit1206/plus4k_score.py: (p4 - p0)/4 per seed; global means years 2-5 from annual_diagnostics,
         land/ocean/tropical from time_mean maps (whole run); LANDFRAC > 0.5 / < 0.5; mean [min, max] over seeds.
"""
import argparse
import datetime as dt
import glob
import json
import os
import sys

import cftime
import netCDF4
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import common as C  # noqa: E402

MEMBER_0101 = f"{C.MEMBER_ROOT}/v3.LR.historical_0101.aigo/run/v3.LR.historical_0101.aigo"
LF_FILE = f"{MEMBER_0101}.eam.h0.1990-01.nc"
REF_DIR = f"{C.EVAL}/ref/co2"
PICLIM_REF = f"{REF_DIR}/piclim_land.npz"
PICLIM_SRC = "/global/cfs/cdirs/m5451/mahf708/hist-v2026.10/runs/deep/w6-co2/e3sm"
CFS_RUNS = "/global/cfs/cdirs/m5451/mahf708/hist-v2026.10/runs"
CACHE = "co2_reduce.npz"
CACHE_VERSION = 1
R_RAD_RR1 = 0.087  # K/dec, W40 land [hist-held] of RR1e2 (old campaign; see docstring)
ERF355_B4E3 = 1.33  # W m-2, old B4e3 (rc3 atmosphere) x1.25 ERF, years 2-10: scales R_RAD_RR1 to another checkpoint
RR1_NOTE = "uses old RR1 radiative constant; not measured for this checkpoint"
RNG_SEED = 20261208
WINDOWS = {"W40": (1990, 2029), "W35": (1990, 2024), "W20": (1990, 2009)}
ZV = ["T_0", "T_1", "T_2", "T_3", "T_4", "T_5", "T_6", "T_7", "U_0", "U_4", "Tat2m"]
STEP_ICS = 8
STEP_WIN = {"day1": (0, 4), "d1_3": (0, 12), "d8_14": (28, 56), "d46_60": (180, 240)}
STEP_K = {"co2x1.2": 1.2, "co2x2": 2.0, "co2x4": 4.0}
ERF_K = {"x0p5": 0.5, "x1p25": 1.25, "x1p5": 1.5, "x2": 2.0, "x4": 4.0}

# ------------------------------------------------------------------------------------------- reference values
# Old ACE values (release atmosphere B4e3 = rc3's atmosphere: the L6 gate reproduces 0.0751 vs 0.075; E66S06e9) and
# E3SM values; sources in eval/ref/co2-reference.md.
OLD = {
    "rc3": {
        "aimip": {"W40_land_truth": 0.412, "W40_land_hist": 0.404, "W40_held_kept": 0.60, "W40_co2_share": 0.40,
                  "S_X": 0.075, "S_X_share": 0.19, "rad_share": 0.21, "R_fast": 3.1, "R_fast_ci": [1.9, 8.1],
                  "A2_ratio": 1.02, "A2_ratio_ci": [0.99, 1.06], "T0_hist_over_truth": 1.02, "K2": "RIGHT PATHWAY",
                  "qbo_sd_ace": 1.10, "qbo_sd_truth": 4.43, "jet_co2_frac_J": 0.88, "jet_co2_frac_G": 0.12,
                  "W20_glob": {"truth": 0.340, "hist": 0.281, "held": 0.212},
                  "W20_land": {"truth": 0.452, "hist": 0.365, "held": 0.262},
                  "W20_T0": {"truth": -0.474, "hist": -0.276, "held": 0.049}},
        "step": {"co2x1.2": {"d1_3": 0.110, "d8_14": 0.405, "ocn_d8_14": 0.199}, "sst1": {"d8_14": 0.295, "ocn_d8_14": 0.627},
                 "q3": 3.7, "l6_day1": 0.075, "l6_day10": 0.164},
        "erf": {"x0p5": {"ntoa": -2.63, "t2m_land": -0.956}, "x1p25": {"ntoa": 1.33, "t2m_land": 0.496},
                "x1p5": {"ntoa": 2.74, "t2m_land": 0.978, "marine": 0.350}, "x2": {"ntoa": 5.35, "t2m_land": 1.919},
                "x4": {"ntoa": 13.87, "t2m_land": 6.210}, "x4_20yr": 13.45},
        "p4k": {"t2m_land": 0.87, "t2m_ocn": 0.77, "land_ocean_ratio": 1.13, "t2m_glob": 0.80, "UT_amp_glob": 1.41,
                "UT_amp_trop": 1.91, "dT_0": 0.29, "dT0_trop": 0.20, "dT0_ext": 0.34, "pr_pct_per_K": 2.46,
                "FLUT": 2.16, "toa": 1.51, "damping": 1.56},
    },
    "E66S06e9": {
        "step": {"l6_day1": 0.062, "l6_day10": 0.199},
        "erf": {"x0p5": {"ntoa": -2.73, "t2m_land": -0.960}, "x1p25": {"ntoa": 1.41, "t2m_land": 0.496},
                "x1p5": {"ntoa": 2.84, "t2m_land": 0.982, "marine": 0.338}, "x2": {"ntoa": 5.82, "t2m_land": 1.830},
                "x4": {"ntoa": 16.83, "t2m_land": 6.503}},
    },
}
E3SM = {
    "erf": {"x1p25": {"ntoa": 1.843, "t2m_land": 0.265}, "x1p5": {"ntoa": 3.149, "t2m_land": 0.435, "marine": 0.053,
                                                                   "lw_share": 0.90, "land_per_erf": 0.138},
            "F4x_gregory": 6.30, "F1_355": (1.46, 2.18), "F1_426": (2.47, 3.70), "lw_share": (0.64, 1.00),
            "land_per_erf": (0.124, 0.190), "climatebench_4x": (6.5, 9.0)},
    "p4k": {"t2m_land": 5.537 / 4, "t2m_glob": 4.485 / 4, "t2m_ocn": (4.485 - 0.29 * 5.537) / 0.71 / 4,
            "UT_amp_glob": 5.787 / 4.677, "pr_pct_per_K": 100 * (3.386 / 2.951 - 1) / 4, "FLUT": 9.841 / 4,
            "toa": 7.413 / 4, "damping": 1.934, "dT_0": 0.55},
    "step": {"fast_land_per_100ppm_x1p25": 0.265 / 0.7108, "fast_land_per_100ppm_x1p5": 0.435 / 1.4216},
}


# ------------------------------------------------------------------------------------------- shared helpers
_G = {}


def grid():
    if not _G:
        with netCDF4.Dataset(LF_FILE) as d:
            lf = np.clip(np.asarray(d["LANDFRAC"][0], float), 0, 1)
            lat = np.asarray(d["lat"][:], float)
        _G.update(lat=lat, lf=lf, w=np.cos(np.deg2rad(lat))[:, None] * np.ones(lf.shape[1]))
    return _G


def regions():
    g = grid()
    lat2 = g["lat"][:, None] * np.ones(g["lf"].shape[1])
    w, lf = g["w"], g["lf"]
    ocn = (1 - lf) >= 0.5
    return {"glob": w, "land": w * ((lf >= 0.5) & (lat2 > -60)), "ocean": w * ocn, "trocn": w * ocn * (np.abs(lat2) <= 20),
            "landfrac": w * lf}


def done(run):
    try:
        with open(f"{run}/launch.log", errors="replace") as f:
            t = f.read()
    except FileNotFoundError:
        return os.path.exists(f"{run}/DONE")
    return "REAL_EXIT=0" in t[-4000:] or os.path.exists(f"{run}/DONE")


def trend(y, t):
    """O/scripts/aimip/analyze.py trend(): OLS per decade, lag-1 inflated SE. Returns slope, se, p, df."""
    y, t = np.asarray(y, float), np.asarray(t, float)
    ok = np.isfinite(y)
    y, t = y[ok], t[ok]
    n = len(y)
    tc = t - t.mean()
    b = (tc * (y - y.mean())).sum() / (tc ** 2).sum()
    r = y - y.mean() - b * tc
    r1 = min(max(0.0, np.corrcoef(r[:-1], r[1:])[0, 1]) if n > 3 else 0.0, 0.95)
    se = np.sqrt((r ** 2).sum() / max(n - 2, 1) / (tc ** 2).sum()) * np.sqrt((1 + r1) / (1 - r1))
    df = max(n * (1 - r1) / (1 + r1) - 2, 1.0)
    p = 2 * stats.t.sf(abs(b / se), df) if se > 0 else 0.0
    return 10 * b, 10 * se, p, df


def tr(y, t):
    return trend(y, t)[0]


def fnum(x, n=3):
    return "nan" if x is None or not np.isfinite(x) else f"{x:+.{n}f}"


def _dates(var):
    u, cal = var.units, getattr(var, "calendar", "noleap")
    return netCDF4.num2date(np.asarray(var[:]).ravel(), u, cal)


# ------------------------------------------------------------------------------------------- 1 aimip
def reduce_aimip(run, cache=None):
    """Monthly regional means, zonal monthly means (gen, truth = gen - error), annual globals -> npz cache."""
    cache = cache or f"{run}/{CACHE}"
    if os.path.exists(cache):
        z = dict(np.load(cache, allow_pickle=True))
        if int(z.get("version", 0)) == CACHE_VERSION:
            return z
    out = {"version": CACHE_VERSION}
    R = regions()
    for src, fn in (("pred", "monthly_mean_predictions.nc"), ("targ", "monthly_mean_target.nc")):
        with netCDF4.Dataset(f"{run}/{fn}") as d:
            t = _dates(d["valid_time"])
            out["m_ym"] = np.array([[x.year, x.month] for x in t])
            for v, regs in (("Tat2m", ("glob", "land", "ocean", "trocn", "landfrac")), ("TS", ("ocean",))):
                x = d[v]
                res = {r: np.empty(x.shape[1]) for r in regs}
                for t0 in range(0, x.shape[1], 60):
                    a = np.asarray(x[0, t0:t0 + 60], float)
                    for r in regs:
                        res[r][t0:t0 + 60] = (a * R[r][None]).sum((1, 2)) / R[r].sum()
                for r in regs:
                    out[f"m_{src}_{v}_{r}"] = res[r]
    cfg = _yaml(run)
    with netCDF4.Dataset(f"{run}/zonal_mean_diagnostics.nc") as d:
        nb = len(d.dimensions["forecast_step"])
        nsteps = int(cfg["n_forward_steps"])
        f = int(np.ceil(nsteps / min(4096, nsteps)))
        s0 = dt.datetime.fromisoformat(cfg["loader"]["start_indices"]["times"][0])
        start = cftime.DatetimeNoLeap(s0.year, s0.month, s0.day, s0.hour)
        centers = [start + dt.timedelta(hours=6 * (i * f + (f + 1) / 2.0)) for i in range(nb)]
        ym = np.array([[c.year, c.month] for c in centers])
        keys = sorted(set(map(tuple, ym)))
        idx = [np.where((ym[:, 0] == k[0]) & (ym[:, 1] == k[1]))[0] for k in keys]
        out["z_ym"], out["z_factor"], out["z_nbins"] = np.array(keys), f, nb
        out["lat"] = np.asarray(d["lat"][:], float)
        for v in ZV:
            g = np.asarray(d[f"gen-{v}"][:], float)
            e = np.asarray(d[f"error-{v}"][:], float)
            out[f"zg_{v}"] = np.array([g[i].mean(0) for i in idx])
            out[f"zt_{v}"] = np.array([(g - e)[i].mean(0) for i in idx])
    if os.path.exists(f"{run}/annual_diagnostics.nc"):
        with netCDF4.Dataset(f"{run}/annual_diagnostics.nc") as d:
            src = [str(s) for s in d["source"][:]]
            out["a_years"] = np.asarray(d["year"][:])
            for v in ("T_0", "T_1", "Tat2m"):
                x = np.asarray(d[v][:], float)
                out[f"a_{v}_target"] = x[src.index("target"), 0]
                out[f"a_{v}_pred"] = x[src.index("prediction"), 0]
    tmp = cache + ".tmp.npz"
    np.savez(tmp, **out)
    os.replace(tmp, cache)
    return out


def _yaml(run):
    import yaml
    for n in ("job.yaml", "config.yaml"):
        if os.path.exists(f"{run}/{n}"):
            with open(f"{run}/{n}") as f:
                return yaml.safe_load(f)
    raise FileNotFoundError(f"{run}: no job.yaml/config.yaml")


def _annual(ym, x, y0, y1):
    """Mean of the 12 monthly means of each year; nan if a month is missing (analyze.annual_from)."""
    d = {(int(a), int(b)): v for (a, b), v in zip(ym, x)}
    return np.array([np.mean(v) if np.all(np.isfinite(v := [d.get((y, m), np.nan) for m in range(1, 13)])) else np.nan
                     for y in range(y0, y1 + 1)])


def _djf(ym, x, y0, y1):
    d = {(int(a), int(b)): v for (a, b), v in zip(ym, x)}
    return np.array([np.mean(v) if np.all(np.isfinite(v := [d.get((y - 1, 12), np.nan), d.get((y, 1), np.nan),
                                                              d.get((y, 2), np.nan)])) else np.nan
                     for y in range(y0, y1 + 1)])


def _band(lat, arr, a, b):
    j = (lat >= a) & (lat <= b)
    w = np.cos(np.deg2rad(lat[j]))
    return (arr[:, j] * w).sum(1) / w.sum()


def _ser(red, kind, src, y0, y1, key=None, terms=None, agg="annual"):
    """Annual (or DJF) series of one reduced run. kind 'map': key = Tat2m_land etc.; 'zon': terms [(sign, var, a, b)];
    'ann': key = T_0 etc. from annual_diagnostics (src pred/target)."""
    if kind == "map":
        return _annual(red["m_ym"], red[f"m_{src}_{key}"], y0, y1)
    if kind == "ann":
        yrs = list(red["a_years"])
        x = red[f"a_{key}_{'pred' if src == 'pred' else 'target'}"]
        return np.array([x[yrs.index(y)] if y in yrs else np.nan for y in range(y0, y1 + 1)])
    zs = "zg" if src == "pred" else "zt"
    x = sum(s * _band(red["lat"], red[f"{zs}_{v}"], a, b) for s, v, a, b in terms)
    return (_djf if agg == "djf" else _annual)(red["z_ym"], x, y0, y1)


def _arm(reds, kind, src, y0, y1, **kw):
    """Seed-mean trend: b, OLS se of the seed mean, se across seeds, seeds, series."""
    t = np.arange(y0, y1 + 1.0)
    ss = [_ser(r, kind, src, y0, y1, **kw) for r in reds]
    m = np.mean(ss, 0)
    b, se, p, df = trend(m, t)
    seeds = [tr(s, t) for s in ss]
    se_seed = float(np.std(seeds, ddof=1) / np.sqrt(len(seeds))) if len(seeds) > 1 else float("nan")
    return dict(b=b, se=se, se_seed=se_seed, seeds=seeds, series=m, t=t, p=p, df=df)


def _mbb_ratio(ya, yt, t, rng, nb=5000, blk=4):
    n = len(t)
    nblk = int(np.ceil(n / blk))
    out = []
    for _ in range(nb):
        st = rng.integers(0, n - blk + 1, nblk)
        i = np.concatenate([np.arange(s, s + blk) for s in st])[:n]
        out.append((tr(ya["T_2"][i], t[i]) / tr(ya["T_6"][i], t[i])) / (tr(yt["T_2"][i], t[i]) / tr(yt["T_6"][i], t[i])))
    return np.array(out)


def aimip(hist_runs, held_runs, short=False, caches=None):
    """hist_runs/held_runs: run dirs (seeds). Truth = the first hist run's target (E3SM 0101)."""
    caches = caches or {}
    H = [reduce_aimip(r, caches.get(r)) for r in hist_runs]
    E = [reduce_aimip(r, caches.get(r)) for r in held_runs]
    rng = np.random.default_rng(RNG_SEED)
    ymax = int(min(max(y for y, m in r["m_ym"] if m == 12) for r in H + E))
    wins = {k: (a, min(b, ymax)) for k, (a, b) in WINDOWS.items() if short or b <= ymax}
    out = {"n_hist": len(H), "n_held": len(E), "last_full_year": ymax, "windows": {}}
    T = [H[0]]
    # whole-run mean differences (the only numbers a smoke run of ~1 yr gives)
    R = regions()
    md = {}
    for reg in ("glob", "land", "landfrac"):
        k = f"m_pred_Tat2m_{reg}"
        md[f"T2m_{reg}_hist_minus_held"] = float(np.mean([r[k].mean() for r in H]) - np.mean([r[k].mean() for r in E]))
        md[f"T2m_{reg}_hist_minus_truth"] = float(np.mean([r[k].mean() for r in H]) - H[0][f"m_targ_Tat2m_{reg}"].mean())
    for v in ("T_0", "T_2", "T_6"):
        g = lambda reds: np.mean([np.nanmean(_band(r["lat"], r[f"zg_{v}"], -90, 90)) for r in reds])  # noqa: E731  (last month may be empty)
        md[f"{v}_hist_minus_held"] = float(g(H) - g(E))
        md[f"{v}_hist_minus_truth"] = float(g(H) - np.nanmean(_band(H[0]["lat"], H[0][f"zt_{v}"], -90, 90)))
    out["mean_diff"] = md
    del R
    for wn, (y0, y1) in wins.items():
        if y1 - y0 < 1:
            continue
        w = {}
        for reg in ("glob", "land", "ocean", "landfrac"):
            key = f"Tat2m_{reg}"
            tru = _arm(T, "map", "targ", y0, y1, key=key)
            hi, he = _arm(H, "map", "pred", y0, y1, key=key), _arm(E, "map", "pred", y0, y1, key=key)
            d = hi["series"] - he["series"]
            sd = np.sqrt(trend(d, hi["t"])[1] ** 2 + np.nan_to_num(hi["se_seed"]) ** 2 + np.nan_to_num(he["se_seed"]) ** 2)
            w[reg] = dict(truth=tru["b"], hist=hi["b"], hist_se=hi["se"], hist_se_seed=hi["se_seed"], held=he["b"],
                          held_se_seed=he["se_seed"], co2=hi["b"] - he["b"], co2_se=float(sd),
                          held_kept=he["b"] / hi["b"], co2_share=(hi["b"] - he["b"]) / hi["b"],
                          hist_err=hi["b"] - tru["b"])
        if "a_years" in H[0]:
            for v in ("T_0", "T_1"):
                tru = _arm(T, "ann", "targ", y0, y1, key=v)
                hi, he = _arm(H, "ann", "pred", y0, y1, key=v), _arm(E, "ann", "pred", y0, y1, key=v)
                w[v] = dict(truth=tru["b"], hist=hi["b"], held=he["b"])
        out["windows"][wn] = w
    if not out["windows"]:
        return out
    main = "W40" if "W40" in out["windows"] else max(out["windows"], key=lambda k: wins[k][1] - wins[k][0])
    out["main_window"] = main
    y0, y1 = wins[main]
    L = out["windows"][main]["land"]
    # CO2-input share, radiative vs shortcut (analyze.py M1 / WR ii with RR1 as a constant)
    sx = L["co2"] - R_RAD_RR1
    guard = abs(L["hist"]) >= 2 * L["hist_se"] and np.sign(L["hist"]) == np.sign(L["truth"])
    out["split"] = dict(window=main, X_hist=L["hist"], co2=L["co2"], co2_se=L["co2_se"], R_rad_RR1=R_RAD_RR1, S_X=sx,
                        S_X_share=sx / L["hist"], rad_share=R_RAD_RR1 / L["hist"], held_kept=L["held_kept"],
                        guard="ok" if guard else "NOISE-LIMITED", WR_ii=bool(guard and sx / L["hist"] >= 0.20))
    # K2 stratospheric marker (M5)
    k2 = {}
    for v in ("T_0", "T_1"):
        if v not in out["windows"][main]:
            continue
        x = out["windows"][main][v]
        Ct, Ch, Ce = -x["truth"], -x["hist"], -x["held"]
        if Ct <= 0:
            verdict = f"NOT APPLICABLE (truth {v} warms)"
        elif abs(Ce) <= 0.25 * abs(Ct) and Ch >= 0.5 * Ct:
            verdict = "RIGHT PATHWAY"
        elif Ce >= 0.3 * Ct:
            verdict = "WRONG"
        else:
            verdict = "UNCLASSIFIED"
        if Ct > 0 and Ch < 0.8 * Ct:
            verdict += " + UNEXPLAINED RESIDUAL COOLING"
        k2[v] = dict(C_truth=Ct, C_hist=Ch, C_held=Ce, hist_over_truth=Ch / Ct if Ct else np.nan,
                     co2_input_cooling_over_truth=(Ch - Ce) / Ct if Ct else np.nan, verdict=verdict)
    out["K2"] = k2
    # R_fast (WR iii), W35 land
    if os.path.exists(PICLIM_REF) and "W35" in wins and wins["W35"][1] == 2024:
        pc = dict(np.load(PICLIM_REF))
        hy, hl = pc["piClim-histGHG_0101_years"], pc["piClim-histGHG_0101_land"]
        cl = pc["piClim-control_land"]
        cclim = cl.mean()
        sel = (hy >= 1990) & (hy <= 2024)
        den, den_se = trend(hl[sel] - cclim, hy[sel])[:2]
        t35 = np.arange(1990, 2025.0)
        hs = [_ser(r, "map", "pred", 1990, 2024, key="Tat2m_land") for r in H]
        he = [_ser(r, "map", "pred", 1990, 2024, key="Tat2m_land") for r in E]
        num = tr(np.mean(hs, 0) - np.mean(he, 0), t35)
        boots = []
        for _ in range(10000):
            a = np.mean([hs[i] for i in rng.integers(0, len(hs), len(hs))], 0)
            b = np.mean([he[i] for i in rng.integers(0, len(he), len(he))], 0)
            boots.append(tr(a - b, t35) / (den + tr(rng.choice(cl - cclim, 35, replace=True), t35)))
        lo, hi = np.percentile(boots, [5, 95])
        truth35 = tr(_ser(T[0], "map", "targ", 1990, 2024, key="Tat2m_land"), t35)
        out["R_fast"] = dict(num=num, den=den, den_se=den_se, R_fast=num / den, ci90=[lo, hi],
                             excess=bool(num / den >= 2 and lo > 1), e3sm_fast_share=den / truth35,
                             ace_fast_share=num / tr(np.mean(hs, 0), t35))
    # tropical amplification (P1 / M2)
    t = np.arange(y0, y1 + 1.0)
    trop = lambda reds, src, v: np.mean([_ser(r, "zon", src, y0, y1, terms=[(1, v, -20, 20)]) for r in reds], 0)  # noqa: E731
    ya = {v: trop(H, "pred", v) for v in ("T_2", "T_6")}
    yt = {v: trop(T, "targ", v) for v in ("T_2", "T_6")}
    ye = {v: trop(E, "pred", v) for v in ("T_2", "T_6")}
    A2a, A2t, A2e = (tr(y["T_2"], t) / tr(y["T_6"], t) for y in (ya, yt, ye))
    am = dict(A2_hist=A2a, A2_truth=A2t, A2_held=A2e, ratio=A2a / A2t,
              T2_co2_share=(tr(ya["T_2"], t) - tr(ye["T_2"], t)) / tr(ya["T_2"], t))
    if len(t) >= 8:
        lo, hi = np.percentile(_mbb_ratio(ya, yt, t, rng), [5, 95])
        am["ratio_ci90"] = [lo, hi]
        am["surface_heavy"] = bool(hi < 0.85)
    am["profile"] = {name: [tr(trop(R_, s, f"T_{i}"), t) for i in range(8)]
                     for name, R_, s in (("truth", T, "targ"), ("hist", H, "pred"), ("held", E, "pred"))}
    out["amplification"] = am
    # K3 QBO: deseasonalised monthly U_0, 10S-10N
    def qsd(red, src):
        zs = "zg" if src == "pred" else "zt"
        ym = red["z_ym"]
        sel = (ym[:, 0] >= y0) & (ym[:, 0] <= y1)
        x = _band(red["lat"], red[f"{zs}_U_0"], -10, 10)[sel]
        mo = ym[sel, 1]
        an = x - np.array([x[mo == m].mean() for m in mo])
        return float(np.std(an, ddof=1))
    out["qbo"] = dict(U0_sd_truth=qsd(T[0], "targ"), U0_sd_hist=float(np.mean([qsd(r, "pred") for r in H])))
    # M4 (W40 part): DJF jet J = U_4(60-50S) - U_4(40-30S), G = T_2(40-20S) - T_2(70-60S)
    JT = [(1, "U_4", -60, -50), (-1, "U_4", -40, -30)]
    GT = [(1, "T_2", -40, -20), (-1, "T_2", -70, -60)]
    yj0 = y0 + 1  # DJF needs the previous December
    jet = {}
    for q, terms in (("J", JT), ("G", GT)):
        r = {name: _arm(R_, "zon", s, yj0, y1, terms=terms, agg="djf")["b"]
             for name, R_, s in (("truth", T, "targ"), ("hist", H, "pred"), ("held", E, "pred"))}
        r["co2_frac"] = (r["hist"] - r["held"]) / r["hist"]
        jet[q] = r
    out["jet"] = jet
    return out


# ------------------------------------------------------------------------------------------- 2 step
def _co2_ppm(ic):
    y, m = ic[:4], ic[5:7]
    with netCDF4.Dataset(f"{MEMBER_0101}.eam.h0.{y}-{m}.nc") as d:
        return float(np.mean(d["co2vmr"][:])) * 1e6


def _step_land(run, nsteps):
    f = f"{run}/autoregressive_predictions.nc"
    if not os.path.exists(f) or not done(run):
        return None
    with netCDF4.Dataset(f) as d:
        x = np.asarray(d["Tat2m"][0], float)
    return x[1:] if x.shape[0] == nsteps + 1 else x


def step(name, short=False):
    """name(i, arm) -> run dir. Same-seed differences arm - ctl per IC."""
    g = grid()
    lat2 = g["lat"][:, None] * np.ones(g["lf"].shape[1])
    land = g["w"] * (g["lf"] > 0.5) * (np.abs(lat2) < 60)
    ocn = g["w"] * (g["lf"] < 0.01) * (np.abs(lat2) < 60)
    res, nsteps = {}, None
    for arm in list(STEP_K) + ["sst1"]:
        rows = []
        for i in range(STEP_ICS):
            rc, ra = name(i, "ctl"), name(i, arm)
            if not (os.path.isdir(rc) and os.path.isdir(ra)):
                continue
            cfg = _yaml(ra)
            n = int(cfg["n_forward_steps"])
            a, b = _step_land(rc, n), _step_land(ra, n)
            if a is None or b is None:
                continue
            nsteps = n
            ic = cfg["loader"]["start_indices"]["times"][0]
            unit = (STEP_K[arm] - 1) * _co2_ppm(ic) / 100.0 if arm in STEP_K else 1.0
            d = b - a
            lm = (d * land).sum((1, 2)) / land.sum() / unit
            om = (d * ocn).sum((1, 2)) / ocn.sum() / unit
            r = {"ic": ic, "unit": unit}
            for wn, (s0, s1) in STEP_WIN.items():
                if len(lm) >= s1:
                    r[wn], r[f"ocn_{wn}"] = float(lm[s0:s1].mean()), float(om[s0:s1].mean())
            rows.append(r)
        if not rows:
            continue
        agg = {"n_ics": len(rows), "ics": [r["ic"] for r in rows]}
        for k in rows[0]:
            if k in ("ic", "unit"):
                continue
            v = np.array([r[k] for r in rows if k in r])
            agg[k] = float(v.mean())
            agg[f"{k}_se"] = float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan")
        res[arm] = agg
    out = {"steps": nsteps, "arms": res, "unit": "K per 100 ppm (co2 arms), K per K (sst1)"}
    c = res.get("co2x1.2", {})
    if "d8_14" in c and "d1_3" in c:
        out["growth_d8_14_over_d1_3"] = c["d8_14"] / c["d1_3"]
        out["land_over_ocean_d8_14"] = c["d8_14"] / c["ocn_d8_14"]
    lin = {}
    for arm in ("co2x2", "co2x4"):
        if arm in res and "co2x1.2" in res:
            lin[arm] = {wn: res[arm][wn] / c[wn] for wn in STEP_WIN if wn in res[arm] and wn in c}
            # per ln unit: per-100-ppm values times dppm / ln k
            lin[f"{arm}_per_ln_over_x1.2"] = {wn: (res[arm][wn] * (STEP_K[arm] - 1) / np.log(STEP_K[arm])) /
                                              (c[wn] * 0.2 / np.log(1.2)) for wn in STEP_WIN if wn in res[arm] and wn in c}
    out["linearity_per_100ppm_ratio_to_x1.2"] = lin
    return out


# ------------------------------------------------------------------------------------------- 3 erf
def _erf_series(run, short):
    """analyze2.alone_series: annual globals from annual_diagnostics (prediction), land T2m and marine air (50S-50N)
    from the monthly maps (LANDFRAC-weighted, counts-weighted per year). Short runs: one 'year' = the whole run."""
    if not done(run):
        return None
    g = grid()
    a = g["w"] * g["lf"]
    lat2 = g["lat"][:, None] * np.ones(g["lf"].shape[1])
    mar = g["w"] * (1 - g["lf"]) * (np.abs(lat2) <= 50)
    with netCDF4.Dataset(f"{run}/monthly_mean_predictions.nc") as d:
        t = _dates(d["valid_time"])
        yr = np.array([x.year for x in t])
        cnt = np.asarray(d["counts"][0], float)
        mon = {}
        for v in ("Tat2m", "FLUT", "FSUTOA", "surface_precipitation_rate"):
            x = np.asarray(d[v][0], float)
            mon[v] = (x * g["w"]).sum((1, 2)) / g["w"].sum()
            if v == "Tat2m":
                mon["t2m_land"] = (x * a).sum((1, 2)) / a.sum()
                mon["marine"] = (x * mar).sum((1, 2)) / mar.sum()
    ann_ok = os.path.exists(f"{run}/annual_diagnostics.nc") and not short
    if ann_ok:
        with netCDF4.Dataset(f"{run}/annual_diagnostics.nc") as d:
            src = [str(s) for s in d["source"][:]]
            ip = src.index("prediction")
            years = np.asarray(d["year"][:])
            o = {"year": years}
            for k, v in (("ntoa", "net_energy_flux_toa_into_atmosphere"), ("t2m", "Tat2m"), ("fsutoa", "FSUTOA"),
                         ("flut", "FLUT"), ("precip", "surface_precipitation_rate"), ("t_0", "T_0")):
                o[k] = np.asarray(d[v][ip, 0], float)
        for k in ("t2m_land", "marine"):
            o[k] = np.array([np.average(mon[k][yr == y], weights=cnt[yr == y]) if (yr == y).any() else np.nan
                             for y in years])
        return o
    # short: one value = the whole run; ntoa from the monthly fluxes (SOLIN is identical between arms)
    wsum = lambda k: float(np.average(mon[k], weights=cnt))  # noqa: E731
    o = {"year": np.array([0])}
    for k, v in (("t2m", "Tat2m"), ("fsutoa", "FSUTOA"), ("flut", "FLUT"), ("precip", "surface_precipitation_rate"),
                 ("t2m_land", "t2m_land"), ("marine", "marine")):
        o[k] = np.array([wsum(v)])
    o["ntoa"] = -(o["flut"] + o["fsutoa"])  # differences only
    with netCDF4.Dataset(f"{run}/mean_diagnostics.nc") as d:
        o["t_0"] = np.array([float(np.mean(np.asarray(d["weighted_mean_gen-T_0"][1:], float)))])
    return o


def _erf_diff(a, b, skip, n=10):
    n = min(len(a["year"]), len(b["year"]), n)
    out = {}
    for k in ("ntoa", "t2m", "t2m_land", "fsutoa", "flut", "precip", "t_0", "marine"):
        x = a[k][skip:n] - b[k][skip:n]
        out[k] = float(np.nanmean(x))
    out["precip_pct"] = float(100 * np.mean(a["precip"][skip:n] / b["precip"][skip:n] - 1))
    return out


def erf(name, short=False):
    """name(k, s) -> run dir; k in x0p5..x4 / x1; s in 1, 2."""
    rows = {}
    for k, kv in ERF_K.items():
        ds = []
        for s in (1, 2):
            if not (os.path.isdir(name(k, s)) and os.path.isdir(name("x1", s))):
                continue
            a, b = _erf_series(name(k, s), short), _erf_series(name("x1", s), short)
            if a is not None and b is not None:
                ds.append(_erf_diff(a, b, 0 if short else 1))
        if not ds:
            continue
        r = {kk: float(np.mean([x[kk] for x in ds])) for kk in ds[0]}
        for kk in ("ntoa", "t2m_land", "flut", "marine"):  # SE of the seed mean (2 seeds: |d1 - d2| / 2)
            r[f"{kk}_se"] = float(np.std([x[kk] for x in ds], ddof=1) / np.sqrt(len(ds))) if len(ds) > 1 else float("nan")
        r.update(k=kv, n_seeds=len(ds), per_doubling=r["ntoa"] / np.log2(kv), sw=-r["fsutoa"], lw=-r["flut"],
                 land_per_ln=r["t2m_land"] / np.log(kv))
        rows[k] = r
    out = {"rungs": rows, "years": "whole run (short)" if short else "2-10"}
    g = E3SM["erf"]
    if "x1p25" in rows:
        x = rows["x1p25"]
        out.update(ERF355=x["ntoa"], ERF355_se=x["ntoa_se"], lw_share_x1p25=x["lw"] / x["ntoa"],
                   land_per_erf_x1p25=x["t2m_land"] / x["ntoa"], marine_air_50_x1p25=x["marine"])
    if "x1p5" in rows:
        x = rows["x1p5"]
        out.update(ERF426=x["ntoa"], lw_share=x["lw"] / x["ntoa"], land_per_erf=x["t2m_land"] / x["ntoa"],
                   marine_air_50=x["marine"])
    if "x4" in rows:
        out["ERF4x"] = rows["x4"]["ntoa"]
        out["ERF4x_in_climatebench"] = bool(g["climatebench_4x"][0] <= out["ERF4x"] <= g["climatebench_4x"][1])
    if "ERF355" in out and "ERF426" in out:
        out["F1"] = "PASS" if (g["F1_355"][0] <= out["ERF355"] <= g["F1_355"][1]
                               and g["F1_426"][0] <= out["ERF426"] <= g["F1_426"][1]) else "FAIL"
    if "x1p5" in rows:
        out["land_linearity_per_ln_over_x1p5"] = {k: r["land_per_ln"] / rows["x1p5"]["land_per_ln"] for k, r in rows.items()}
    return out


# ------------------------------------------------------------------------------------------- 4 p4k
TV = [f"T_{k}" for k in range(8)]
P4K_GV = TV + ["Tat2m", "TS", "surface_precipitation_rate", "FLUT", "FSUTOA", "LHFLX", "SHFLX", "FLUS", "FLDS", "FSNS"]


def _p4k_stats(run, short):
    g = grid()
    w, lf, lat = g["w"], g["lf"], g["lat"]
    LAND, OCN = lf > 0.5, lf < 0.5
    TROP = (np.abs(lat) <= 20)[:, None] * np.ones((1, lf.shape[1]), bool)
    am = lambda a, m: float((a * w * m).sum() / (w * m).sum())  # noqa: E731
    out = {}
    if not short:
        with netCDF4.Dataset(f"{run}/annual_diagnostics.nc") as a:
            src = [str(s) for s in a["source"][:]]
            ip = src.index("prediction")
            out = {v: float(np.asarray(a[v][ip, 0, 1:5]).mean()) for v in P4K_GV}
    else:
        with netCDF4.Dataset(f"{run}/mean_diagnostics.nc") as a:
            out = {v: float(np.mean(np.asarray(a[f"weighted_mean_gen-{v}"][1:], float))) for v in P4K_GV}
    with netCDF4.Dataset(f"{run}/time_mean_diagnostics.nc") as t:
        m = lambda v: np.asarray(t[f"gen_map-{v}"][:], float)  # noqa: E731
        T2, P = m("Tat2m"), m("surface_precipitation_rate")
        out.update(t2m_land=am(T2, LAND), t2m_ocn=am(T2, OCN), T2_trop=am(m("T_2"), TROP), T6_trop=am(m("T_6"), TROP),
                   T0_trop=am(m("T_0"), TROP), T1_trop=am(m("T_1"), TROP), T0_ext=am(m("T_0"), ~TROP),
                   T1_ext=am(m("T_1"), ~TROP), pr_land=am(P, LAND))
    return out


def _p4k_response(hi, lo, dk):
    r = {f"d{v}": (hi[v] - lo[v]) / dk for v in TV + ["T0_trop", "T1_trop", "T0_ext", "T1_ext", "T2_trop", "T6_trop"]}
    r["t2m_glob"] = (hi["Tat2m"] - lo["Tat2m"]) / dk
    r["t2m_land"] = (hi["t2m_land"] - lo["t2m_land"]) / dk
    r["t2m_ocn"] = (hi["t2m_ocn"] - lo["t2m_ocn"]) / dk
    r["land_ocean_ratio"] = r["t2m_land"] / r["t2m_ocn"]
    r["UT_amp_glob"] = r["dT_2"] / r["dT_6"]
    r["UT_amp_trop"] = r["dT2_trop"] / r["dT6_trop"]
    r["pr_pct_per_K"] = 100 * (hi["surface_precipitation_rate"] / lo["surface_precipitation_rate"] - 1) / dk
    r["FLUT"] = (hi["FLUT"] - lo["FLUT"]) / dk
    r["toa"] = r["FLUT"] + (hi["FSUTOA"] - lo["FSUTOA"]) / dk
    r["damping"] = sum(s * (hi[v] - lo[v]) for s, v in ((1, "LHFLX"), (1, "SHFLX"), (1, "FLUS"), (-1, "FLDS"),
                                                         (-1, "FSNS"))) / dk
    return r


def p4k(name, short=False):
    """name(p, s) -> run dir; p in p0/p4, s in 1..4."""
    per = []
    for s in (1, 2, 3, 4):
        a, b = name("p4", s), name("p0", s)
        if done(a) and done(b):
            per.append(_p4k_response(_p4k_stats(a, short), _p4k_stats(b, short), 4.0))
    if not per:
        return {}
    out = {"n_seeds": len(per), "years": "whole run (short)" if short else "global 2-5, maps 1-5"}
    for k in per[0]:
        v = [p[k] for p in per]
        out[k] = [float(np.mean(v)), float(np.min(v)), float(np.max(v))]
    return out


# ------------------------------------------------------------------------------------------- per token
def score(tok, runs, short=False):
    tag = f"a{tok}"
    out = {"tag": tag, "checkpoint": C.atm_ckpt(tok), "short": short}
    hist = sorted(glob.glob(f"{runs}/co2-aimip-{tag}-hist-s*"))
    held = sorted(glob.glob(f"{runs}/co2-aimip-{tag}-held-s*"))
    hist, held = [r for r in hist if done(r)], [r for r in held if done(r)]
    if hist and held:
        out["aimip"] = aimip(hist, held, short)
    s = step(lambda i, arm: f"{runs}/co2-step-{tag}-ic{i}-{arm}", short)
    if s.get("arms"):
        out["step"] = s
    e = erf(lambda k, sd: f"{runs}/co2-erf-{tag}-{k}-s{sd}", short)
    if e.get("rungs"):
        out["erf"] = e
    p = p4k(lambda pp, sd: f"{runs}/co2-p4k-{tag}-{pp}-s{sd}", short)
    if p:
        out["p4k"] = p
    sp = out.get("aimip", {}).get("split")
    if sp and "ERF355" in out.get("erf", {}):
        rr = R_RAD_RR1 * out["erf"]["ERF355"] / ERF355_B4E3
        sp.update(R_rad_scaled=rr, S_X_scaled=sp["co2"] - rr, S_X_scaled_share=(sp["co2"] - rr) / sp["X_hist"],
                  S_X_scaled_note=f"R_RAD_RR1 x ERF355(this) / {ERF355_B4E3} (ERF355 of B4e3); assumption, not measured")
    out["old"] = OLD.get(tok, {})
    return out


def report(res):
    """Markdown table of the headline numbers next to the old ACE and E3SM values."""
    tok = res["tag"][1:]
    old = OLD.get(tok, {})
    L = [f"# CO2-response battery: {res['tag']}" + (" (SHORT runs: smoke values, not comparable to the designs)" if res.get("short") else ""),
         "", f"checkpoint `{res['checkpoint']}`; scorer eval/co2.py; references eval/ref/co2-reference.md", "",
         "| test | quantity | this | old ACE (same ckpt) | E3SM |", "|---|---|---|---|---|"]

    def row(t, q, v, o=None, e=None, n=3):
        f = lambda x: x if isinstance(x, str) else ("" if x is None else fnum(x, n))  # noqa: E731
        L.append(f"| {t} | {q} | {f(v)} | {f(o)} | {f(e)} |")

    a = res.get("aimip")
    if a and "main_window" not in a:
        for k, v in a.get("mean_diff", {}).items():
            row("aimip", f"whole-run mean {k} (K)", v)
    elif a:
        oa = old.get("aimip", {})
        w = a["windows"][a["main_window"]]
        mw = a["main_window"]
        row("aimip", f"{mw} land T2m trend hist (K/dec)", w["land"]["hist"], oa.get("W40_land_hist"), w["land"]["truth"])
        row("aimip", f"{mw} global T2m trend hist", w["glob"]["hist"], None, w["glob"]["truth"])
        row("aimip", f"{mw} land trend kept with CO2 held (held/hist)", w["land"]["held_kept"], oa.get("W40_held_kept"))
        row("aimip", f"{mw} CO2-input share of land trend", w["land"]["co2_share"], oa.get("W40_co2_share"))
        for reg in ("land", "glob"):
            row("aimip", f"{mw} {reg} T2m [hist-held] (K/dec, +- SE)", f"{w[reg]['co2']:+.3f} +- {w[reg]['co2_se']:.3f}")
        sp = a["split"]
        row("aimip", f"radiative share (RR1 const / hist) [{RR1_NOTE}]", sp["rad_share"], oa.get("rad_share"))
        row("aimip", f"shortcut S_X (K/dec), share [WR(ii) >= 0.20: {sp['WR_ii']}] [{RR1_NOTE}]",
            f"{sp['S_X']:+.3f} ({sp['S_X_share']:.2f})",
            f"{oa.get('S_X', float('nan')):+.3f} ({oa.get('S_X_share', float('nan')):.2f})" if oa else None)
        if "S_X_scaled" in sp:
            row("aimip", f"shortcut S_X' = [hist-held] - 0.087 x ERF355/{ERF355_B4E3} (K/dec), share [RR1 scaled by "
                "this ckpt's ERF355; not measured]", f"{sp['S_X_scaled']:+.3f} ({sp['S_X_scaled_share']:.2f})")
        if "T_0" in a["K2"]:
            k = a["K2"]["T_0"]
            row("aimip", f"strat marker T_0: hist cooling / E3SM; held cooling ({k['verdict']})",
                f"{k['hist_over_truth']:.2f}; {k['C_held']:+.3f}", oa.get("T0_hist_over_truth"), k["C_truth"])
        if "R_fast" in a:
            rf = a["R_fast"]
            row("aimip", "R_fast W35 land (90% CI)", f"{rf['R_fast']:.2f} [{rf['ci90'][0]:.2f}, {rf['ci90'][1]:.2f}]",
                f"{oa['R_fast']} [{oa['R_fast_ci'][0]}, {oa['R_fast_ci'][1]}]" if oa else None, f"den {rf['den']:+.3f} K/dec")
        am = a["amplification"]
        row("aimip", "tropical A2 = tr(T_2)/tr(T_6), ratio to E3SM", f"{am['A2_hist']:.2f} (ratio {am['ratio']:.2f}"
            + (f" [{am['ratio_ci90'][0]:.2f}, {am['ratio_ci90'][1]:.2f}])" if "ratio_ci90" in am else ")"),
            oa.get("A2_ratio"), am["A2_truth"])
        row("aimip", "QBO: U_0 10S-10N monthly SD (m/s)", a["qbo"]["U0_sd_hist"], oa.get("qbo_sd_ace"), a["qbo"]["U0_sd_truth"])
        if "W20" in a["windows"]:
            w20 = a["windows"]["W20"]
            for reg, key in (("glob", "W20_glob"), ("landfrac", "W20_land")):
                o = oa.get(key, {})
                row("aimip", f"W20 (co2-clock) {reg} trend hist / held", f"{w20[reg]['hist']:+.3f} / {w20[reg]['held']:+.3f}",
                    f"{o['hist']:+.3f} / {o['held']:+.3f}" if o else None, w20[reg]["truth"])
    s = res.get("step")
    if s:
        os_ = old.get("step", {})
        for arm in ("co2x1.2", "co2x2", "co2x4", "sst1"):
            if arm not in s["arms"]:
                continue
            x = s["arms"][arm]
            o = os_.get(arm, {})
            unit = "K/K SST" if arm == "sst1" else "K/100 ppm"
            for wn in ("day1", "d1_3", "d8_14", "d46_60"):
                if wn in x:
                    row("step", f"{arm} land {wn} ({unit}, n={x['n_ics']})", f"{x[wn]:+.3f} +- {x[wn + '_se']:.3f}", o.get(wn),
                        E3SM["step"]["fast_land_per_100ppm_x1p25"] if (arm == "co2x1.2" and wn == "d46_60") else None)
        for arm in ("co2x1.2", "sst1"):  # ocean-cell T2m (LANDFRAC < 0.01, |lat| < 60)
            x, o = s["arms"].get(arm, {}), os_.get(arm, {})
            unit = "K/K SST" if arm == "sst1" else "K/100 ppm"
            for wn in ("d1_3", "d8_14", "d46_60"):
                if f"ocn_{wn}" in x:
                    row("step", f"{arm} ocean T2m {wn} ({unit}, n={x['n_ics']})",
                        f"{x['ocn_' + wn]:+.3f} +- {x['ocn_' + wn + '_se']:.3f}", o.get(f"ocn_{wn}"))
        x = s["arms"].get("sst1", {})
        if "d8_14" in x and "d46_60" in x:
            row("step", "sst1 land adjustment fraction d8-14 / d46-60", x["d8_14"] / x["d46_60"])
        if "growth_d8_14_over_d1_3" in s:
            row("step", "co2x1.2 growth d8-14 / d1-3", s["growth_d8_14_over_d1_3"], os_.get("q3"))
        for arm, lin in s.get("linearity_per_100ppm_ratio_to_x1.2", {}).items():
            if not arm.endswith("over_x1.2"):
                row("step", f"linearity {arm} / x1.2 per 100 ppm (d8-14; d46-60)",
                    f"{lin.get('d8_14', float('nan')):.2f}; {lin.get('d46_60', float('nan')):.2f}")
    e = res.get("erf")
    if e:
        oe, ee = old.get("erf", {}), E3SM["erf"]
        for k, r in e["rungs"].items():
            row("erf", f"{k} ERF (W m-2); fast land T2m (K) (+- SE, {r['n_seeds']} seeds)",
                f"{r['ntoa']:+.2f} +- {r.get('ntoa_se', float('nan')):.2f}; {r['t2m_land']:+.3f} +- "
                f"{r.get('t2m_land_se', float('nan')):.3f}",
                f"{oe[k]['ntoa']:+.2f}; {oe[k]['t2m_land']:+.3f}" if k in oe else None,
                f"{ee[k]['ntoa']:+.2f}; {ee[k]['t2m_land']:+.3f}" if k in ee else None)
        row("erf", f"F1 (ERF355 1.46-2.18, ERF426 2.47-3.70): {e.get('F1', 'n/a')}", e.get("ERF355"), oe.get("x1p25", {}).get("ntoa"), ee["x1p25"]["ntoa"], 2)
        if "ERF4x" in e:
            row("erf", "4xCO2 ERF (ClimateBench 6.5-9.0)", e["ERF4x"], oe.get("x4", {}).get("ntoa"), ee["F4x_gregory"], 2)
        if "lw_share_x1p25" in e:
            row("erf", "x1.25: LW share; land/ERF (K per W m-2); marine air", f"{e['lw_share_x1p25']:.2f}; "
                f"{e['land_per_erf_x1p25']:.3f}; {e['marine_air_50_x1p25']:+.3f}",
                None, f"-; {ee['x1p25']['t2m_land'] / ee['x1p25']['ntoa']:.3f}; -")
        if "lw_share" in e:
            row("erf", "x1.5: LW share; land/ERF (K per W m-2); marine air", f"{e['lw_share']:.2f}; {e['land_per_erf']:.3f}; {e['marine_air_50']:+.3f}",
                None, f"{ee['x1p5']['lw_share']:.2f}; {ee['x1p5']['land_per_erf']:.3f}; {ee['x1p5']['marine']:+.3f}")
    p = res.get("p4k")
    if p:
        op, ep = old.get("p4k", {}), E3SM["p4k"]
        for k in ("t2m_land", "t2m_ocn", "land_ocean_ratio", "t2m_glob", "UT_amp_glob", "UT_amp_trop", "dT_0", "dT0_trop",
                  "dT0_ext", "pr_pct_per_K", "FLUT", "toa", "damping"):
            row("p4k", f"{k} per K (n={p['n_seeds']}) [min, max]", f"{p[k][0]:+.3f} [{p[k][1]:+.3f}, {p[k][2]:+.3f}]", op.get(k), ep.get(k))
    return "\n".join(L) + "\n"


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items() if k not in ("series", "t")}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    return o


# ------------------------------------------------------------------------------------------- known answer / refs
def make_ref():
    """O/scripts/aimip/calib_d8.piclim(): annual land (LANDFRAC >= 0.5 N of 60S, piClim grid) TREFHT."""
    res = {}
    for name in ("piClim-histGHG_0101", "piClim-control"):
        root = f"{PICLIM_SRC}/{name}/post/atm/180x360_aave/ts/monthly"
        lff = sorted(glob.glob(f"{PICLIM_SRC}/piClim-control/post/atm/180x360_aave/ts/monthly/*/LANDFRAC_*.nc"))[0]
        with netCDF4.Dataset(lff) as dl:
            lat = np.asarray(dl["lat"][:], float)
            lf = np.asarray(dl["LANDFRAC"][0], float)
        w = np.cos(np.deg2rad(lat))[:, None] * ((lf >= 0.5) & (lat[:, None] > -60))
        ann = {}
        for f in sorted(glob.glob(f"{root}/*/TREFHT_*.nc")):
            if "/30yr/" in f:
                continue
            y0 = int(f.rsplit("_", 2)[-2][:4])
            with netCDF4.Dataset(f) as d:
                x = np.asarray(d["TREFHT"][:], float)
            ser = (x * w[None]).sum((1, 2)) / w.sum()
            for i in range(len(ser) // 12):
                ann[y0 + i] = ser[12 * i: 12 * i + 12].mean()
        ys = sorted(ann)
        res[f"{name}_years"] = np.array(ys)
        res[f"{name}_land"] = np.array([ann[y] for y in ys])
    os.makedirs(REF_DIR, exist_ok=True)
    np.savez(PICLIM_REF, **res)
    print("wrote", PICLIM_REF, {k: v.shape for k, v in res.items()})


def known_answer(results):
    """Re-score the old runs that survive on CFS: +4K pairs of B4e3 and E66S06e9 (sstprobe5-*), the 1990-2009 co2-clock
    hold arms of B4e3 (split-atm-B4e3-1990-po transient, co2hold-alone-B4e3-1990-s{1,2}-po held). Caches go to
    eval/results/co2-ka-cache/ (CFS stays read-only)."""
    cdir = f"{results}/co2-ka-cache"
    os.makedirs(cdir, exist_ok=True)
    out, L = {}, ["CO2 battery known answer (eval/co2.py --known-answer): old runs on CFS re-scored with this port", ""]
    for tag, tok in (("Scft-B4-e3", "rc3"), ("Sprod-p2-3m-resA-s6-e9", "E66S06e9")):
        p = p4k(lambda pp, s: f"{CFS_RUNS}/sstprobe5-{tag}-{pp}-s{s}")
        out[f"p4k {tag}"] = p
        op = OLD.get(tok, {}).get("p4k", {})
        L.append(f"+4K {tag} (n={p.get('n_seeds')}), this port vs old (O/notes/lit-1206/sec-plus4k.md):")
        for k in ("t2m_land", "t2m_ocn", "land_ocean_ratio", "t2m_glob", "UT_amp_glob", "UT_amp_trop", "dT_0",
                  "dT0_trop", "dT0_ext", "pr_pct_per_K", "FLUT", "toa", "damping"):
            L.append(f"  {k:18s} {p[k][0]:+.3f} [{p[k][1]:+.3f}, {p[k][2]:+.3f}]   old {fnum(op.get(k), 2) if k in op else '-'}")
    hist = [f"{CFS_RUNS}/split-atm-B4e3-1990-po"]
    held = [f"{CFS_RUNS}/co2hold-alone-B4e3-1990-s{s}-po" for s in (1, 2)]
    caches = {r: f"{cdir}/{os.path.basename(r)}.npz" for r in hist + held}
    a = aimip(hist, held, short=False, caches=caches)
    out["aimip co2-clock 1990-2009"] = a
    w = a["windows"]["W20"]
    oa = OLD["rc3"]["aimip"]
    L.append("")
    L.append("co2-clock hold 1990-2009 (B4e3, 1 transient + 2 held seeds), this port vs O/runs/co2-clock/REPORT.txt 1a:")
    for reg, key in (("glob", "W20_glob"), ("landfrac", "W20_land")):
        o = oa[key]
        L.append(f"  T2m {reg:9s} E3SM {w[reg]['truth']:+.3f} (old {o['truth']:+.3f})  transient {w[reg]['hist']:+.3f} "
                 f"(old {o['hist']:+.3f})  held {w[reg]['held']:+.3f} (old {o['held']:+.3f})  share {w[reg]['co2_share']:.2f}")
    if "T_0" in w:
        o = oa["W20_T0"]
        L.append(f"  T_0 global   E3SM {w['T_0']['truth']:+.3f} (old {o['truth']:+.3f})  transient {w['T_0']['hist']:+.3f} "
                 f"(old {o['hist']:+.3f})  held {w['T_0']['held']:+.3f} (old {o['held']:+.3f})")
    L.append(f"  (AIMIP mask, LANDFRAC >= 0.5 N of 60S: land E3SM {w['land']['truth']:+.3f}, transient {w['land']['hist']:+.3f}, "
             f"held {w['land']['held']:+.3f}; A2 ratio {a['amplification']['ratio']:.2f}; QBO SD ACE {a['qbo']['U0_sd_hist']:.2f} vs "
             f"E3SM {a['qbo']['U0_sd_truth']:.2f})")
    if "R_fast" not in a and os.path.exists(PICLIM_REF):
        pc = dict(np.load(PICLIM_REF))
        hy, hl, cl = pc["piClim-histGHG_0101_years"], pc["piClim-histGHG_0101_land"], pc["piClim-control_land"]
        sel = (hy >= 1990) & (hy <= 2024)
        out["piclim_den_1990_2024"] = trend(hl[sel] - cl.mean(), hy[sel])[:2]
        L.append(f"  E3SM piClim-histGHG fast land trend 1990-2024 (R_fast denominator): "
                 f"{out['piclim_den_1990_2024'][0]:+.3f} +- {out['piclim_den_1990_2024'][1]:.3f} K/dec")
    txt = "\n".join(L) + "\n"
    print(txt)
    with open(f"{results}/co2-known-answer.txt", "w") as f:
        f.write(txt)
    with open(f"{results}/co2-known-answer.json", "w") as f:
        json.dump(_clean(out), f, indent=1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tok", nargs="*")
    ap.add_argument("--runs-dir", default=C.RUNS)
    ap.add_argument("--results-dir", default=C.RESULTS)
    ap.add_argument("--short", action="store_true")
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--known-answer", action="store_true")
    ap.add_argument("--make-ref", action="store_true")
    a = ap.parse_args(argv)
    if a.make_ref:
        make_ref()
    if a.known_answer:
        known_answer(a.results_dir)
    for t in a.tok:
        res = _clean(score(t, a.runs_dir, a.short))
        md = report(res)
        print(md)
        if not a.no_write:
            os.makedirs(a.results_dir, exist_ok=True)
            with open(f"{a.results_dir}/co2-a{t}.json", "w") as f:
                json.dump(res, f, indent=1)
            with open(f"{a.results_dir}/co2-a{t}.md", "w") as f:
                f.write(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
