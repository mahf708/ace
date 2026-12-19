#!/usr/bin/env python3
"""ClimateBench-v2 (arXiv 2610.04558) Tier I entry-ticket analogues for the released emulator B4e3+Se50, with E3SM
computed identically from the same caches (Table 1; Appendix B).
  B1  energy balance on piControl: |mean N| < 0.5 W m-2 and drift of the 10-yr running mean < 0.02 W m-2/decade
      (our controls are 40-70 yr, not the requested last 100 of >= 500 yr)
  B2  water budget |<P> - <E>| < 0.05 mm/day; atmospheric energy |Qrad - (L P + SH)| < 2 W m-2 (piControl)
  B5  ENSO: s.d. of monthly Nino3.4 in [0.5, 1.4] K; 2-7 yr / 1-2 yr band power > 1.5; tropical (30S-30N)
      teleconnection pattern r > 0.7 against HadISST (SST) and GPCP (precipitation). Deviation: regressions use DJF and
      JJA seasonal means (the cached fields), not all months, and SST only over ocean.
  B7  implied meridional heat transport (piControl): ocean peak 1.5-2.0 PW at 15-20 deg, atmosphere peak 4-5 PW at
      41 +- 2.5 N (cumulative integral from the South Pole, global imbalance not removed; parabolic peak refinement)
  B8  ITCZ-EFE (historical 1985-2014 climatological seasonal cycle): ITCZ latitude lagged 2 months behind the
      cross-equatorial atmospheric energy transport; |slope| within 2.1-3.9 deg/PW and |r| > 0.85. Deviation: the
      transport is implied from TOA minus surface fluxes without the atmospheric storage term, for emulator, E3SM and
      ERA5 alike, after removing the annual global-mean column imbalance (about 5 W m-2 in ERA5, ~0 in the models).
      ERA5 MHT is shown with both global means removed (its surface fluxes do not close).
    python eval/diag/cb2/tier1.py   -> eval/diag/out/cb2/tier1.json, fig/tier1_mht_itcz.png
"""
import json
import os

import numpy as np
from scipy.signal import welch

EXP = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = f"{EXP}/runs"
C = f"{EXP}/diag/cache/cb2"
LV, LF = 2.501e6, 3.34e5
A_E = 6.371e6


def annual(x, ym):
    ys = np.unique(ym[:, 0])
    out = [np.nanmean(x[ym[:, 0] == y]) for y in ys if (ym[:, 0] == y).sum() == 12]
    return np.array(out)


def drift(n_ann):
    """slope of the 10-yr running mean, W m-2 per decade."""
    if len(n_ann) < 20:
        return np.nan
    rm = np.convolve(n_ann, np.ones(10) / 10, mode="valid")
    t = np.arange(len(rm))
    return float(np.polyfit(t, rm, 1)[0] * 10)


def b1_b2():
    """Budgets of the preindustrial controls (six rc3 runs, five distinct E3SM segments) from the monthly files themselves."""
    import netCDF4 as nc
    import sys
    sys.path.insert(0, f"{EXP}/diag")
    from collect import _times
    out = {}
    for tag, kind, ks in (("emulator", "predictions", range(1, 7)), ("E3SM", "target", range(1, 6))):
        rows = {}
        for k in ks:
            with nc.Dataset(f"{EXP}/runs/pi-rc3-m{k}/atmosphere/monthly_mean_{kind}.nc") as d:
                yms, cnt = _times(d)
                keep = [i for i, c in enumerate(cnt) if c > 50]
                ym = np.array([yms[i] for i in keep])
                w = np.cos(np.deg2rad(np.asarray(d["lat"][:], float)))
                w /= w.sum()
                g = {v: np.array([(np.asarray(d[v][0, i], np.float64).mean(-1) * w).sum() for i in keep]) for v in
                     ("FSUTOA", "FLUT", "FSNS", "FLDS", "FLUS", "SHFLX", "LHFLX", "surface_precipitation_rate", "frozen_precipitation_rate")}
            S = (solin_on(np.load(f"{C}/zon_pi-m1.npz")["lat"]) * w).sum(1)[ym[:, 1] - 1]
            net = S - g["FSUTOA"] - g["FLUT"]
            n, P, pf = annual(net, ym), annual(g["surface_precipitation_rate"], ym), annual(g["frozen_precipitation_rate"], ym)
            sh, lh = annual(g["SHFLX"], ym), annual(g["LHFLX"], ym)
            qrad = annual(net - (g["FSNS"] + g["FLDS"] - g["FLUS"]), ym)      # into the column minus into the surface, < 0
            rows[f"m{k}"] = dict(years=int(len(n)), mean_N=float(n.mean()), drift_N=drift(n), P_minus_E=float((P - lh / LV).mean() * 86400),
                                 Ra_LP=float((-qrad - (LV * P + LF * pf + sh)).mean()), P=float(P.mean() * 86400))
        out[tag] = rows
    return out


# ------------------------------------------------------------------------------------------ ENSO
def _deseason_detrend(x, ym):
    x = np.asarray(x, float).copy()
    mo = ym % 12
    for m in range(12):
        x[mo == m] -= np.nanmean(x[mo == m])
    t = np.arange(len(x))
    ok = np.isfinite(x)
    x[ok] -= np.polyval(np.polyfit(t[ok], x[ok], 2), t[ok])
    return x


def _band_ratio(x):
    f, p = welch(x, fs=12.0, nperseg=min(len(x), 360), detrend="linear")
    a = p[(f >= 1 / 7) & (f < 1 / 2)].sum()
    b = p[(f >= 1 / 2) & (f <= 1)].sum()
    return float(a / b)


def _seasonal_index(n34, ym, years, months):
    out = []
    yr, mo = ym // 12, ym % 12 + 1
    for y in years:
        if months == "DJF":
            sel = ((yr == y - 1) & (mo == 12)) | ((yr == y) & (mo <= 2))
        else:
            sel = (yr == y) & (mo >= 6) & (mo <= 8)
        out.append(np.nanmean(n34[sel]) if sel.sum() == 3 else np.nan)
    return np.array(out)


def _regmap(field, idx):
    """field (ny, nlat, nlon), idx (ny,) -> regression map per standardized index."""
    ok = np.isfinite(idx)
    f = field[ok] - np.nanmean(field[ok], 0)
    i = (idx[ok] - idx[ok].mean()) / idx[ok].std()
    return np.nanmean(f * i[:, None, None], 0)


def _patcorr(a, b, lat):
    sel = np.abs(lat) <= 30
    w = np.cos(np.deg2rad(lat[sel]))[:, None] * np.ones(a.shape[1])
    x, y = a[sel], b[sel]
    ok = np.isfinite(x) & np.isfinite(y)
    w, x, y = w[ok], x[ok], y[ok]
    x = x - np.sum(w * x) / w.sum()
    y = y - np.sum(w * y) / w.sum()
    return float(np.sum(w * x * y) / np.sqrt(np.sum(w * x * x) * np.sum(w * y * y)))


def b5():
    lat2 = np.linspace(-89, 89, 90)
    import glob
    obs = np.load(f"{C}/enso_obs.npz")
    n34o = _deseason_detrend(obs["n34"], obs["ym"])
    ref = {f"{a}_{v}": _regmap(obs[f"{a}_{v}"], _seasonal_index(n34o, obs["ym"], obs[f"{a}_{v}_years"], a.upper())) for a in ("djf", "jja") for v in ("sst", "pr")}
    out = {"obs": {"sd_n34": float(np.nanstd(n34o)), "band_ratio": _band_ratio(n34o)}}
    for tag, pat in (("emulator_piControl", "pi_rc3-m*"), ("E3SM_piControl", "pi_e3sm-m*"), ("emulator_hist", "hist_rc3-m*"), ("E3SM_0101_hist", "hist_0101")):
        ms = []
        for f in sorted(glob.glob(f"{C}/enso_{pat}.npz")):
            d = np.load(f)
            n34 = _deseason_detrend(d["n34"], d["ym"])
            m = {"sd_n34": float(n34.std()), "band_ratio": _band_ratio(n34), "years": len(n34) / 12}
            for a in ("djf", "jja"):
                for v in ("sst", "pr"):
                    idx = _seasonal_index(n34, d["ym"], d[f"{a}_{v}_years"], a.upper())
                    m[f"r_{a}_{v}"] = _patcorr(_regmap(d[f"{a}_{v}"], idx), ref[f"{a}_{v}"], lat2)
            ms.append(m)
        out[tag] = {k: [float(np.mean([m[k] for m in ms])), float(min(m[k] for m in ms)), float(max(m[k] for m in ms))] for k in ms[0]}
        out[tag]["n_records"] = len(ms)
    out["note"] = "[mean, min, max] over runs; hist 1979-2014; observed patterns HadISST 1979-2014 and GPCP v3.2 1983-2014"
    return out


# ------------------------------------------------------------------------------------------ MHT / ITCZ
def band_area(lat):
    e = np.concatenate([[-90.0], 0.5 * (lat[1:] + lat[:-1]), [90.0]])
    return 2 * np.pi * A_E ** 2 * np.diff(np.sin(np.deg2rad(e))), e


def implied(q, lat):
    """q (..., nlat) W m-2 -> northward transport (..., nlat+1) PW at band edges."""
    a, e = band_area(lat)
    t = np.concatenate([np.zeros(q.shape[:-1] + (1,)), np.cumsum(q * a, -1)], -1) / 1e15
    return t, e


def peak(t, e, lo, hi, sign=1):
    sel = np.where((e >= lo) & (e <= hi))[0]
    i = sel[np.argmax(sign * t[sel])]
    if 0 < i < len(t) - 1:
        y0, y1, y2 = t[i - 1], t[i], t[i + 1]
        den = y0 - 2 * y1 + y2
        dx = 0.5 * (y0 - y2) / den if den != 0 else 0.0
        de = e[i + 1] - e[i]
        return float(e[i] + dx * de), float(y1 - 0.25 * (y0 - y2) * dx)
    return float(e[i]), float(t[i])


def solin_on(lat):
    s = np.load(f"{C}/solin.npz")
    return np.stack([np.interp(lat, s["lat"], s["clim"][m]) for m in range(12)])


def model_fluxes(names, y0=None, y1=None):
    """concatenate zonal caches -> monthly climatology (12, nlat) of R (net TOA), F (net surface), P."""
    zs = [np.load(f"{C}/{n}.npz") for n in names]
    lat = zs[0]["lat"]
    S = solin_on(lat)
    acc = {k: [] for k in ("R", "F", "P", "mo")}
    for z in zs:
        ym = z["ym"]
        sel = np.ones(len(ym), bool)
        if y0 is not None:
            sel = (ym[:, 0] >= y0) & (ym[:, 0] <= y1)
        mo = ym[sel, 1] - 1
        acc["R"].append(S[mo] - z["up"][sel])
        acc["F"].append(z["sfc"][sel])
        acc["P"].append(z["pr"][sel])
        acc["mo"].append(mo)
    mo = np.concatenate(acc["mo"])
    clim = {k: np.stack([np.concatenate(acc[k])[mo == m].mean(0) for m in range(12)]) for k in ("R", "F", "P")}
    return clim, lat


def era_fluxes(y0, y1):
    z = np.load(f"{C}/era5.npz")
    ym, lat = z["ym"], z["lat"]
    sel = (ym[:, 0] >= y0) & (ym[:, 0] <= y1)
    mo = ym[sel, 1] - 1
    g = {v: z[f"zon_{v}"][sel] for v in ("rsdt", "rsut", "rlut", "rsds", "rsus", "rlds", "rlus", "hfls", "hfss", "pr")}
    R_ = g["rsdt"] - g["rsut"] - g["rlut"]
    F_ = g["rsds"] - g["rsus"] + g["rlds"] - g["rlus"] - g["hfls"] - g["hfss"]
    P_ = g["pr"] * 86400.0
    clim = {k: np.stack([v[mo == m].mean(0) for m in range(12)]) for k, v in (("R", R_), ("F", F_), ("P", P_))}
    return clim, lat


def mht(clim, lat, demean=False):
    R_, F_ = clim["R"].mean(0), clim["F"].mean(0)
    if demean:   # ERA5 surface fluxes do not close (about +5.9 W m-2 into the surface); remove both global means
        w = band_area(lat)[0]
        R_ = R_ - np.average(R_, weights=w)
        F_ = F_ - np.average(F_, weights=w)
    tot, e = implied(R_, lat)
    oce, _ = implied(F_, lat)
    atm = tot - oce
    o_lat, o_pk = peak(oce, e, 0, 40)
    a_lat, a_pk = peak(atm, e, 20, 70)
    so_lat, so_pk = peak(oce, e, -40, 0, -1)
    sa_lat, sa_pk = peak(atm, e, -70, -20, -1)
    return dict(ocean_peak_NH=[o_lat, o_pk], atm_peak_NH=[a_lat, a_pk], ocean_peak_SH=[so_lat, so_pk],
                atm_peak_SH=[sa_lat, sa_pk], total_at_NP=float(tot[-1]), mean_R=float(np.average(R_, weights=band_area(lat)[0])),
                pass_ocean=bool(1.5 <= o_pk <= 2.0 and 15 <= o_lat <= 20),
                pass_atm=bool(4.0 <= a_pk <= 5.0 and 38.5 <= a_lat <= 43.5)), (e, tot, oce, atm)


def itcz_efe(clim, lat):
    a_, e = band_area(lat)
    out_lat, aht0 = [], []
    off = np.average((clim["R"] - clim["F"]).mean(0), weights=a_)   # annual global column imbalance (ERA5 ~ -5 W m-2)
    for m in range(12):
        q = clim["R"][m] - clim["F"][m] - off
        t, e = implied(q, lat)
        aht0.append(float(np.interp(0.0, e, t)))
        P = clim["P"][m]
        sel = np.where(np.abs(lat) <= 20)[0]
        i = sel[np.argmax(P[sel])]
        y0, y1, y2 = P[i - 1], P[i], P[i + 1]
        den = y0 - 2 * y1 + y2
        dx = 0.5 * (y0 - y2) / den if den != 0 else 0.0
        out_lat.append(float(lat[i] + dx * (lat[i + 1] - lat[i])))
    itcz = np.array(out_lat)
    aht = np.array(aht0)
    itcz_lag = np.roll(itcz, -2)       # ITCZ two months after the transport
    slope = float(np.polyfit(aht, itcz_lag, 1)[0])
    r = float(np.corrcoef(aht, itcz_lag)[0, 1])
    return dict(slope_deg_per_PW=slope, r=r, itcz_lat=itcz.tolist(), aht0_PW=aht.tolist(),
                pass_slope=bool(2.1 <= abs(slope) <= 3.9), pass_r=bool(abs(r) > 0.85))


def main():
    res = {"B1_B2": b1_b2()}
    print(json.dumps(res["B1_B2"], indent=0)[:1500], flush=True)
    res["B5"] = b5()
    print(json.dumps(res["B5"])[:2500], flush=True)
    curves = {}
    res["B7"] = {}
    for tag, names in (("emulator_piControl", [f"zon_pi-m{k}" for k in range(1, 7)]), ("E3SM_piControl", [f"zon_piT-m{k}" for k in range(1, 6)]),
                       ("emulator_hist_1979_2014", [f"zon_hist-m{k}" for k in range(1, 9)]),
                       ("E3SM_0101_hist_1979_2014", ["zon_histT"])):
        y = (1979, 2014) if "hist" in tag else (None, None)
        clim, lat = model_fluxes(names, *y)
        res["B7"][tag], curves[tag] = mht(clim, lat)
        if "hist" in tag:
            res.setdefault("B8", {})[tag] = itcz_efe(clim, lat)
    clim, lat = era_fluxes(1979, 2014)
    res["B7"]["ERA5_1979_2014_raw"], _ = mht(clim, lat)
    res["B7"]["ERA5_1979_2014"], curves["ERA5_1979_2014"] = mht(clim, lat, demean=True)
    res["B8"]["ERA5_1979_2014"] = itcz_efe(clim, lat)
    print(json.dumps({k: res[k] for k in ("B7", "B8")})[:3000], flush=True)
    with open(f"{EXP}/diag/out/cb2/tier1.json", "w") as f:
        json.dump(res, f, indent=1)

    print("done", flush=True)


if __name__ == "__main__":
    main()
