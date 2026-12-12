"""Per-run reductions and per-ensemble metrics for the release criteria (port of the old campaign's
scripts/selection/metrics.py; the criteria definitions are unchanged, see eval/score.py).

Everything here reads the small files every coupled evaluator run writes:
  ocean/annual_diagnostics.nc       annual global means per sample, prediction and target: sst, the 19
                                    temperatureCoarsened_k levels (ocean heat content), ocean_sea_ice_fraction
  ocean/enso_index_diagnostics.nc   the monthly Nino3.4 SST index per sample, prediction and target
  atmosphere/annual_diagnostics.nc  annual global means: Tat2m, FSUTOA, net_energy_flux_toa_into_atmosphere
  level areas                       the ocean mask per level (finite cells): ocean/initial_condition.nc if the run
                                    wrote one, else the first 0101 fmeDepthCoarsening5D file (same static mask)
Definitions follow the old notes/technote-figs/appendix/wu-metrics/wu_metrics.py (constants copied below):
  global-mean SST trend   OLS slope of annual means over a 20-year period, K/decade
  ocean heat uptake       (OHC[last year] - OHC[first year]) / (n_years - 1), W m-2 of Earth surface; OHC =
                          rho cp sum_k mean_k(T) A_k dz_k with A_k the area of level k's finite cells
  Nino3.4                 the evaluator's own index (ocean/enso_index_diagnostics.nc); anomalies w.r.t. the run's
                          monthly climatology, linear trend removed; std ratio emulator/E3SM and the spectral peak
                          period between 1.2 and 10 yr
Extras (reported, not criteria; added 12-12 for the retrain, notes/review/2026-12-12-gates/SYNTHESIS.md items 5-6):
  OHU by depth band       the same end-to-end OHU for 0-700, 700-2000 and >2000 m; a level that straddles a band edge
                          (530-1020 m, 1980-2820 m) is split by thickness (uniform temperature within the level)
  spurious open-ocean ice per member, the maximum over the run of the monthly area (1e6 km2 of sea surface) with ice
                          fraction >= 0.15 in cells E3SM 0101 never ices (eval/ref/never_icy_0101.nc: monthly mean
                          < 0.01 in every month 1940-2063); count of members above 0.10 Mkm2 (the old PREREG-ICE P1/P2
                          limit). Needs ocean/monthly_mean_predictions.nc with ocean_sea_ice_fraction.
  collapse months         months with ocean-mean |tau| < 0.8 x E3SM's and ocean-mean LHFLX bias < -10 W m-2 (the old
                          scripts/gate_report.sh G1 rule). Needs atmosphere monthly TAUX, TAUY, LHFLX.
A run may hold several samples (members batched in one process); every sample is one member.
"""
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
# constants of the old wu_metrics.py
RHO_CP = 1026.0 * 3996.0
IDEPTH = np.array([0, 20, 30, 40, 50, 80, 110, 140, 170, 230, 410, 530, 1020, 1080, 1720, 1980, 2820, 3380, 4620,
                   6380.0])
DZ = np.diff(IDEPTH)
A_EARTH = 4 * np.pi * 6371.0e3 ** 2
SEC_YR = 365.0 * 86400.0

E3SM_TREND_SD = 0.043  # K/decade, member s.d. of 20-yr global-mean SST trends (old runs/e3sm-member-spread.txt)
CACHE_NAME = "selection_reduce.npz"
CACHE_VERSION = 3  # 2 = the old campaign's; 3 adds per-level OHC, spurious ice and collapse series
MASK_FILE = ("/pscratch/sd/m/mahf708/e3sm-members/v3.LR.historical_0101.aigo/run/"
             "v3.LR.historical_0101.aigo.mpaso.hist.am.fmeDepthCoarsening5D.1990-01.remapped.nc")
SST_MASK_FILE = ("/pscratch/sd/m/mahf708/e3sm-members/v3.LR.historical_0101.aigo/run/"
                 "v3.LR.historical_0101.aigo.mpaso.hist.am.fmeDerivedFields5D.1990-01.remapped.nc")
NEVER_ICY = f"{HERE}/ref/never_icy_0101.nc"
BANDS = {"0-700": (0.0, 700.0), "700-2000": (700.0, 2000.0), ">2000": (2000.0, np.inf)}
SPUR_LIMIT = 0.10  # Mkm2


def band_weights(lo: float, hi: float) -> np.ndarray:
    return np.clip(np.minimum(IDEPTH[1:], hi) - np.maximum(IDEPTH[:-1], lo), 0, None) / DZ


def run_done(run_dir: str) -> bool:
    try:
        with open(f"{run_dir}/launch.log", errors="replace") as f:
            codes = re.findall(r"^REAL_EXIT=(\d+)", f.read(), re.M)
    except FileNotFoundError:
        return False
    return bool(codes) and codes[-1] == "0"


def _level_areas(run_dir: str) -> np.ndarray:
    import xarray as xr

    ic_path = f"{run_dir}/ocean/initial_condition.nc"
    ic = xr.open_dataset(ic_path if os.path.exists(ic_path) else MASK_FILE)
    lat = ic["lat"].values
    nlon = ic.sizes["lon"]
    # cell area on the regular 1-degree grid: R^2 dlon (sin(lat+) - sin(lat-))
    dl = np.deg2rad(abs(lat[1] - lat[0]))
    cell = (A_EARTH / (4 * np.pi)) * (2 * np.pi / nlon) * (
        np.sin(np.deg2rad(lat) + dl / 2) - np.sin(np.deg2rad(lat) - dl / 2)
    )
    areas = []
    for k in range(19):
        x = ic[f"temperatureCoarsened_{k}"]
        x = x.isel({d: 0 for d in x.dims if d not in ("lat", "lon")}).values
        areas.append(float((np.isfinite(x) * cell[:, None]).sum()))
    return np.array(areas)


def _monthly_extras(run_dir: str, out: dict) -> None:
    """Spurious-ice and collapse series from the monthly files, when the run wrote them."""
    import xarray as xr

    po, to = f"{run_dir}/ocean/monthly_mean_predictions.nc", f"{run_dir}/ocean/monthly_mean_target.nc"
    if os.path.exists(po) and os.path.exists(NEVER_ICY):
        ref = xr.open_dataset(NEVER_ICY)
        never = ref["never_icy"].values.astype(bool)
        area = ref["sea_area_mkm2"].values
        for path, s in ((po, "p"), (to, "t")):
            if not os.path.exists(path):
                continue
            with xr.open_dataset(path, decode_times=False) as d:
                if "ocean_sea_ice_fraction" not in d:
                    continue
                ice = np.nan_to_num(d["ocean_sea_ice_fraction"].values)  # (sample, time, lat, lon)
                out[f"spur_{s}"] = (((ice >= 0.15) & never) * area).sum((-1, -2))  # (sample, month)
    pa, ta = f"{run_dir}/atmosphere/monthly_mean_predictions.nc", f"{run_dir}/atmosphere/monthly_mean_target.nc"
    if os.path.exists(pa) and os.path.exists(ta):
        with xr.open_dataset(pa, decode_times=False) as p, xr.open_dataset(ta, decode_times=False) as t:
            if all(v in p for v in ("TAUX", "TAUY", "LHFLX")):
                with xr.open_dataset(SST_MASK_FILE) as m:
                    ocean = np.isfinite(m["sst"].isel(time=0).values)
                w = (np.cos(np.deg2rad(p.lat.values))[:, None] * np.ones(p.lon.size)) * ocean
                n = min(p.sizes["time"], t.sizes["time"])

                def om(x):  # (sample, time, lat, lon) -> (sample, time)
                    return np.nansum(x * w, (-1, -2)) / w.sum()

                tp = om(np.hypot(p["TAUX"].values[:, :n], p["TAUY"].values[:, :n]))
                tr = om(np.hypot(t["TAUX"].values[:, :n], t["TAUY"].values[:, :n]))
                out["tau_ratio_p"] = tp / tr
                out["lh_bias_p"] = om(p["LHFLX"].values[:, :n] - t["LHFLX"].values[:, :n])


def reduce_run(run_dir: str) -> dict | None:
    """The run's annual/monthly series (cached in <run>/selection_reduce.npz); None if it is not finished.
    Runs of 2 years or less have no annual diagnostics (fme's annual aggregator needs > 730 days): their record holds
    only the monthly extras and annual=0."""
    if not run_done(run_dir):
        return None
    cache = f"{run_dir}/{CACHE_NAME}"
    if os.environ.get("EVAL_NO_CACHE") != "1" and os.path.exists(cache) and os.path.getmtime(cache) >= os.path.getmtime(f"{run_dir}/launch.log"):
        z = dict(np.load(cache, allow_pickle=False))
        if int(z.get("version", 0)) == CACHE_VERSION:
            return z
    import xarray as xr

    out = {"version": np.array(CACHE_VERSION), "annual": np.array(0)}
    if os.path.exists(f"{run_dir}/ocean/annual_diagnostics.nc"):
        o = xr.open_dataset(f"{run_dir}/ocean/annual_diagnostics.nc")
        a = xr.open_dataset(f"{run_dir}/atmosphere/annual_diagnostics.nc")
        area = _level_areas(run_dir)

        def series(ds, v, src):  # (sample, year)
            return ds[v].sel(source=src).values.astype(np.float64)

        out["annual"] = np.array(1)
        out["year"] = o["year"].values.astype(np.int64)
        for src, s in (("prediction", "p"), ("target", "t")):
            out[f"sst_{s}"] = series(o, "sst", src)
            lev = np.stack([series(o, f"temperatureCoarsened_{k}", src) * area[k] * DZ[k] for k in range(19)], -1)
            out[f"ohc_lev_{s}"] = lev * RHO_CP  # J per level, (sample, year, 19)
            out[f"ohc_{s}"] = out[f"ohc_lev_{s}"].sum(-1)
            out[f"ice_{s}"] = series(o, "ocean_sea_ice_fraction", src)
            out[f"t2m_{s}"] = series(a, "Tat2m", src)
            out[f"fsutoa_{s}"] = series(a, "FSUTOA", src)
            out[f"ntoa_{s}"] = series(a, "net_energy_flux_toa_into_atmosphere", src)
        ep = f"{run_dir}/ocean/enso_index_diagnostics.nc"
        if os.path.exists(ep):
            e = xr.open_dataset(ep, decode_times=False)
            for src, s in (("prediction", "p"), ("target", "t")):
                out[f"nino_{s}"] = e["sst"].sel(source=src).values.astype(np.float64)  # (sample, month)
    _monthly_extras(run_dir, out)
    if os.environ.get("EVAL_NO_CACHE") != "1":  # set when reading runs that are not ours (score.py --known-answer)
        np.savez(cache, **out)
    return out


def trend(y: np.ndarray, i: int, j: int) -> float:
    return float(np.polyfit(np.arange(j - i), y[i:j], 1)[0] * 10)


def ohu(ohc: np.ndarray) -> float:
    """W m-2 of Earth surface, from annual-mean OHC (J)."""
    return float((ohc[-1] - ohc[0]) / ((len(ohc) - 1) * SEC_YR) / A_EARTH)


def _nino_stats(x: np.ndarray) -> tuple[float, float]:
    # the evaluator's index is NaN for its first months (running-mean spin-up): keep the finite span, from a
    # January so the monthly climatology lines up
    fin = np.flatnonzero(np.isfinite(x))
    if len(fin) < 60:
        return float("nan"), float("nan")
    i0 = fin[0] + (-fin[0]) % 12
    x = x[i0 : fin[-1] + 1]
    n = len(x) // 12 * 12
    y = x[:n].reshape(-1, 12)
    a = (y - y.mean(0)).ravel()
    t = np.arange(n)
    a = a - np.polyval(np.polyfit(t, a, 1), t)
    f = np.fft.rfftfreq(n, 1 / 12)
    s = np.abs(np.fft.rfft(a - a.mean())) ** 2
    k = (f > 1 / 10) & (f < 1 / 1.2)
    return float(a.std()), float(1 / f[k][np.argmax(s[k])])


def members(runs: list[str]) -> tuple[list[dict], list[str]]:
    """One record per member (sample) of the finished runs, and the runs not finished."""
    recs, missing = [], []
    for r in runs:
        z = reduce_run(r)
        if z is None:
            missing.append(os.path.basename(r))
            continue
        ns = next((v.shape[0] for k, v in z.items() if k.endswith("_p") and v.ndim >= 2), 1)
        for s in range(ns):
            recs.append({k: (v[s] if v.ndim >= 2 else v) for k, v in z.items()} | {"run": os.path.basename(r)})
    return recs, missing


def _extras(recs: list[dict], out: dict) -> None:
    spur = [r for r in recs if "spur_p" in r]
    if spur:
        m = [float(r["spur_p"].max()) for r in spur]
        out["spurious_ice_max_mkm2"] = m
        out["spurious_ice_n_over"] = int(sum(x > SPUR_LIMIT for x in m))
        out["spurious_ice_n"] = len(m)
        if any("spur_t" in r for r in spur):
            out["spurious_ice_e3sm_max_mkm2"] = float(max(r["spur_t"].max() for r in spur if "spur_t" in r))
    col = [r for r in recs if "tau_ratio_p" in r]
    if col:
        # the first month is partial (the run starts on the 6th): dropped as in the old regime monitor
        c = [int(((r["tau_ratio_p"][1:] < 0.8) & (r["lh_bias_p"][1:] < -10)).sum()) for r in col]
        out["collapse_months"] = c
        out["min_tau_ratio"] = float(min(r["tau_ratio_p"][1:].min() for r in col))


def ensemble_metrics(runs: list[str], first_year: int, periods: list[tuple[int, int]]) -> dict:
    """Metrics of one ensemble (same start, system), from its members' runs.

    periods: [(start_year, end_year_exclusive), ...] for the 20-year trends.
    """
    recs, missing = members(runs)
    out: dict = {"n": len(recs), "missing": missing}
    if not recs:
        return out
    _extras(recs, out)
    recs_a = [r for r in recs if int(r.get("annual", 1)) and "sst_p" in r]
    if len(recs_a) < len(recs):
        out["no_annual"] = len(recs) - len(recs_a)  # runs of <= 2 yr (smoke tests)
    out["n_annual"] = len(recs_a)
    if not recs_a:
        out["years"] = 0
        return out
    recs = recs_a
    yr = recs[0]["year"]
    ny = min(len(r["year"]) for r in recs)
    out["years"] = int(ny)
    for p0, p1 in periods:
        i, j = p0 - first_year, p1 - first_year
        key = f"{p0}-{p1 - 1}"
        if j > ny:
            out[f"trend {key}"] = None
            continue
        m = np.array([trend(r["sst_p"], i, j) for r in recs])
        out[f"trend {key}"] = {
            "members": m.tolist(),
            "mean": float(m.mean()),
            "sd": float(m.std(ddof=1)) if len(m) > 1 else float("nan"),
            "se": float(m.std(ddof=1) / np.sqrt(len(m))) if len(m) > 1 else float("nan"),
            "ensmean": trend(np.mean([r["sst_p"][:ny] for r in recs], 0), i, j),
            "e3sm": trend(recs[0]["sst_t"], i, j),
        }
    ohc_p = np.mean([r["ohc_p"][:ny] for r in recs], 0)
    out["ohu"] = ohu(ohc_p)
    out["ohu_e3sm"] = ohu(recs[0]["ohc_t"][:ny])
    out["ohu_members"] = [ohu(r["ohc_p"][:ny]) for r in recs]
    # extra: OHU by depth band (same end-to-end formula)
    lev_p = np.mean([r["ohc_lev_p"][:ny] for r in recs], 0)
    lev_t = recs[0]["ohc_lev_t"][:ny]
    out["ohu_bands"] = {}
    for b, (lo, hi) in BANDS.items():
        w = band_weights(lo, hi)
        e, t = ohu(lev_p @ w), ohu(lev_t @ w)
        out["ohu_bands"][b] = {"emu": e, "e3sm": t, "ratio": e / t if t else float("nan")}
    sstb = np.array([r["sst_p"][:ny] - r["sst_t"][:ny] for r in recs])
    t2b = np.array([r["t2m_p"][:ny] - r["t2m_t"][:ny] for r in recs])
    out["decade_bias"] = [float(sstb.mean(0)[k : k + 10].mean()) for k in range(0, ny - ny % 10, 10)]
    out["max_abs_sst_bias"] = float(np.nanmax(np.abs(sstb))) if np.isfinite(sstb).all() else float("inf")
    out["max_abs_t2m_bias"] = float(np.nanmax(np.abs(t2b))) if np.isfinite(t2b).all() else float("inf")
    if all("nino_p" in r for r in recs):
        ns = [_nino_stats(r["nino_p"]) for r in recs]
        nt = _nino_stats(recs[0]["nino_t"])
        out["nino_std_ratio"] = float(np.median([s for s, _ in ns]) / nt[0])
        out["nino_peak_yr"] = float(np.median([p for _, p in ns]))
        out["nino_peak_yr_e3sm"] = nt[1]
    # Pinatubo (eruption 1991-06): annual FSUTOA 1992 minus 1990, emulator ensemble mean vs this run's E3SM member
    if yr[0] <= 1990 and yr[0] + ny > 1992:
        i0, i2 = 1990 - yr[0], 1992 - yr[0]
        out["pinatubo_fsutoa"] = float(np.mean([r["fsutoa_p"][i2] - r["fsutoa_p"][i0] for r in recs]))
        out["pinatubo_fsutoa_e3sm"] = float(recs[0]["fsutoa_t"][i2] - recs[0]["fsutoa_t"][i0])
    ice_p = np.mean([r["ice_p"][:ny] for r in recs], 0)
    out["ice_trend_ratio"] = (
        float(np.polyfit(np.arange(ny), ice_p, 1)[0] / np.polyfit(np.arange(ny), recs[0]["ice_t"][:ny], 1)[0])
        if ny >= 10
        else None
    )
    return out


def z_scores(m: dict, periods: list[str]) -> list[float]:
    """Deviations from E3SM in units of the selection tolerances: trends / 0.043 K/decade, heat uptake / 25%."""
    z = []
    for key in periods:
        t = m.get(f"trend {key}")
        if t:
            z.append((t["ensmean"] - t["e3sm"]) / E3SM_TREND_SD)
    if m.get("ohu_e3sm"):
        z.append((m["ohu"] / m["ohu_e3sm"] - 1) / 0.25)
    return z


def rms(z: list[float]) -> float:
    return float(np.sqrt(np.mean(np.square(z)))) if z else float("nan")
