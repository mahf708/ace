"""Score the screening gates written by eval/make_gates.py (port of the old campaign's gate scorers).

    python -I eval/gates.py atm <tok> [...]       a<tok>: alone 10 yr, +-1 K damping probe, CO2 L6
    python -I eval/gates.py ocn <tok> [...]       o<tok>: ocean alone 10 yr
    python -I eval/gates.py cpl <SYSTEM> [...]    cpl-<SYSTEM>-10y coupled screen
    common flags: --runs-dir D (default eval/runs), --results-dir D (default eval/results), --short (score runs shorter than the gate design: probes use
                  every day instead of days 365-730; smoke tests only), --no-write
Writes eval/results/gates-<tag>.json (tag a<tok>, o<tok>, cpl-<SYSTEM>) and prints one line per gate.

Old sources, same formulas:
  alone      scripts/regime_monitor.py + gate_report.sh: per month, ocean-mean |tau| pred/E3SM, LHFLX bias,
             global T2m bias; collapse month = LH bias < -10 W m-2 and |tau| ratio < 0.8 (first, partial month
             dropped). Ocean mask: E3SM's MPAS sst (0101 file; the old script read a deleted run's target)
  probe      scripts/gates_to_wandb.py _sstprobe: (p1 - m1)/2 of the daily means of mean_diagnostics.nc
             weighted_mean_gen-<v>, mean of days 365-730; damping = LHFLX+SHFLX+FLUS-FLDS-FSNS (W m-2 K-1),
             toa = FLUT+FSUTOA, t2m_per_k = Tat2m. (iii): 1.8 <= damping <= 2.2
  l6         scripts/l6_co2_probe.py report: land (LANDFRAC > 0.5 of 0101 eam.h0 1985-07, now from the re-staged
             member) cos-lat mean of Tat2m(x1.2) - Tat2m(x1.0) at output step 3 ("day 1") and the last step;
             (iii): |day 1| <= 0.1 K
  cpl        scripts/yearly_summary.py, flux_budget.py, cpl_summary.py, gates_to_wandb._yearly: yearly SST rmse/bias,
             NH/SH ice area, T2m bias; G3 = yearly ocean-mean net surface heat flux bias Q (FSNS+FLDS-FLUS-LHFLX-SHFLX);
             keys sst_rmse_mean, sst_bias_trend (K/decade), sst_bias_last, t2m_bias_last, g3_mean,
             southern_ocean_mean; old tier-1 screen: |sst_bias_last| <= 0.5 K and |g3_mean| <= 5
  ocn        scripts/ocn_trend_share.py: global SST trend share vs E3SM (% all / first half / second half), bias by decade
"""
import argparse
import glob
import re
import json
import os
import sys

import numpy as np
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import common as C  # noqa: E402

MEMBER_0101 = f"{C.MEMBER_ROOT}/v3.LR.historical_0101.aigo/run/v3.LR.historical_0101.aigo"
SST_MASK = f"{MEMBER_0101}.mpaso.hist.am.fmeDerivedFields5D.1990-01.remapped.nc"
L6_LANDFRAC = f"{MEMBER_0101}.eam.h0.1985-07.nc"
SEA_FRAC_FILE = f"{C.LANDFRAC5D}/landfrac5d.1990.nc"
R_EARTH_KM = 6371.0
L6_THRESHOLD = 0.1
DAMPING_BAND = (1.8, 2.2)


def _open(p):
    return xr.open_dataset(p, decode_times=False, decode_timedelta=False)


def _ocean_mask():
    with _open(SST_MASK) as o:
        return np.isfinite(o["sst"].isel(time=0).values)


def _cell_area_km2(lat, lon):
    dlat = np.deg2rad(abs(float(lat[1] - lat[0])))
    dlon = np.deg2rad(abs(float(lon[1] - lon[0])))
    return (R_EARTH_KM ** 2 * dlat * dlon * np.cos(np.deg2rad(lat)))[:, None] * np.ones(lon.size)


# --------------------------------------------------------------------------------------------------- atmosphere
def alone(run: str) -> dict:
    sub = "atmosphere/" if os.path.isdir(f"{run}/atmosphere") else ""
    p, t = _open(f"{run}/{sub}monthly_mean_predictions.nc"), _open(f"{run}/{sub}monthly_mean_target.nc")
    ocean = _ocean_mask()
    w = np.cos(np.deg2rad(p.lat.values))[:, None] * np.ones(p.lon.size)

    def om(x):
        return np.sum((x * w)[ocean]) / np.sum(w[ocean])

    def gl(x):
        return np.sum(x * w) / np.sum(w)

    rows = []
    for k in range(p.sizes["time"]):
        a, b = p.isel(sample=0, time=k), t.isel(sample=0, time=k)
        if not np.isfinite(a["TAUX"].values).any():
            break
        tp, tr = np.hypot(a.TAUX.values, a.TAUY.values), np.hypot(b.TAUX.values, b.TAUY.values)
        rows.append((om(tp), om(tr), om(a.LHFLX.values - b.LHFLX.values), om(a.Tat2m.values - a.TS.values),
                     om(b.Tat2m.values - b.TS.values), gl(a.FSUTOA.values - b.FSUTOA.values),
                     gl(a.Tat2m.values - b.Tat2m.values)))
    lines = [run, " mon  |tau| pred/E3SM   LH bias  Tat2m-TS pred/E3SM  FSUTOA bias  T2m bias"]
    lines += [f"{k:4d}  {r[0]:6.3f} {r[1]:6.3f}  {r[2]:+8.1f}  {r[3]:+7.2f} {r[4]:+7.2f}  {r[5]:+9.1f}  {r[6]:+7.2f}"
              for k, r in enumerate(rows)]
    with open(f"{run}/regime.txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    r = rows[1:]  # gate_report.sh: NR>2 skips the header lines and month 0 (partial)
    if not r:
        return {"months": len(rows)}
    ratio = [x[0] / x[1] for x in r]
    return {"months": len(r), "collapse_months": int(sum(x[2] < -10 and q < 0.8 for x, q in zip(r, ratio))),
            "min_tau_ratio": float(min(ratio)), "min_lh_bias": float(min(x[2] for x in r)),
            "last_t2m_bias": float(r[-1][6])}


def sstprobe(tag: str, runs: str, short: bool) -> dict:
    paths = {s: f"{runs}/sstprobe-{tag}-{s}/mean_diagnostics.nc" for s in ("p0", "p1", "m1")}
    if not all(os.path.exists(p) for p in paths.values()):
        return {}
    x = {s: _open(p) for s, p in paths.items()}

    def d(v):
        k = f"weighted_mean_gen-{v}"
        if k not in x["p1"]:
            return None
        n = (x["p1"].sizes["forecast_step"] - 1) // 4  # whole days after the initial condition
        if n < 730 and not short:
            return None
        a = {s: x[s][k].values[1:n * 4 + 1].reshape(-1, 4).mean(1) for s in ("p1", "m1")}
        lo, hi = (365, 730) if n >= 730 else (0, n)
        return float(((a["p1"] - a["m1"]) / 2)[lo:hi].mean())

    v = {k: d(k) for k in ("LHFLX", "SHFLX", "FLUS", "FLDS", "FSNS", "FLUT", "FSUTOA", "Tat2m")}
    out = {"days": int((x["p1"].sizes["forecast_step"] - 1) // 4)}
    if None not in (v["LHFLX"], v["SHFLX"], v["FLUS"], v["FLDS"], v["FSNS"]):
        out["damping"] = v["LHFLX"] + v["SHFLX"] + v["FLUS"] - v["FLDS"] - v["FSNS"]
    if v["FLUT"] is not None and v["FSUTOA"] is not None:
        out["toa"] = v["FLUT"] + v["FSUTOA"]
    if v["Tat2m"] is not None:
        out["t2m_per_k"] = v["Tat2m"]
    if out["days"] < 730:
        out["short"] = True
    return out


def l6(tag: str, runs: str) -> dict:
    files = {arm: glob.glob(f"{runs}/l6-{tag}-{arm}/autoregressive_predictions.nc") for arm in ("co2x1.0", "co2x1.2")}
    if not all(files.values()):
        return {}
    r = {arm: _open(f[0]) for arm, f in files.items()}
    with _open(L6_LANDFRAC) as ds:
        land = (ds["LANDFRAC"].isel(time=0).values > 0.5).astype(float)
    diff = (r["co2x1.2"]["Tat2m"] - r["co2x1.0"]["Tat2m"]).squeeze(drop=True)
    if "sample" in diff.dims:
        diff = diff.isel(sample=0)
    w = np.cos(np.deg2rad(diff["lat"].values))[:, None] * land
    series = (diff.values.reshape(-1, *land.shape) * w).sum(axis=(1, 2)) / w.sum()
    day1, last = float(series[min(3, len(series) - 1)]), float(series[-1])
    return {"day1": day1, "day10": last, "steps": int(len(series)), "pass": abs(day1) <= L6_THRESHOLD}


def atm(tok: str, runs: str, short: bool) -> dict:
    tag = f"a{tok}"
    out = {"tag": tag, "checkpoint": C.atm_ckpt(tok)}
    a = f"{runs}/gate-{tag}-alone-10y"
    if os.path.exists(f"{a}/DONE") or os.path.exists(f"{a}/monthly_mean_predictions.nc"):
        out["alone"] = alone(a)
    p = sstprobe(tag, runs, short)
    if p:
        out["probe"] = p
    q = l6(tag, runs)
    if q:
        out["l6"] = q
    # extra L6 noise seeds (make_gates.py --l6-seeds): l6-<tag>n<seed>-*
    seeds = sorted({int(m[1]) for d in glob.glob(f"{runs}/l6-{tag}n*-co2x1.2")
                    if (m := re.search(rf"l6-{re.escape(tag)}n(\d+)-co2x1.2$", d))})
    d1 = ([q["day1"]] if q else []) + [r["day1"] for k in seeds if (r := l6(f"{tag}n{k}", runs))]
    if len(d1) > 1:
        out["l6_seeds"] = {"n": len(d1), "day1": d1, "mean": float(np.mean(d1)), "sd": float(np.std(d1, ddof=1))}
    dmp, d1 = out.get("probe", {}).get("damping"), out.get("l6", {}).get("day1")
    if dmp is not None and d1 is not None and not out["probe"].get("short"):
        out["iii"] = "PASS" if abs(d1) <= L6_THRESHOLD and DAMPING_BAND[0] <= dmp <= DAMPING_BAND[1] else "FAIL"
    return out


# --------------------------------------------------------------------------------------------------- coupled
def _sea_fraction(lat, lon):
    d = _open(SEA_FRAC_FILE)
    assert np.allclose(d["lat"].values, lat, atol=1e-4) and np.allclose(d["lon"].values, lon, atol=1e-4)
    return d["sea_surface_fraction"].isel(time=0).values.astype(np.float64)


def yearly(run: str) -> list[dict]:
    sub = "ocean/" if os.path.isdir(f"{run}/ocean") else ""
    po, to = _open(f"{run}/{sub}monthly_mean_predictions.nc"), _open(f"{run}/{sub}monthly_mean_target.nc")
    pa = ta = None
    if sub:
        pa, ta = _open(f"{run}/atmosphere/monthly_mean_predictions.nc"), _open(f"{run}/atmosphere/monthly_mean_target.nc")
    area = _cell_area_km2(po.lat.values, po.lon) * _sea_fraction(po.lat.values, po.lon.values)
    w = np.cos(np.deg2rad(po.lat.values))[:, None] * np.ones(po.lon.size)
    nh = np.broadcast_to(po.lat.values[:, None] > 0, area.shape)
    rows = []
    for k in range(po.sizes["time"]):
        pi = np.nan_to_num(po["ocean_sea_ice_fraction"].isel(sample=0, time=k).values)
        ti = np.nan_to_num(to["ocean_sea_ice_fraction"].isel(sample=0, time=k).values)
        ps, ts = po["sst"].isel(sample=0, time=k).values, to["sst"].isel(sample=0, time=k).values
        ok = np.isfinite(ps) & np.isfinite(ts)
        d = (ps - ts)[ok]
        r = {"sst_bias": float(np.sum(d * w[ok]) / np.sum(w[ok])),
             "sst_rmse": float(np.sqrt(np.sum(d ** 2 * w[ok]) / np.sum(w[ok]))),
             "nh": float(np.sum((pi * area)[nh]) / 1e6), "nh_ref": float(np.sum((ti * area)[nh]) / 1e6),
             "sh": float(np.sum((pi * area)[~nh]) / 1e6), "sh_ref": float(np.sum((ti * area)[~nh]) / 1e6),
             "t2m_bias": np.nan}
        if pa is not None and k < pa.sizes["time"]:
            r["t2m_bias"] = float(((pa["Tat2m"] - ta["Tat2m"]).isel(sample=0, time=k) * w).sum() / w.sum())
        rows.append(r)
    rs = rows[1:]
    out, lines = [], [f"months {len(rows)}"]
    for y in range(len(rs) // 12):
        yr = rs[12 * y: 12 * (y + 1)]
        m = {k: float(np.mean([r[k] for r in yr])) for k in ("sst_rmse", "sst_bias", "t2m_bias")}
        m |= {"nh_min": min(r["nh"] for r in yr), "nh_min_ref": min(r["nh_ref"] for r in yr),
              "nh_max": max(r["nh"] for r in yr), "nh_max_ref": max(r["nh_ref"] for r in yr),
              "sh_max": max(r["sh"] for r in yr), "sh_max_ref": max(r["sh_ref"] for r in yr)}
        out.append(m)
        line = (f"yr{y + 1:2d} SST rmse {m['sst_rmse']:.2f} bias {m['sst_bias']:+.2f} | NH min {m['nh_min']:.1f} "
                f"({m['nh_min_ref']:.1f}) max {m['nh_max']:.1f} ({m['nh_max_ref']:.1f}) | SH max {m['sh_max']:.1f} "
                f"({m['sh_max_ref']:.1f})")
        if np.isfinite(m["t2m_bias"]):
            line += f" | T2m bias {m['t2m_bias']:+.2f}"
        lines.append(line)
    with open(f"{run}/yearly.txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    return out


FLUXES = ["FSNS", "FLDS", "FLUS", "LHFLX", "SHFLX"]


def flux_budget(run: str) -> dict:
    p, t = _open(f"{run}/atmosphere/monthly_mean_predictions.nc"), _open(f"{run}/atmosphere/monthly_mean_target.nc")
    o = _open(f"{run}/ocean/monthly_mean_target.nc")
    ocean = np.isfinite(o["sst"].isel(sample=0, time=min(1, o.sizes["time"] - 1)).values)
    lat = p.lat.values[:, None] * np.ones(p.lon.size)
    w = np.cos(np.deg2rad(lat))
    regions = {"global": ocean, "arctic": ocean & (lat > 60), "south": ocean & (lat < -55)}
    n = min(p.sizes["time"], t.sizes["time"])

    def q(ds):
        return ds["FSNS"] + ds["FLDS"] - ds["FLUS"] - ds["LHFLX"] - ds["SHFLX"]

    out, lines = {}, [f"{run}: bias prediction - E3SM over ocean, W/m2 (Q = net down)"]
    for name, mask in regions.items():
        out[name] = []
        lines += [f"-- {name}", "yr   " + " ".join(f"{v:>7s}" for v in FLUXES + ["Q"])]
        for y in range((n - 1) // 12):
            sl = slice(1 + 12 * y, 1 + 12 * (y + 1))
            vals = []
            for v in FLUXES + ["Q"]:
                a = (q(p) if v == "Q" else p[v]).isel(sample=0, time=sl).mean("time").values
                b = (q(t) if v == "Q" else t[v]).isel(sample=0, time=sl).mean("time").values
                vals.append(float(np.sum(((a - b) * w)[mask]) / np.sum(w[mask])))
            out[name].append(vals[-1])
            lines.append(f"{y + 1:2d}   " + " ".join(f"{x:+7.2f}" for x in vals))
    with open(f"{run}/flux_budget.txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    return out


def cpl(system: str, runs: str) -> dict:
    run = f"{runs}/cpl-{system}-10y"
    out = {"tag": f"cpl-{system}", "run": run}
    if not os.path.exists(f"{run}/atmosphere/monthly_mean_predictions.nc"):
        return out
    ys = yearly(run)
    g3 = flux_budget(run)
    out["years"] = len(ys)
    out["yearly"] = ys
    if ys:
        out["sst_rmse_mean"] = float(np.mean([y["sst_rmse"] for y in ys]))
        out["sst_bias_last"] = ys[-1]["sst_bias"]
        out["t2m_bias_last"] = ys[-1]["t2m_bias"]
        if len(ys) >= 3:
            out["sst_bias_trend"] = float(np.polyfit(np.arange(len(ys)), [y["sst_bias"] for y in ys], 1)[0] * 10)
    if g3.get("global"):
        out["g3_mean"] = float(np.mean(g3["global"]))
        out["southern_ocean_mean"] = float(np.mean(g3["south"]))
    if "sst_bias_last" in out and "g3_mean" in out:
        out["screen"] = "PASS" if abs(out["sst_bias_last"]) <= 0.5 and abs(out["g3_mean"]) <= 5.0 else "FAIL"
    return out


def ocn(tok: str, runs: str) -> dict:
    run = f"{runs}/gate-o{tok}-alone-10y"
    out = {"tag": f"o{tok}", "checkpoint": C.ocn_ckpt(tok), "run": run}
    if not os.path.exists(f"{run}/monthly_mean_predictions.nc"):
        return out
    p, t = _open(f"{run}/monthly_mean_predictions.nc"), _open(f"{run}/monthly_mean_target.nc")

    def gm(d, v="sst"):
        x = d[v].isel(sample=0) if "sample" in d[v].dims else d[v]
        return x.weighted(np.cos(np.deg2rad(x.lat))).mean(("lat", "lon")).values

    a, b = gm(p), gm(t)
    n = len(a) // 12 * 12
    ya, yb = a[:n].reshape(-1, 12).mean(1), b[:n].reshape(-1, 12).mean(1)
    yr, N = np.arange(len(ya)), len(ya)
    out["years"] = int(N)
    if N >= 4:
        sh = [float(np.polyfit(yr[lo:hi], ya[lo:hi], 1)[0] / np.polyfit(yr[lo:hi], yb[lo:hi], 1)[0] * 100)
              for lo, hi in ((0, N), (0, N // 2), (N // 2, N))]
        out |= {"share_all": sh[0], "share_y1_5": sh[1], "share_y6_10": sh[2]}
    out["bias_by_decade"] = [float((ya[i:i + 10] - yb[i:i + 10]).mean()) for i in range(0, N, 10)]
    out["bias"] = out["bias_by_decade"][0] if N else None
    return out


def write(tag: str, res: dict, results: str = C.RESULTS) -> str:
    os.makedirs(results, exist_ok=True)
    p = f"{results}/gates-{tag}.json"
    with open(p, "w") as f:
        json.dump(res, f, indent=1, default=float)
    return p


def line(res: dict) -> str:
    t = res["tag"]
    if "probe" in res or "l6" in res or "alone" in res:
        al, pr, l = res.get("alone", {}), res.get("probe", {}), res.get("l6", {})
        return (f"{t:16s} alone: collapse months {al.get('collapse_months', '-')} min tau ratio "
                f"{al.get('min_tau_ratio', float('nan')):.2f} | damping {pr.get('damping', float('nan')):.2f} "
                f"({pr.get('days', '-')} d) toa {pr.get('toa', float('nan')):.2f} | L6 day1 "
                f"{l.get('day1', float('nan')):+.3f} K day{l.get('steps', 0) // 4} {l.get('day10', float('nan')):+.3f} K"
                f" | (iii) {res.get('iii', '-')}"
                + (f" | L6 day1 over {res['l6_seeds']['n']} seeds {res['l6_seeds']['mean']:+.3f} "
                   f"sd {res['l6_seeds']['sd']:.3f}" if "l6_seeds" in res else ""))
    if t.startswith("cpl-"):
        return (f"{t:28s} yrs {res.get('years', 0)} SST bias last {res.get('sst_bias_last', float('nan')):+.2f} "
                f"rmse {res.get('sst_rmse_mean', float('nan')):.2f} G3 {res.get('g3_mean', float('nan')):+.1f} "
                f"SO {res.get('southern_ocean_mean', float('nan')):+.1f} screen {res.get('screen', '-')}")
    return (f"{t:16s} yrs {res.get('years', 0)} share {res.get('share_all', float('nan')):.0f}/"
            f"{res.get('share_y1_5', float('nan')):.0f}/{res.get('share_y6_10', float('nan')):.0f}% bias by decade "
            f"{' '.join(f'{b:+.2f}' for b in res.get('bias_by_decade', []))}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("kind", choices=("atm", "ocn", "cpl"))
    ap.add_argument("tok", nargs="+")
    ap.add_argument("--runs-dir", default=C.RUNS)
    ap.add_argument("--short", action="store_true")
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--results-dir", default=C.RESULTS)
    a = ap.parse_args(argv)
    for t in a.tok:
        res = atm(t, a.runs_dir, a.short) if a.kind == "atm" else ocn(t, a.runs_dir) if a.kind == "ocn" \
            else cpl(t, a.runs_dir)
        print(line(res))
        if not a.no_write:
            print("  ->", write(res["tag"], res, a.results_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
