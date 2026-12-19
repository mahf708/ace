"""Score the 2026 El Niño hindcasts by the rules of notes/ENSO2026.md section 5 (written before any result).

    python -I eval/enso2026/score.py extract VARIANT [nproc]     runs -> <D>/scores/<variant>.nc (CPU node)
    python -I eval/enso2026/score.py hind VARIANT                gates and tables -> eval/results/enso2026-hind-<variant>.json
    python -I eval/enso2026/score.py fcst VARIANT                2026 starts -> eval/results/enso2026-fcst-<variant>.json
    python -I eval/enso2026/score.py selftest
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import xarray as xr

HERE = os.path.dirname(os.path.realpath(__file__))
EVAL = os.path.dirname(HERE)
sys.path.insert(0, f"{EVAL}/s2d")
import assemble as A  # noqa: E402
import skillcommon as C  # noqa: E402

D = "/pscratch/sd/m/mahf708/enso2026"
NL = 24
BASE = (1980, 2018)
RNG = np.random.default_rng(2026)


# ------------------------------------------------------------------------------------------------- runs -> indices
def one(a):
    run, lf = a
    r = A._one((run, lf))
    o = xr.open_dataset(f"{run}/ocean/monthly_mean_predictions.nc").sst.isel(time=slice(0, NL))
    x = o.values.astype(float)
    w = np.cos(np.deg2rad(o.lat.values))[:, None] * (np.abs(o.lat.values) <= 20)[:, None] * np.isfinite(x)
    trop = (np.nan_to_num(x) * w).sum((-2, -1)) / w.sum((-2, -1))
    return {"nino34": r["nino34"], "trop": trop, "gmt": r["gmt"], "tpr": r["tpr"]}


def extract(variant, nproc=24):
    base = f"{HERE}/runs/{variant}"
    names = sorted(n for n in os.listdir(base) if os.path.exists(f"{base}/{n}/DONE"))
    lf = xr.open_dataset(A.BASE_E3SM).landfrac2.values.astype(float)
    with Pool(nproc) as p:
        got = p.map(one, [(f"{base}/{n}", lf) for n in names], chunksize=1)
    os.makedirs(f"{D}/scores", exist_ok=True)
    xr.Dataset({v: (("run", "member", "lead"), np.stack([g[v] for g in got])) for v in got[0]},
               coords={"run": names}).to_netcdf(f"{D}/scores/{variant}.nc")
    print(len(names), "runs")


# ------------------------------------------------------------------------------------------------------ observations
def obs():
    """Monthly observed series keyed by ym = 12 * year + month - 1, 1975-2026: absolute values."""
    ym = np.arange(1975 * 12, 2027 * 12)
    e = xr.open_dataset(f"{D}/verif/ersstv5.nc").sst
    t = e.time.dt.year.values * 12 + e.time.dt.month.values - 1
    wl = np.cos(np.deg2rad(e.lat))

    def mean(b):
        return b.weighted(wl).mean(("lat", "lon")).values
    s = {"n_e": mean(e.where((abs(e.lat) <= 5) & (e.lon >= 190) & (e.lon <= 240), drop=True)),
         "trop": mean(e.where(abs(e.lat) <= 20, drop=True))}
    out = {k: np.full(ym.size, np.nan) for k in ("nino34", "trop", "gmt", "tpr")}
    ok = (t >= ym[0]) & (t <= ym[-1])
    ersst = np.full(ym.size, np.nan)
    ersst[t[ok] - ym[0]], out["trop"][t[ok] - ym[0]] = s["n_e"][ok], s["trop"][ok]
    q = np.genfromtxt(f"{D}/verif/sstoi.indices", skip_header=1)
    i = (q[:, 0] * 12 + q[:, 1] - 1).astype(int) - ym[0]
    out["nino34"][i] = q[:, 8]
    both = np.isfinite(out["nino34"]) & np.isfinite(ersst)
    off = np.array([np.mean((out["nino34"] - ersst)[both & (ym % 12 == m)]) for m in range(12)])
    gap = np.isnan(out["nino34"])
    out["nino34"][gap] = (ersst + off[ym % 12])[gap]  # before 1982: ERSST on OISST's mean
    b = xr.open_dataset(f"{C.DATA}/obs.nc")
    for v in ("gmt", "tpr"):
        out[v][b.ym.values - ym[0]] = b[v].values
    return ym, out


def normal(ym, x, y0=1991, y1=2020):
    """Monthly normal of x as a 12-vector."""
    y = ym // 12
    return np.array([np.nanmean(x[(y >= y0) & (y <= y1) & (ym % 12 == m)]) for m in range(12)])


# ------------------------------------------------------------------------------------------------------- anomalies
def anomalies(d, var, month, ym, ob, hold=1):
    """Drift-corrected hindcast anomalies and observations for starts in `month`.
    Returns years, f (start, member, lead), o (start, lead); both about the observed 1991-2020 normal.
    hold: a start within `hold` years of the one being corrected is left out of the drift estimate."""
    runs = [r for r in d.run.values if r[4:] == f"{month:02d}"]
    yr = np.array([int(r[:4]) for r in runs])
    F = d[var].sel(run=runs).values
    i = (yr * 12 + month - 1)[:, None] + np.arange(NL)[None] - ym[0]
    O = np.where(i < ym.size, ob[np.minimum(i, ym.size - 1)], np.nan)
    ncl = normal(ym, ob)[(month - 1 + np.arange(NL)) % 12]
    f = np.empty_like(F)
    for k, y in enumerate(yr):
        tr = (yr >= BASE[0]) & (yr <= BASE[1]) & (np.abs(yr - y) > hold)
        f[k] = F[k] - drift(F[tr], O[tr])
    return yr, f - ncl, O - ncl


def drift(F, O):
    """Mean forecast minus mean observation at each lead, over starts with both."""
    e = F.mean(1) - O
    return np.nanmean(e, 0)


def relative(a, b):
    return a[0], a[1] - b[1], a[2] - b[2]


def seas(x, n=3):
    """Centred n-month means along the last axis; lead index l holds leads l .. l + 2 (so length 22)."""
    return np.stack([x[..., k:k + n].mean(-1) for k in range(x.shape[-1] - n + 1)], -1)


def corr(a, b):
    g = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[g], b[g])[0, 1]) if g.sum() > 3 else np.nan


def fair_brier(p, m, o):
    """Fair Brier score: the ensemble-size penalty p(1-p)/(m-1) removed."""
    return float(np.mean((p - o) ** 2 - p * (1 - p) / (m - 1)))


def brier_block(f, o, yr, test):
    """Fair Brier skill of an event against the climatological frequency with the same three years left out."""
    g = np.isfinite(o)
    f, o, yr = f[g], o[g], yr[g]
    p, e = test(f).mean(1), test(o).astype(float)
    c = np.array([e[np.abs(yr - y) > 1].mean() for y in yr])
    bs, bc = fair_brier(p, f.shape[1], e), float(np.mean((c - e) ** 2))
    return {"bss": 1 - bs / bc if bc > 0 else np.nan, "base_rate": float(e.mean()), "mean_p": float(p.mean()),
            "n": int(e.size)}


def spread_error(f, o):
    g = np.isfinite(o)
    m = f.shape[1]
    rm = np.sqrt(np.mean((f.mean(1) - o)[g] ** 2))
    return float(np.sqrt(np.mean(f[g].var(1, ddof=1))) * np.sqrt((m + 1) / m) / rm)


LANINA, NINO, STRONG = (lambda x: x <= -0.5), (lambda x: x >= 0.5), (lambda x: x >= 1.5)


def boot_corr(a, b, n=5000):
    g = np.flatnonzero(np.isfinite(a) & np.isfinite(b))
    r = [corr(a[j], b[j]) for j in RNG.choice(g, (n, g.size))]
    return [float(v) for v in np.nanpercentile(r, [5, 95])]


def shock(d, ym, ob):
    """Month 1 in the model frame, against E3SM 0101's own 1980-2018 mean of that month."""
    u = xr.open_dataset(f"{D}/scores/e3sm0101-nino34.nc").nino34
    out = {}
    for m in (5, 11):
        runs = [r for r in d.run.values if r[4:] == f"{m:02d}" and BASE[0] <= int(r[:4]) <= BASE[1]]
        if not runs:
            continue
        ys = np.array([int(r[:4]) for r in runs])
        fa = d.nino34.sel(run=runs).values[:, :, 0].mean(1) - float(u.sel(month=m))
        oa = ob["nino34"][ys * 12 + m - 1 - ym[0]]
        out["May" if m == 5 else "Nov"] = float(fa.mean() - (oa - oa.mean()).mean())
    return out


def hind(variant):
    d = xr.open_dataset(f"{D}/scores/{variant}.nc").load()
    d = d.sel(run=[r for r in d.run.values if len(r) == 6])
    ym, ob = obs()
    res = {"variant": variant, "shock": shock(d, ym, ob), "n_runs": int(d.run.size)}
    for m, name in ((5, "May"), (11, "Nov")):
        if not any(r.endswith(f"{m:02d}") for r in d.run.values):
            continue
        an = {v: anomalies(d, v, m, ym, ob[v]) for v in ("nino34", "trop", "gmt", "tpr")}
        an["relative"] = relative(an["nino34"], an["trop"])
        r = res[name] = {}
        for v in ("nino34", "relative", "gmt", "tpr"):
            yr, f, o = an[v]
            b = (yr >= BASE[0]) & (yr <= BASE[1])
            em = f.mean(1)
            q = r[v] = {"acc": [corr(em[b, k], o[b, k]) for k in range(NL)],
                        "rmse": [float(np.sqrt(np.nanmean((em - o)[b, k] ** 2))) for k in range(NL)]}
            # correlation averaged over leads 4-9, as in the rc3 hindcast score it is compared with
            q["acc_L4_9"] = float(np.mean(q["acc"][3:9]))
            q["trend_error_per_decade"] = [10 * float(np.polyfit(yr[g := np.isfinite(o[:, k])], (em - o)[g, k], 1)[0])
                                           for k in range(NL)]
            late = yr > BASE[1]
            q["late"] = {str(y): {"f": np.round(em[i], 2).tolist(), "o": np.round(o[i], 2).tolist()}
                         for i, y in enumerate(yr) if late[i]}
            with np.errstate(invalid="ignore"):
                import warnings
                warnings.simplefilter("ignore")
                q["late_bias"] = np.nanmean((em - o)[late], 0).tolist()
            if v in ("gmt", "tpr"):
                continue
            q["spread_error"] = [spread_error(f[b, :, k], o[b, k]) for k in range(NL)]
            q["spread_error_L3_12"] = float(np.median(q["spread_error"][2:12]))
            F, O = seas(f), seas(o)
            q["events"] = {e: [brier_block(F[b, :, k], O[b, k], yr[b], t) for k in range(NL - 2)]
                           for e, t in (("la_nina", LANINA), ("el_nino", NINO), ("strong", STRONG))}
            # damped persistence of the last month before the start
            p = ob["nino34"] - normal(ym, ob["nino34"])[ym % 12]
            if v == "relative":
                p = p - (ob["trop"] - normal(ym, ob["trop"])[ym % 12])
            p0 = p[yr * 12 + m - 2 - ym[0]]
            q["persistence_acc"] = [corr(p0[b], o[b, k]) for k in range(NL)]
            if m == 11:
                k = 13  # leads 14-16 of a November start: December-February of the second winter
                w2 = q["second_winter"] = {"acc": corr(F[b].mean(1)[:, k], O[b, k]),
                                           "acc_5_95": boot_corr(F[b].mean(1)[:, k], O[b, k]),
                                           "rmse": float(np.sqrt(np.nanmean((F[b].mean(1)[:, k] - O[b, k]) ** 2))),
                                           "la_nina": q["events"]["la_nina"][k],
                                           "amplitude_ratio": float(F[b, :, k].std() / np.nanstd(O[b, k]))}
                warm = o[:, 0] >= 1.0
                w2["after_warm_starts"] = {str(y): {"start": round(float(o[i, 0]), 2), "p_la_nina":
                                                    round(float(LANINA(F[i, :, k]).mean()), 2),
                                                    "mean": round(float(F[i, :, k].mean()), 2),
                                                    "obs": round(float(O[i, k]), 2)}
                                           for i, y in enumerate(yr) if warm[i]}
            if m == 5:
                k = 5  # leads 6-8 of a May start: October-December
                q["strong_OND"] = {str(y): {"p_strong": round(float(STRONG(F[i, :, k]).mean()), 2),
                                            "p_el_nino": round(float(NINO(F[i, :, k]).mean()), 2),
                                            "mean": round(float(F[i, :, k].mean()), 2), "obs": round(float(O[i, k]), 2)}
                                   for i, y in enumerate(yr)}
            q["cases"] = {str(y): {"mean": np.round(em[i], 2).tolist(), "obs": np.round(o[i], 2).tolist()}
                          for i, y in enumerate(yr) if y in (1982, 1997, 2015, 2023)}
    if "May" in res and "Nov" in res:
        g = {"acc_May": res["May"]["nino34"]["acc_L4_9"] >= 0.65, "acc_Nov": res["Nov"]["nino34"]["acc_L4_9"] >= 0.65,
             "shock": max(abs(v) for v in res["shock"].values()) < 0.5,
             "spread_May": 0.7 <= res["May"]["nino34"]["spread_error_L3_12"] <= 1.3,
             "spread_Nov": 0.7 <= res["Nov"]["nino34"]["spread_error_L3_12"] <= 1.3}
        res["first_winter_usable"] = all(g.values())
        for v in ("nino34", "relative"):
            w = res["Nov"][v]["second_winter"]
            res[f"second_winter_usable_{v}"] = bool(res["first_winter_usable"] and w["acc_5_95"][0] > 0
                                                    and w["la_nina"]["bss"] > 0)
        res["gates"] = {k: bool(v) for k, v in g.items()}
    json.dump(res, open(f"{EVAL}/results/enso2026-hind-{variant}.json", "w"), indent=1)
    print("shock", res["shock"], "gates", res.get("gates"), {k: v for k, v in res.items() if "usable" in k})
    for n in ("May", "Nov"):
        for v in ("nino34", "relative", "gmt", "tpr"):
            q = res.get(n, {}).get(v)
            if q:
                print(n, v, "acc L4-9 %.2f" % q["acc_L4_9"], "by lead", np.round(q["acc"][::3], 2), "spread/err",
                      round(q.get("spread_error_L3_12", np.nan), 2), "late bias", np.round(q["late_bias"][::4], 2))
        w = res.get(n, {}).get("nino34", {})
        print(json.dumps(w.get("second_winter", w.get("strong_OND", {})))[:3500])


def fcst(variant):
    d = xr.open_dataset(f"{D}/scores/{variant}.nc").load()
    ym, ob = obs()
    res = {"variant": variant}
    for m, name in ((5, "May"), (11, "Nov")):
        hr = [r for r in d.run.values if len(r) == 6 and r.endswith(f"{m:02d}") and BASE[0] <= int(r[:4]) <= BASE[1]]
        fr = [r for r in d.run.values if r.startswith(f"2026{m:02d}-s")]
        if not fr:
            continue
        yr = np.array([int(r[:4]) for r in hr])
        out = {}
        for v in ("nino34", "trop", "gmt", "tpr"):
            x = ob[v]
            O = x[(yr * 12 + m - 1)[:, None] + np.arange(NL)[None] - ym[0]]
            ncl = normal(ym, x)[(m - 1 + np.arange(NL)) % 12]
            out[v] = d[v].sel(run=fr).values.reshape(-1, NL) - drift(d[v].sel(run=hr).values, O) - ncl
        out["relative"] = out["nino34"] - out["trop"]
        r = res[name] = {"members": int(out["nino34"].shape[0]),
                         "unique_paths": int(np.unique(np.round(out["nino34"], 5), axis=0).shape[0])}
        for v, x in out.items():
            r[v] = {"mean": np.round(x.mean(0), 3).tolist(),
                    "pct_5_25_50_75_95": np.round(np.percentile(x, [5, 25, 50, 75, 95], axis=0), 3).tolist()}
            if v in ("nino34", "relative"):
                s = seas(x)
                for e, t in (("la_nina", LANINA), ("el_nino", NINO), ("strong", STRONG)):
                    r[v][f"share_{e}"] = np.round(t(s).mean(0), 3).tolist()
                r[v]["members"] = np.round(x, 3).tolist()
        i = np.arange(NL) + 2026 * 12 + m - 1 - ym[0]
        for v in ("nino34", "trop"):
            a = ob[v] - normal(ym, ob[v])[ym % 12]
            r[f"obs_{v}"] = [None if j >= ym.size or not np.isfinite(a[j]) else round(float(a[j]), 2) for j in i]
    json.dump(res, open(f"{EVAL}/results/enso2026-fcst-{variant}.json", "w"), indent=1)
    for n in ("May", "Nov"):
        if n in res:
            q = res[n]
            print(n, q["members"], q["unique_paths"], "\n obs", q["obs_nino34"], "\n mean", q["nino34"]["mean"], "\n P(La Nina)",
                  q["nino34"]["share_la_nina"], "\n P(strong)", q["nino34"]["share_strong"], "\n rel mean",
                  q["relative"]["mean"], "\n rel P(La Nina)", q["relative"]["share_la_nina"])


def selftest():
    ym, ob = obs()
    a = ob["nino34"] - normal(ym, ob["nino34"])[ym % 12]
    at = lambda y, m: a[y * 12 + m - 1 - ym[0]]  # noqa: E731
    print("observed anomalies Dec 1997 %.2f, Dec 2015 %.2f, Dec 1988 %.2f, Nov 2026 %.2f" % tuple(
        at(*q) for q in ((1997, 12), (2015, 12), (1988, 12), (2026, 11))))
    # a synthetic model = observations + fixed drift + noise must give no bias, the right spread and high skill
    runs = [f"{y}{m:02d}" for y in range(1980, 2024) for m in (5, 11)]
    X = {}
    for v in ("nino34", "trop", "gmt", "tpr"):
        i = np.array([int(r[:4]) * 12 + int(r[4:]) - 1 for r in runs])[:, None] + np.arange(NL) - ym[0]
        o = np.where(np.isfinite(ob[v][i]), ob[v][i], np.nanmean(ob[v]))
        X[v] = (("run", "member", "lead"), o[:, None] + 0.1 * np.arange(NL) - 1 + 0.5 * RNG.normal(size=(len(runs), 10, NL))
                + 0.5 * RNG.normal(size=(len(runs), 1, NL)))
    d = xr.Dataset(X, coords={"run": runs})
    for m in (5, 11):
        yr, f, o = anomalies(d, "nino34", m, ym, ob["nino34"])
        b = yr <= 2018
        print(m, "bias %.3f (0)" % np.nanmean(f.mean(1) - o), "spread/error %.2f (1)" % np.median(
            [spread_error(f[b, :, k], o[b, k]) for k in range(NL)]), "acc %.2f" % corr(f[b].mean(1)[:, 8], o[b, 8]))
    o = RNG.random((4000, 1)) < 0.3  # fair Brier: no skill gives 0 whatever the ensemble size
    yr = np.arange(4000) * 5
    ens = np.where(RNG.random((4000, 10)) < 0.3, -1.0, 1.0)
    print("no-skill fair Brier skill %.3f (0)" % brier_block(ens, np.where(o[:, 0], -1.0, 1.0), yr, LANINA)["bss"])


def e3sm_clim():
    """E3SM 0101 monthly Niño3.4 (five-day ocean records), mean of 1980-2018, May and November."""
    rd = "/pscratch/sd/m/mahf708/e3sm-members/v3.LR.historical_0101.aigo/run"
    import netCDF4
    out = {}
    for m in (5, 11):
        v = []
        for y in range(BASE[0], BASE[1] + 1):
            with netCDF4.Dataset(f"{rd}/v3.LR.historical_0101.aigo.mpaso.hist.am.fmeDerivedFields5D.{y}-{m:02d}"
                                 ".remapped.nc") as d:
                la, lo = np.asarray(d["lat"][:]), np.asarray(d["lon"][:])
                x = np.ma.filled(d["sst"][:].astype(float), np.nan).mean(0) + 273.15
            w = np.cos(np.deg2rad(la))[:, None] * ((np.abs(la) <= 5)[:, None] & ((lo >= 190) & (lo <= 240))[None])
            g = np.isfinite(x) & (w > 0)
            v.append((np.where(g, x, 0) * w).sum() / (w * g).sum())
        out[m] = np.mean(v)
    os.makedirs(f"{D}/scores", exist_ok=True)
    xr.Dataset({"nino34": ("month", list(out.values()))}, coords={"month": list(out)}).to_netcdf(
        f"{D}/scores/e3sm0101-nino34.nc")
    print("E3SM 0101 Niño3.4, 1980-2018:", {k: round(v - 273.15, 2) for k, v in out.items()})


if __name__ == "__main__":
    f = {"extract": extract, "hind": hind, "fcst": fcst, "selftest": selftest, "e3sm_clim": e3sm_clim}[sys.argv[1]]
    f(*[int(x) if x.isdigit() else x for x in sys.argv[2:]])
