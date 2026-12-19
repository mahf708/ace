#!/usr/bin/env python3
"""ENSO process relationships and teleconnections in the six rc3 preindustrial runs against the E3SMv3 piControl
(years 0500-0569, the target of pi-rc3-m5). Replaces the December no-ramp numbers (W3 summary, pi_telecon.tsv).

Reduction (cached): monthly box series from w3_common.py (a copy of the W3 module, same definitions), and monthly T2m
and precipitation maps.  Windows: independent 35-year windows, 0500-0534 and 0535-0569 for E3SM; m1-m4 give one window
each (their first 35 years), m5-m6 two each, so 8 emulator windows.  In each window the monthly climatology and the
linear trend are removed.
Process slopes (Planton et al. 2021 definitions as in w3_metrics.py): tauu(Nino4) on SST(Nino3); SST(Nino3) on
SSH(Nino3); SSH(Nino3) on tauu(Nino4); net surface heat flux and its parts on SST(Nino3); WWV lead correlation with
Nino3.4; recharge-oscillator fit (logm of the lag-1 matrix).  Pooled over windows; 95% intervals of the rc3/E3SM ratio
from resampling runs and five-year blocks (rc3) and five-year blocks (E3SM).
Teleconnections: regression of monthly T2m (land 60S-75N) and precipitation (30S-30N) anomalies on the five-month
trailing-mean Nino3.4 (surface temperature).  r and RMSE of pooled rc3 against pooled E3SM, and single-window
distances: E3SM against E3SM, rc3 against rc3 (different runs), rc3 against E3SM.  The old test used overlapping E3SM
blocks (0530-0569 against 0500-0559) as the sampling error, which is too small.
    python -I pi_enso_process.py [--reduce]
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import netCDF4 as nc
import numpy as np
from scipy.linalg import logm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import w3_common as C  # noqa: E402

N = os.path.abspath(f"{HERE}/../../..")
RUNS = f"{N}/eval/runs"
CA = f"{N}/eval/diag/cache/pi-enso"
OUT = f"{N}/eval/results/pi-enso-process-rc3.json"
LF = "/pscratch/sd/m/mahf708/e3sm-hist-inputs/landfrac5d/landfrac5d.1990.nc"
JOBS = [(f"pi-rc3-m{m}", "predictions") for m in range(1, 7)] + [("pi-rc3-m5", "target")]
NY = 35


def reduce(job):
    run, src = job
    a = nc.Dataset(f"{RUNS}/{run}/atmosphere/monthly_mean_{src}.nc")
    o = nc.Dataset(f"{RUNS}/{run}/ocean/monthly_mean_{src}.nc")
    res = {}
    ta, to = (nc.num2date(d["valid_time"][0, :], d["valid_time"].units, d["valid_time"].calendar) for d in (a, o))
    ya = [(t.year, t.month) for t in ta]
    assert ya == [(t.year, t.month) for t in to] and ya[0][1] == 1
    n = len(ya) // 12 * 12
    assert ya[n - 1][1] == 12 and all(ya[i + 1] == (ya[i][0] + ya[i][1] // 12, ya[i][1] % 12 + 1) for i in range(n - 1))
    lat, lon = (np.asarray(a[v][:], np.float64) for v in ("lat", "lon"))
    assert np.allclose(lat, o["lat"][:]) and np.allclose(lon, o["lon"][:])
    js = np.where(abs(lat) <= 15.5)[0]
    is_ = np.where((lon >= 99) & (lon <= 291))[0]
    J, I = slice(js[0], js[-1] + 1), slice(is_[0], is_[-1] + 1)
    g = C.Grid(lat[J], lon[I])

    def rd(d, v, sub=True):
        x = d[v][0, :n, J, I] if sub else d[v][0, :n]
        return np.ma.filled(x.astype(np.float32), np.nan)
    F = {v: rd(a, v) for v in ("TAUX", "LHFLX", "SHFLX", "FSNS", "FLDS", "FLUS", "TS")}
    res.update(C.atm_reduce(g, -F["TAUX"], F["FSNS"], -F["LHFLX"], -F["SHFLX"], F["FLDS"] - F["FLUS"], F["TS"]))
    T = np.stack([rd(o, f"temperatureCoarsened_{k}") for k in range(C.NLEV)])
    res.update(C.ocean_reduce(g, rd(o, "sst"), rd(o, "ssh"), T))
    res["t2m"] = rd(a, "Tat2m", False)
    res["pr"] = rd(a, "surface_precipitation_rate", False) * 86400
    res.update(ym=np.array(ya[:n]), lat=lat, lon=lon)
    res = {k: v for k, v in res.items() if not k.startswith("hov")}
    np.savez(f"{CA}/{run}.{src}.npz", **res)
    return run, src, n, float(res["nino34"].std())


def anom(x):
    """(nt, ...) whole years -> climatology and linear trend removed."""
    s = x.shape
    x = np.asarray(x, np.float64).reshape(s[0] // 12, 12, -1)
    x = (x - x.mean(0)).reshape(s[0], -1)
    t = np.arange(s[0]) - (s[0] - 1) / 2
    return (x - np.outer(t, t @ x / (t @ t))).reshape(s)


KEYS = ["nino3", "nino34", "tauu4", "ssh3", "z20_3", "wwv", "thf3", "sw3", "lh3"]
SLOPES = {"tauu4_on_sst3": ("tauu4", "nino3", 1e3), "sst3_on_ssh3": ("nino3", "ssh3", 1e-2),
          "ssh3_on_tauu4": ("ssh3", "tauu4", 0.1), "sst3_on_z20": ("nino3", "z20_3", 10.),
          "heatflux_on_sst3": ("thf3", "nino3", 1.), "shortwave_on_sst3": ("sw3", "nino3", 1.),
          "latent_on_sst3": ("lh3", "nino3", 1.)}


def stats(ws):
    """ws = list of dicts of anomaly blocks (arrays of months)."""
    out = {}
    for k, (y, x, f) in SLOPES.items():
        out[k] = f * sum((b[y] * b[x]).sum() for b in ws) / sum((b[x] ** 2).sum() for b in ws)
    out["nino34_sd"] = np.sqrt(np.mean(np.concatenate([b["nino34"] for b in ws]) ** 2))
    sh = np.sqrt(np.mean(np.concatenate([b["wwv"] for b in ws]) ** 2))
    A = B = 0
    for b in ws:
        X = np.stack([b["nino3"], b["wwv"] / sh])
        A = A + X[:, 1:] @ X[:, :-1].T
        B = B + X[:, :-1] @ X[:, :-1].T
    L = np.real(logm(A @ np.linalg.inv(B))) * 12
    ev = np.linalg.eigvals(L)
    w = abs(ev[0].imag)
    out.update(ro_sst_damping=-L[0, 0], ro_wwv_to_sst=L[0, 1], ro_sst_to_wwv=-L[1, 0], ro_wwv_damping=-L[1, 1],
               ro_growth=ev.real.max(), ro_period=2 * np.pi / w if w > 1e-6 else np.nan)
    return out


def blocks(w, n=60):
    return [{k: v[i:i + n] for k, v in w.items()} for i in range(0, len(w["nino3"]), n)]


def regmap(zs):
    """pooled regression maps over windows of (index, t2m, pr)."""
    den = sum((z[0] ** 2).sum() for z in zs)
    return [sum(np.tensordot(z[0], z[i], 1) for z in zs) / den for i in (1, 2)]


def main():
    os.makedirs(CA, exist_ok=True)
    if "--reduce" in sys.argv:
        with ProcessPoolExecutor(7) as ex:
            for r in ex.map(reduce, JOBS):
                print(*r, flush=True)
    rng = np.random.default_rng(1218)
    W, M = {"rc3": [], "e3sm": []}, {"rc3": [], "e3sm": []}
    for run, src in JOBS:
        z = np.load(f"{CA}/{run}.{src}.npz")
        lat, lon = z["lat"], z["lon"]
        D = {k: z[k] for k in KEYS + ["ts34", "t2m", "pr"]}
        grp = "rc3" if src == "predictions" else "e3sm"
        for i in range(len(z["ym"]) // (12 * NY)):
            s = slice(i * 12 * NY, (i + 1) * 12 * NY)
            W[grp].append((run, {k: anom(D[k][s]) for k in KEYS}))
            q = anom(D["ts34"][s])
            c = np.convolve(q, np.ones(5) / 5, "full")[:len(q)]
            M[grp].append((run, (c[4:], anom(D["t2m"][s])[4:], anom(D["pr"][s])[4:])))
    res = {"windows": {g: [r for r, _ in W[g]] for g in W}, "process": {}, "teleconnections": {}}
    P = {g: stats([w for _, w in W[g]]) for g in W}
    each = {g: [stats([w]) for _, w in W[g]] for g in W}
    runs = sorted({r for r, _ in W["rc3"]})
    byrun = {r: [b for q, w in W["rc3"] if q == r for b in blocks(w)] for r in runs}
    eb = [b for _, w in W["e3sm"] for b in blocks(w)]
    # block estimates of the lag-1 fit lose one month pair in 60, the same for both models
    boot = []
    for _ in range(2000):
        e = stats([eb[i] for i in rng.integers(0, len(eb), len(eb))])
        bs = []
        for r in rng.choice(runs, len(runs)):
            bs += [byrun[r][i] for i in rng.integers(0, len(byrun[r]), len(byrun[r]))]
        a = stats(bs)
        boot.append({k: (a[k], e[k], a[k] / e[k], a[k] - e[k]) for k in a})
    ci = lambda k, j: [float(x) for x in np.nanpercentile([b[k][j] for b in boot], [2.5, 97.5])]  # noqa: E731
    for k in P["rc3"]:
        res["process"][k] = dict(rc3=float(P["rc3"][k]), e3sm=float(P["e3sm"][k]), ratio=float(P["rc3"][k] / P["e3sm"][k]),
                                 ratio_ci95=ci(k, 2), difference_ci95=ci(k, 3), rc3_ci95=ci(k, 0), e3sm_ci95=ci(k, 1),
                                 rc3_windows=[float(x[k]) for x in each["rc3"]],
                                 e3sm_windows=[float(x[k]) for x in each["e3sm"]])
    lags = np.arange(0, 19)
    lc = {g: np.mean([[np.corrcoef(w["wwv"][:len(w["wwv"]) - k], w["nino34"][k:])[0, 1] for k in lags] for _, w in W[g]], 0)
          for g in W}
    res["wwv_leads_nino34"] = {g: dict(r_by_lead=lc[g].tolist(), peak_lead_months=int(lags[lc[g].argmax()]),
                                       peak_r=float(lc[g].max())) for g in W}
    # teleconnections
    with nc.Dataset(LF) as d:
        v = d["LANDFRAC"]
        lf = np.ma.filled(v[0] if v.ndim == 3 else v[:], 0)
    area = np.cos(np.deg2rad(lat))[:, None] * np.ones(len(lon))
    LAT = lat[:, None] * np.ones(len(lon))
    reg = {"t2m_land": (0, area * ((lf > .5) & (LAT > -60) & (LAT < 75))), "precip_tropics": (1, area * (abs(LAT) < 30))}
    maps = {g: [(r, regmap([z])) for r, z in M[g]] for g in M}
    pool = {g: regmap([z for _, z in M[g]]) for g in M}

    def cmp(a, b, w):
        w = w / w.sum()
        rm = np.sqrt((w * (a - b) ** 2).sum())
        x, y = a - (w * a).sum(), b - (w * b).sum()
        return float((w * x * y).sum() / np.sqrt((w * x * x).sum() * (w * y * y).sum())), float(rm)
    for k, (i, w) in reg.items():
        ee = [cmp(maps["e3sm"][0][1][i], maps["e3sm"][1][1][i], w)]
        aa = [cmp(p[i], q[i], w) for n1, (r1, p) in enumerate(maps["rc3"]) for r2, q in maps["rc3"][n1 + 1:] if r1 != r2]
        ae = [cmp(p[i], q[i], w) for _, p in maps["rc3"] for _, q in maps["e3sm"]]
        ms = lambda z: float(np.mean([x[1] ** 2 for x in z]))  # noqa: E731
        sys2 = ms(ae) - .5 * (ms(aa) + ms(ee))
        amp = float((w * pool["rc3"][i] * pool["e3sm"][i]).sum() / (w * pool["e3sm"][i] ** 2).sum())
        res["teleconnections"][k] = dict(
            pooled_r=cmp(pool["rc3"][i], pool["e3sm"][i], w)[0], pooled_rmse=cmp(pool["rc3"][i], pool["e3sm"][i], w)[1],
            projection_on_e3sm=amp,
            window_r=dict(e3sm_e3sm=ee[0][0], rc3_rc3=float(np.mean([x[0] for x in aa])), rc3_e3sm=float(np.mean([x[0] for x in ae]))),
            window_rmse=dict(e3sm_e3sm=ee[0][1], rc3_rc3=ms(aa) ** .5, rc3_e3sm=ms(ae) ** .5),
            rc3_e3sm_r_range=[min(x[0] for x in ae), max(x[0] for x in ae)],
            rmse_ratio_to_e3sm_sampling=ms(ae) ** .5 / ee[0][1],
            systematic_rmse=float(np.sqrt(max(sys2, 0))), e3sm_map_rms=float(np.sqrt((w * pool["e3sm"][i] ** 2).sum() / w.sum())))
    np.savez(f"{CA}/maps.npz", lat=lat, lon=lon, **{f"{g}_{v}": pool[g][i] for g in pool for i, v in enumerate(("t2m", "pr"))})
    json.dump(res, open(OUT, "w"), indent=1)
    for k, v in res["process"].items():
        print(f"{k:20s} rc3 {v['rc3']:8.3f} e3sm {v['e3sm']:8.3f} ratio {v['ratio']:.2f} [{v['ratio_ci95'][0]:.2f},{v['ratio_ci95'][1]:.2f}]"
              f"  diff ci [{v['difference_ci95'][0]:.3f},{v['difference_ci95'][1]:.3f}]  windows rc3 "
              f"{min(v['rc3_windows']):.3f}..{max(v['rc3_windows']):.3f} e3sm {np.round(v['e3sm_windows'], 3)}")
    print(json.dumps(res["wwv_leads_nino34"]))
    print(json.dumps(res["teleconnections"], indent=1))


if __name__ == "__main__":
    main()
