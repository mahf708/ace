#!/usr/bin/env python3
"""Historical counterpart of pi_enso_process.py: rc3 roll-rc3-m1..m8 against E3SMv3, 1979-2014 (repeat 1951-2014).

Process slopes: E3SM = members with ocean output through 2014 in the W3 cache (0051, 0101, 0151, 0201, 0301; 0251 ends
in 2011), reduced by w3_collect_e3sm.py from the native 5-day files with the same definitions; 0101 is also reduced
here from its emulator-grid target; ratio_same_grid divides the ratio by the 0101 emulator-grid / native-grid factor.
95% intervals: members resampled in both models.
Teleconnections: DJF and JJA regression of TS and precipitation (2-degree maps) on the seasonal Nino3.4 SST, climatology and
trend removed, rc3 (8) against the 25-member large ensemble (W3 cache); land 60S-75N, tropics 30S-30N.  Reported:
projection of the rc3 mean map on the E3SM mean map (1 = same amplitude), pattern correlation, and where single rc3
members fall among E3SM members, each scored against the mean of the other E3SM members.  LE 0201 has no precipitation before 1996 and is left
out for precipitation.  (LE 0101 is a separate simulation from the coupled-training member 0101.)
    python -I hist_enso_process.py [--reduce]
"""
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import netCDF4 as nc
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pi_enso_process as P  # noqa: E402
import w3_common as C  # noqa: E402

CA = f"{P.N}/eval/diag/cache/hist-enso"
W3 = "/global/cfs/cdirs/m5451/mahf708/hist-v2026.10/runs/deep/w3-mechanism/cache/e3sm"
OUT = f"{P.N}/eval/results/hist-enso-process-rc3.json"
JOBS = [(f"roll-rc3-m{m}", "predictions") for m in range(1, 9)] + [("roll-rc3-m1", "target")]
Y0, Y1 = 1949, 2014


def reduce(job):
    run, src = job
    a = nc.Dataset(f"{P.RUNS}/{run}/atmosphere/monthly_mean_{src}.nc")
    o = nc.Dataset(f"{P.RUNS}/{run}/ocean/monthly_mean_{src}.nc")
    ya, yo = ([(t.year, t.month) for t in nc.num2date(d["valid_time"][0, :], d["valid_time"].units, d["valid_time"].calendar)]
              for d in (a, o))
    i0, i1 = ya.index((Y0, 1)), ya.index((Y1, 12)) + 1
    assert ya == yo and i1 - i0 == 12 * (Y1 - Y0 + 1)
    lat, lon = (np.asarray(a[v][:], np.float64) for v in ("lat", "lon"))
    js, is_ = np.where(abs(lat) <= 15.5)[0], np.where((lon >= 99) & (lon <= 291))[0]
    J, I = slice(js[0], js[-1] + 1), slice(is_[0], is_[-1] + 1)
    g, gf = C.Grid(lat[J], lon[I]), C.Grid(lat, lon)

    def rd(d, v, sub=True):
        x = d[v][0, i0:i1, J, I] if sub else d[v][0, i0:i1]
        return np.ma.filled(x.astype(np.float32), np.nan)
    F = {v: rd(a, v) for v in ("TAUX", "LHFLX", "SHFLX", "FSNS", "FLDS", "FLUS", "TS")}
    res = C.atm_reduce(g, -F["TAUX"], F["FSNS"], -F["LHFLX"], -F["SHFLX"], F["FLDS"] - F["FLUS"], F["TS"])
    T = np.stack([rd(o, f"temperatureCoarsened_{k}") for k in range(C.NLEV)])
    res.update(C.ocean_reduce(g, rd(o, "sst"), rd(o, "ssh"), T))
    res = {k: v for k, v in res.items() if not k.startswith("hov")}
    res["ym"] = np.array(ya[i0:i1])
    ys = np.arange(Y0 + 1, Y1 + 1)
    for v, name, f in (("ts", "TS", 1), ("pr", "surface_precipitation_rate", 86400)):
        m = gf.map2(rd(a, name, False) * f)
        for s, off in (("djf", -1), ("jja", 5)):
            res[f"{v}_{s}"] = np.stack([m[12 * (y - Y0) + off:12 * (y - Y0) + off + 3].mean(0) for y in ys]).astype(np.float32)
    res["years_season"] = ys
    np.savez(f"{CA}/{run}.{src}.npz", **res)
    return run, src, float(res["nino34"].std())


def window(z, y0, y1):
    ym = z["ym"]
    s = (ym[:, 0] >= y0) & (ym[:, 0] <= y1)
    if s.sum() != 12 * (y1 - y0 + 1):
        return None
    return {k: P.anom(np.asarray(z[k], np.float64)[s]) for k in P.KEYS}


def tele(z, y0, y1, s):
    ys = z["years_season"]
    sel = (ys >= y0) & (ys <= y1)
    idx = {tuple(k): i for i, k in enumerate(z["ym"])}
    off = [(-1, 12), (0, 1), (0, 2)] if s == "djf" else [(0, 6), (0, 7), (0, 8)]
    n = np.array([np.mean([z["nino34"][idx[(y + a, m)]] for a, m in off]) for y in ys[sel]], np.float64)
    assert sel.sum() == y1 - y0 + 1
    t = np.arange(len(n)) - (len(n) - 1) / 2

    def det(x):
        x = x - x.mean(0)
        return x - np.multiply.outer(t, np.tensordot(t, x, 1) / (t @ t))
    na = det(n)
    return {v: np.tensordot(na, det(np.asarray(z[f"{v}_{s}"], np.float64)[sel]), 1) / (na @ na) for v in ("ts", "pr")}


def main():
    os.makedirs(CA, exist_ok=True)
    if "--reduce" in sys.argv:
        with ProcessPoolExecutor(5) as ex:
            for r in ex.map(reduce, JOBS):
                print(*r, flush=True)
    rng = np.random.default_rng(1218)
    load = lambda p: dict(np.load(p))  # noqa: E731
    R = [load(f"{CA}/roll-rc3-m{m}.predictions.npz") for m in range(1, 9)]
    T = load(f"{CA}/roll-rc3-m1.target.npz")
    E = {os.path.basename(p)[5:9]: load(p) for p in sorted(glob.glob(f"{W3}/aigo-*.npz"))}
    LE = {os.path.basename(p)[3:7]: load(p) for p in sorted(glob.glob(f"{W3}/le-*.npz"))}
    with nc.Dataset(P.LF) as d:
        v = d["LANDFRAC"]
        lf = np.ma.filled(v[0] if v.ndim == 3 else v[:], 0)
        g = C.Grid(d["lat"][:], d["lon"][:])
    land = g.map2(lf[None].astype(float))[0]
    LAT = np.arange(-89, 90, 2.)[:, None] * np.ones(180)
    area = np.cos(np.deg2rad(LAT))
    W = {"ts": area * ((land > .5) & (LAT > -60) & (LAT < 75)), "pr": area * (abs(LAT) < 30)}
    res = {}
    for y0, y1 in ((1979, 2014), (1951, 2014)):
        r = res[f"{y0}-{y1}"] = {"process": {}, "teleconnections": {}}
        a = [window(z, y0, y1) for z in R]
        e = {k: window(z, y0, y1) for k, z in E.items()}
        e = {k: w for k, w in e.items() if w is not None}
        r["e3sm_members"] = sorted(e)
        ev = list(e.values())
        pa, pe = P.stats(a), P.stats(ev)
        one_a, one_e = [P.stats([w]) for w in a], {k: P.stats([w]) for k, w in e.items()}
        chk = P.stats([window(T, y0, y1)])
        boot = []
        for _ in range(2000):
            x = P.stats([a[i] for i in rng.integers(0, len(a), len(a))])
            y = P.stats([ev[i] for i in rng.integers(0, len(ev), len(ev))])
            boot.append({k: x[k] / y[k] for k in x})
        print(f"\n== {y0}-{y1} E3SM {sorted(e)}")
        for k in pa:
            ci = np.nanpercentile([b[k] for b in boot], [2.5, 97.5]).tolist()
            r["process"][k] = dict(rc3=float(pa[k]), e3sm=float(pe[k]), ratio=float(pa[k] / pe[k]), ratio_ci95=ci,
                                   ratio_same_grid=float(pa[k] / pe[k] / (chk[k] / one_e['0101'][k])),
                                   rc3_members=[float(m[k]) for m in one_a], e3sm_members={q: float(m[k]) for q, m in one_e.items()},
                                   check_0101_emulator_grid=float(chk[k]))
            print(f"{k:20s} rc3 {pa[k]:8.3f} e3sm {pe[k]:8.3f} ratio {pa[k] / pe[k]:.2f} [{ci[0]:.2f},{ci[1]:.2f}]  rc3 "
                  f"{min(m[k] for m in one_a):.3f}..{max(m[k] for m in one_a):.3f} e3sm {[round(float(m[k]), 3) for m in one_e.values()]}"
                  f" same-grid ratio {r['process'][k]['ratio_same_grid']:.2f}")
        for s in ("djf", "jja"):
            ma = [tele(z, y0, y1, s) for z in R]
            me = {k: tele(z, y0, y1, s) for k, z in LE.items()}
            for v, w0 in W.items():
                A, B = np.stack([m[v] for m in ma]), np.stack([m[v] for m in me.values() if np.isfinite(m[v]).any()])
                w = np.where(np.isfinite(A).all(0) & np.isfinite(B).all(0), w0, 0)
                w = w / w.sum()
                A, B = np.nan_to_num(A), np.nan_to_num(B)

                def sc(x, y):
                    x0, y0_ = x - (w * x).sum(), y - (w * y).sum()
                    return (float((w * x * y).sum() / (w * y * y).sum()),
                            float((w * x0 * y0_).sum() / np.sqrt((w * x0 * x0).sum() * (w * y0_ * y0_).sum())),
                            float(np.sqrt((w * (x - y) ** 2).sum())))
                n = len(B)
                loo = np.array([sc(B[i], (B.sum(0) - B[i]) / (n - 1)) for i in range(n)])
                mem = np.array([sc(x, B.mean(0)) for x in A])
                bt = np.array([sc(A[rng.integers(0, 8, 8)].mean(0), B[rng.integers(0, n, n)].mean(0)) for _ in range(1000)])
                # finite-ensemble correction of the squared error between the two mean maps
                sys2 = (w * (A.mean(0) - B.mean(0)) ** 2).sum() - (w * (A.var(0, ddof=1) / 8 + B.var(0, ddof=1) / n)).sum()
                m = sc(A.mean(0), B.mean(0))
                r["teleconnections"][f"{v}_{s}"] = dict(
                    projection=m[0], projection_ci95=np.percentile(bt[:, 0], [2.5, 97.5]).tolist(), mean_map_r=m[1], mean_map_rmse=m[2],
                    systematic_rmse=float(np.sqrt(max(sys2, 0))), e3sm_map_rms=float(np.sqrt((w * B.mean(0) ** 2).sum())),
                    rc3_member_projection=mem[:, 0].tolist(), e3sm_member_projection=loo[:, 0].tolist(),
                    rc3_member_r=mem[:, 1].tolist(), e3sm_member_r=loo[:, 1].tolist(),
                    rc3_member_rmse=mem[:, 2].tolist(), e3sm_member_rmse=loo[:, 2].tolist(), n_e3sm=n)
                print(f"{v}_{s}: projection {m[0]:.2f} {np.percentile(bt[:, 0], [2.5, 97.5]).round(2)} mean-map r {m[1]:.3f} "
                      f"sys rmse {np.sqrt(max(sys2, 0)):.3f} map rms {np.sqrt((w * B.mean(0) ** 2).sum()):.3f} | member r rc3 {np.mean(mem[:, 1]):.2f} "
                      f"e3sm {np.mean(loo[:, 1]):.2f} | member proj rc3 {mem[:, 0].min():.2f}..{mem[:, 0].max():.2f} e3sm "
                      f"{np.percentile(loo[:, 0], [5, 95]).round(2)} n {n}")
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
