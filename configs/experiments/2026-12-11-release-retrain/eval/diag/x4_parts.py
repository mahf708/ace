#!/usr/bin/env python3
"""Why does the emulator warm so fast after abrupt 4xCO2? Global T2m and TOA anomalies split by surface and by
shortwave/longwave, rc3 coupled (4 members) | rc3 at fixed SST and ice (2 seeds) | E3SM. First N years (EXPLORATORY).

Parts are contributions to the global mean (they add up to it): land (LANDFRAC-weighted), low sea (ocean, |lat| < 50),
north sea and south sea (ocean poleward of 50). Anomaly = run - linear fit of its control over the same years, parts
first (E3SM: run - 70-year mean of its control; fixed SST: run - control, years 2-10). TOA terms are positive into the atmosphere.
  python -I eval/diag/x4_parts.py [N]
"""
import glob, json, os, sys
from concurrent.futures import ProcessPoolExecutor

import netCDF4
import numpy as np
import xarray as xr

EV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, EV)
import suite_cpl as S  # noqa: E402
from co2 import LF_FILE as LF_EMU  # noqa: E402

R, SUB = f"{EV}/runs", "post/atm/180x360_aave/ts/monthly/10yr"
X4 = f"{EV}/ref/e3sm-co2/x4-atm/{SUB}"
AIGO = "/global/cfs/cdirs/e3smdata/simulations/v3.LR.piControl.aigo/run/v3.LR.piControl.aigo"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 35
DAYS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], float)
CTL = {5: "pi-rc3-m5", 6: "pi-rc3-m6", 7: "suite-ctl-rc3-m7", 8: "suite-ctl-rc3-m8"}
PARTS = ("land", "low sea", "north sea", "south sea")


def weights(f):
    with netCDF4.Dataset(f) as d:
        lf, lat = np.clip(np.ma.filled(d["LANDFRAC"][0], 0).astype(float), 0, 1), np.asarray(d["lat"][:], float)
    a = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, 360))
    a, la = a / a.sum(), lat[:, None] * np.ones((1, 360))
    sea = a * (1 - lf)
    return lat, np.stack([a * lf, sea * (abs(la) < 50), sea * (la >= 50), sea * (la <= -50)])


def emu(run):
    """Annual parts of a run; pieces segment_a, segment_b are cut at 1 January and joined."""
    run = f"{R}/{run}"
    seg = [f"{run}/segment_{q}" for q in ("ab" if N > 35 else "a")] if os.path.isdir(f"{run}/segment_a") else [run]
    lat, W = weights(LF_EMU)
    out = {}
    for s in seg:
        atm = f"{s}/atmosphere" if os.path.isdir(f"{s}/atmosphere") else s
        with xr.open_dataset(f"{atm}/monthly_mean_predictions.nc", decode_times=False) as d:
            assert np.allclose(d["lat"].values, lat, atol=1e-3)
            c, yr = d["counts"].values[0].astype(float), 1970 + d["valid_time"].values[0] // 365
            ys = [y for y in np.unique(yr) if c[yr == y].sum() > 1400]
            avg = lambda z: np.array([(z[yr == y] * c[yr == y, None]).sum(0) / c[yr == y].sum() for y in ys])  # noqa: B023,E731
            for k, v, sg in (("t2m", "Tat2m", 1), ("sw", "FSUTOA", -1), ("lw", "FLUT", -1)):
                out.setdefault(k, []).append(sg * avg(np.einsum("tij,pij->tp", d[v].isel(sample=0).values.astype(float), W)))
        if os.path.isdir(f"{s}/ocean"):
            with xr.open_dataset(f"{s}/ocean/monthly_mean_predictions.nc", decode_times=False) as d:
                i = np.nan_to_num(d["ocean_sea_ice_fraction"].isel(sample=0).values.astype(float))
                out.setdefault("ice", []).append(avg(np.einsum("tij,pij->tp", i, W)))
    return {k: np.concatenate(v)[:N] for k, v in out.items()}


def base_map(v):
    """E3SM piControl time mean on the emulator grid: target of the 70-yr control run; SOLIN from one year of eam.h0."""
    if v == "SOLIN":
        fs = sorted(glob.glob(f"{AIGO}.eam.h0.0500-*.nc"))
        assert len(fs) == 12, len(fs)
        x = []
        for f in fs:
            with netCDF4.Dataset(f) as d:
                x.append(np.asarray(d["SOLIN"][:], float).mean(0))
        return np.tensordot(DAYS, np.array(x), 1) / 365
    with xr.open_dataset(f"{R}/pi-rc3-m5/atmosphere/monthly_mean_target.nc", decode_times=False) as d:
        c = d["counts"].values[0].astype(float)
        return np.tensordot(c[:840], d[v].isel(sample=0).values[:840].astype(float), 1) / c[:840].sum()


def e3_ice(_):
    """E3SM sea-ice area in year N of abrupt-4xCO2, % of the 70-yr control mean: north, south."""
    f = [g for g in sorted(glob.glob(f"{X4}/ICEFRAC_*.nc")) if int(os.path.basename(g)[8:12]) <= N <= int(os.path.basename(g)[15:19])]
    assert len(f) == 1, f
    with netCDF4.Dataset(f[0]) as d:
        i = 12 * (N - int(os.path.basename(f[0])[8:12]))
        x, lat = np.tensordot(DAYS, np.ma.filled(d["ICEFRAC"][i:i + 12], 0).astype(float), 1) / 365, np.asarray(d["lat"][:], float)
    a = np.cos(np.deg2rad(lat))[:, None] / (np.cos(np.deg2rad(lat)).sum() * 360)
    new = np.array([(x * a)[lat > 0].sum(), (x * a)[lat < 0].sum()])
    le, W = weights(LF_EMU)
    with xr.open_dataset(f"{R}/pi-rc3-m5/ocean/monthly_mean_target.nc", decode_times=False) as d:
        c = d["counts"].values[0].astype(float)[:840]
        y = np.tensordot(c, np.nan_to_num(d["ocean_sea_ice_fraction"].isel(sample=0).values[:840].astype(float)), 1) / c.sum()
    y = y * W[1:].sum(0)
    return (100 * new / np.array([y[le > 0].sum(), y[le < 0].sum()])).tolist()


def e3_raw():
    """First N years of E3SM abrupt-4xCO2, annual maps."""
    out = {}
    for v in ("TREFHT", "FSNTOA", "FLUT"):
        x = []
        for f in sorted(glob.glob(f"{X4}/{v}_*.nc")):
            a, b = (int(q[:4]) for q in os.path.basename(f)[len(v) + 1:-3].split("_"))
            if a > N:
                continue
            with netCDF4.Dataset(f) as nc:
                z = np.ma.filled(nc[v][:], np.nan).astype(float)
            z = z.reshape(-1, 12, *z.shape[1:])
            x += [np.tensordot(DAYS, q, 1) / 365 for y, q in zip(range(a, b + 1), z) if y <= N]
        assert len(x) == N, (v, len(x))
        out[v] = np.array(x)
    return out


def e3_anom(raw, base):
    lat, W = weights(sorted(glob.glob(f"{X4}/LANDFRAC_*.nc"))[0])
    le = weights(LF_EMU)[0]
    g = {k: np.stack([np.interp(lat, le, v[:, j]) for j in range(360)], 1) for k, v in base.items()}
    an = {"t2m": raw["TREFHT"] - g["Tat2m"], "sw": raw["FSNTOA"] - (g["SOLIN"] - g["FSUTOA"]), "lw": g["FLUT"] - raw["FLUT"]}
    return {k: np.einsum("tij,pij->tp", v, W) for k, v in an.items()}


def detr(e, c):
    n = min(len(e), len(c))
    t = np.arange(n)
    p = np.polyfit(t, c[:n], 1)
    return e[:n] - (t[:, None] * p[0] + p[1])


def main():
    jobs = [(emu, (f"suite-x4-rc3-m{m}",)) for m in CTL] + [(emu, (c,)) for c in CTL.values()]
    jobs += [(emu, (f"co2-erf-arc3-{k}-s{s}",)) for k in ("x4", "x1") for s in (1, 2)]
    BV = ("Tat2m", "FSUTOA", "FLUT", "SOLIN")
    jobs += [(base_map, (v,)) for v in BV] + [(e3_raw, ()), (e3_ice, (0,))]
    with ProcessPoolExecutor(len(jobs)) as ex:
        r = [f.result() for f in [ex.submit(f, *a) for f, a in jobs]]
    cpl = {k: np.mean([detr(r[i][k], r[4 + i][k]) for i in range(4)], 0) for k in r[0]}
    fix = {k: np.mean([(r[8 + i][k][1:10] - r[10 + i][k][1:10]).mean(0) for i in (0, 1)], 0) for k in r[8]}
    ref = e3_anom(r[16], dict(zip(BV, r[12:16])))
    g = S.e3sm()["x4"]  # known answer: global series used for the published fits
    print("E3SM parts summed minus global series, mean over years: T2m %+.2f K, net TOA %+.2f W/m2" % (
        (ref["t2m"].sum(1) - g["t2m"][:N]).mean(), ((ref["sw"] + ref["lw"]).sum(1) - g["ntoa"][:N]).mean()))
    ice0 = np.mean([r[4 + i]["ice"][:N] for i in range(4)], (0, 1))
    res = {"parts": PARTS, "coupled": {k: v.tolist() for k, v in cpl.items()}, "fixed_sst": {k: v.tolist() for k, v in fix.items()},
           "e3sm": {k: v.tolist() for k, v in ref.items()}, "ice_control": ice0.tolist(), "ice_e3sm_percent": r[17]}
    with open(f"{EV}/results/x4-parts.json", "w") as fh:
        json.dump(res, fh, indent=1)
    fmt = lambda q: " ".join(f"{z:+7.2f}" for z in [q.sum(), *q])  # noqa: E731
    print(f"{'':28s}  global    " + "  ".join(PARTS))
    for k in ("t2m", "sw", "lw"):
        print(f"{k:5s}{'rc3 fixed SST':23s}", fmt(fix[k]))
        for a, b in ((0, 1), (1, 2), (2, 5), (5, 10), (10, 20), (20, 35), (N - 20, N)):
            print(f"{k:5s}{f'rc3 years {a+1}-{b}':23s}", fmt(cpl[k][a:b].mean(0)))
            print(f"{k:5s}{f'E3SM years {a+1}-{b}':23s}", fmt(ref[k][a:b].mean(0)))
    print(f"E3SM sea ice left in year {N}, % of control, north and south: {r[17][0]:.0f} {r[17][1]:.0f}")
    print("rc3 sea ice left, % of control, north and south:")
    for y in (1, 2, 3, 5, 10, 20, 35, N):
        print(y, np.round(100 * (1 + cpl["ice"][y - 1] / ice0)[2:], 0))


if __name__ == "__main__":
    main()
