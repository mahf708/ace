#!/usr/bin/env python3
"""Seasonal forecasts of rc3 with part of the starting ocean taken from another year (EXPLORATORY; notes/RC3-SUITE.md).

    python -I eval/s2d/make_swap.py --ics                    (write the 2 x 78 ocean states and check them; CPU node)
    python -I eval/s2d/make_swap.py [--smoke]                (write the configs)

Arms, for every start of set A (1 May and 1 Nov, 1980-2018); everything not named stays the start's own:
  sub  temperature and salinity of layers 4-18 (below 50 m) from the partner start
  top  sst and temperature and salinity of layers 0-3 (0-50 m) from the partner start
Partner = same calendar month, 19 places later in the 39 years (cyclic, so 19 or 20 years away); its field is moved to the
start's own year with the linear trend over the 39 starts, cell by cell. Member i takes the partner's member i (i modulo the
partner's count; 2011-05 has 7). Sea ice, sea surface height, currents and the whole atmosphere are always the start's own.
Runs: 12 months, otherwise as eval/s2d/make_s2d.py rc3 (seed 101); the control is the existing set eval/s2d/skill/rc3.
"""
import argparse
import os
import shutil
import sys

import netCDF4
import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
import make_s2d as S  # noqa: E402

C = S.C
ICDIR = f"{C.EVAL}/ref/s2d-swap"
SHIFT = 19
TS = ("temperatureCoarsened", "salinityCoarsened")
ARMS = {"sub": [f"{v}_{k}" for v in TS for k in range(4, 19)], "top": ["sst"] + [f"{v}_{k}" for v in TS for k in range(4)]}


def src(ym):
    return S.remap(f"{S.ic_dir('A', ym)}/ocean_ic.nc")


def partner(sts, ym, shift=SHIFT):
    same = [s for s in sts if s[4:] == ym[4:]]
    return same[(same.index(ym) + shift) % len(same)]


def moved(x, yr, i, j, slope):
    """Partner j's members on start i's year; x = list of (member, lat, lon)."""
    n = x[i].shape[0]
    return x[j][np.arange(n) % x[j].shape[0]] + slope * (yr[i] - yr[j])


def ics():
    sts = S.starts("A")
    assert len(sts) == 78
    for arm in ARMS:
        for ym in sts:
            os.makedirs(f"{ICDIR}/{arm}/{ym}", exist_ok=True)
            shutil.copyfile(src(ym), f"{ICDIR}/{arm}/{ym}/ocean_ic.nc.tmp")
    for mon in ("05", "11"):
        same = [s for s in sts if s.endswith(mon)]
        assert len(same) == 39 and [int(s[:4]) for s in same] == list(range(1980, 2019))
        yr = np.array([int(s[:4]) for s in same], float)
        pj = [same.index(partner(sts, s)) for s in same]
        assert sorted(pj) == list(range(39)) and all(abs(yr[i] - yr[j]) in (19, 20) for i, j in enumerate(pj))
        keep = {}
        for arm, names in ARMS.items():
            for v in names:
                x = []
                for s in same:
                    with netCDF4.Dataset(src(s)) as d:
                        x.append(np.ma.filled(d[v][:], np.nan).astype(np.float64))
                wet = np.isfinite(x[0][0])
                if not all((np.isfinite(q) == wet).all() for q in x):
                    raise SystemExit(f"{v} {mon}: the starts have different ocean masks")
                em = np.array([q.mean(0) for q in x])
                t = yr - yr.mean()
                slope = (t[:, None, None] * em).sum(0) / (t ** 2).sum()
                assert np.array_equal(moved(x, yr, 3, 3, slope), x[3], equal_nan=True)  # own state stays itself
                for i, s in enumerate(same):
                    q = moved(x, yr, i, pj[i], slope)
                    if v.startswith("salinity"):
                        q = np.where(q < 0, 0, q)
                    with netCDF4.Dataset(f"{ICDIR}/{arm}/{s}/ocean_ic.nc.tmp", "r+") as d:
                        fill = getattr(d[v], "_FillValue", None)
                        d[v][:] = np.ma.masked_invalid(q) if fill is not None else q
                if v in ("temperatureCoarsened_3", "temperatureCoarsened_4"):
                    keep[v] = (np.array([q[0] for q in x]), np.array([moved(x, yr, i, pj[i], slope)[0] for i in range(39)]))
                print(mon, arm, v, f"mean |change| {np.nanmean(np.abs(np.array([em[j] for j in pj]) - em)):.3f}", flush=True)
        a, b = keep["temperatureCoarsened_3"], keep["temperatureCoarsened_4"]
        own, sub, top = a[0] - b[0], a[0] - b[1], a[1] - b[0]
        for n, q in (("own", own), ("sub", sub), ("top", top)):
            print(f"{mon} {n}: layer 4 warmer than layer 3 by over 1 K in {100 * np.nanmean(np.where(np.isfinite(q), q < -1, np.nan)):.2f} % of ocean cells")
    for arm, names in ARMS.items():
        for ym in sts:
            p = f"{ICDIR}/{arm}/{ym}/ocean_ic.nc"
            with netCDF4.Dataset(p + ".tmp") as d, netCDF4.Dataset(src(ym)) as o:
                assert set(d.variables) == set(o.variables)
                for v in o.variables:
                    e = np.array_equal(np.ma.filled(d[v][:].astype(float), np.nan), np.ma.filled(o[v][:].astype(float), np.nan), equal_nan=True)
                    if e == (v in names):
                        raise SystemExit(f"{arm} {ym} {v}: {'unchanged but should be swapped' if e else 'changed but should be its own'}")
            os.replace(p + ".tmp", p)
    print("ICS OK: 156 files; only the named variables differ from the start's own state")


def configs(a):
    system = C.parse_system("rc3")
    sts = S.starts("A")
    n = 3 if a.smoke else 74  # 12 complete months
    base = f"{C.EVAL}/smoke/swap" if a.smoke else HERE
    for arm in ARMS:
        for ym in (["199711"] if a.smoke else sts):
            c = S.s2d_config(system, "A", ym, n)
            c["initial_condition"]["ocean"]["path"] = f"{ICDIR}/{arm}/{ym}/ocean_ic.nc"
            C.write_config(ym, c, f"s2d/make_swap.py: rc3 forecast, {arm} ocean from start {partner(sts, ym)}",
                           configs_dir=f"{base}/configs/swap-{arm}-rc3", runs_dir=f"{base}/runs/swap-{arm}-rc3")
    print("configs written under", base)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ics", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    ics() if args.ics else configs(args)
