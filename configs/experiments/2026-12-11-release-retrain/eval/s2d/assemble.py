"""Assemble emulator S2D hindcasts into the format of the E3SM baseline's hindcast_e3sm.nc, so that
eval/s2d/compute_skill.py scores them exactly as it scores E3SM. Port (12-12) of O/scripts/s2d_hc/assemble.py; the
definitions below are unchanged. Port changes: a start is finished when <run>/DONE (eval/node-eval.sh) or the old
<base>/done/<ym> exists; output to <out>/hindcast_emu.nc (eval/s2d/score_s2d.py passes eval/s2d/skill/<set>);
--partial keeps unfinished/missing starts and leads beyond a run's end as NaN (smoke tests), with only months whose
monthly mean is complete (counts) used.

    python -I eval/s2d/assemble.py eval/s2d/runs/<set> --out eval/s2d/skill/<set> [--nproc 32] [--partial]

Definitions (E3SM's in scripts/s2d_skill/extract_hindcast.py, emulator equivalents here):
  lead 1..24   monthly means of the coupled run's monthly_mean_predictions.nc time 0..23 (lead 1 = start month; the
               last entry, one 6-h sample of month 25, is dropped). Lead 1 lacks the initial instant (123 of 124 samples).
  nino34       ocean `sst` (K), 5S-5N 190-240E, cos(lat) weights over ocean (non-NaN) cells of the 1-degree grid.
               E3SM: TS on pg2 with area*OCNFRAC weights.
  tas_em/pr_em/ts_em   ensemble means of Tat2m, surface_precipitation_rate (kg m-2 s-1 -> mm/day), TS, regridded
               conservatively (sin-lat x lon overlaps) from the emulator's 180x360 grid to the 2-degree grid of common.py.
  gmt, lmt, tpr        common.indices_from_2deg on each member's 2-degree Tat2m / precipitation, with E3SM's landfrac2
               (the same weights as the E3SM baseline). psl_em is NaN (the emulator has PS, not PSL).
Members: samples 0..n-1 of each run (201105 has 7: E3SM members 0, 4-9), padded with NaN to 10.
"""
import argparse
import glob
import os
import sys
from multiprocessing import Pool

import numpy as np
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import skillcommon as C  # noqa: E402

NLEAD, NMEM = 24, 10
BASE_E3SM = f"{C.DATA}/hindcast_e3sm.nc"


def _edges(c):
    e = np.empty(c.size + 1)
    e[1:-1] = 0.5 * (c[1:] + c[:-1])
    e[0], e[-1] = (-90.0, 90.0) if c[0] < c[-1] else (90.0, -90.0)
    return e


def _overlap(src_edges, dst_edges, sin=False):
    f = np.sin if sin else (lambda x: x)
    s0, s1 = np.minimum(src_edges[:-1], src_edges[1:]), np.maximum(src_edges[:-1], src_edges[1:])
    W = np.zeros((dst_edges.size - 1, s0.size))
    for i in range(dst_edges.size - 1):
        lo = np.maximum(s0, dst_edges[i])
        hi = np.minimum(s1, dst_edges[i + 1])
        W[i] = np.where(hi > lo, f(np.deg2rad(hi)) - f(np.deg2rad(lo)) if sin else hi - lo, 0.0)
    return W


def _regrid(x, Wlat, Wlon):
    """x (..., nlat, nlon) -> (..., NLAT2, NLON2), NaN-aware area-weighted mean."""
    m = np.isfinite(x)
    num = Wlat @ np.where(m, x, 0.0) @ Wlon.T
    den = Wlat @ m.astype(np.float64) @ Wlon.T
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def done(base, ym):
    return os.path.exists(f"{base}/{ym}/DONE") or os.path.exists(f"{base}/done/{ym}")


def complete_leads(ds, nmax=NLEAD) -> int:
    """Leads whose monthly mean is complete: every entry but the last one written (a run's last entry is the partial
    month it ends in; for a full 146-step run that is the one 6-h sample of month 25)."""
    return min(nmax, ds.sizes["time"] - 1)


def _padlead(x, n):
    """(sample, lead, ...) with < NLEAD leads -> NaN-padded to NLEAD."""
    if x.shape[1] >= NLEAD:
        return x
    return np.concatenate([x, np.full((x.shape[0], NLEAD - x.shape[1]) + x.shape[2:], np.nan)], axis=1)


def _one(args):
    run, landfrac2 = args
    a = xr.open_dataset(f"{run}/atmosphere/monthly_mean_predictions.nc")
    o = xr.open_dataset(f"{run}/ocean/monthly_mean_predictions.nc")
    nl = complete_leads(o)
    lat, lon = a.lat.values, a.lon.values
    Wlat = _overlap(_edges(lat), C.LAT_EDGES, sin=True)
    Wlon = _overlap(np.concatenate([lon - 0.5, [lon[-1] + 0.5]]), C.LON_EDGES)
    sl = slice(0, nl)
    tas = a.Tat2m.isel(time=sl).values.astype(np.float64)  # (sample, lead, lat, lon)
    pr = a.surface_precipitation_rate.isel(time=sl).values.astype(np.float64) * 86400.0
    ts = a.TS.isel(time=sl).values.astype(np.float64)
    tas2, pr2, ts2 = (_regrid(v, Wlat, Wlon) for v in (tas, pr, ts))
    idx = C.indices_from_2deg({"tas": tas2, "pr": pr2}, landfrac2)
    sst = o.sst.isel(time=sl)
    olon = sst.lon.values % 360
    box = ((np.abs(sst.lat.values) <= 5)[:, None] & ((olon >= 190) & (olon <= 240))[None, :])
    w = np.cos(np.deg2rad(sst.lat.values))[:, None] * box
    v = sst.values.astype(np.float64)
    m = np.isfinite(v) & (w > 0)
    nino = (np.where(m, v, 0) * w).sum((-2, -1)) / (m * w).sum((-2, -1))
    n = tas.shape[0]
    pad = lambda x: np.concatenate([x, np.full((NMEM - n,) + x.shape[1:], np.nan)]) if n < NMEM else x  # noqa: E731
    pl = lambda x: _padlead(pad(x), nl)  # noqa: E731
    em = lambda x: _padlead(np.nanmean(x, 0)[None], nl)[0]  # noqa: E731
    return dict(n=n, nlead=nl, nino34=pl(nino), gmt=pl(idx["gmt"]), lmt=pl(idx["lmt"]), tpr=pl(idx["tpr"]),
                tas_em=em(tas2), pr_em=em(pr2), ts_em=em(ts2))


def _missing():
    nan = np.full((NMEM, NLEAD), np.nan)
    nmap = np.full((NLEAD, C.NLAT2, C.NLON2), np.nan)
    return dict(n=0, nlead=0, nino34=nan, gmt=nan, lmt=nan, tpr=nan, tas_em=nmap, pr_em=nmap, ts_em=nmap)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("base")
    p.add_argument("--out", required=True)
    p.add_argument("--nproc", type=int, default=16)
    p.add_argument("--partial", action="store_true")
    a = p.parse_args()
    base = os.path.abspath(a.base)
    ref = xr.open_dataset(BASE_E3SM)
    inits = [str(i) for i in ref.init.values]
    runs = [f"{base}/{i}" for i in inits]
    have = [done(base, i) or (a.partial and os.path.exists(f"{base}/{i}/ocean/monthly_mean_predictions.nc"))
            for i in inits]
    missing = [i for i, h in zip(inits, have) if not h]
    assert a.partial or not missing, f"not done: {missing}"
    lf = ref.landfrac2.values.astype(np.float64)
    with Pool(max(1, min(a.nproc, sum(have)))) as pool:
        got = pool.map(_one, [(r, lf) for r, h in zip(runs, have) if h])
    it = iter(got)
    res = [next(it) if h else _missing() for h in have]
    dims_i = ("init", "lead", "member")
    dims_m = ("init", "lead", "lat", "lon")
    ds = xr.Dataset(
        {v: (dims_i, np.stack([r[v] for r in res]).transpose(0, 2, 1)) for v in ("nino34", "gmt", "lmt", "tpr")}
        | {v: (dims_m, np.stack([r[v] for r in res]).astype(np.float32)) for v in ("tas_em", "pr_em", "ts_em")}
        | {"psl_em": (dims_m, np.full((len(inits), NLEAD, C.NLAT2, C.NLON2), np.nan, np.float32)),
           "landfrac2": (("lat", "lon"), ref.landfrac2.values),
           "co2vmr": (("init", "lead"), ref.co2vmr.values),
           "n_members": (("init",), np.array([r["n"] for r in res])),
           "n_leads": (("init",), np.array([r["nlead"] for r in res]))},
        coords={c: ref[c] for c in ("init", "init_year", "init_month", "init_ym", "lead", "member", "lat", "lon")},
        attrs=dict(source=base, lead1="first month of the run (May for 1 May starts)",
                   regrid="conservative sin-lat x lon overlaps from the emulator 180x360 grid (eval/s2d/assemble.py)",
                   partial=int(a.partial), n_starts=int(sum(have)),
                   nino34="ocean sst, cos-lat weights over ocean cells 5S-5N 190-240E"))
    ds["nino34"].attrs.update(units="K")
    ds["tpr"].attrs.update(units="mm/day")
    ds["pr_em"].attrs.update(units="mm/day")
    os.makedirs(a.out, exist_ok=True)
    out = f"{a.out}/hindcast_emu.nc"
    ds.to_netcdf(out + ".tmp", format="NETCDF4")
    os.replace(out + ".tmp", out)
    print(out, {v: float(np.nanmean(ds[v])) for v in ("nino34", "gmt", "lmt", "tpr")})


if __name__ == "__main__":
    main()
