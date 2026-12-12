"""Sea-ice, upper-ocean temperature and SST indices of emulator S2D hindcasts, in the format of the E3SM baseline's
hindcast_e3sm_extra.nc, so that eval/s2d/compute_skill_extra.py scores them exactly as it scores E3SM. Port (12-12)
of O/scripts/s2d_hc/assemble_extra.py; definitions unchanged; port changes as eval/s2d/assemble.py (DONE markers,
--out, --partial).

    python -I eval/s2d/assemble_extra.py eval/s2d/runs/<set> --out eval/s2d/skill/<set> [--nproc 16] [--partial]

Definitions (scripts/s2d_skill/extra_defs.py; emulator specifics here). Grid: the ocean model's 180 x 360 Gaussian
grid; cell area A from the Gaussian weights; sea-surface fraction s = time mean of sea_surface_fraction in
e3sm-hist-inputs/landfrac5d/landfrac5d.1990.nc (static to 1e-6), used only on the ocean model's mask (finite sst):
with land_off_ocean_mask the coupled run treats every other cell as land.
  nh/sh_extent, _area   ocean_sea_ice_fraction f (fraction of the sea surface, clipped to [0, 1]):
                        extent = sum A s [f >= 0.15], area = sum A s f, by hemisphere            [km2]
  t300_glob/_spg, t700  volume-mean of temperatureCoarsened_k (degC; bin k spans EMU_BOUNDS[k]..[k+1] m) with
                        weights A s dz_k(D) over the cells finite at level k, dz_k(D) the part of bin k above D:
                        0-300 m = bins 0-8 (0-230 m) + 70 m of bin 9 (230-410 m), i.e. bin 9 is assumed uniform;
                        0-700 m = bins 0-11 + 170 m of bin 12 (530-1020 m)
  sst_spg, iod, sst_gm  sst (K -> degC) box means with weights A s over finite cells
  sst_np, pdo           sst regridded conservatively (assemble.py) to the 2-degree PDO domain; pdo from the
                        obs_extra.nc pattern (compute_skill_extra.py recomputes it from sst_np / sst_gm)
lead 1..24 = monthly_mean_predictions time 0..23 (assemble.py). Members: samples 0..n-1, NaN-padded to 10.
"""
import argparse
import os
import sys
from multiprocessing import Pool

import numpy as np
import xarray as xr

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
import assemble as A  # noqa: E402
import skillcommon as C  # noqa: E402
import extra_defs as X  # noqa: E402

NLEAD, NMEM = 24, 10
LANDFRAC = "/pscratch/sd/m/mahf708/e3sm-hist-inputs/landfrac5d/landfrac5d.1990.nc"
BASE_E3SM = f"{C.DATA}/hindcast_e3sm.nc"
OBS_EXTRA = f"{C.DATA}/obs_extra.nc"


def _static(o: xr.Dataset) -> dict:
    lat, lon = o.lat.values.astype(float), o.lon.values.astype(float)
    area = X.gaussian_cell_area(lat, lon.size)[:, None] * np.ones(lon.size)[None, :]
    lf = xr.open_dataset(LANDFRAC)
    assert np.allclose(lf.lat.values, lat, atol=1e-4) and np.allclose(lf.lon.values, lon)
    s = lf.sea_surface_fraction.mean("time").values.astype(np.float64)
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    sl_la, sl_lo = X.pdo_domain_2deg(C.LAT2, C.LON2)
    Wlat = A._overlap(A._edges(lat), C.LAT_EDGES[sl_la.start: sl_la.stop + 1], sin=True)
    Wlon = A._overlap(np.concatenate([lon - 0.5, [lon[-1] + 0.5]]), C.LON_EDGES[sl_lo.start: sl_lo.stop + 1])
    return dict(lat=lat, lon=lon, la=la, lo=lo, As=area * s, Wlat=Wlat, Wlon=Wlon)


def _wmean(x, w):
    """x (..., lat, lon) with NaN; w (lat, lon) -> weighted mean over valid cells."""
    ok = np.isfinite(x)
    return np.where(ok, x * w, 0.0).sum((-2, -1)) / np.where(ok, w, 0.0).sum((-2, -1))


def _one(run):
    o = xr.open_dataset(f"{run}/ocean/monthly_mean_predictions.nc")
    g = _static(o)
    nl = A.complete_leads(o)
    sl = slice(0, nl)
    As = g["As"]
    sst = o.sst.isel(time=sl).values.astype(np.float64) - 273.15  # (sample, lead, lat, lon)
    ocean = np.isfinite(sst)
    Aso = np.where(ocean, As, 0.0)
    f = np.clip(o.ocean_sea_ice_fraction.isel(time=sl).values.astype(np.float64), 0.0, 1.0)
    f = np.where(ocean, np.nan_to_num(f), 0.0)
    res = {}
    for hem, m in (("nh", g["la"] > 0), ("sh", g["la"] < 0)):
        w = Aso * m * 1e-6  # km2
        res[f"{hem}_extent"] = (w * (f >= X.ICE_EXTENT_THRESHOLD)).sum((-2, -1))
        res[f"{hem}_area"] = (w * f).sum((-2, -1))
    spg = X.in_box(g["la"], g["lo"], X.SPG)
    for name, depth, reg in (("t300_glob", 300.0, None), ("t300_spg", 300.0, spg), ("t700_glob", 700.0, None)):
        dz = X.emu_layer_weights(depth)
        num = 0.0
        den = 0.0
        for k in np.nonzero(dz > 0)[0]:
            T = o[f"temperatureCoarsened_{k}"].isel(time=sl).values.astype(np.float64)
            w = As * dz[k] * (1.0 if reg is None else reg)
            ok = np.isfinite(T)
            num = num + np.where(ok, T * w, 0.0).sum((-2, -1))
            den = den + np.where(ok, w, 0.0).sum((-2, -1))
        res[name] = num / den
    res["sst_spg"] = _wmean(sst, As * spg)
    res["iod"] = _wmean(sst, As * X.in_box(g["la"], g["lo"], X.IOD_W)) - _wmean(sst, As * X.in_box(g["la"], g["lo"], X.IOD_E))
    res["sst_gm"] = _wmean(sst, As * (g["la"] >= X.GM_LAT[0]) * (g["la"] <= X.GM_LAT[1]))
    snp = A._regrid(sst, g["Wlat"], g["Wlon"])
    n = sst.shape[0]

    def pad(x):
        return np.concatenate([x, np.full((NMEM - n,) + x.shape[1:], np.nan)]) if n < NMEM else x

    return {k: A._padlead(pad(v), nl) for k, v in res.items()} | {"sst_np": A._padlead(pad(snp), nl), "n": n}


def _missing(names):
    sl_la, sl_lo = X.pdo_domain_2deg(C.LAT2, C.LON2)
    shp = (NMEM, NLEAD, sl_la.stop - sl_la.start, sl_lo.stop - sl_lo.start)
    return {v: np.full((NMEM, NLEAD), np.nan) for v in names} | {"sst_np": np.full(shp, np.nan), "n": 0}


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
    have = [A.done(base, i) or (a.partial and os.path.exists(f"{base}/{i}/ocean/monthly_mean_predictions.nc"))
            for i in inits]
    missing = [i for i, h in zip(inits, have) if not h]
    assert a.partial or not missing, f"not done: {missing}"
    names = [v for v in X.INDEX_VARS if v != "pdo"] + ["sst_gm"]
    with Pool(max(1, min(a.nproc, sum(have)))) as pool:
        got = pool.map(_one, [r for r, h in zip(runs, have) if h])
    it = iter(got)
    res = [next(it) if h else _missing(names) for h in have]
    sl_la, sl_lo = X.pdo_domain_2deg(C.LAT2, C.LON2)
    ds = xr.Dataset(
        {v: (("init", "lead", "member"), np.stack([r[v] for r in res]).transpose(0, 2, 1)) for v in names}
        | {"sst_np": (("init", "lead", "member", "lat_np", "lon_np"),
                      np.stack([r["sst_np"] for r in res]).transpose(0, 2, 1, 3, 4).astype(np.float32)),
           "n_members": (("init",), np.array([r["n"] for r in res]))},
        coords={c: ref[c] for c in ("init", "init_year", "init_month", "init_ym", "lead", "member")}
        | dict(lat_np=C.LAT2[sl_la], lon_np=C.LON2[sl_lo]),
        attrs=dict(source=base, lead1="first month of the run (May for 1 May starts)",
                   definitions="eval/s2d/extra_defs.py + eval/s2d/assemble_extra.py docstring", partial=int(a.partial)),
    )
    for v in names:
        ds[v].attrs["units"] = X.UNITS.get(v, "degC")
    if os.path.exists(OBS_EXTRA):
        ob = xr.open_dataset(OBS_EXTRA)
        pdo = X.pdo_project(ds["sst_np"].values.astype(np.float64), ds["sst_gm"].values, ob["pdo_weights"].values,
                            float(ob["pdo_weights"].attrs["scale"]))
        ds["pdo"] = xr.DataArray(pdo, dims=("init", "lead", "member")).where(np.isfinite(ds["sst_gm"]))
        ds["pdo"].attrs.update(units=X.UNITS["pdo"], pattern=OBS_EXTRA)
    for v in [v for v in X.INDEX_VARS if v in ds]:
        ds[f"{v}_em"] = ds[v].mean("member")
    os.makedirs(a.out, exist_ok=True)
    out = f"{a.out}/hindcast_emu_extra.nc"
    ds.to_netcdf(out + ".tmp", format="NETCDF4")
    os.replace(out + ".tmp", out)
    print(out, {v: float(np.nanmean(ds[v])) for v in X.INDEX_VARS if v in ds})


if __name__ == "__main__":
    main()
