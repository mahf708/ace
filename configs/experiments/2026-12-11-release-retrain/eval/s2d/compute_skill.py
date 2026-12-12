"""(Port of O/scripts/s2d_skill/compute_skill.py, 12-12: imports, --out (per-set directory), --leads and the < 3-start
guard for partial sets; scoring unchanged.)
Score the E3SMv3 S2D hindcasts (and the uninitialized / persistence baselines).

Reads $OUT/data/{hindcast_e3sm,obs,uninit_e3sm}.nc, writes
  $OUT/skill_indices.nc, skill_indices.tsv     index scores by start month, lead, init set
  $OUT/skill_maps.nc                           grid-point ACC maps (lead windows)
Init sets per index ("max"): every start whose 24 verification months and pre-init month
are observed by that index's obs product. "common": 1983-2015 starts for every index.
To score another system (e.g. an emulator), build a hindcast Dataset with the same
variables/dims as hindcast_e3sm.nc and pass --hindcast <file> --tag <name>.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import skillcommon as C  # noqa: E402
import skillmetrics as M  # noqa: E402

# index name -> (hindcast var, obs var, uninit var, obs label)
INDICES = {
    "nino34": ("nino34", "nino34_hadisst", "nino34", "HadISST"),
    "nino34_era5": ("nino34", "nino34_era5", "nino34", "ERA5 skin T"),
    "gmt": ("gmt", "gmt", "gmt", "ERA5 tas"),
    "lmt": ("lmt", "lmt", "lmt", "ERA5 tas"),
    "tpr": ("tpr", "tpr", "tpr", "GPCP v3.2"),
}
MAPS = {"tas": ("tas_em", "tas", "tas", "ERA5 tas"), "pr": ("pr_em", "pr", "pr", "GPCP v3.2")}
COMMON = (1983, 2015)
START_MONTHS = {5: "May", 11: "Nov"}


def load(hindcast_path):
    hc = xr.open_dataset(hindcast_path)
    obs = xr.open_dataset(f"{C.DATA}/obs.nc")
    un = xr.open_dataset(f"{C.DATA}/uninit_e3sm.nc")
    return hc, obs, un


def init_sets(hc_sm, obs_index):
    iym = hc_sm["init_ym"].values
    ok = M.valid_inits(obs_index, iym, hc_sm["lead"].values)
    y = hc_sm["init_year"].values
    return {"max": ok, "common": ok & (y >= COMMON[0]) & (y <= COMMON[1])}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hindcast", default=f"{C.DATA}/hindcast_e3sm.nc")
    p.add_argument("--tag", default="")
    p.add_argument("--nboot", type=int, default=2000)
    p.add_argument("--out", default=C.OUT, help="output directory (port: per set, eval/s2d/skill/<set>)")
    p.add_argument("--leads", type=int, default=24, help="score only leads 1..N (partial sets; default 24)")
    a = p.parse_args()
    C.OUT = a.out
    os.makedirs(a.out, exist_ok=True)
    sfx = f"_{a.tag}" if a.tag else ""
    hc, obs, un = load(a.hindcast)
    rows, dsets = [], []
    for sm, smn in START_MONTHS.items():
        h = hc.sel(init=hc["init_month"].values == sm)
        if a.leads < 24:  # port: partial sets (smoke tests): first N leads, starts with a finite ensemble mean there
            h = h.isel(lead=slice(0, a.leads))
            v0 = h["nino34"] if "nino34" in h else h["sst_gm"]
            h = h.isel(init=np.nonzero(np.isfinite(v0.mean("member")).all("lead").values)[0])
        for name, (hv, ov, uv, olab) in INDICES.items():
            u = un[uv].mean("member")
            for setname, ok in init_sets(h, obs[ov]).items():
                hs = h[hv].isel(init=np.nonzero(ok)[0])
                if hs.sizes["init"] < 3:  # port: partial sets
                    print("skip (< 3 starts)", name, smn, setname, flush=True)
                    continue
                ds = M.score_index(hs, obs[ov], u, nboot=a.nboot)
                df = ds.to_dataframe().reset_index()
                ds["n_inits"] = xr.DataArray(hs.sizes["init"])
                ds["first_init_year"] = xr.DataArray(int(hs["init_year"].min()))
                ds = ds.expand_dims(index=[name], start_month=[sm], init_set=[setname])
                dsets.append(ds)
                yrs = hs["init_year"].values
                df.insert(0, "index", name)
                df.insert(1, "obs", olab)
                df.insert(2, "start", smn)
                df.insert(3, "init_set", setname)
                df.insert(4, "n_inits", len(yrs))
                df.insert(5, "init_years", f"{yrs.min()}-{yrs.max()}")
                rows.append(df)
                print(name, smn, setname, len(yrs), f"{yrs.min()}-{yrs.max()}", flush=True)
    if not rows:
        print("nothing to score (partial set)")
        return
    tab = pd.concat(rows, ignore_index=True)
    tab.to_csv(f"{C.OUT}/skill_indices{sfx}.tsv", sep="\t", index=False, float_format="%.4f")
    xr.merge(dsets, compat="no_conflicts", join="outer").to_netcdf(f"{C.OUT}/skill_indices{sfx}.nc")

    maps = {v: [] for v in MAPS}
    for sm in START_MONTHS:
        h = hc.sel(init=hc["init_month"].values == sm)
        if a.leads < 24:  # port: partial sets (smoke tests): first N leads, starts with a finite ensemble mean there
            h = h.isel(lead=slice(0, a.leads))
            v0 = h["nino34"] if "nino34" in h else h["sst_gm"]
            h = h.isel(init=np.nonzero(np.isfinite(v0.mean("member")).all("lead").values)[0])
        for name, (hv, ov, uv, olab) in MAPS.items():
            idx_obs = {"tas": "gmt", "pr": "tpr"}[name]
            ok = init_sets(h, obs[idx_obs])["max"]
            hs = h[hv].isel(init=np.nonzero(ok)[0]).astype(np.float64)
            if hs.sizes["init"] < 3:  # port: partial sets
                continue
            ds = M.score_map(hs, obs[ov].astype(np.float64), un[uv].mean("member").astype(np.float64))
            ds = ds.rename({k: f"{name}_{k}" for k in ds.data_vars})
            yrs = hs["init_year"].values
            for k in ds.data_vars:
                ds[k].attrs.update(n_inits=len(yrs), init_years=f"{yrs.min()}-{yrs.max()}", obs=olab, r_crit_95=M.r_crit(len(yrs)))
            maps[name].append(ds.expand_dims(start_month=[sm]))
            print("map", name, sm, len(yrs), flush=True)
    if not all(maps.values()):
        print("done (no maps: partial set)")
        return
    mp = xr.merge([xr.concat(maps[v], dim="start_month", combine_attrs="drop_conflicts") for v in MAPS], combine_attrs="drop_conflicts")
    mp["landfrac2"] = hc["landfrac2"]
    mp.to_netcdf(f"{C.OUT}/skill_maps{sfx}.nc")
    print("done")


if __name__ == "__main__":
    main()
