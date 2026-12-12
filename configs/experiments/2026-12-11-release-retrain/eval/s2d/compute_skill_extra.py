"""(Port of O/scripts/s2d_skill/compute_skill_extra.py, 12-12: imports, --out (per-set directory), --leads and the < 3-start
guard for partial sets; scoring unchanged.)
Score the sea-ice / upper-ocean / SST-index extension (11-24) with the machinery of compute_skill.py
(metrics.score_index: lead-dependent drift removal, ACC / RMSE / spread ratio by lead and lead window, bootstrap
5-95 % ACC over starts, persistence of the pre-init obs anomaly). No uninitialized baseline (no E3SM historical
ocean/ice extraction yet), so the uninit_* columns are absent.

    python -I compute_skill_extra.py                                       # E3SM: data/hindcast_e3sm_extra.nc
    python -I compute_skill_extra.py --hindcast <base>/hindcast_emu_extra.nc --tag emu<set>
Writes $OUT/skill_extra[_<tag>].{nc,tsv}. The pdo of every system is recomputed here from its sst_np / sst_gm with
the obs_extra.nc pattern, so all systems share one projection. Init sets as compute_skill.py: "max" = every start
whose 24 verification months and pre-init month are covered by the reference; "common" = 1983-2015 starts.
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
import extra_defs as X  # noqa: E402
import skillmetrics as M  # noqa: E402

NSIDC = "NSIDC SII v4"
FOS = "FOSIRL init analysis"
HAD = "HadISST1"
# index name -> (hindcast var, obs var, reference label)
INDICES = {
    "nh_extent": ("nh_extent", "nh_extent", NSIDC),
    "sh_extent": ("sh_extent", "sh_extent", NSIDC),
    "nh_area": ("nh_area", "nh_area", NSIDC),
    "sh_area": ("sh_area", "sh_area", NSIDC),
    "t300_glob": ("t300_glob", "t300_glob", FOS),
    "t300_spg": ("t300_spg", "t300_spg", FOS),
    "t700_glob": ("t700_glob", "t700_glob", FOS),
    "sst_spg": ("sst_spg", "sst_spg", HAD),
    "iod": ("iod", "iod", HAD),
    "pdo": ("pdo", "pdo", HAD),
}
COMMON = (1983, 2015)
START_MONTHS = {5: "May", 11: "Nov"}


def with_pdo(hc: xr.Dataset, obs: xr.Dataset) -> xr.Dataset:
    w = obs["pdo_weights"]
    pdo = X.pdo_project(hc["sst_np"].values.astype(np.float64), hc["sst_gm"].values, w.values,
                        float(w.attrs["scale"]))
    hc = hc.copy()
    hc["pdo"] = (("init", "lead", "member"), np.where(np.isfinite(hc["sst_gm"].values), pdo, np.nan))
    return hc


def init_sets(hc_sm, obs_index):
    ok = M.valid_inits(obs_index, hc_sm["init_ym"].values, hc_sm["lead"].values)
    y = hc_sm["init_year"].values
    return {"max": ok, "common": ok & (y >= COMMON[0]) & (y <= COMMON[1])}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hindcast", default=f"{C.DATA}/hindcast_e3sm_extra.nc")
    p.add_argument("--obs", default=f"{C.DATA}/obs_extra.nc")
    p.add_argument("--tag", default="")
    p.add_argument("--nboot", type=int, default=2000)
    p.add_argument("--out", default=C.OUT, help="output directory (port: per set, eval/s2d/skill/<set>)")
    p.add_argument("--leads", type=int, default=24, help="score only leads 1..N (partial sets; default 24)")
    a = p.parse_args()
    C.OUT = a.out
    os.makedirs(a.out, exist_ok=True)
    sfx = f"_{a.tag}" if a.tag else ""
    obs = xr.open_dataset(a.obs)
    hc = with_pdo(xr.open_dataset(a.hindcast), obs)
    rows, dsets = [], []
    for sm, smn in START_MONTHS.items():
        h = hc.sel(init=hc["init_month"].values == sm)
        if a.leads < 24:  # port: partial sets (smoke tests): first N leads, starts with a finite ensemble mean there
            h = h.isel(lead=slice(0, a.leads))
            v0 = h["nino34"] if "nino34" in h else h["sst_gm"]
            h = h.isel(init=np.nonzero(np.isfinite(v0.mean("member")).all("lead").values)[0])
        for name, (hv, ov, olab) in INDICES.items():
            if ov not in obs:
                print("skip (no reference)", name, flush=True)
                continue
            for setname, ok in init_sets(h, obs[ov]).items():
                hs = h[hv].isel(init=np.nonzero(ok)[0])
                if hs.sizes["init"] < 3:  # port: partial sets
                    print("skip (< 3 starts)", name, smn, setname, flush=True)
                    continue
                ds = M.score_index(hs, obs[ov], None, nboot=a.nboot)
                df = ds.to_dataframe().reset_index()
                yrs = hs["init_year"].values
                ds["n_inits"] = xr.DataArray(hs.sizes["init"])
                ds["first_init_year"] = xr.DataArray(int(yrs.min()))
                ds["last_init_year"] = xr.DataArray(int(yrs.max()))
                ds = ds.expand_dims(index=[name], start_month=[sm], init_set=[setname])
                dsets.append(ds)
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
    out = f"{C.OUT}/skill_extra{sfx}"
    tab.to_csv(out + ".tsv.tmp", sep="\t", index=False, float_format="%.4f")
    os.replace(out + ".tsv.tmp", out + ".tsv")
    res = xr.merge(dsets, compat="no_conflicts", join="outer")
    res.attrs.update(hindcast=os.path.abspath(a.hindcast), obs=os.path.abspath(a.obs),
                     references=f"sea ice: {NSIDC}; t300/t700: {FOS} (not observations); sst_spg/iod/pdo: {HAD}",
                     definitions="scripts/s2d_skill/extra_defs.py")
    res.to_netcdf(out + ".nc.tmp")
    os.replace(out + ".nc.tmp", out + ".nc")
    print("wrote", out + ".{nc,tsv}")


if __name__ == "__main__":
    main()
