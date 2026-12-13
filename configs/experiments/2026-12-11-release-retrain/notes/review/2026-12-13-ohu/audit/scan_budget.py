"""OHU audit (2026-12-13), step 1: per-5-day-window global heat-budget terms from E3SM truth.

Usage (CPU, login node):
    python -I scan_budget.py <out_dir> <ckpt_geometry.npz> <member> <year0> <nyears> [nproc]
member: 0101 | 0201. Writes <out_dir>/scan_<member>_<year0>.npz with, for every MPAS 5-day window whose label t
lies in [year0-01-01, year0+nyears-01-01]:

All global quantities are sums over cells of w * x with w = cos(lat) / sum(cos(lat)) over ALL cells, i.e. "per m2 of
Earth" exactly as fme's area_weighted_mean normalises (fme/core/metrics.py:14-32, spherical_area_weights; the
corrector's own means are per m2 of mask_2d area, the ratio is a constant).

Corrector weighting (fme/core/corrector/ocean.py:918-951, 1233-1258): F_global = sum(w * m0 * s * F), H likewise with
H = rho cp sum_k dz_k T_k (NaN -> 0) (fme/core/coordinates.py:410-436), s = sea_surface_fraction (landfrac5d, static),
m0 = mask_2d (== mask_0, checked from the ocean checkpoint), rho cp = 1026 * 3996.

Coupled hfds (fme/coupled/stepper.py:1388-1407; eval/configs/ens-*.yaml:17-27):
    C = FSNS + FLDS - FLUS - LHFLX - SHFLX - 334000 * frozen_precipitation_rate,  frozen_precipitation_rate = 1000 PRECST,
window mean of the 6-hourly EAM records whose interval ends in (t-5 d, t] (the coupler averages the atmosphere steps
of the ocean step, stepper.py:1388-1407), no offset.
MPAS training hfds (runs/ocn-s1/job/train.yaml:43-53): the 9-term combine of fmeDerivedFields5D.
"""
import os
import sys
from multiprocessing import Pool

import numpy as np
import xarray as xr

MEMBERS = {
    "0101": ("/pscratch/sd/m/mahf708/e3sm-members/v3.LR.historical_0101.aigo/run", "v3.LR.historical_0101.aigo"),
    "0201": ("/pscratch/sd/m/mahf708/e3sm-members/v3.LR.historical_0201.aigo_cpl/run",
             "v3.LR.historical_0201.aigo_cpl"),
}
LF5D = "/pscratch/sd/m/mahf708/e3sm-hist-inputs/landfrac5d/landfrac5d.1990.nc"
RHO_CP = 1026.0 * 3996.0
CP = 3996.0
LF = 334000.0          # coupled config coefficient (and MPAS-SI Lfresh)
LV = 2.501e6           # EAM latent heat of vaporisation (to turn LHFLX into evaporation)
RHO_ICE, RHO_SNOW = 917.0, 330.0   # MPAS-SI defaults
NLEV = 19
HFDS_TERMS = {"shortWaveHeatFlux": 1, "longWaveHeatFluxDown": 1, "longWaveHeatFluxUp": 1, "latentHeatFlux": 1,
              "sensibleHeatFlux": 1, "seaIceHeatFlux": 1, "icebergHeatFlux": 1, "snowFluxLf": -1,
              "iceRunoffFluxLf": -1}
MASS_TERMS = ["rainFlux", "snowFlux", "evaporationFlux", "seaIceFreshWaterFlux", "iceRunoffFlux", "riverRunoffFlux"]
EAM_DAY0 = 90 * 365.0  # EAM time is days since 1850-01-01 (noleap); MPAS days since 1940-01-01

G = {}


def init(geom_path):
    g = np.load(geom_path)
    lat = g["lat"].astype(np.float64)
    cos = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, 360))
    w = cos / cos.sum()
    s = xr.open_dataset(LF5D)["sea_surface_fraction"].values[0].astype(np.float64)
    mask = np.moveaxis(g["mask"] > 0.5, -1, 0)  # (19, lat, lon)
    m0 = g["mask_2d"] > 0.5
    assert np.array_equal(m0, mask[0])
    dz = np.diff(g["idepth"].astype(np.float64))
    G.update(w=w, s=s, mask=mask, m0=m0, dz=dz, ws=w * s * m0, lat=lat)


def _S(x, wt):
    return float((np.nan_to_num(np.asarray(x, dtype=np.float64)) * wt).sum())


def scan_ocean_month(args):
    member, ym = args
    run, case = MEMBERS[member]
    w, s, mask, m0, dz, ws = G["w"], G["s"], G["mask"], G["m0"], G["dz"], G["ws"]
    der = xr.open_dataset(f"{run}/{case}.mpaso.hist.am.fmeDerivedFields5D.{ym}.remapped.nc", decode_times=False)
    dep = xr.open_dataset(f"{run}/{case}.mpaso.hist.am.fmeDepthCoarsening5D.{ym}.remapped.nc", decode_times=False)
    ice = xr.open_dataset(f"{run}/{case}.mpassi.hist.am.fmeSeaiceDerivedFields5D.{ym}.remapped.nc", decode_times=False)
    t = der["time"].values.astype(np.float64)
    assert np.array_equal(t, dep["time"].values) and np.array_equal(t, ice["time"].values)
    nt = len(t)
    out = {"t": t}
    vnames = list(HFDS_TERMS) + MASS_TERMS + ["sst", "riverRunoffFluxTemperature", "surfaceHeatFluxTotal"]
    V = {v: der[v].values.astype(np.float64) for v in vnames}
    aice = ice["iceAreaTotal"].values.astype(np.float64)
    vice = ice["iceVolumeTotal"].values.astype(np.float64)
    vsno = ice["snowVolumeTotal"].values.astype(np.float64)
    # cell classes for the regional split (per window): coastal = s < 0.999, icy = ice area > 0.01 (not coastal), open
    coastal = (s < 0.999) & m0
    for key in ["hfds"] + [f"term_{v}" for v in list(HFDS_TERMS) + ["surfaceHeatFluxTotal"]] + \
               [f"fwh_{v}" for v in MASS_TERMS] + [f"water_{v}" for v in MASS_TERMS] + \
               ["hfds_coastal", "hfds_icy", "hfds_open", "hfds_no_s", "ice_area", "ice_lat", "snow_lat",
                "ice_lat_nos", "sst_mean", "frac_icy"]:
        out[key] = np.zeros(nt)
    out["ohc_corr"] = np.zeros((nt, NLEV))     # corrector metric per level, J per m2 of Earth
    out["tmean_lev"] = np.zeros((nt, NLEV))    # cos-weighted mean T over finite cells of level k (scorer)
    out["ohc_thick"] = np.zeros((nt, NLEV))    # actual layerThickness, s-weighted (diagnostic)
    out["icy_mask"] = []
    out["sst_map"] = []
    out["aice_map"] = []
    for i in range(nt):
        hfds = sum(c * np.nan_to_num(V[v][i]) for v, c in HFDS_TERMS.items())
        icy = (np.nan_to_num(aice[i]) > 0.01) & m0 & ~coastal
        opn = m0 & ~coastal & ~icy
        out["hfds"][i] = _S(hfds, ws)
        out["hfds_no_s"][i] = _S(hfds, w * m0)
        out["hfds_coastal"][i] = _S(hfds, ws * coastal)
        out["hfds_icy"][i] = _S(hfds, ws * icy)
        out["hfds_open"][i] = _S(hfds, ws * opn)
        out["frac_icy"][i] = float((ws * icy).sum())
        for v in list(HFDS_TERMS) + ["surfaceHeatFluxTotal"]:
            out[f"term_{v}"][i] = _S(V[v][i], ws)
        sst = V["sst"][i]
        for v in MASS_TERMS:
            out[f"water_{v}"][i] = _S(V[v][i], ws)
            # heat carried by the water at the SST relative to 0 degC (river: its own temperature field)
            out[f"fwh_{v}"][i] = _S(CP * V["riverRunoffFluxTemperature"][i], ws) if v == "riverRunoffFlux" \
                else _S(CP * V[v][i] * sst, ws)
        out["sst_mean"][i] = _S(sst, ws) / float(ws.sum())
        out["ice_area"][i] = _S(aice[i], ws)
        # latent-heat content of ice and snow (J per m2 of Earth, negative); its tendency is heat used to melt/grow ice
        out["ice_lat"][i] = -LF * RHO_ICE * _S(vice[i], ws)
        out["snow_lat"][i] = -LF * RHO_SNOW * _S(vsno[i], ws)
        out["ice_lat_nos"][i] = -LF * RHO_ICE * _S(vice[i], w * m0)
        for k in range(NLEV):
            T = dep[f"temperatureCoarsened_{k}"].values[i].astype(np.float64)
            h = dep[f"layerThicknessCoarsened_{k}"].values[i].astype(np.float64)
            out["ohc_corr"][i, k] = RHO_CP * dz[k] * _S(T, ws * mask[k])
            fin = np.isfinite(T)
            out["tmean_lev"][i, k] = float((np.where(fin, T, 0) * w).sum() / (w * fin).sum())
            out["ohc_thick"][i, k] = RHO_CP * _S(T * h, ws)
        out["icy_mask"].append(icy)
        out["sst_map"].append(np.nan_to_num(sst).astype(np.float32))
        out["aice_map"].append(np.nan_to_num(aice[i]).astype(np.float32))
    out["icy_mask"] = np.array(out["icy_mask"])
    out["sst_map"] = np.array(out["sst_map"])
    out["aice_map"] = np.array(out["aice_map"])
    return out


def scan_eam_month(args):
    member, ym, ocean_t, icy_masks, sst_maps, aice_maps = args
    run, case = MEMBERS[member]
    ws, s, m0 = G["ws"], G["s"], G["m0"]
    coastal = (s < 0.999) & m0
    d = xr.open_dataset(f"{run}/{case}.eam.h0.{ym}.nc", decode_times=False)
    te = d["time"].values.astype(np.float64) - EAM_DAY0      # end of each 6-h interval, MPAS days
    names = ("FSNS", "FLDS", "FLUS", "LHFLX", "SHFLX", "PRECST", "PRECT", "ICEFRAC", "OCNFRAC")
    X = {v: d[v].values.astype(np.float64) for v in names}
    comb = X["FSNS"] + X["FLDS"] - X["FLUS"] - X["LHFLX"] - X["SHFLX"] - LF * 1000.0 * X["PRECST"]
    res = []
    # per ocean window label t (only those whose records live in this file, partial sums allowed)
    for j, t in enumerate(ocean_t):
        sel = (te > t - 5.0 + 1e-6) & (te <= t + 1e-6)
        n = int(sel.sum())
        if n == 0:
            continue
        icy = icy_masks[j]
        opn = m0 & ~coastal & ~icy
        sm = lambda a: a[sel].sum(0)  # noqa: E731  (sum; divided by the record count later)
        c = sm(comb)
        r = {"t": t, "n": n, "C": _S(c, ws), "C_coastal": _S(c, ws * coastal), "C_icy": _S(c, ws * icy),
             "C_open": _S(c, ws * opn), "C_nomask": _S(c, G["w"] * s), "C_no_s": _S(c, G["w"] * m0)}
        for v in ("FSNS", "FLDS", "FLUS", "LHFLX", "SHFLX"):
            r[f"eam_{v}"] = _S(sm(X[v]), ws)
        r["eam_snowLf"] = _S(LF * 1000.0 * sm(X["PRECST"]), ws)
        r["eam_rain"] = _S(1000.0 * (sm(X["PRECT"]) - sm(X["PRECST"])), ws)   # kg m-2 s-1 (x n)
        r["eam_evap"] = _S(sm(X["LHFLX"]) / LV, ws)
        r["eam_icefrac"] = _S(sm(X["ICEFRAC"]), ws)
        # freshwater enthalpy computable in a coupled run from ACE outputs + ocean SST: cp SST (rain - evap),
        # rain = 1000 (PRECT - PRECST), evap = LHFLX / Lv, both cell-mean; and the open-water-weighted variant
        pe = 1000.0 * (sm(X["PRECT"]) - sm(X["PRECST"])) - sm(X["LHFLX"]) / LV
        r["eam_fwh"] = _S(CP * sst_maps[j] * pe, ws)
        r["eam_fwh_open"] = _S(CP * sst_maps[j] * pe * (1.0 - aice_maps[j]), ws)
        r["eam_fwh_evap"] = _S(-CP * sst_maps[j] * sm(X["LHFLX"]) / LV, ws)
        res.append(r)
    return res


def main():
    out_dir, geom, member, y0, ny = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    nproc = int(sys.argv[6]) if len(sys.argv) > 6 else 8
    init(geom)
    months = [f"{y}-{m:02d}" for y in range(y0, y0 + ny) for m in range(1, 13)] + [f"{y0 + ny}-01"]
    run, case = MEMBERS[member]
    months = [m for m in months if os.path.exists(f"{run}/{case}.mpaso.hist.am.fmeDerivedFields5D.{m}.remapped.nc")]
    with Pool(nproc, initializer=init, initargs=(geom,)) as p:
        ocn = p.map(scan_ocean_month, [(member, m) for m in months])
        o = {k: np.concatenate([r[k] for r in ocn]) for k in ocn[0]}
        # EAM: the window ending at label t needs the records in (t-5, t]; a window can straddle two monthly files
        jobs = []
        eam_months = [m for m in months if os.path.exists(f"{run}/{case}.eam.h0.{m}.nc")]
        for m in eam_months:
            yy, mm = int(m[:4]), int(m[5:])
            # MPAS-day range of this EAM month (noleap)
            cum = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334, 365]
            d0 = (yy - 1940) * 365 + cum[mm - 1]
            d1 = (yy - 1940) * 365 + cum[mm]
            j = np.flatnonzero((o["t"] > d0 - 0.01) & (o["t"] - 5.0 < d1 + 0.01))
            jobs.append((member, m, o["t"][j], o["icy_mask"][j], o["sst_map"][j], o["aice_map"][j]))
        eam = p.map(scan_eam_month, jobs)
    acc = {}
    for lst in eam:
        for r in lst:
            a = acc.setdefault(r["t"], {})
            for k, v in r.items():
                if k != "t":
                    a[k] = a.get(k, 0.0) + v
    keys = [k for k in next(iter(acc.values())) if k != "n"]
    nt = len(o["t"])
    o["eam_n"] = np.zeros(nt)
    for k in keys:
        o[k] = np.full(nt, np.nan)
    for i, t in enumerate(o["t"]):
        if t in acc:
            a = acc[t]
            o["eam_n"][i] = a["n"]
            for k in keys:
                o[k][i] = a[k] / a["n"]
    del o["icy_mask"], o["sst_map"], o["aice_map"]
    o["ws_sum"] = np.array(G["ws"].sum())
    o["w_m0_sum"] = np.array((G["w"] * G["m0"]).sum())
    o["w_s_sum"] = np.array((G["w"] * G["s"]).sum())
    np.savez(f"{out_dir}/scan_{member}_{y0}.npz", **o)
    print(f"{member} {y0}: {nt} windows, eam records per window: min {o['eam_n'].min()} max {o['eam_n'].max()}")


if __name__ == "__main__":
    main()
