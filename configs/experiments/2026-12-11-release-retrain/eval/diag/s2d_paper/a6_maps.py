"""A6: regional skill maps with grid-point bootstrap + FDR, and Atlantic Niño, NPGO and TNA indices.

    python -I eval/diag/s2d_paper/a6_maps.py --set <set> [--nboot 1000]   (CPU compute node: ~16k grid points x bootstrap;
                                                                          see run_heavy.sh)
Writes eval/diag/out/s2d_paper/<set>/a6_maps.nc, a6_maps.json, a6_indices.tsv, a6_map_{tas,pr,ts}.png.
Port (12-13) of O/scripts/s2d_paper/a6_maps.py: paths, --set, and a paired grid-point bootstrap of set - rc3 (same
draws; p_rc3_*, *_rc3_* area fractions) added when the set is not rc3. The consistency check is now against the set's
own eval/s2d/skill/<set>/skill_maps.nc (tas_init_acc_detr vs the set's ACC; the E3SM skill_maps.nc is not kept in N).

Maps: ensemble-mean ACC (raw and detrended) of tas (ERA5, 39 starts), pr (GPCP, 36) and ts (HadISST SST, 36 starts,
open ocean 60S-60N: cells with HadISST in every month 1979-2017) on the 2-degree grid, windows 1-3, 1-12, 13-24
(as runs/s2d/e3sm_baseline/skill_maps.nc, which this reproduces for E3SM), emulator and E3SM.
  difference  emu - E3SM; paired bootstrap over start years at every grid point (--nboot draws, the same draws at every
              point and for both systems); two-sided p = 2 min(P(d <= 0), P(d >= 0)); Benjamini-Hochberg FDR at
              alpha_FDR = 0.10 over the cells of the map (Wilks 2016: ~0.05 global level for spatially correlated
              fields). Reported: area fractions where emu is significantly below / above E3SM.
  skill > 0   one-sided t-test of each system's ACC, FDR 0.10; area fraction with significant positive skill.
Indices from the ensemble-mean ts (2-degree; E3SM TS, emulator TS) against HadISST SST on the same grid:
  atl3  Atlantic Niño, 3S-3N 20W-0E box mean (Zebiak 1993)
  tna   Tropical North Atlantic, 5.5-23.5N 57.5W-15W box mean (Enfield et al. 1999; cell centres inside)
  npgo  NPGO SST proxy: projection on the 2nd EOF of HadISST monthly anomalies 1980-2017 over 25-62N, 180-110W
        (sqrt(cos lat) weights; Di Lorenzo et al. 2008 use SSH, whose EOF2 has this SST counterpart), scaled to unit
        HadISST PC s.d.; ensemble means only (no member maps), so ACC and persistence, no spread
Scores as A1 (windows 1-3, 4-9, 10-12, 13-24, raw and detrended, persistence, paired bootstrap 10,000).
"""
import os
import sys

import numpy as np
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib_paper as L  # noqa: E402

M, C = L.M, L.C
MWIN = {"1-3": (1, 3), "1-12": (1, 12), "13-24": (13, 24)}
VARS = {"tas": ("tas", "gmt"), "pr": ("pr", "tpr"), "ts": ("sst_hadisst", "nino34_hadisst")}


def hadisst_ocean(obs):
    s = obs["sst_hadisst"].sel(ym=slice(C.ym(1979, 1), C.ym(2017, 12)))
    return np.isfinite(s).all("ym").values & (np.abs(C.LAT2)[:, None] <= 60)


def map_scores(var, sm, nboot, rng_seed):
    obs = L.obs_ds("obs")
    ov, iobs = VARS[var]
    out = {}
    hs = {}
    systems = ("emu", "e3sm") + (("rc3",) if L.has_ref() else ())
    for system in systems:
        h = L.system_ds(system, "main")[f"{var}_em"]
        h = h.isel(init=np.nonzero(h["init_month"].values == sm)[0])
        ok = M.valid_inits(obs[iobs], h["init_ym"].values, h["lead"].values)
        hs[system] = h.isel(init=np.nonzero(ok)[0]).astype(np.float64)
    h0 = hs["emu"]
    assert (h0["init"].values == hs["e3sm"]["init"].values).all()
    leads = h0["lead"].values
    yrs = h0["init_year"].values
    o = M.align(obs[ov].astype(np.float64), h0["init_ym"].values, leads).values
    ow = L.window_values(o, leads, MWIN)  # (n, w, lat, lon)
    n = len(yrs)
    idx = L.boot_idx(n, nboot, rng_seed)
    for kind in ("raw", "detr"):
        oa = L.anom(ow)
        if kind == "detr":
            oa = L.detrend(oa, yrs)
        fa = {}
        for system in systems:
            f = L.anom(L.window_values(hs[system].values, leads, MWIN))
            fa[system] = L.detrend(f, yrs) if kind == "detr" else f
            out[f"{system}_acc_{kind}"] = L.corr(fa[system], oa)
        # paired bootstrap of the difference, chunked
        others = ("e3sm", "rc3") if "rc3" in systems else ("e3sm",)
        le = {k: np.zeros(out["emu_acc_" + kind].shape) for k in others}
        ge = {k: np.zeros(out["emu_acc_" + kind].shape) for k in others}
        for c0 in range(0, nboot, 50):
            ii = idx[c0: c0 + 50]
            ce = L.corr(fa["emu"][ii], oa[ii], axis=1)
            for k in others:
                d = ce - L.corr(fa[k][ii], oa[ii], axis=1)
                le[k] += (d <= 0).sum(0)
                ge[k] += (d >= 0).sum(0)
        for k in others:
            p = np.minimum(1.0, 2 * np.minimum(le[k], ge[k]) / nboot)
            p = np.where(np.isfinite(out["emu_acc_" + kind]) & np.isfinite(out[f"{k}_acc_" + kind]), p, np.nan)
            out[f"p_diff_{kind}" if k == "e3sm" else f"p_rc3_{kind}"] = p
    return out, n, yrs


def t_pvalue(r, n):
    from scipy import stats

    t = r * np.sqrt((n - 2) / np.maximum(1e-12, 1 - r ** 2))
    return stats.t.sf(t, n - 2)


def box_index(field, lat, lon, box_lat, box_lon, mask=None):
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    w = C.box_weights(la, lo, C.area2(), box_lat, box_lon)
    if mask is not None:
        w = w * mask
    return C.wmean(field, w, (-2, -1))


def npgo_pattern(obs, ocean):
    s = obs["sst_hadisst"].sel(ym=slice(C.ym(1980, 1), C.ym(2017, 12))).values.astype(np.float64)
    la, lo = np.meshgrid(C.LAT2, C.LON2, indexing="ij")
    dom = (la >= 25) & (la <= 62) & (lo >= 180) & (lo <= 250) & ocean_np(ocean, obs)
    nt = s.shape[0]
    clim = np.stack([s[m::12].mean(0) for m in range(12)])
    a = s - np.tile(clim, (nt // 12, 1, 1))
    w = np.sqrt(np.cos(np.deg2rad(la)))
    X = (a * w)[:, dom]
    X = X - X.mean(0)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    pat = np.zeros(la.shape)
    pat[dom] = Vt[1] * w[dom]
    pc2 = X @ Vt[1]
    var_frac = (S ** 2 / (S ** 2).sum())[:3]
    return pat, float(pc2.std()), var_frac


def ocean_np(ocean, obs):
    lf = L.system_ds("e3sm", "main")["landfrac2"].values
    s = obs["sst_hadisst"].sel(ym=slice(C.ym(1979, 1), C.ym(2017, 12)))
    return np.isfinite(s).all("ym").values & (lf < 0.5)


def indices_part():
    obs = L.obs_ds("obs")
    ocean = ocean_np(None, obs)
    pat, sd, vf = npgo_pattern(obs, ocean)
    defs = {"atl3": ((-3, 3), (340, 360)), "tna": ((5.5, 23.5), (302.5, 345))}

    def make(field):  # (..., lat, lon) -> dict of indices
        f = np.asarray(field, np.float64)
        out = {k: box_index(f, C.LAT2, C.LON2, b[0], b[1], ocean) for k, b in defs.items()}
        dom = pat != 0
        valid = np.isfinite(f[..., dom]).all(-1)
        out["npgo"] = np.where(valid, (np.where(np.isfinite(f), f, 0.0) * pat).sum((-2, -1)) / sd, np.nan)
        return out

    obs_idx = make(obs["sst_hadisst"].values)
    obs_idx = {k: xr.DataArray(v, dims="ym", coords={"ym": obs.ym}) for k, v in obs_idx.items()}
    hc = {s: make(L.system_ds(s, "main")["ts_em"].values) for s in ("emu", "e3sm")}
    rows = []
    for name in ("atl3", "tna", "npgo"):
        ob = obs_idx[name]
        for sm in L.SM:
            ref = L.system_ds("emu", "main")["ts_em"]
            sel = np.nonzero(ref["init_month"].values == sm)[0]
            iym = ref["init_ym"].values[sel]
            leads = ref["lead"].values
            ok = M.valid_inits(ob, iym, leads)
            yrs = ref["init_year"].values[sel][ok]
            al = M.align(ob, iym[ok], leads).values
            o = L.window_values(al, leads)
            p = np.repeat(ob.reindex(ym=iym[ok] - 1).values[:, None], len(L.WINDOWS), 1)
            fe = L.window_values(hc["emu"][name][sel][ok], leads)
            fx = L.window_values(hc["e3sm"][name][sel][ok], leads)
            idx = L.boot_idx(len(yrs))
            for kind in ("raw", "detr"):
                a = {k: L.anom(v) for k, v in (("emu", fe), ("e3sm", fx), ("obs", o), ("pers", p))}
                if kind == "detr":
                    a = {k: L.detrend(v, yrs) for k, v in a.items()}
                acc = {k: L.corr(a[k], a["obs"]) for k in ("emu", "e3sm", "pers")}
                bt = {k: L.boot_corr(a[k], a["obs"], idx) for k in ("emu", "e3sm", "pers")}
                for j, w in enumerate(L.WINDOWS):
                    row = dict(index=name, start=L.SM[sm], window=w, kind=kind, n=len(yrs), acc_emu=acc["emu"][j],
                               acc_e3sm=acc["e3sm"][j], acc_pers=acc["pers"][j])
                    for lab, (s1, s2) in (("emu_e3sm", ("emu", "e3sm")), ("emu_pers", ("emu", "pers"))):
                        d = bt[s1][:, j] - bt[s2][:, j]
                        lo, hi = L.ci(d)
                        row[f"d_{lab}"] = acc[s1][j] - acc[s2][j]
                        row[f"d_{lab}_lo"], row[f"d_{lab}_hi"] = lo, hi
                        row[f"sig_{lab}"] = int(lo > 0 or hi < 0)
                    rows.append(row)
    L.write_tsv(rows, f"{L.OUT}/a6_indices.tsv")
    return rows, dict(npgo_eof_var_frac=[float(v) for v in vf])


def main():
    ap = L.parser(__doc__)
    ap.add_argument("--nboot", type=int, default=1000)
    a = ap.parse_args()
    L.set_system(a.set)
    obs = L.obs_ds("obs")
    ocean = hadisst_ocean(obs)
    a2 = C.area2()
    res, summ = {}, {}
    for var in VARS:
        for sm in L.SM:
            out, n, yrs = map_scores(var, sm, a.nboot, L.SEED)
            mask = ocean if var == "ts" else np.ones_like(ocean)
            for kind in ("raw", "detr"):
                pdiff = np.where(mask, out[f"p_diff_{kind}"], np.nan)
                for j, w in enumerate(MWIN):
                    rej = L.bh_fdr(pdiff[j], 0.10)
                    d = out[f"emu_acc_{kind}"][j] - out[f"e3sm_acc_{kind}"][j]
                    wt = a2 * mask
                    ok = np.isfinite(d) & (wt > 0)
                    key = f"{var}_{L.SM[sm]}_{w}_{kind}"
                    s = dict(n=n, area_mean_emu=float((out[f"emu_acc_{kind}"][j] * wt)[ok].sum() / wt[ok].sum()),
                             area_mean_e3sm=float((out[f"e3sm_acc_{kind}"][j] * wt)[ok].sum() / wt[ok].sum()),
                             frac_emu_below_fdr=float((wt * (rej & (d < 0)))[ok].sum() / wt[ok].sum()),
                             frac_emu_above_fdr=float((wt * (rej & (d > 0)))[ok].sum() / wt[ok].sum()),
                             frac_emu_below_p05_uncorrected=float((wt * ((pdiff[j] < 0.05) & (d < 0)))[ok].sum() / wt[ok].sum()),
                             frac_emu_above_p05_uncorrected=float((wt * ((pdiff[j] < 0.05) & (d > 0)))[ok].sum() / wt[ok].sum()))
                    if f"p_rc3_{kind}" in out:
                        prc = np.where(mask, out[f"p_rc3_{kind}"], np.nan)
                        rr = L.bh_fdr(prc[j], 0.10)
                        dr = out[f"emu_acc_{kind}"][j] - out[f"rc3_acc_{kind}"][j]
                        okr = np.isfinite(dr) & (wt > 0)
                        s.update(area_mean_rc3=float((out[f"rc3_acc_{kind}"][j] * wt)[okr].sum() / wt[okr].sum()),
                                 frac_emu_below_rc3_fdr=float((wt * (rr & (dr < 0)))[okr].sum() / wt[okr].sum()),
                                 frac_emu_above_rc3_fdr=float((wt * (rr & (dr > 0)))[okr].sum() / wt[okr].sum()))
                    for system in ("emu", "e3sm"):
                        r = out[f"{system}_acc_{kind}"][j]
                        pr = np.where(mask & np.isfinite(r), t_pvalue(r, n), np.nan)
                        rj = L.bh_fdr(pr, 0.10)
                        s[f"frac_skill_{system}_fdr"] = float((wt * rj)[ok].sum() / wt[ok].sum())
                        res[f"{var}_{system}_acc_{kind}_sig"] = res.get(f"{var}_{system}_acc_{kind}_sig", {})
                        res[f"{var}_{system}_acc_{kind}_sig"][(sm, j)] = rj
                    res.setdefault(f"{var}_diff_{kind}_sig", {})[(sm, j)] = rej
                    summ[key] = s
                    print(key, {k: round(v, 3) for k, v in s.items()}, flush=True)
                for system in ("emu", "e3sm"):
                    res.setdefault(f"{var}_{system}_acc_{kind}", {})[sm] = out[f"{system}_acc_{kind}"]
                res.setdefault(f"{var}_p_diff_{kind}", {})[sm] = pdiff
    # to netCDF
    ds = {}
    for k, v in res.items():
        if k.endswith("_sig"):
            arr = np.stack([np.stack([v[(sm, j)] for j in range(len(MWIN))]) for sm in L.SM]).astype(np.int8)
        else:
            arr = np.stack([v[sm] for sm in L.SM])
        ds[k] = (("start_month", "lead", "lat", "lon"), arr)
    mp = xr.Dataset(ds, coords=dict(start_month=list(L.SM), lead=list(MWIN), lat=C.LAT2, lon=C.LON2),
                    attrs=dict(description="A6 maps; *_sig = Benjamini-Hochberg FDR 0.10 rejections", nboot=a.nboot))
    mp.to_netcdf(f"{L.OUT}/a6_maps.nc.tmp")
    os.replace(f"{L.OUT}/a6_maps.nc.tmp", f"{L.OUT}/a6_maps.nc")
    # check against the set's own skill_maps.nc (eval/s2d/compute_skill.py)
    skp = f"{L.SKILL}/{L.SET_NAME}/skill_maps.nc"
    chk = None
    if os.path.exists(skp):
        sk = xr.open_dataset(skp)
        chk = float(np.nanmax(np.abs(sk["tas_init_acc_detr"].values - mp["tas_emu_acc_detr"].values)))
    irows, iinfo = indices_part()
    L.write_json(dict(description=__doc__, nboot=a.nboot, check_vs_skill_maps_nc_max_abs=chk, maps=summ,
                      indices_info=iinfo,
                      indices=[{k: (L.r4(v) if isinstance(v, float) else v) for k, v in r.items()} for r in irows]),
                 f"{L.OUT}/a6_maps.json")
    print("check vs skill_maps.nc", chk)
    plot(mp)


def plot(mp):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for var in VARS:
        fig, axes = plt.subplots(4, 3, figsize=(16, 12))
        for i, (sm, w) in enumerate(((5, "1-12"), (5, "13-24"), (11, "1-12"), (11, "13-24"))):
            e = mp[f"{var}_emu_acc_detr"].sel(start_month=sm, lead=w)
            x = mp[f"{var}_e3sm_acc_detr"].sel(start_month=sm, lead=w)
            sig = mp[f"{var}_diff_detr_sig"].sel(start_month=sm, lead=w)
            for j, (fld, ttl, cm, vr) in enumerate(((x, "E3SM", "RdBu_r", 1), (e, "emulator", "RdBu_r", 1),
                                                    (e - x, "emu − E3SM", "PuOr_r", 0.6))):
                ax = axes[i, j]
                im = ax.pcolormesh(mp.lon, mp.lat, fld, cmap=cm, vmin=-vr, vmax=vr, shading="auto")
                if j == 2:
                    yy, xx = np.nonzero(sig.values)
                    ax.scatter(mp.lon.values[xx], mp.lat.values[yy], s=0.6, c="k", marker=".")
                ax.set_title(f"{var} detrended ACC, {L.SM[sm]} starts, leads {w}: {ttl}", fontsize=8)
                ax.set_xticks([])
                ax.set_yticks([-60, 0, 60])
                fig.colorbar(im, ax=ax, shrink=0.8)
        fig.suptitle(f"A6: {var} detrended ACC maps, emulator set {L.SET_NAME}; dots = emu − E3SM significant (grid-point paired bootstrap, "
                     "Benjamini-Hochberg FDR 0.10)", fontsize=10)
        fig.tight_layout()
        fig.savefig(f"{L.OUT}/a6_map_{var}.png", dpi=105)
        plt.close(fig)


if __name__ == "__main__":
    main()
