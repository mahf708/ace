"""A7 (E13): DJF ENSO teleconnections in the hindcasts: tas / pr / sea-level pressure regressed on hindcast Niño3.4.

    python -I eval/diag/s2d_paper/a7_teleconnections.py --set <set>   (login node is fine; psl needs
                         out/s2d_paper/data/hindcast_emu_ps_<set>.nc and obs_psl.nc from extract_ps.py)
Writes eval/diag/out/s2d_paper/<set>/a7_teleconnections.{tsv,json}, a7_teleconnections.nc, a7_teleconnections.png.
Port (12-13) of O/scripts/s2d_paper/a7_teleconnections.py: paths, --set, PS cache per set (extract_ps.py replaces the
old heavy_extract.py census/era5psl caches, which no longer exist). When a set's raw monthly output has been pruned
(no PS cache can be regenerated without rerunning the hindcasts), its psl rows are NaN and the psl panel is blank.
Added: r_emu_rc3 / amp_emu_rc3, the same pattern statistics of the set against rc3 (when the set is not rc3).

Per system (emulator = the selected set; E3SM hindcasts), DJF of lead year 1 and 2: Nov starts leads 2-4 / 14-16, May starts
leads 8-10 / 20-22; all 39 starts. Ensemble-mean DJF anomalies (lead-dependent climatology over the starts), linearly
detrended in start year; regression map b(x) = cov(F(x), N) / var(N) per K of the ensemble-mean DJF Niño3.4 (hindcast
member indices). Observations: the same for every DJF 1980/81-2016/17 with HadISST Niño3.4, ERA5 tas and psl, GPCP v3.2
precipitation (from 1983/84).
Sea-level pressure: E3SM psl_em; the emulator writes no PSL, so its surface pressure PS is used OVER OCEAN ONLY
(landfrac2 < 0.1), where PS = PSL to within the hydrostatic correction of a zero-height surface; psl comparisons (obs,
E3SM, emulator) are all restricted to that ocean mask.
Scores per field and domain (global 60S-75N, PNA 20-75N 150E-60W, tropics 20S-20N): area-weighted centred pattern
correlation with obs and between emulator and E3SM; amplitude = area-weighted RMS of the regression map / that of obs.
"""
import os
import sys

import numpy as np
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib_paper as L  # noqa: E402

C = L.C
SEASONS = {"Nov_y1": (11, (2, 4)), "May_y1": (5, (8, 10)), "Nov_y2": (11, (14, 16)), "May_y2": (5, (20, 22))}
DOMAINS = {"global": ((-60, 75), (0, 360)), "PNA": ((20, 75), (150, 300)), "tropics": ((-20, 20), (0, 360))}


def regress(F, N):
    """F (n, lat, lon), N (n,) anomalies -> slope map."""
    Nc = N - N.mean()
    Fc = F - np.nanmean(F, 0)
    return np.nansum(Fc * Nc[:, None, None], 0) / (Nc ** 2).sum()


def detr(x, t):
    return L.detrend(L.anom(x), t)


def pattern_stats(m, o, mask):
    w = C.area2() * mask
    ok = np.isfinite(m) & np.isfinite(o) & (w > 0)
    if not ok.any():
        return np.nan, np.nan
    ww = w[ok] / w[ok].sum()
    mm, oo = m[ok] - (m[ok] * ww).sum(), o[ok] - (o[ok] * ww).sum()
    r = (ww * mm * oo).sum() / np.sqrt((ww * mm ** 2).sum() * (ww * oo ** 2).sum())
    amp = np.sqrt((ww * m[ok] ** 2).sum() / (ww * o[ok] ** 2).sum())
    return float(r), float(amp)


def ps_cache(system):
    name = L.SET_NAME if system == "emu" else L.REF_SET
    return f"{L.DATA}/hindcast_emu_ps_{name}.nc"


def model_maps(system, sm, leads_win):
    ds = L.system_ds(system, "main")
    sel = np.nonzero(ds["init_month"].values == sm)[0]
    yrs = ds["init_year"].values[sel]
    a, b = leads_win
    lw = slice(a - 1, b)  # lead index 0-based
    nino = np.nanmean(ds["nino34"].values[sel][:, lw], (1, 2))
    out = {"nino": detr(nino, yrs)}
    out["tas"] = detr(ds["tas_em"].values[sel][:, lw].mean(1).astype(np.float64), yrs)
    out["pr"] = detr(ds["pr_em"].values[sel][:, lw].mean(1).astype(np.float64), yrs)
    if system in ("emu", "rc3"):
        if os.path.exists(ps_cache(system)):
            pds = xr.open_dataset(ps_cache(system))
            assert (pds["init"].values == ds["init"].values).all()
            ps = pds["ps_em"].values[sel][:, lw].mean(1).astype(np.float64)
            out["psl"] = detr(ps / 100.0, yrs)  # hPa
        else:
            out["psl"] = np.full_like(out["tas"], np.nan)
    else:
        out["psl"] = detr(ds["psl_em"].values[sel][:, lw].mean(1).astype(np.float64) / 100.0, yrs)
    return {k: (regress(v, out["nino"]) if k != "nino" and np.isfinite(v).any() else
                (v if k == "nino" else np.full(v.shape[1:], np.nan))) for k, v in out.items()}, yrs


def obs_maps():
    obs = L.obs_ds("obs")
    psl = xr.open_dataset(f"{L.DATA}/obs_psl.nc")["psl"]
    ym = obs.ym.values

    def djf(series, y):  # DJF of winter y/y+1
        idx = [C.ym(y, 12), C.ym(y + 1, 1), C.ym(y + 1, 2)]
        return series.reindex(ym=idx).mean("ym", skipna=False).values

    years = list(range(1980, 2017))
    nino = np.array([djf(obs["nino34_hadisst"], y) for y in years], float)
    res = {}
    for name, da in (("tas", obs["tas"]), ("pr", obs["pr"]), ("psl", psl / 100.0)):
        F = np.stack([djf(da, y) for y in years]).astype(np.float64)
        ok = np.isfinite(F).reshape(len(years), -1).any(1) & np.isfinite(nino)
        yy = np.array(years)[ok]
        res[name] = regress(detr(F[ok], yy), detr(nino[ok], yy))
        res[f"{name}_years"] = f"{yy.min()}/{yy.min() + 1}-{yy.max()}/{yy.max() + 1} ({ok.sum()})"
    del ym
    return res


def main():
    a = L.parser(__doc__).parse_args()
    L.set_system(a.set)
    systems = ("emu", "e3sm") + (("rc3",) if L.has_ref() else ())
    lf = L.system_ds("e3sm", "main")["landfrac2"].values
    ocean = (lf < 0.1).astype(float)
    LA, LO = np.meshgrid(C.LAT2, C.LON2, indexing="ij")
    dmask = {k: ((LA >= a[0]) & (LA <= a[1]) & (LO >= b[0]) & (LO <= b[1])).astype(float) for k, (a, b) in DOMAINS.items()}
    ob = obs_maps()
    rows, maps = [], {}
    for sname, (sm, lw) in SEASONS.items():
        mm = {}
        for system in systems:
            mm[system], yrs = model_maps(system, sm, lw)
        for var in ("tas", "pr", "psl"):
            maps[f"obs_{var}"] = ob[var]
            for system in ("emu", "e3sm"):
                maps[f"{system}_{var}_{sname}"] = mm[system][var]
            for dom, dm in dmask.items():
                mask = dm * (ocean if var == "psl" else 1.0)
                re, ae = pattern_stats(mm["emu"][var], ob[var], mask)
                rx, ax = pattern_stats(mm["e3sm"][var], ob[var], mask)
                rex, aex = pattern_stats(mm["emu"][var], mm["e3sm"][var], mask)
                row = dict(season=sname, field=var, domain=dom, mask="ocean" if var == "psl" else "all",
                           r_emu_obs=re, amp_emu_obs=ae, r_e3sm_obs=rx, amp_e3sm_obs=ax, r_emu_e3sm=rex,
                           amp_emu_e3sm=aex, n_starts=len(yrs), obs_winters=ob[f"{var}_years"])
                if "rc3" in mm:
                    row["r_emu_rc3"], row["amp_emu_rc3"] = pattern_stats(mm["emu"][var], mm["rc3"][var], mask)
                rows.append(row)
        print(sname, [(r["field"], r["domain"], round(r["r_emu_obs"], 2), round(r["r_e3sm_obs"], 2), round(r["amp_emu_obs"], 2),
                       round(r["amp_e3sm_obs"], 2), round(r["r_emu_e3sm"], 2)) for r in rows if r["season"] == sname], flush=True)
    L.write_tsv(rows, f"{L.OUT}/a7_teleconnections.tsv")
    L.write_json(dict(description=__doc__, rows=rows), f"{L.OUT}/a7_teleconnections.json")
    xr.Dataset({k: (("lat", "lon"), v) for k, v in maps.items()}, coords=dict(lat=C.LAT2, lon=C.LON2)).to_netcdf(
        f"{L.OUT}/a7_teleconnections.nc")
    plot(maps, ocean)


def plot(maps, ocean):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 3, figsize=(16, 9.5))
    for i, (var, vr, unit) in enumerate((("tas", 1.5, "K/K"), ("pr", 2.0, "mm/day/K"), ("psl", 3.0, "hPa/K"))):
        for j, (lab, key) in enumerate((("observations (DJF 1980/81-2016/17)", f"obs_{var}"),
                                        ("E3SM hindcasts, Nov starts, DJF yr 1", f"e3sm_{var}_Nov_y1"),
                                        (f"emulator ({L.SET_NAME}), Nov starts, DJF yr 1", f"emu_{var}_Nov_y1"))):
            ax = axes[i, j]
            f = maps[key].copy()
            if var == "psl":
                f = np.where(ocean > 0, f, np.nan)
            im = ax.pcolormesh(L.C.LON2, L.C.LAT2, f, cmap="RdBu_r" if var != "pr" else "BrBG", vmin=-vr, vmax=vr,
                               shading="auto")
            ax.set_title(f"{var} regressed on Niño3.4 — {lab}", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([-60, 0, 60])
            fig.colorbar(im, ax=ax, shrink=0.8, label=unit)
    fig.suptitle("A7: DJF ENSO teleconnections (detrended regressions on DJF Niño3.4; ensemble means for the hindcasts; "
                 "psl over ocean only, emulator PS)", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{L.OUT}/a7_teleconnections.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
