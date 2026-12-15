#!/usr/bin/env python3
"""Fig. 4 analogue (manuscript make_overview_figures.py heat_uptake()) and the SI ohc_toa.png analogue, on the
retrain's uninterrupted 1940-2064 runs roll-<SYS>-m1..8 (one 0101 1940 state, 8 seeds).

Definition (verbatim from the old O/scripts/e3smv3_gap/a3_ohc_toa.py, which made evidence/runs/e3smv3-gap/ohc_toa.json):
  OHC_k = rho cp dz_k sum(T_k area) over finite cells of coarse level k (19 levels, interfaces 0..6380 m),
  rho cp = 1026 x 3996; 0-700 m = levels to 530 m + 170/490 of the 530-1020 m level; 0-2000 m = levels to 1980 m +
  20/840 of the 1980-2820 m level; full depth = all 19. Annual means = mean of the 12 monthly values.
  OHU = OLS slope of annual OHC over the window / (365 d) / (4 pi R^2): W m-2 of Earth's surface.
  dOHC_1990_2022 = mean 2020-24 minus mean 1988-92 (1e23 J).
Inputs, in order of preference
  "cache"  eval/diag/cache/roll-<SYS>-m<k>.npz (eval/diag/collect.py: ohc_lev = monthly sum T_k x area, global box),
           E3SM 0101 = roll-rc3-m1.target.npz. This is exactly the old input path (rollouts-deep collect caches).
  "annual" ocean/annual_diagnostics.nc (fme annual global means of temperatureCoarsened_k) x the wet area of level k
           (eval/metrics.py _level_areas) - the scorer's OHC. Used only when a cache is missing; it gives E3SM 0101
           ~1 % below the cache path (0.357 vs 0.360 W m-2 full depth, 1970-2014), so the band is reported per source.
  Native E3SM (5 original members 0051..0251, full-depth MPAS ohc, post/ocn/glb on CFS, read-only, tiny files): as old.
  Net TOA: emulator and 0101 target = atmosphere/annual_diagnostics.nc net_energy_flux_toa_into_atmosphere (old: the
           6-hourly mean_diagnostics, averaged; both are the same fme quantity); LE25 = eval/ref/diag/le_series.npz
           (glb FSNTOA - FLUT 1940-2024, rtmt 2031-2050), the same 25 members as the old le_series.
    python -I eval/diag/manuscript/fig04_heat_uptake.py [--source auto|cache|annual]    (login node: seconds with
                                                                                      either source)
Writes out/manuscript/fig04_heat_uptake.{png,pdf}, ohc_toa_si.{png,pdf}, fig04_heat_uptake.json, fig04_heat_uptake.tsv
"""
import argparse
import glob
import os
import sys

import numpy as np
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import style as S  # noqa: E402
from style import plt, BLUE, ORANGE, GREY  # noqa: E402

sys.path.insert(0, str(S.EVAL))
import metrics as M  # noqa: E402  (constants and _level_areas only)

IDEPTH = np.array([0, 20, 30, 40, 50, 80, 110, 140, 170, 230, 410, 530, 1020, 1080, 1720, 1980, 2820, 3380, 4620, 6380.0])
DZ = np.diff(IDEPTH)
RHO_CP = 1026.0 * 3996.0
A_EARTH = 4 * np.pi * 6371.0e3 ** 2
SEC_YR = 365.0 * 86400.0
W = {"0-700 m": np.r_[np.ones(11), 170 / 490, np.zeros(7)], "0-2000 m": np.r_[np.ones(15), 20 / 840, np.zeros(3)],
     "full depth": np.ones(19)}
WINS = [(1970, 2014), (1990, 2024), (1955, 2014), (2015, 2063)]
NMEM = 8
CFS = "/global/cfs/cdirs/e3smdata/simulations"
ORIG = ["0051", "0101", "0151", "0201", "0251"]
assert np.allclose(DZ, M.DZ) and RHO_CP == M.RHO_CP


def ohu(ys, a, y0, y1):
    k = (ys >= y0) & (ys <= y1)
    return np.polyfit(ys[k], np.asarray(a)[..., k].T, 1)[0] / SEC_YR / A_EARTH


def docc(ys, a):
    return (a[..., (ys >= 2020) & (ys <= 2024)].mean(-1) - a[..., (ys >= 1988) & (ys <= 1992)].mean(-1)) / 1e23


# ------------------------------------------------------------------------------------------------- readers
def from_cache(path):
    """(years, ohc_lev (ny, 19) J, toa (ny,)) from a collect.py npz; annual = mean of 12 months (full years only)."""
    z = np.load(path)
    ym = z["ym"]
    ys = np.array(sorted({y for y in ym[:, 0] if (ym[:, 0] == y).sum() == 12}))
    lev = z["ohc_lev"][:, :, 0].astype(np.float64)                     # (nm, 19) K m2
    lev = np.stack([np.nanmean(lev[ym[:, 0] == y], 0) for y in ys]) * DZ * RHO_CP
    toa = np.array([np.nanmean(z["toa_net"][ym[:, 0] == y]) for y in ys])
    return ys, lev, toa


_AREA = {}


def from_annual(run, src):
    if "a" not in _AREA:
        _AREA["a"] = M._level_areas(str(S.RUNS / run))
    o = xr.open_dataset(S.RUNS / run / "ocean" / "annual_diagnostics.nc")
    a = xr.open_dataset(S.RUNS / run / "atmosphere" / "annual_diagnostics.nc")
    ys = o.year.values.astype(int)
    lev = np.stack([o[f"temperatureCoarsened_{k}"].sel(source=src).values[0].astype(np.float64) * _AREA["a"][k]
                    for k in range(19)], -1) * DZ * RHO_CP
    toa = a["net_energy_flux_toa_into_atmosphere"].sel(source=src).values[0].astype(np.float64)
    assert np.array_equal(a.year.values, o.year.values)
    return ys, lev, toa


def load_system(sysname, source):
    runs = [f"roll-{sysname}-m{k}" for k in range(1, NMEM + 1)]
    for r in runs:
        assert (S.RUNS / r / "DONE").exists(), r
    have = all((S.CACHE / f"{r}.npz").exists() for r in runs)
    use = "cache" if (source == "cache" or (source == "auto" and have)) else "annual"
    out = [from_cache(S.CACHE / f"{r}.npz") if use == "cache" else from_annual(r, "prediction") for r in runs]
    ys = out[0][0]
    assert all(np.array_equal(o[0], ys) for o in out)
    return use, ys, np.stack([o[1] for o in out]), np.stack([o[2] for o in out])


def load_e3sm(source):
    t = S.CACHE / "roll-rc3-m1.target.npz"
    if source == "cache" or (source == "auto" and t.exists()):
        return ("cache",) + from_cache(t)
    ys, lev, toa = from_annual("roll-rc3-m1", "target")
    ys2, lev2, _ = from_annual("roll-a3e6-orc3-m1", "target")
    assert np.allclose(lev, lev2, rtol=1e-6), "0101 targets differ between systems"
    return ("annual", ys, lev, toa)


def native_orig():
    """Full-depth MPAS ohc of the 5 original members (J), annual, years from 1850 (as old e3sm_refs/a3_ohc_toa)."""
    cache = S.OUT / "cache_native_ohc.npz"
    if cache.exists():
        z = np.load(cache)
        return z["years"], z["ohc"]
    import netCDF4 as nc
    rows = []
    for m in ORIG:
        fs = sorted(glob.glob(f"{CFS}/v3.LR.historical_{m}/post/ocn/glb/ts/monthly/5yr/mpaso.glb.*.nc"))
        x = np.concatenate([np.asarray(nc.Dataset(f)["ohc"][:], float).ravel() for f in fs])
        rows.append(x)
    L = min(len(x) for x in rows)
    nat = np.stack([x[:L] for x in rows])
    ny = L // 12
    a = nat[:, :ny * 12].reshape(len(ORIG), ny, 12).mean(2)
    ys = 1850 + np.arange(ny)
    np.savez(cache, years=ys, ohc=a)
    return ys, a


def le_toa():
    z = np.load(S.EVAL / "ref" / "diag" / "le_series.npz")
    return z["years"], z["ntoa"], z["years_2031"], z["rtmt_2031"]


# ------------------------------------------------------------------------------------------------- compute
def compute(source):
    ev = S.evidence_json("runs/e3smv3-gap/ohc_toa.json")
    res = {"definition": __doc__.split("Inputs")[0].strip(), "systems": {}, "E3SM_0101_coarse": {}, "old": {},
           "native_5orig": {}, "toa": {}}
    data = {}
    for s in S.SYSTEMS:
        use, ys, lev, toa = load_system(s, source)
        data[s] = (ys, lev, toa)
        res["systems"][s] = {"source": use, "members": [f"roll-{s}-m{k}" for k in range(1, NMEM + 1)], "ohc": {}}
    use_e, ye, leve, toae = load_e3sm(source)
    data["E3SM"] = (ye, leve, toae)
    res["E3SM_0101_coarse"]["source"] = use_e
    yn, nat = native_orig()
    for b, w in W.items():
        for a, c in WINS:
            key = f"OHU_Wm2_{a}_{c}"
            for s in S.SYSTEMS:
                ys, lev, _ = data[s]
                v = ohu(ys, lev @ w, a, c)
                e = float(ohu(ye, leve @ w, a, c))
                d = res["systems"][s]["ohc"].setdefault(b, {})
                d[key] = S.rng(v)
                d[key]["members"] = [float(x) for x in v]
                d[key]["ratio_to_0101"] = d[key]["mean"] / e
            res["E3SM_0101_coarse"].setdefault(b, {})[key] = float(ohu(ye, leve @ w, a, c))
            o = ev["ohc"][b][key]
            res["old"].setdefault(b, {})[key] = {k: o[k] for k in ("m1_8", "m1_25", "ramp_8", "E3SM_0101_coarse")}
            if b == "full depth" and c <= 2024:
                res["native_5orig"][key] = S.rng(ohu(yn, nat, a, c))
                res["old"][b][key]["E3SM_native_5orig"] = o["E3SM_native_5orig"]
        for s in S.SYSTEMS:
            ys, lev, _ = data[s]
            res["systems"][s]["ohc"][b]["dOHC_1990_2022_1e23J"] = S.rng(docc(ys, lev @ w))
        res["E3SM_0101_coarse"][b]["dOHC_1990_2022_1e23J"] = float(docc(ye, leve @ w))
        res["old"][b]["dOHC_1990_2022_1e23J"] = {k: v for k, v in ev["ohc"][b]["dOHC_1990_2022_1e23J"].items()
                                                 if k in ("m1_8", "E3SM_0101_coarse", "E3SM_native_5orig")}
    res["native_5orig"]["dOHC_1990_2022_1e23J"] = S.rng(docc(yn, nat))
    # TOA
    yl, le, y31, rt31 = le_toa()
    for a, c in ((1985, 2014), (2001, 2014), (2005, 2024), (1950, 1979), (2031, 2050)):
        r = {}
        for s in S.SYSTEMS:
            ys, _, toa = data[s]
            k = (ys >= a) & (ys <= c)
            r[s] = S.rng(toa[:, k].mean(1))
        k = (ye >= a) & (ye <= c)
        r["E3SM_0101_target"] = float(toa_e(data)[k].mean())
        if c <= 2024:
            kl = (yl >= a) & (yl <= c)
            r["LE25"] = S.rng(le[:, kl].mean(1))
        else:
            r["LE25_rtmt"] = S.rng(rt31.mean(1))
        ok = ev["toa"].get(f"{a}_{c}", {})
        r["old"] = {k: ok[k] for k in ("m1_8", "m1_25", "ramp_8", "E3SM_0101_aigo") if k in ok}
        res["toa"][f"{a}_{c}"] = r
    return res, data, (yn, nat), (yl, le, y31, rt31)


def toa_e(data):
    return data["E3SM"][2]


# ------------------------------------------------------------------------------------------------- figures
def fig_main(res):
    labels = ["0–700 m", "0–2000 m", "Full depth"]
    keys = list(W)
    key = "OHU_Wm2_1970_2014"
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    series = [("old", "m1_25", "Earlier configuration, no ramp (25; manuscript)", BLUE, -.27, .45),
              ("old", "ramp_8", "Earlier rc3 freezing-point ramp (8; manuscript)", ORANGE, -.13, .45)]
    for s, dy in zip(S.SYSTEMS, (.04, .18)):
        series.append(("new", s, f"{S.LABEL[s]} (8)", S.SYSCOL[s], dy, 1.0))
    for kind, field, label, col, dy, alpha in series:
        for i, k in enumerate(keys):
            d = res["old"][k][key][field] if kind == "old" else res["systems"][field]["ohc"][k][key]
            ax.errorbar(d["mean"], i + dy, xerr=[[d["mean"] - d["min"]], [d["max"] - d["mean"]]], fmt="o", color=col,
                        capsize=3, lw=1.6, alpha=alpha, label=label if i == 0 else None)
    new = [res["E3SM_0101_coarse"][k][key] for k in keys]
    old = [res["old"][k][key]["E3SM_0101_coarse"] for k in keys]
    ax.scatter(new, np.arange(3) - .05, marker="D", s=45, color=GREY, zorder=5,
               label=f"E3SM 0101, common coarsened definition (recomputed, {res['E3SM_0101_coarse']['source']})")
    ax.scatter(old, np.arange(3) - .05, marker="D", s=45, facecolor="none", edgecolor=GREY, zorder=5,
               label="E3SM 0101 (manuscript value)")
    ax.set(yticks=np.arange(3), yticklabels=labels, xlim=(.15, .60),
           xlabel="1970–2014 heat uptake (W m$^{-2}$ of Earth's surface)")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.18)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), frameon=False, fontsize=10.5)
    fig.tight_layout()
    S.save(fig, "fig04_heat_uptake")


def fig_si(res, data, nat, le):
    """SI ohc_toa.png analogue: (a) OHC 0-700/0-2000 m, (b) full depth incl. native E3SM, (c) net TOA vs LE25."""
    yn, natA = nat
    yl, leA, y31, rt31 = le
    base = lambda Y, A: A - A[..., (Y >= 1960) & (Y <= 1969)].mean(-1, keepdims=True)  # noqa: E731
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    ye, leve, toae = data["E3SM"]
    for s in S.SYSTEMS:
        ys, lev, toa = data[s]
        col = S.SYSCOL[s]
        for nm, ls in (("0-700 m", "-"), ("0-2000 m", "-.")):
            a = base(ys, lev @ W[nm]) / 1e23
            ax[0].fill_between(ys, a.min(0), a.max(0), color=col, alpha=0.15, lw=0)
            ax[0].plot(ys, a.mean(0), color=col, lw=1.8, ls=ls, label=f"{s} {nm} (8, range)")
        a = base(ys, lev @ W["full depth"]) / 1e23
        ax[1].fill_between(ys, a.min(0), a.max(0), color=col, alpha=0.18, lw=0)
        ax[1].plot(ys, a.mean(0), color=col, lw=2, label=f"{s} full depth (8, range)")
        ax[2].fill_between(ys, toa.min(0), toa.max(0), color=col, alpha=0.18, lw=0)
        ax[2].plot(ys, toa.mean(0), color=col, lw=1.6, label=f"{s} (8, mean, min-max)")
    for nm, ls in (("0-700 m", "-"), ("0-2000 m", "-.")):
        ax[0].plot(ye, base(ye, leve @ W[nm]) / 1e23, color="k", ls=ls, lw=1.1, label=f"E3SM 0101 {nm}")
    ax[0].set_ylabel("OHC anomaly vs 1960-69 ($10^{23}$ J)")
    ax[0].set_title("(a) OHC by depth (coarse levels)", fontsize=13)
    ax[0].legend(fontsize=8)
    ax[1].plot(ye, base(ye, leve @ W["full depth"]) / 1e23, "k--", lw=1.2, label="E3SM 0101 coarse levels")
    b = base(yn, natA) / 1e23
    kk = yn >= 1940
    ax[1].fill_between(yn[kk], b[:, kk].min(0), b[:, kk].max(0), color="#b2182b", alpha=0.2, lw=0)
    ax[1].plot(yn[kk], b[:, kk].mean(0), color="#b2182b", lw=2, label="E3SM 5 members, native MPAS ohc (range)")
    ax[1].set_title("(b) Full-depth OHC", fontsize=13)
    ax[1].legend(fontsize=8)
    kl = yl >= 1940
    ax[2].fill_between(yl[kl], leA[:, kl].min(0), leA[:, kl].max(0), color="0.6", alpha=0.35, lw=0,
                       label="E3SMv3 LE 25 (min-max)")
    ax[2].plot(yl[kl], leA[:, kl].mean(0), color="0.3", lw=1.5, label="LE mean")
    ax[2].fill_between(y31, rt31.min(0), rt31.max(0), color="0.6", alpha=0.35, lw=0)
    ax[2].plot(y31, rt31.mean(0), color="0.3", lw=1.5)
    ax[2].plot(ye, toae, "k", lw=0.8, label="E3SM 0101 (aigo target)")
    ax[2].axhline(0, color="0.5", lw=0.5)
    ax[2].set_ylabel("net TOA (W m$^{-2}$)")
    ax[2].set_title("(c) Net TOA flux, annual", fontsize=13)
    ax[2].legend(fontsize=8, loc="upper left")
    for a in ax:
        a.tick_params(labelsize=11)
    fig.tight_layout()
    S.save(fig, "ohc_toa_si")


def table(res):
    key = "OHU_Wm2_1970_2014"
    with open(S.OUT / "fig04_heat_uptake.tsv", "w") as f:
        f.write("band\twindow\told_noramp_m1_25\told_noramp_m1_8\told_rc3ramp_8\told_E3SM0101\tE3SM0101_recomputed"
                + "".join(f"\t{s}_mean\t{s}_min\t{s}_max\t{s}_ratio0101" for s in S.SYSTEMS) + "\n")
        for b in W:
            for a, c in WINS:
                key = f"OHU_Wm2_{a}_{c}"
                o = res["old"][b][key]
                row = [b, f"{a}-{c}", o["m1_25"]["mean"], o["m1_8"]["mean"], o["ramp_8"]["mean"],
                       o["E3SM_0101_coarse"], res["E3SM_0101_coarse"][b][key]]
                for s in S.SYSTEMS:
                    d = res["systems"][s]["ohc"][b][key]
                    row += [d["mean"], d["min"], d["max"], d["ratio_to_0101"]]
                f.write("\t".join(x if isinstance(x, str) else f"{x:.4f}" for x in row) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["auto", "cache", "annual"], default="auto")
    a = ap.parse_args()
    res, data, nat, le = compute(a.source)
    S.dump(res, "fig04_heat_uptake.json")
    table(res)
    fig_main(res)
    fig_si(res, data, nat, le)
    key = "OHU_Wm2_1970_2014"
    print("sources:", {s: res["systems"][s]["source"] for s in S.SYSTEMS}, "E3SM:", res["E3SM_0101_coarse"]["source"])
    for b in W:
        print(b, "E3SM0101 %.4f (old %.4f)" % (res["E3SM_0101_coarse"][b][key], res["old"][b][key]["E3SM_0101_coarse"]),
              " ".join("%s %.4f [%.4f, %.4f]" % (s, *(res["systems"][s]["ohc"][b][key][x] for x in ("mean", "min", "max")))
                       for s in S.SYSTEMS),
              "| old ramp_8 %.4f m1_8 %.4f m1_25 %.4f" % tuple(res["old"][b][key][x]["mean"] for x in ("ramp_8", "m1_8", "m1_25")))
    print("native 5orig 1970-2014 full:", res["native_5orig"][key], "old:", res["old"]["full depth"][key]["E3SM_native_5orig"])
    print("TOA 1985-2014:", {k: (v["mean"] if isinstance(v, dict) and "mean" in v else v) for k, v in res["toa"]["1985_2014"].items()})


if __name__ == "__main__":
    main()
