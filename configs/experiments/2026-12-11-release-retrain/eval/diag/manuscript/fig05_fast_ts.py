"""Time series behind the fig05 fast-response ratio R_fast, and a check of its E3SM denominator.

R_fast (eval/co2.py) = trend 1990-2024 of ACE land T2m [hist - held] (AIMIP, prescribed 0101 SST/ice, CO2 input
transient vs held at 1990) / trend 1990-2024 of E3SM v3 piClim-histGHG_0101 land T2m (fixed preindustrial SST/ice,
one member) minus the piClim-control mean.

Checks drawn here:
  (a) the E3SM v3 histGHG series itself (one member, 1850-2024) and the E3SM-2-0 RFMIP fixed-SST runs on the NERSC
      CMIP6 mirror (piClim-histall, piClim-histaer, 3 members each, 1850-2014): ACE's only anthropogenic input is
      global_mean_co2, so its [hist - held] response could correspond to all anthropogenic forcing, not GHG only.
  (b) the ACE [hist - held] series per atmosphere (2 seeds each) next to the E3SM fast series, anomalies vs 1990-1994.
  (c) the raw hist and held arms for each atmosphere, with the E3SM 0101 coupled truth.
  (d) control-run noise: spread of OLS trends over 35-yr (and 25-yr) windows of the piClim-control runs.
Land = LANDFRAC (sftlf) >= 0.5 north of 60S, cos-lat weights (same as eval/co2.py). Login-node CPU, ~5 min.
Outputs eval/diag/out/manuscript/fig05_fast_ts.{png,pdf,md,json}.
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import netCDF4  # noqa: E402
import numpy as np  # noqa: E402

N = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, f"{N}/eval")
import co2 as C2  # noqa: E402

OUT = f"{N}/eval/diag/out/manuscript"
RUNS = f"{N}/eval/runs"
V3REF = f"{N}/eval/ref/co2/piclim_land.npz"
CM = "/global/cfs/cdirs/m3522/cmip6/CMIP6"
E2 = f"{CM}/RFMIP/E3SM-Project/E3SM-2-0"
SFTLF = f"{CM}/CMIP/E3SM-Project/E3SM-2-0/amip/r1i1p1f1/fx/sftlf"
CACHE = f"{OUT}/fig05_fast_ts_e3sm2.npz"
ATMS = ["arc3", "a3e6", "abD2e4", "abS2e4"]
COL = {"arc3": "C0", "a3e6": "C1", "abD2e4": "C2", "abS2e4": "C3"}


def ols(y, t):
    """slope (K/dec), SE with AR1 inflation (as eval/co2.py trend)."""
    return C2.trend(np.asarray(y, float), np.asarray(t, float))[:2]


def e3sm2_land():
    if os.path.exists(CACHE):
        return dict(np.load(CACHE))
    f = sorted(glob.glob(f"{SFTLF}/*/*/*.nc"))[0]
    with netCDF4.Dataset(f) as d:
        lat = np.asarray(d["lat"][:], float)
        lf = np.asarray(d["sftlf"][:], float) / 100.0
    w = np.cos(np.deg2rad(lat))[:, None] * ((lf >= 0.5) & (lat[:, None] > -60))
    res = {}
    for exp in ("piClim-histall", "piClim-histaer", "piClim-control"):
        for m in sorted(glob.glob(f"{E2}/{exp}/r*")):
            ann = {}
            for fn in sorted(glob.glob(f"{m}/Amon/tas/*/*/*.nc")):
                y0 = int(fn.rsplit("_", 1)[-1][:4])
                if exp != "piClim-control" and y0 < 1900:
                    continue
                with netCDF4.Dataset(fn) as d:
                    x = np.asarray(d["tas"][:], float)
                s = (x * w[None]).sum((1, 2)) / w.sum()
                for i in range(len(s) // 12):
                    ann[y0 + i] = s[12 * i:12 * i + 12].mean()
            ys = sorted(ann)
            k = f"{exp}_{os.path.basename(m)}"
            res[f"{k}_years"], res[f"{k}_land"] = np.array(ys), np.array([ann[y] for y in ys])
            print("read", k, ys[0], ys[-1], flush=True)
    np.savez(CACHE, **res)
    return res


def ace(tok):
    """per seed: (hist, held, truth) annual land T2m 1990-2029."""
    H = [C2.reduce_aimip(r) for r in sorted(glob.glob(f"{RUNS}/co2-aimip-{tok}-hist-s*"))]
    E = [C2.reduce_aimip(r) for r in sorted(glob.glob(f"{RUNS}/co2-aimip-{tok}-held-s*"))]
    s = lambda r, src: C2._ser(r, "map", src, 1990, 2029, key="Tat2m_land")  # noqa: E731
    return np.array([s(r, "pred") for r in H]), np.array([s(r, "pred") for r in E]), s(H[0], "targ")


def window_trends(x, n):
    t = np.arange(len(x), dtype=float)
    return np.array([ols(x[i:i + n], t[i:i + n])[0] for i in range(len(x) - n + 1)])


def main():
    v3 = dict(np.load(V3REF))
    hy, hl = v3["piClim-histGHG_0101_years"], v3["piClim-histGHG_0101_land"]
    cl = v3["piClim-control_land"]
    v3a = hl - cl.mean()
    e2 = e3sm2_land()
    e2c = e2["piClim-control_r1i1p1f1_land"]

    def e2mean(exp):
        ks = sorted(k[:-6] for k in e2 if k.startswith(exp) and k.endswith("_years"))
        ys = e2[f"{ks[0]}_years"]
        arr = np.array([e2[f"{k}_land"] for k in ks]) - e2c.mean()
        return ys, arr

    ally, alla = e2mean("piClim-histall")
    aery, aera = e2mean("piClim-histaer")
    t35, t25 = np.arange(1990, 2025.0), np.arange(1990, 2015.0)
    s35, s25 = (hy >= 1990) & (hy <= 2024), (hy >= 1990) & (hy <= 2014)
    s25a = (ally >= 1990) & (ally <= 2014)
    tab = {}
    tab["E3SM v3 piClim-histGHG (1 member)"] = dict(w35=ols(v3a[s35], t35), w25=ols(v3a[s25], t25))
    for nm, arr in (("E3SM-2-0 piClim-histall", alla), ("E3SM-2-0 piClim-histaer", aera),
                    ("E3SM-2-0 histall - histaer (non-aerosol)", alla - aera)):
        per = [ols(a[s25a], t25)[0] for a in arr]
        mn = ols(arr.mean(0)[s25a], t25)
        tab[nm + f" ({len(arr)} members)"] = dict(w25=mn, w25_members=per)
    A = {}
    for tok in ATMS:
        hi, he, tr_ = ace(tok)
        d = hi - he
        A[tok] = dict(hist=hi, held=he, truth=tr_, diff=d)
        tab[f"ACE {tok} [hist - held] ({len(d)} seeds)"] = dict(
            w35=ols(d.mean(0)[:35], t35), w25=ols(d.mean(0)[:25], t25),
            w35_seeds=[ols(x[:35], t35)[0] for x in d])
    tr35 = ols(A["arc3"]["truth"][:35], t35)
    tab["E3SM 0101 coupled land T2m (truth, total)"] = dict(w35=tr35, w25=ols(A["arc3"]["truth"][:25], t25))
    noise = {"v3 control 35-yr": window_trends(cl, 35), "v3 control 25-yr": window_trends(cl, 25),
             "E3SM-2-0 control 25-yr": window_trends(e2c, 25)}

    # ---- figure
    fig, ax = plt.subplots(2, 2, figsize=(13, 8.5))
    a = ax[0, 0]
    a.plot(hy, v3a, color="k", lw=0.6, alpha=0.5)
    a.plot(hy[4:-4], np.convolve(v3a, np.ones(9) / 9, "valid"), color="k", lw=2, label="E3SM v3 piClim-histGHG (1 mem), 9-yr mean")
    for arr, ys, c, nm in ((alla, ally, "C4", "E3SM-2-0 piClim-histall"), (aera, aery, "C5", "E3SM-2-0 piClim-histaer")):
        for x in arr:
            a.plot(ys, x, color=c, lw=0.4, alpha=0.4)
        m = arr.mean(0)
        a.plot(ys[4:-4], np.convolve(m, np.ones(9) / 9, "valid"), color=c, lw=2, label=f"{nm} ({len(arr)}-mem mean), 9-yr")
    a.axvspan(1990, 2024, color="0.9", zorder=0)
    a.axhline(0, color="0.5", lw=0.5)
    a.set(xlim=(1900, 2025), ylabel="land T2m minus control mean (K)",
          title="(a) E3SM fixed-SST land T2m (preindustrial SST/ice)")
    a.legend(fontsize=7, loc="upper left")

    a = ax[0, 1]
    base = lambda x: x - np.nanmean(x[:5])  # noqa: E731
    yy = np.arange(1990, 2030)
    for tok in ATMS:
        d = A[tok]["diff"]
        for x in d:
            a.plot(yy, base(x), color=COL[tok], lw=0.5, alpha=0.35)
        sl = tab[f"ACE {tok} [hist - held] ({len(d)} seeds)"]["w35"][0]
        a.plot(yy, base(d.mean(0)), color=COL[tok], lw=2, label=f"ACE {tok} hist-held ({sl:+.3f} K/dec)")
    sl = tab["E3SM v3 piClim-histGHG (1 member)"]["w35"][0]
    a.plot(hy[s35], base(v3a[s35]), color="k", lw=2, label=f"E3SM v3 histGHG - ctl ({sl:+.3f} K/dec)")
    sl2 = tab["E3SM-2-0 piClim-histall (3 members)"]["w25"][0]
    a.plot(ally[s25a], base(alla.mean(0)[s25a]), color="C4", lw=2, label=f"E3SM-2-0 histall - ctl, 1990-2014 ({sl2:+.3f})")
    a.axhline(0, color="0.5", lw=0.5)
    a.axvline(2024.5, color="0.5", ls=":", lw=0.8)
    a.set(xlim=(1990, 2029), ylabel="K (anomaly vs 1990-1994)",
          title="(b) fast (fixed-SST) land T2m response: ACE CO2-input effect vs E3SM")
    a.legend(fontsize=7, loc="upper left")

    a = ax[1, 0]
    a.plot(yy, base(A["arc3"]["truth"]), color="k", lw=2, label="E3SM 0101 coupled (truth)")
    for tok in ATMS:
        a.plot(yy, base(A[tok]["hist"].mean(0)), color=COL[tok], lw=1.6, label=f"{tok} hist")
        a.plot(yy, base(A[tok]["held"].mean(0)), color=COL[tok], lw=1.6, ls="--", label=f"{tok} held (CO2 at 1990)")
    a.set(xlim=(1990, 2029), ylabel="land T2m anomaly vs 1990-1994 (K)",
          title="(c) AIMIP arms (prescribed 0101 SST/ice), seed means")
    a.legend(fontsize=6.5, ncol=2, loc="upper left")

    a = ax[1, 1]
    bins = np.linspace(-0.25, 0.25, 41)
    for (nm, x), c in zip(noise.items(), ("k", "0.5", "C4")):
        a.hist(x, bins=bins, histtype="step", color=c, lw=1.5, label=f"{nm} trends (n={len(x)}, sd {x.std():.3f})")
    a.axvline(tab["E3SM v3 piClim-histGHG (1 member)"]["w35"][0], color="k", ls="--", label="v3 histGHG 1990-2024")
    a.axvline(tab["E3SM-2-0 piClim-histall (3 members)"]["w25"][0], color="C4", ls="--", label="E3SM-2-0 histall 1990-2014")
    for tok in ATMS:
        a.axvline(tab[f"ACE {tok} [hist - held] ({len(A[tok]['diff'])} seeds)"]["w35"][0], color=COL[tok], lw=1)
    a.set(xlabel="land T2m trend (K/dec)", ylabel="count",
          title="(d) control trend noise vs denominators\n(thin colored: ACE numerators W35)")
    a.legend(fontsize=7)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/fig05_fast_ts.{ext}", dpi=150)

    # ---- table
    L = ["# fig05 R_fast: underlying time series and the E3SM denominator", "",
         "Land T2m OLS trends (K/dec, +- SE with AR1 inflation). W35 = 1990-2024, W25 = 1990-2014 (E3SM-2-0 runs end 2014).", "",
         "| series | W35 | W25 | members / seeds |", "|---|---|---|---|"]
    f = lambda v: f"{v[0]:+.3f} +- {v[1]:.3f}" if v is not None else "-"  # noqa: E731
    for k, v in tab.items():
        mem = v.get("w25_members") or v.get("w35_seeds")
        L.append(f"| {k} | {f(v.get('w35'))} | {f(v.get('w25'))} | {', '.join(f'{x:+.3f}' for x in mem) if mem else ''} |")
    L += ["", "Control trend noise (sd of OLS trends over all windows of that length; overlapping windows):"]
    L += [f"- {k}: sd {x.std():.3f} K/dec, n = {len(x)}" for k, x in noise.items()]
    L += ["", "R_fast alternatives (ACE [hist-held] trend / E3SM fast trend):", "",
          "| atm | / v3 histGHG W35 (as published) | / v3 histGHG W25 | / E3SM-2-0 histall W25 | / E3SM-2-0 histall-histaer W25 |",
          "|---|---|---|---|---|"]
    dv35 = tab["E3SM v3 piClim-histGHG (1 member)"]["w35"][0]
    dv25 = tab["E3SM v3 piClim-histGHG (1 member)"]["w25"][0]
    da25 = tab["E3SM-2-0 piClim-histall (3 members)"]["w25"][0]
    dn25 = tab["E3SM-2-0 histall - histaer (non-aerosol) (3 members)"]["w25"][0]
    for tok in ATMS:
        v = tab[f"ACE {tok} [hist - held] ({len(A[tok]['diff'])} seeds)"]
        L.append(f"| {tok} | {v['w35'][0] / dv35:.2f} | {v['w25'][0] / dv25:.2f} | {v['w25'][0] / da25:.2f} | {v['w25'][0] / dn25:.2f} |")
    # window / volcanic sensitivity of the denominators (piClim-histall includes volcanic forcing: Pinatubo 1991
    # cools land under fixed SST at the start of the 1990-2014 window and inflates that trend)
    L += ["", "Denominator robustness (land T2m trend, K/dec +- SE; E3SM-2-0 = 3-member means):", "",
          "| window | E3SM-2-0 histall | E3SM-2-0 histaer | E3SM-2-0 histall - histaer | E3SM v3 histGHG |", "|---|---|---|---|---|"]
    volc = [1963, 1964, 1965, 1982, 1983, 1984, 1991, 1992, 1993, 1994]
    for lab, y0, y1, drop in (("1990-2014", 1990, 2014, []), ("1990-2014, 1991-1995 dropped", 1990, 2014, list(range(1991, 1996))),
                              ("1996-2014", 1996, 2014, []), ("1970-2014", 1970, 2014, []),
                              ("1960-2014, volcanic years dropped", 1960, 2014, volc), ("1960-2024 (v3 only)", 1960, 2024, [])):
        def T(x, yy):
            s = (yy >= y0) & (yy <= y1) & ~np.isin(yy, drop)
            return f(ols(x[s], yy[s])) if s.sum() > 5 and yy[s].max() >= y1 - 1 else "-"
        L.append(f"| {lab} | {T(alla.mean(0), ally)} | {T(aera.mean(0), aery)} | {T((alla - aera).mean(0), ally)} | {T(v3a, hy)} |")
    open(f"{OUT}/fig05_fast_ts.md", "w").write("\n".join(L) + "\n")
    json.dump({k: {kk: (list(map(float, vv)) if hasattr(vv, "__len__") else vv) for kk, vv in v.items()} for k, v in tab.items()},
              open(f"{OUT}/fig05_fast_ts.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
