"""fig05 R_fast denominator with E3SM v3's own RFMIP-like fixed-SST runs (3 members each).

Source: v3.LR.piClim-{histall,histGHG}_{0101,0151,0201}, piClim-histaer_0201 (histaer 0101/0151 archived without
post-processed output), piClim-control (iceini), all by Wuyin Lin, NERSC HPSS
/home/projects/e3sm/www/CoupledSystem/E3SMv3/LR; TREFHT 5-yr zppy time series streamed out 12-15 (xfer 63247804) to
CFS runs/deep/w6-co2/e3sm/piClim-<exp>_<mem>/. Land = LANDFRAC >= 0.5 north of 60S (piClim-control), cos-lat.
Numerator = ACE AIMIP [hist - held] land T2m trend (eval/co2.py, 2 seeds per atmosphere). The emulator's only
anthropogenic input is global_mean_co2 (a proxy for all anthropogenic forcing in its training data) and it has no
volcanic input, so the candidate denominators are: GHG-only (published), all forcing, and all forcing with the
volcanic-affected years dropped. Outputs eval/diag/out/manuscript/fig05_fast_ts_v3.{png,pdf,md,json}.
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig05_fast_ts as F  # noqa: E402

B = "/global/cfs/cdirs/m5451/mahf708/hist-v2026.10/runs/deep/w6-co2/e3sm"
CACHE = f"{F.OUT}/fig05_fast_ts_v3.npz"
EXPS = {"histall": ["0101", "0151", "0201"], "histGHG": ["0101", "0151", "0201"], "histaer": ["0201"]}
VOLC = [1963, 1964, 1965, 1982, 1983, 1984, 1991, 1992, 1993, 1994]
WINDOWS = [("1990-2024 (ACE W35)", 1990, 2024, []), ("1990-2024, volcanic yrs dropped", 1990, 2024, VOLC),
           ("1970-2024, volcanic yrs dropped", 1970, 2024, VOLC), ("1960-2024, volcanic yrs dropped", 1960, 2024, VOLC)]
COLE = {"histall": "C4", "histGHG": "k", "histaer": "C5"}


def load():
    if os.path.exists(CACHE):
        return dict(np.load(CACHE))
    lff = sorted(glob.glob(f"{B}/piClim-control/post/atm/180x360_aave/ts/monthly/*/LANDFRAC_*.nc"))[0]
    with netCDF4.Dataset(lff) as d:
        lat = np.asarray(d["lat"][:], float)
        lf = np.asarray(d["LANDFRAC"][0], float)
    w = np.cos(np.deg2rad(lat))[:, None] * ((lf >= 0.5) & (lat[:, None] > -60))
    out = {}
    for e, mems in EXPS.items():
        for m in mems:
            ann = {}
            for f in sorted(glob.glob(f"{B}/piClim-{e}_{m}/post/atm/180x360_aave/ts/monthly/5yr/TREFHT_*.nc")):
                y0 = int(f.rsplit("_", 2)[-2][:4])
                with netCDF4.Dataset(f) as d:
                    x = np.asarray(d["TREFHT"][:], float)
                s = (x * w[None]).sum((1, 2)) / w.sum()
                for i in range(len(s) // 12):
                    ann[y0 + i] = s[12 * i:12 * i + 12].mean()
            ys = sorted(ann)
            out[f"{e}_{m}_years"], out[f"{e}_{m}_land"] = np.array(ys), np.array([ann[y] for y in ys])
            print("read", e, m, ys[0], ys[-1], len(ys), flush=True)
    np.savez(CACHE, **out)
    return out


def trend(y, x, a, b, drop):
    s = (y >= a) & (y <= b) & ~np.isin(y, drop)
    return F.ols(x[s], y[s])


def main():
    d = load()
    ref = dict(np.load(F.V3REF))
    cm = ref["piClim-control_land"].mean()
    S = {e: {m: (d[f"{e}_{m}_years"], d[f"{e}_{m}_land"] - cm) for m in ms} for e, ms in EXPS.items()}
    yrs = S["histall"]["0101"][0]
    for e in S:
        for m in S[e]:
            assert np.array_equal(S[e][m][0], yrs), (e, m)
    mean = {e: np.mean([v[1] for v in S[e].values()], 0) for e in S}
    A = {tok: F.ace(tok) for tok in F.ATMS}
    t35 = np.arange(1990, 2025.0)
    num = {tok: F.ols((A[tok][0] - A[tok][1]).mean(0)[:35], t35) for tok in F.ATMS}

    tab = {}
    for lab, a, b, drop in WINDOWS:
        row = {}
        for e in S:
            row[e] = dict(mean=trend(yrs, mean[e], a, b, drop), members={m: trend(yrs, v[1], a, b, drop)[0] for m, v in S[e].items()})
        row["histall-histGHG-histaer"] = dict(mean=trend(yrs, mean["histall"] - mean["histGHG"] - mean["histaer"], a, b, drop))
        tab[lab] = row

    # ---- figure
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.2))
    a = ax[0]
    for e in S:
        for m, (y, v) in S[e].items():
            a.plot(y, v, color=COLE[e], lw=0.4, alpha=0.35)
        mm = np.convolve(mean[e], np.ones(9) / 9, "valid")
        a.plot(yrs[4:-4], mm, color=COLE[e], lw=2.2, label=f"v3 piClim-{e} ({len(S[e])}-mem mean, 9-yr)")
    for yv in (1963, 1982, 1991):
        a.axvline(yv, color="0.6", ls=":", lw=0.8)
    a.axvspan(1990, 2024, color="0.92", zorder=0)
    a.axhline(0, color="0.5", lw=0.5)
    a.set(xlim=(1900, 2025), ylabel="land T2m minus piClim-control mean (K)",
          title="(a) E3SM v3 fixed-SST land T2m (dotted: Agung, El Chichon, Pinatubo)")
    a.legend(fontsize=7.5, loc="upper left")

    a = ax[1]
    yy = np.arange(1990, 2030)
    base = lambda x: x - np.nanmean(x[:5])  # noqa: E731
    for tok in F.ATMS:
        dd = A[tok][0] - A[tok][1]
        a.plot(yy, base(dd.mean(0)), color=F.COL[tok], lw=1.8, label=f"ACE {tok} hist-held ({num[tok][0]:+.3f} K/dec)")
    s35 = (yrs >= 1990) & (yrs <= 2024)
    for e in ("histall", "histGHG"):
        sl = tab["1990-2024 (ACE W35)"][e]["mean"][0]
        for m, (y, v) in S[e].items():
            a.plot(y[s35], base(v[s35]), color=COLE[e], lw=0.5, alpha=0.4)
        a.plot(yrs[s35], base(mean[e][s35]), color=COLE[e], lw=2.6, ls="--",
               label=f"E3SM v3 {e} - ctl, {len(S[e])}-mem mean ({sl:+.3f})")
    a.axhline(0, color="0.5", lw=0.5)
    a.set(xlim=(1990, 2029), ylabel="K (anomaly vs 1990-1994)", title="(b) fast land response: ACE CO2-input effect vs E3SM v3")
    a.legend(fontsize=7, loc="upper left")

    a = ax[2]
    labs = [w[0] for w in WINDOWS]
    x = np.arange(len(labs))
    for k, e in enumerate(("histGHG", "histall", "histaer")):
        mu = [tab[l][e]["mean"][0] for l in labs]
        se = [tab[l][e]["mean"][1] for l in labs]
        a.errorbar(x + (k - 1) * 0.18, mu, yerr=se, fmt="o", color=COLE[e], capsize=3, label=f"v3 {e} ({len(S[e])}-mem mean +- SE)")
        for l_i, l in enumerate(labs):
            a.scatter([l_i + (k - 1) * 0.18] * len(S[e]), list(tab[l][e]["members"].values()), color=COLE[e], s=8, alpha=0.5)
    for tok in F.ATMS:
        a.axhline(num[tok][0], color=F.COL[tok], lw=1, label=f"ACE {tok} numerator (W35)")
    a.axhline(0, color="0.5", lw=0.5)
    a.set_xticks(x)
    a.set_xticklabels([l.replace(", ", ",\n") for l in labs], fontsize=7)
    a.set(ylabel="land T2m trend (K/dec)", title="(c) denominators by window (dots: members)")
    a.legend(fontsize=6.5, loc="upper right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{F.OUT}/fig05_fast_ts_v3.{ext}", dpi=150)

    # ---- table
    f = lambda v: f"{v[0]:+.3f} +- {v[1]:.3f}"  # noqa: E731
    L = ["# fig05 R_fast with E3SM v3 fixed-SST runs (3 members; histaer 1)", "",
         "Land T2m trend, K/dec (+- SE, AR1-inflated), minus the piClim-control mean. Members in brackets.", "",
         "| window | v3 histGHG | v3 histall | v3 histaer | histall - histGHG - histaer (O3, LU, solar, volcanic, ...) |",
         "|---|---|---|---|---|"]
    for l in labs:
        r = tab[l]
        c = lambda e: f"{f(r[e]['mean'])} [{', '.join(f'{v:+.3f}' for v in r[e]['members'].values())}]"  # noqa: E731
        L.append(f"| {l} | {c('histGHG')} | {c('histall')} | {c('histaer')} | {f(r['histall-histGHG-histaer']['mean'])} |")
    L += ["", "ACE numerators (AIMIP [hist - held] land trend 1990-2024, 2 seeds): " +
          ", ".join(f"{t} {f(num[t])}" for t in F.ATMS), "",
          "R_fast = numerator / denominator (W35 numerator over the denominator in each window):", "",
          "| atm | " + " | ".join(f"/ GHG {l}" for l in labs[:2]) + " | " + " | ".join(f"/ ALL {l}" for l in labs) + " |",
          "|---|" + "---|" * (2 + len(labs))]
    for tok in F.ATMS:
        g = [num[tok][0] / tab[l]["histGHG"]["mean"][0] for l in labs[:2]]
        al = [num[tok][0] / tab[l]["histall"]["mean"][0] for l in labs]
        L.append(f"| {tok} | " + " | ".join(f"{v:.2f}" for v in g) + " | " + " | ".join(f"{v:.2f}" for v in al) + " |")
    open(f"{F.OUT}/fig05_fast_ts_v3.md", "w").write("\n".join(L) + "\n")
    json.dump({"windows": {l: {e: {"mean": list(map(float, v["mean"])), **({"members": v["members"]} if "members" in v else {})}
                               for e, v in r.items()} for l, r in tab.items()},
               "ace_num_w35": {t: list(map(float, v)) for t, v in num.items()}},
              open(f"{F.OUT}/fig05_fast_ts_v3.json", "w"), indent=1, default=float)
    print("\n".join(L))


if __name__ == "__main__":
    main()
