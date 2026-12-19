"""Extremes and variability: SamudrACE (release, n runs) vs E3SM v3 members, 1981-2010. notes/PREREG-ENS-EXTREMES-20261204.txt"""
import glob, json, os, sys
import numpy as np
from math import gamma, log
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
RUNS = os.environ.get("EXT_RUNS", "/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/ref/extremes/new"); B = "/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/ref/extremes/ens-extremes"; O = os.environ.get("EXT_OUT", "/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/ref/extremes/new") + "/score"; os.makedirs(O, exist_ok=True)
lf, lat = np.load(f"{B}/landfrac.npy"), np.load(f"{B}/lat.npy"); cw = np.cos(np.deg2rad(lat))[:, None] * np.ones((180, 360))
TR, HO = ["0101", "0201", "0301"], ["0051", "0151", "0251", "0301c"]
E = {m: np.load(f"{B}/red/e3sm_{m}.npz") for m in TR + HO}
S = {os.path.basename(f)[4:-4]: np.load(f) for f in sorted(glob.glob(f"{RUNS}/red/run_*x*1980*.npz"))}
nE, nS = list(E), list(S); print("E3SM", nE, "SamudrACE", len(nS)); assert nS
LAND = (lf > .5) & (abs(lat)[:, None] < 60); TO = (lf < .01) & (abs(lat)[:, None] < 20); GL = lf > -1; EXT = (lf > .5) & (abs(lat)[:, None] >= 30) & (lat[:, None] > -60)
M = lambda x, m: float(np.nansum(x * cw * m) / np.nansum(cw * m * np.isfinite(x)))
W = lambda d, k: d[k].mean(0) if d[k].ndim == 3 else d[k]
maps = {n: {k: W(d, k) for k in ("TXx", "TNn", "Rx1", "R99", "wet", "prmean", "tmean", "HWdays", "HWlen", "sd_day_DJF", "sd_day_JJA", "sd_ia_DJF", "sd_ia_JJA")} for n, d in list(E.items()) + list(S.items())}
def hp(h, q):
    c = np.cumsum(h) / h.sum(); i = np.searchsorted(c, q); lo = c[i-1]; return 10 ** ((i - 1 + (q - lo) / (c[i] - lo)) / 50 - 2)
SC = {"TXx land": ("TXx", LAND), "TNn land": ("TNn", LAND), "Rx1day land": ("Rx1", LAND), "Rx1day trop. ocean": ("Rx1", TO), "R99 land": ("R99", LAND), "R99 trop. ocean": ("R99", TO),
      "wet days land": ("wet", LAND), "mean precip land": ("prmean", LAND), "mean T land": ("tmean", LAND), "heat-wave days land": ("HWdays", LAND), "heat-wave length land": ("HWlen", LAND),
      "daily T s.d. DJF, land": ("sd_day_DJF", LAND), "daily T s.d. JJA, land": ("sd_day_JJA", LAND), "interann. T s.d. DJF, land": ("sd_ia_DJF", LAND), "interann. T s.d. JJA, land": ("sd_ia_JJA", LAND),
      "interann. T s.d. DJF, trop. ocean": ("sd_ia_DJF", TO), "interann. T s.d. JJA, trop. ocean": ("sd_ia_JJA", TO)}
D = {**E, **S}; val = {k: {n: M(maps[n][v], m) for n in D} for k, (v, m) in SC.items()}
for reg, nm in (("land", "land"), ("tocn", "trop. ocean")):
    for q in (.99, .999, .9999): val[f"daily precip p{100*q:g} {nm}"] = {n: hp(D[n][f"h_{reg}"], q) for n in D}
# annual-max tail: GEV by L-moments per cell on pooled member-years
def lm(x):
    x = np.sort(x, 0); n = len(x); i = np.arange(n)[:, None, None]
    b0, b1, b2 = x.mean(0), (i * x).mean(0) / (n - 1), (i * (i - 1) * x).mean(0) / ((n - 1) * (n - 2)); l2 = 2*b1 - b0; t3 = (6*b2 - 6*b1 + b0) / l2
    c = 2 / (3 + t3) - log(2) / log(3); k = 7.859 * c + 2.9554 * c * c; g = np.vectorize(gamma)(1 + k); a = l2 * k / ((1 - 2. ** -k) * g); return b0 - a * (1 - g) / k, a, k
def rl(x, T=20):
    u, a, k = lm(x.astype(np.float64)); return u + a / k * (1 - (-np.log(1 - 1 / T)) ** k)
tail = {}
for v in ("TXx", "TNn", "Rx1"):
    sg = -1 if v == "TNn" else 1
    for lab, L in (("E", nE), ("S", nS)):
        x = np.concatenate([D[n][v] for n in L]) * sg; r = rl(x); tail[lab, v] = (r * sg, r - x.mean(0))
    # yardstick: each E3SM member against the rest
    tail["Eloo", v] = [M(rl(E[m][v] * sg) - (E[m][v] * sg).mean(0), LAND) for m in nE]; tail["Sone", v] = [M(rl(S[m][v] * sg) - (S[m][v] * sg).mean(0), LAND) for m in nS]
out = {"n": [len(nE), len(nS)], "scalars": {}, "tail": {}, "pattern": {}}
L = ["quantity | E3SM mean [min, max] (n=%d) | SamudrACE mean [min, max] (n=%d) | difference | ratio | trained-E3SM mean | held-out-E3SM mean | inside E3SM range?" % (len(nE), len(nS))]
for k, v in val.items():
    e, s = np.array([v[n] for n in nE]), np.array([v[n] for n in nS]); t, h = np.mean([v[n] for n in TR]), np.mean([v[n] for n in HO])
    out["scalars"][k] = dict(E=e.tolist(), S=s.tolist(), trained=t, heldout=h)
    L.append(f"{k} | {e.mean():.3f} [{e.min():.3f}, {e.max():.3f}] | {s.mean():.3f} [{s.min():.3f}, {s.max():.3f}] | {s.mean()-e.mean():+.3f} | {s.mean()/e.mean():.3f} | {t:.3f} | {h:.3f} | {'yes' if e.min() <= s.mean() <= e.max() else 'NO'}")
L += ["", "Tail width = 20-year return value minus mean annual extreme (pooled GEV, L-moments), area mean; land |lat|<60 (Rx1 also tropical ocean)"]
for v in ("TXx", "TNn", "Rx1"):
    for nm, m in (("land", LAND),) + ((("trop. ocean", TO),) if v == "Rx1" else ()):
        a, b = M(tail["E", v][1], m), M(tail["S", v][1], m); out["tail"][f"{v} {nm}"] = [a, b]; L.append(f"{v} {nm}: E3SM {a:.3f}  SamudrACE {b:.3f}  ratio {b/a:.3f}")
    L.append(f"   single 30-yr members, land: E3SM {np.mean(tail['Eloo', v]):.3f} [{min(tail['Eloo', v]):.3f}, {max(tail['Eloo', v]):.3f}]  SamudrACE {np.mean(tail['Sone', v]):.3f} [{min(tail['Sone', v]):.3f}, {max(tail['Sone', v]):.3f}]")
L += ["", "Pattern RMSE of 30-yr mean maps over land |lat|<60 (Rx1 also tropical ocean): E3SM member vs the other six; SamudrACE run vs six E3SM members (mean over leave-one-out sets)"]
for k in ("TXx", "TNn", "Rx1", "HWdays", "sd_day_JJA", "sd_day_DJF", "sd_ia_DJF"):
    for nm, m in (("land", LAND),) + ((("trop. ocean", TO),) if k == "Rx1" else ()):
        tot = sum(maps[n][k] for n in nE); rm = lambda a, b: M((a - b) ** 2, m) ** .5
        e = [rm(maps[n][k], (tot - maps[n][k]) / (len(nE) - 1)) for n in nE]; s = [np.mean([rm(maps[x][k], (tot - maps[n][k]) / (len(nE) - 1)) for n in nE]) for x in nS]
        a, b = np.mean([maps[x][k] for x in nS], 0), tot / len(nE); ok = m & np.isfinite(a) & np.isfinite(b); r = np.corrcoef(a[ok], b[ok])[0, 1]
        out["pattern"][f"{k} {nm}"] = [np.mean(e), np.mean(s), r]; L.append(f"{k} {nm}: E3SM {np.mean(e):.3f}  SamudrACE {np.mean(s):.3f}  (pattern r of ensemble means {r:.3f})")
# cyclones
tc = {}
for n in nE + nS:
    f = f"{B if n in E else RUNS}/red/tc_{'e3sm' if n in E else 'run'}_{n}.npz"
    if os.path.exists(f):
        z = np.load(f); g = z["gen"]; k = (abs(g[:, 1]) >= 5) & (abs(g[:, 1]) <= 25); tc[n] = [len(g) / 10, k.sum() / 10, np.median(z["life_wmax"][k]), np.percentile(z["life_wmax"][k], 90), np.median(z["dur"][k])]
L += ["", "Cyclones 1995-2004, genesis 5-25 deg (per year; median lifetime-max 10-m wind; 90th pct; median duration d):"]
for nm, ns in (("E3SM", nE), ("SamudrACE", nS)):
    q = np.array([tc[n] for n in ns if n in tc])
    if len(q): L.append(f"{nm} n={len(q)}: {q[:,1].mean():.1f} [{q[:,1].min():.1f}, {q[:,1].max():.1f}] /yr; wind {q[:,2].mean():.1f}, p90 {q[:,3].mean():.1f} m/s; {q[:,4].mean():.1f} d; all tracks {q[:,0].mean():.0f}/yr")
out["tc"] = tc; open(f"{O}/summary.txt", "w").write("\n".join(L) + "\n"); json.dump(out, open(f"{O}/score.json", "w"), default=float, indent=1); print("\n".join(L))
# ---- figures
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False}); CE, CS = "#7f7f7f", "#0b7285"
lon = np.arange(361); le = np.linspace(-90, 90, 181)
em = lambda k, L: np.mean([maps[n][k] for n in L], 0)
fig, ax = plt.subplots(4, 3, figsize=(12, 9.2))
for i, (k, t, off, lim, cm, dl, dcm, lk) in enumerate((("TXx", "Hottest day of the year (°C)", 273.15, (0, 50), "inferno", 4, "RdBu_r", 1), ("TNn", "Coldest night of the year (°C)", 273.15, (-60, 25), "viridis", 6, "RdBu_r", 1),
      ("Rx1", "Wettest day of the year (mm/day)", 0, (0, 150), "YlGnBu", 30, "BrBG", 0), ("sd_day_JJA", "Day-to-day T2m s.d., JJA (K)", 0, (0, 6), "magma", 1, "PuOr_r", 0))):
    a, b = em(k, nE) - off, em(k, nS) - off
    for j, (x, tt) in enumerate(((a, "E3SM, %d members" % len(nE)), (b, "SamudrACE, %d runs" % len(nS)), (b - a, "SamudrACE minus E3SM"))):
        p = ax[i, j].pcolormesh(lon, le, np.where(lf > .5, x, np.nan) if lk else x, vmin=-dl if j == 2 else lim[0], vmax=dl if j == 2 else lim[1], cmap=dcm if j == 2 else cm, rasterized=True)
        ax[i, j].contour(np.arange(360) + .5, lat, lf, [.5], colors="k", linewidths=.4); ax[i, j].set_xticks([]); ax[i, j].set_yticks([]); fig.colorbar(p, ax=ax[i, j], shrink=.85, pad=.02)
        if i == 0: ax[i, j].set_title(tt, fontsize=10, weight="bold")
    ax[i, 0].set_ylabel(t, fontsize=9)
fig.tight_layout(); fig.savefig(f"{O}/extremes_maps.png", dpi=170); plt.close(fig)
ks = list(val)[:6] + [k for k in val if k.startswith("daily precip")] + list(val)[6:8] + list(val)[9:17]
fig, ax = plt.subplots(figsize=(9.5, 7.5))
for i, k in enumerate(ks[::-1]):
    e, s = np.array([val[k][n] for n in nE]), np.array([val[k][n] for n in nS])
    ax.plot([0], [0], alpha=0)
    z = (lambda x: 100 * (x / e.mean() - 1)) if k not in ("TXx land", "TNn land") else (lambda x: 10 * (x - e.mean()))
    ax.scatter(z(e), np.full(len(e), i + .16), s=16, color=CE, label="E3SM member" if i == 0 else None); ax.scatter(z(s), np.full(len(s), i - .16), s=16, color=CS, alpha=.8, label="SamudrACE run" if i == 0 else None)
NM = {"TXx land": "hottest day of the year, land (0.1 K)", "TNn land": "coldest night of the year, land (0.1 K)", "Rx1day land": "wettest day of the year, land", "Rx1day trop. ocean": "wettest day of the year, tropical ocean", "R99 land": "local 99th percentile of daily precip., land", "R99 trop. ocean": "local 99th percentile of daily precip., trop. ocean"}
ax.set_yticks(range(len(ks)), [NM.get(k, k.replace("daily precip p", "pooled daily precip., percentile ").replace("interann.", "year-to-year").replace("daily T", "day-to-day T").replace("trop. ocean", "tropical ocean").replace(" land", ", land").replace(",,", ",")) for k in ks[::-1]]); ax.axvline(0, color="k", lw=.7); ax.grid(axis="x", alpha=.3); ax.set_xlabel("Difference from the E3SM mean (%; tenths of a kelvin for hottest day and coldest night)"); ax.legend(loc="upper left")
fig.tight_layout(); fig.savefig(f"{O}/extremes_members.png", dpi=170); plt.close(fig)
fig, ax = plt.subplots(1, 3, figsize=(13, 3.9)); mid = 10 ** ((np.arange(301) - .5) / 50 - 2)
for j, (reg, t) in enumerate((("land", "Daily precipitation, land 60°S–60°N"), ("tocn", "Daily precipitation, ocean 20°S–20°N"))):
    for ns, c, lab in ((nE, CE, "E3SM"), (nS, CS, "SamudrACE")):
        ex = np.array([1 - np.cumsum(D[n][f"h_{reg}"]) / D[n][f"h_{reg}"].sum() for n in ns]); ed = 10 ** (np.arange(301) / 50 - 2); ok = ex.min(0) > 1e-7
        ax[j].fill_between(ed[ok], ex.min(0)[ok], ex.max(0)[ok], color=c, alpha=.3, lw=0); ax[j].plot(ed[ok], ex.mean(0)[ok], color=c, label=lab)
    ax[j].set_xscale("log"); ax[j].set_yscale("log"); ax[j].set_xlim(5, 600); ax[j].set_ylim(1e-7, .5); ax[j].set_title(t); ax[j].set_xlabel("mm/day"); ax[j].grid(alpha=.3)
ax[0].set_ylabel("Fraction of days and area above"); ax[0].legend()
for x, (ns, c) in enumerate(((nE, CE), (nS, CS))):
    q = [tc[n][1] for n in ns if n in tc]; ax[2].scatter(x + np.linspace(-.15, .15, len(q)), q, color=c, s=24)
ax[2].set_xticks([0, 1], ["E3SM", "SamudrACE"]); ax[2].set_xlim(-.6, 1.6); ax[2].set_ylim(0, 36); ax[2].set_title("Cyclone-like vortices per year, 1995–2004"); ax[2].grid(axis="y", alpha=.3)
fig.tight_layout(); fig.savefig(f"{O}/extremes_precip_tc.png", dpi=170)
