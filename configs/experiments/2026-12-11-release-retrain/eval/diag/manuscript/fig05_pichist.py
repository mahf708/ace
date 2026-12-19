"""Like-for-like fast response: rc3's atmosphere (arc3) run E3SM-piClim style, vs E3SM v3 piClim-histall/histGHG.

ACE runs (eval/make_co2.py pichist arm, configs co2-pichist{1940,1850}-arc3-{hist,held}-s{1,2}): SST and sea ice from
the v3 piControl (aigo, years 0401-0531), the same 6-hourly piControl forcing in both arms; "hist" reads the E3SM
inputdata CO2 time series (CMIP6 historical + SSP2-4.5 after 2015, EAM's annual-anchor interpolation,
eval/make_pichist_forcing.py), "held" holds CO2 at its value at the start (1940: 311.357 ppm; 1850: piControl
284.317 ppm). hist - held is then the emulator's fixed-SST response to its only anthropogenic input, the same
design as E3SM's piClim-histGHG (and -histall, which also has aerosols, ozone, land use and volcanoes) minus
piClim-control.
Quantities (annual means): land T2m (LANDFRAC >= 0.5, north of 60S, cos-lat; same mask as fig05_fast_ts_v3.py),
global T2m, and net TOA. ACE predicts FSUTOA and FLUT with prescribed SOLIN, identical in both arms, so
dN = -(dFSUTOA + dFLUT); E3SM dN = d(FSNT - FLNT) from the zppy glb time series. With SST fixed, dN is the
effective radiative forcing (ERF) and d(land T2m) the fast land response.
Partial runs are used up to their last complete year (the outputs grow while the runs are going).
Outputs eval/diag/out/manuscript/fig05_pichist.{png,pdf,md,json}.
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

N = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
RUNS = f"{N}/eval/runs"
B = "/global/cfs/cdirs/m5451/mahf708/hist-v2026.10/runs/deep/w6-co2/e3sm"
# 1940/1850 runs (12-15) were all NaN: piControl sst/ice NaN in ~740 Antarctic ice-shelf cells; 1945f = rerun with fill_nans
STARTS = {"1945f": 1945, "1940f": 1940, "1850f": 1850}  # 1940f/1850f = 12-17 reruns with fill_nans (mirror inputs); a start is used only when its 4 runs are DONE
SEEDS = ("s1", "s2")
EXPS = {"histall": ["0101", "0151", "0201"], "histGHG": ["0101", "0151", "0201"]}
COLE = {"histall": "C4", "histGHG": "k"}
COLA = {"1945f": "C3", "1940f": "C1", "1850f": "C0", "1940": "C3", "1850": "C0"}
WINDOWS = [(1979, 2014), (1950, 2014), (1990, 2024), (1960, 2024), (1950, 1978), (2005, 2014)]


def landmask():
    f = sorted(glob.glob(f"{B}/piClim-control/post/atm/180x360_aave/ts/monthly/*/LANDFRAC_*.nc"))[0]
    with netCDF4.Dataset(f) as d:
        lat = np.asarray(d["lat"][:], float)
        lf = np.asarray(d["LANDFRAC"][0], float)
    cw = np.cos(np.deg2rad(lat))[:, None] * np.ones_like(lf)
    return lat, cw * ((lf >= 0.5) & (lat[:, None] > -60)), cw


def ace_run(name, wl, wg):
    f = f"{RUNS}/{name}/monthly_mean_predictions.nc"
    with netCDF4.Dataset(f) as d:
        nt = d.dimensions["time"].size
        ny = nt // 12
        t2 = np.asarray(d["Tat2m"][0, : 12 * ny], float)
        n = -(np.asarray(d["FSUTOA"][0, : 12 * ny], float) + np.asarray(d["FLUT"][0, : 12 * ny], float))
    if np.isnan(t2).all():
        raise SystemExit(f"{name}: Tat2m predictions are all NaN")
    ann = lambda x: x.reshape(ny, 12).mean(1)  # noqa: E731
    return {"land": ann((t2 * wl).sum((1, 2)) / wl.sum()), "glob": ann((t2 * wg).sum((1, 2)) / wg.sum()),
            "N": ann((n * wg).sum((1, 2)) / wg.sum())}


def ace(wl, wg):
    out = {}
    for st in STARTS:
        # monthly_mean_predictions.nc is NaN until a run finishes: use a start only when all 4 of its runs are DONE
        if not all(os.path.exists(f"{RUNS}/co2-pichist{st}-arc3-{a}-{s}/DONE") for a in ("hist", "held") for s in SEEDS):
            print(f"skip {st} start: runs not finished")
            continue
        per = []
        for s in SEEDS:
            h = ace_run(f"co2-pichist{st}-arc3-hist-{s}", wl, wg)
            c = ace_run(f"co2-pichist{st}-arc3-held-{s}", wl, wg)
            ny = min(len(h["land"]), len(c["land"]))
            per.append({k: h[k][:ny] - c[k][:ny] for k in h})
        ny = min(len(p["land"]) for p in per)
        out[st] = {"years": STARTS[st] + np.arange(ny),
                   "seeds": [{k: v[:ny] for k, v in p.items()} for p in per],
                   "mean": {k: np.mean([p[k][:ny] for p in per], 0) for k in per[0]}}
    return out


def e3sm_glb(member, var):
    ann = {}
    for f in sorted(glob.glob(f"{B}/{member}/post/atm/glb/ts/monthly/5yr/{var}_*.nc")):
        y0 = int(os.path.basename(f).split("_")[1][:4])
        with netCDF4.Dataset(f) as d:
            x = np.asarray(d[var][:, 0], float)
        for i in range(len(x) // 12):
            ann[y0 + i] = x[12 * i:12 * i + 12].mean()
    if not ann:  # control: one long file
        for f in sorted(glob.glob(f"{B}/{member}/post/atm/glb/ts/monthly/*/{var}_*.nc")):
            with netCDF4.Dataset(f) as d:
                x = np.asarray(d[var][:, 0], float)
            for i in range(len(x) // 12):
                ann[i] = x[12 * i:12 * i + 12].mean()
    ys = sorted(ann)
    return np.array(ys), np.array([ann[y] for y in ys])


def e3sm():
    v3 = dict(np.load(f"{F.OUT}/fig05_fast_ts_v3.npz"))
    ref = dict(np.load(F.V3REF))
    cl = ref["piClim-control_land"].mean()
    _, cf = e3sm_glb("piClim-control", "FSNT")
    _, cn = e3sm_glb("piClim-control", "FLNT")
    cN = (cf - cn).mean()
    out = {}
    for e, ms in EXPS.items():
        L, NN = [], []
        for m in ms:
            yl, land = v3[f"{e}_{m}_years"], v3[f"{e}_{m}_land"] - cl
            yf, fs = e3sm_glb(f"piClim-{e}_{m}", "FSNT")
            yn, fl = e3sm_glb(f"piClim-{e}_{m}", "FLNT")
            assert np.array_equal(yf, yn)
            L.append(dict(zip(yl.tolist(), land))); NN.append(dict(zip(yf.tolist(), fs - fl - cN)))
        ys = sorted(set.intersection(*[set(x) for x in L + NN]))
        out[e] = {"years": np.array(ys), "land_members": np.array([[x[y] for y in ys] for x in L]),
                  "N_members": np.array([[x[y] for y in ys] for x in NN])}
        out[e]["land"] = out[e]["land_members"].mean(0); out[e]["N"] = out[e]["N_members"].mean(0)
    return out


def win(y, x, a, b):
    s = (y >= a) & (y <= b)
    return None if s.sum() < (b - a + 1) else (float(F.ols(x[s], y[s].astype(float))[0]), float(x[s].mean()))


def main():
    lat, wl, wg = landmask()
    A, E = ace(wl, wg), e3sm()
    res = {"ace": {}, "e3sm": {}}
    for st, a in A.items():
        res["ace"][st] = {"last_year": int(a["years"][-1]), "windows": {}}
        for (p, q) in WINDOWS:
            r = {}
            for k in ("land", "glob", "N"):
                m = win(a["years"], a["mean"][k], p, q)
                if m:
                    r[k] = {"trend_per_dec": m[0], "mean": m[1],
                            "seeds_trend": [win(a["years"], s[k], p, q)[0] for s in a["seeds"]]}
            if r:
                res["ace"][st]["windows"][f"{p}-{q}"] = r
    for e, x in E.items():
        res["e3sm"][e] = {"windows": {}}
        for (p, q) in WINDOWS:
            r = {}
            for k in ("land", "N"):
                m = win(x["years"], x[k], p, q)
                if m:
                    r[k] = {"trend_per_dec": m[0], "mean": m[1],
                            "members_trend": [win(x["years"], v, p, q)[0] for v in x[f"{k}_members"]]}
            res["e3sm"][e]["windows"][f"{p}-{q}"] = r
    # like-for-like ratios where both exist
    res["ratios"] = {}
    for st in A:
        for w, r in res["ace"][st]["windows"].items():
            for e in E:
                er = res["e3sm"][e]["windows"].get(w, {})
                for k in ("land", "N"):
                    if k in r and k in er:
                        res["ratios"][f"{st} {w} {k} trend ACE/{e}"] = r[k]["trend_per_dec"] / er[k]["trend_per_dec"]
                        res["ratios"][f"{st} {w} {k} mean ACE/{e}"] = r[k]["mean"] / er[k]["mean"]

    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    sm = lambda x, n=5: np.convolve(x, np.ones(n) / n, "valid")  # noqa: E731
    for i, (k, lab) in enumerate([("land", "land T2m (K)"), ("N", "net TOA = ERF (W m$^{-2}$)")]):
        a = ax[i]
        for e, x in E.items():
            for v in x[f"{k}_members"]:
                a.plot(x["years"], v, color=COLE[e], lw=0.4, alpha=0.3)
            a.plot(x["years"][2:-2], sm(x[k]), color=COLE[e], lw=2.2, label=f"E3SM v3 piClim-{e} - control (3-mem, 5-yr)")
        for st, x in A.items():
            for s in x["seeds"]:
                a.plot(x["years"], s[k], color=COLA[st], lw=0.4, alpha=0.35)
            if len(x["years"]) > 5:
                a.plot(x["years"][2:-2], sm(x["mean"][k]), color=COLA[st], lw=2.2, ls="--",
                       label=f"ACE rc3 atm, {st} start, hist - held (2 seeds, 5-yr)")
        a.axhline(0, color="0.5", lw=0.5)
        a.set(xlim=(1850, 2025), ylabel=lab, title=f"({'ab'[i]}) fixed-SST response: {lab.split(' (')[0]}")
        a.legend(fontsize=7, loc="upper left")
    a = ax[2]
    for e, x in E.items():
        a.scatter(x["N"], x["land"], s=6, color=COLE[e], alpha=0.5, label=f"E3SM {e}")
    for st, x in A.items():
        a.scatter(x["mean"]["N"], x["mean"]["land"], s=8, color=COLA[st], alpha=0.6, label=f"ACE {st} start")
    a.axhline(0, color="0.5", lw=0.5); a.axvline(0, color="0.5", lw=0.5)
    a.set(xlabel="ERF (W m$^{-2}$)", ylabel="land T2m (K)", title="(c) fast land warming per unit forcing (annual)")
    a.legend(fontsize=7)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{F.OUT}/fig05_pichist.{ext}", dpi=150)
    with open(f"{F.OUT}/fig05_pichist.json", "w") as f:
        json.dump(res, f, indent=1)
    L = ["# fig05 like-for-like: ACE rc3 atm piClim-style (hist - held) vs E3SM v3 piClim-{histall,histGHG} - control", ""]
    L.append(f"ACE years available: " + (", ".join(f"{st} start to {res['ace'][st]['last_year']}" for st in A) or "none finished"))
    L += ["", "| window | quantity | " + " | ".join(f"ACE {st}" for st in STARTS) + " | E3SM histall | E3SM histGHG |", "|---|---|" + "---|" * (len(STARTS) + 2)]
    for (p, q) in WINDOWS:
        w = f"{p}-{q}"
        for k in ("land", "glob", "N"):
            for stat in ("trend_per_dec", "mean"):
                cells = []
                for st in STARTS:
                    v = res["ace"].get(st, {}).get("windows", {}).get(w, {}).get(k, {}).get(stat)
                    cells.append("-" if v is None else f"{v:+.3f}")
                for e in ("histall", "histGHG"):
                    v = res["e3sm"][e]["windows"].get(w, {}).get(k, {}).get(stat)
                    cells.append("-" if v is None else f"{v:+.3f}")
                if any(c != "-" for c in cells):
                    L.append(f"| {w} | {k} {stat.replace('_per_dec', ' /dec')} | " + " | ".join(cells) + " |")
    L += ["", "Ratios ACE/E3SM:", ""] + [f"- {k}: {v:.2f}" for k, v in res["ratios"].items()]
    with open(f"{F.OUT}/fig05_pichist.md", "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
