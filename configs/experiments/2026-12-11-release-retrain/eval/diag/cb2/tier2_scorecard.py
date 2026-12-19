#!/usr/bin/env python3
"""ClimateBench v2 (arXiv 2610.04558) Tier II for rc3: fair CRPS of annual global anomalies against observations after 2014, realized
warming, trends and the 1950-1985 hemispheric contrast. Utilities are those of the December script; rc3 = 25 members from 1950.
Anomalies use the benchmark's own base period, 1985-2014 (2001-2014 for CERES). Reference: the 25-member E3SMv3 large ensemble.
    python tier2_scorecard.py  -> eval/diag/out/cb2/tier2.json"""
import csv
import json
import os

import numpy as np

EV = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
C, RC, DL = f"{EV}/diag/cache/cb2", f"{EV}/diag/cache", f"{EV}/ref/obs-gmst"
NSIDC = "/global/cfs/cdirs/m5451/mahf708/hist-v2026.10/runs/s2d/e3sm_baseline/data/nsidc_g02135_dl"
RNG = np.random.default_rng(20261205)
NBOOT = 2000


# ----------------------------------------------------------------------------------------------- scoring utilities
def crps_fair(x, y):
    """x (M,) ensemble, y scalar -> fair CRPS (Ferro 2014)."""
    x = np.asarray(x, float)
    M = len(x)
    a = np.abs(x - y).mean()
    b = np.abs(x[:, None] - x[None, :]).sum() / (2.0 * M * (M - 1))
    return a - b


def score(ens, obs):
    """ens (M, T) anomalies, obs (P, T) anomalies -> E = mean_t mean_p CRPS_fair."""
    return float(np.mean([[crps_fair(ens[:, t], obs[p, t]) for t in range(ens.shape[1])] for p in range(obs.shape[0])]))


def clim_score(obs):
    return float(np.mean(np.abs(obs)))


def block_years(T, L=2):
    starts = RNG.integers(0, T, size=int(np.ceil(T / L)))
    return np.concatenate([(s + np.arange(L)) % T for s in starts])[:T]


def boot_S(ens_a, ens_b, obs, n=NBOOT):
    """S = 1 - E_a / E_b with years, members (each group) and products resampled."""
    T = obs.shape[1]
    s_ref, s_clim = [], []
    for _ in range(n):
        ti = block_years(T)
        pa = RNG.integers(0, obs.shape[0], obs.shape[0])
        a = ens_a[RNG.integers(0, len(ens_a), len(ens_a))][:, ti]
        b = ens_b[RNG.integers(0, len(ens_b), len(ens_b))][:, ti]
        o = obs[pa][:, ti]
        if len(np.unique(a[:, 0])) < 2 or len(np.unique(b[:, 0])) < 2:
            continue
        ea, eb = score(a, o), score(b, o)
        s_ref.append(1 - ea / eb)
        s_clim.append(1 - ea / clim_score(o))
    return np.percentile(s_ref, [5, 95]).tolist(), np.percentile(s_clim, [5, 95]).tolist()


# ----------------------------------------------------------------------------------------------- data
def annual_from_monthly(x, ym, years, months=None):
    """x (..., nm) monthly, ym (nm, 2) -> (..., ny) annual (or selected-month) means; nan if incomplete."""
    out = np.full(x.shape[:-1] + (len(years),), np.nan)
    for i, y in enumerate(years):
        sel = (ym[:, 0] == y) if months is None else ((ym[:, 0] == y) & np.isin(ym[:, 1], months))
        need = 12 if months is None else len(months)
        if sel.sum() == need:
            out[..., i] = np.nanmean(x[..., sel], axis=-1)
    return out


def anom(a, years, b0, b1):
    sel = (years >= b0) & (years <= b1)
    return a - np.nanmean(a[..., sel], axis=-1, keepdims=True)


def read_obs_gmst():
    o = {}
    for n, f in (("HadCRUT5", "global"), ("HadCRUT5_north", "nh"), ("HadCRUT5_south", "sh")):
        o[n] = {int(x[0]): float(x[1]) for x in list(csv.reader(open(f"{DL}/hadcrut5_{f}_annual.csv")))[1:]}
    o["GISTEMP"] = {}
    for x in list(csv.reader(open(f"{DL}/gistemp_glb.csv")))[2:]:
        try:
            o["GISTEMP"][int(x[0])] = float(x[13])
        except ValueError:
            pass
    # the file has two annual tables (air temperature above sea ice, then water temperature below it): keep the first
    o["Berkeley"] = {}
    for line in open(f"{DL}/berkeley_summary.txt"):
        p = line.split()
        if line.startswith("%") or len(p) < 2 or p[1] == "NaN":
            continue
        o["Berkeley"].setdefault(int(p[0]), float(p[1]))
    return o


def nsidc(hemi, mo):
    out = {}
    with open(f"{NSIDC}/{hemi}_{mo:02d}_extent_v4.0.csv") as f:
        for x in list(csv.reader(f))[1:]:
            if float(x[4]) > 0:
                out[int(x[0])] = float(x[4])
    return out


def series(d, years):
    return np.array([d.get(int(y), np.nan) for y in years])


def main():
    Y = np.arange(1940, 2025)
    G = {}
    for g, fs in (("RC3", [f"le-rc3-m{k}.npz" for k in range(1, 26)]), ("E0101", ["le-rc3-m1.target.npz"])):
        Z = [np.load(f"{RC}/{f}") for f in fs]
        ym = Z[0]["ym"]
        st = lambda f: annual_from_monthly(np.stack([f(z) for z in Z]).astype(float), ym, Y)  # noqa: E731
        d = {"t2m": st(lambda z: z["A_t2m"][:, 0, 0]), "pr": st(lambda z: z["A_precip"][:, 0, 0]), "net": st(lambda z: z["toa_net"]), "olr": st(lambda z: z["A_flut"][:, 0, 0]),
             "nh": st(lambda z: z["A_t2m"][:, 1, 0]), "sh": st(lambda z: z["A_t2m"][:, 2, 0]),
             "nhsep": annual_from_monthly(np.stack([z["ice_ext_nh"] for z in Z]), ym, Y, [9]), "shfeb": annual_from_monthly(np.stack([z["ice_ext_sh"] for z in Z]), ym, Y, [2])}
        d["asr"] = d["net"] + d["olr"]
        G[g] = d
    ls, lg = np.load(f"{EV}/ref/diag/le_series.npz"), np.load(f"{C}/le_glb.npz")
    assert list(ls["members"]) == list(lg["members"]) and list(ls["years"]) == list(Y)
    lym = np.array([(y, m) for y in Y for m in range(1, 13)])
    h = np.array([(y, m) for y in range(1950, 1990) for m in range(1, 13)])
    G["LE25"] = {"t2m": ls["gmst"], "asr": ls["fsntoa"], "olr": ls["flut"], "net": ls["ntoa"], "pr": annual_from_monthly(lg["pr"], lym, Y),
                 "nhsep": annual_from_monthly(ls["nh_ext"], lym, Y, [9]), "shfeb": annual_from_monthly(ls["sh_ext"], lym, Y, [2]),
                 "nh": annual_from_monthly(lg["nh"], h, Y), "sh": annual_from_monthly(lg["sh"], h, Y)}
    era, og = np.load(f"{C}/era5.npz"), np.load(f"{C}/obsglb.npz")
    ob = read_obs_gmst()
    ea = {v: annual_from_monthly(era[f"glb_{v}"], era["ym"], Y) for v in ("tas", "rsdt", "rsut", "rlut")}
    ce = {v: annual_from_monthly(og[f"ceres_{v}"], og["ceres_ym"], Y) for v in ("rsdt", "rsut", "rlut")}
    O = {"t2m": {**{k: series(ob[k], Y) for k in ("HadCRUT5", "GISTEMP", "Berkeley")}, "ERA5 tas": ea["tas"]},
         "pr": {"GPCP v3.2": annual_from_monthly(og["gpcp_pr"], og["gpcp_ym"], Y)}, "net": {"CERES-EBAF 4.1": ce["rsdt"] - ce["rsut"] - ce["rlut"]},
         "asr": {"CERES-EBAF 4.1": ce["rsdt"] - ce["rsut"]}, "olr": {"CERES-EBAF 4.1": ce["rlut"]}, "net_era": {"ERA5": ea["rsdt"] - ea["rsut"] - ea["rlut"]},
         "nhsep": {"NSIDC v4": series(nsidc("N", 9), Y)}, "shfeb": {"NSIDC v4": series(nsidc("S", 2), Y)}}
    VARS = [("t2m", 2015, 2024, (1985, 2014)), ("pr", 2015, 2021, (1985, 2014)), ("net", 2015, 2018, (2001, 2014)), ("asr", 2015, 2018, (2001, 2014)),
            ("olr", 2015, 2018, (2001, 2014)), ("net_era", 2015, 2024, (1985, 2014)), ("nhsep", 2015, 2024, (1985, 2014)), ("shfeb", 2015, 2024, (1985, 2014))]
    res = {}
    for key, w0, w1, (b0, b1) in VARS:
        k = "net" if key == "net_era" else key
        win = (Y >= w0) & (Y <= w1)
        oa = np.stack([anom(v, Y, b0, b1)[win] for v in O[key].values()])
        assert np.isfinite(oa).all(), key
        A = {g: anom(G[g][k], Y, b0, b1)[:, win] for g in ("RC3", "LE25")}
        assert all(np.isfinite(a).all() for a in A.values()), key
        E = {g: score(a, oa) for g, a in A.items()}
        E["climatology"] = clim_score(oa)
        ci_le, ci_cl = boot_S(A["RC3"], A["LE25"], oa)
        res[key] = dict(window=[w0, w1], baseline=[b0, b1], obs=list(O[key]), E=E, S_vs_LE=1 - E["RC3"] / E["LE25"], S_vs_LE_ci90=ci_le,
                        S_vs_clim=1 - E["RC3"] / E["climatology"], S_vs_clim_ci90=ci_cl, S_LE_vs_clim=1 - E["LE25"] / E["climatology"],
                        mean_anom={**{g: float(a.mean()) for g, a in A.items()}, "obs": float(oa.mean())})
        print(f"{key:8s} S vs LE {res[key]['S_vs_LE']:+.2f} [{ci_le[0]:+.2f}, {ci_le[1]:+.2f}]  vs climatology {res[key]['S_vs_clim']:+.2f} (LE {res[key]['S_LE_vs_clim']:+.2f})  anomaly", {a: round(b, 3) for a, b in res[key]["mean_anom"].items()}, flush=True)

    def wl(a):
        return np.nanmean(a[..., (Y >= 2015)], -1) - np.nanmean(a[..., (Y >= 1985) & (Y <= 2014)], -1)

    def tr(a, y0, y1):
        s = (Y >= y0) & (Y <= y1)
        X = Y[s] - Y[s].mean()
        A = np.atleast_2d(a)[:, s]
        return (A - A.mean(1, keepdims=True)) @ X / (X @ X) * 10
    st = lambda x: [float(x.mean()), float(x.std(ddof=1)), float(x.min()), float(x.max())]  # noqa: E731
    res["warming_level"] = {"obs": {k: float(wl(v)) for k, v in O["t2m"].items()}, **{g: st(wl(G[g]["t2m"])) for g in ("RC3", "LE25")}}
    T = {}
    for k, a, b in (("gmst_1979_2014", 1979, 2014), ("gmst_1950_2024", 1950, 2024)):
        T[k] = {**{g: st(tr(G[g]["t2m"], a, b)) for g in ("RC3", "LE25")}, **{p: float(tr(v, a, b)[0]) for p, v in O["t2m"].items() if np.isfinite(v[(Y >= a) & (Y <= b)]).all()}}
    T["nh_minus_sh_1950_1985"] = {**{g: st(tr(G[g]["nh"] - G[g]["sh"], 1950, 1985)) for g in ("RC3", "LE25")},
                                  "HadCRUT5": float(tr(series(ob["HadCRUT5_north"], Y) - series(ob["HadCRUT5_south"], Y), 1950, 1985)[0])}
    T["units"] = "K per decade; ensembles [mean, member s.d., min, max]"
    res["trends"] = T
    print(json.dumps({k: res[k] for k in ("warming_level", "trends")}, indent=1), flush=True)
    json.dump(res, open(f"{EV}/diag/out/cb2/tier2.json", "w"), indent=1)


if __name__ == "__main__":
    main()
