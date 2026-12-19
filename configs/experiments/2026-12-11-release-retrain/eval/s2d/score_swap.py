#!/usr/bin/env python3
"""Nino3.4 in the swapped-ocean forecasts (eval/s2d/make_swap.py; plan in notes/RC3-SUITE.md), EXPLORATORY.

    python -I eval/s2d/score_swap.py --check     the control alone: rc3's published scores, and two made-up sets with known answers
    python -I eval/s2d/score_swap.py [--partial]
Index, observations (HadISST) and anomalies as eval/s2d/score_mini.py; correlations are means over the leads of a window.
Weights: least squares of the swapped ensemble-mean anomaly on the control's anomaly of its own start and of the partner start,
over starts, window-mean index. Intervals: 95 %, 2000 bootstrap draws over starts (a start keeps its partner).
"""
import argparse
import json
import os
import sys

import numpy as np
import xarray as xr

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
import make_swap as W  # noqa: E402
import score_mini as Q  # noqa: E402

WIN = {"1-3": (0, 3), "4-9": (3, 9), "10-12": (9, 12)}
PUBLISHED = {5: 0.7291, 11: 0.7857}  # eval/results/s2d-rc3.md, leads 4-9
NB = 2000


def control():
    d = xr.open_dataset(f"{HERE}/skill/rc3/hindcast_emu.nc")
    return [str(s) for s in d.init.values], d.init_ym.values, d.nino34.values[:, :12].astype(float)


def swapped(arm, sts, partial):
    x = np.full((len(sts), 12, 10), np.nan)
    miss = []
    for i, s in enumerate(sts):
        run = f"{HERE}/runs/swap-{arm}-rc3/{s}"
        if not os.path.exists(f"{run}/DONE"):
            miss.append(s)
            continue
        n = Q.nino34_of_run(run)
        if n.shape[1] < 12 or not np.isfinite(n[:, :12]).all():
            raise SystemExit(f"{run}: {n.shape}, incomplete Nino3.4")
        x[i, :, :n.shape[0]] = n[:, :12].T
    if miss and not partial:
        raise SystemExit(f"swap-{arm}: {len(miss)} starts are not done: {miss[:5]}")
    return None if len(miss) == len(sts) else x


def em(x):
    """Ensemble-mean anomaly (start, lead) about the mean over the starts given"""
    return np.nanmean(Q._anom(x), 2)


def analyse(x, c, ym, sts, rng):
    out = {}
    for mon in (5, 11):
        i = np.where((np.array([int(s[4:]) for s in sts]) == mon) & np.isfinite(x).any(2).all(1))[0]
        if len(i) < 10:
            continue
        pos = {sts[k]: n for n, k in enumerate(np.where(np.array([int(s[4:]) for s in sts]) == mon)[0])}
        allm = np.where(np.array([int(s[4:]) for s in sts]) == mon)[0]
        fc = em(c[allm])
        own = np.array([pos[sts[k]] for k in i])
        par = np.array([pos[W.partner(sts, sts[k])] for k in i])
        fx = em(x[i])
        ok, ob = Q.obs_for(ym[i])
        ok &= Q.M.valid_inits(xr.open_dataset(f"{Q.SC.DATA}/obs.nc")["nino34_hadisst"], ym[i], np.arange(1, 25))  # the published start set
        r = {"n": len(i), "n_obs": int(ok.sum())}
        for w, (a, b) in WIN.items():
            X = np.stack([fc[own, a:b].mean(1), fc[par, a:b].mean(1)], 1)
            y = fx[:, a:b].mean(1)

            def fit(k):
                q = X[k] - X[k].mean(0)
                return np.linalg.lstsq(q, y[k] - y[k].mean(), rcond=None)[0]

            fo, cc, o = fx[ok], fc[own][ok], ob[ok]

            def acc(f, k):
                return Q._corr(f[k][:, a:b], o[k][:, a:b]).mean()

            n, m = len(i), int(ok.sum())
            B = np.array([fit(rng.integers(0, n, n)) for _ in range(NB)])
            D = np.array([acc(fo, k) - acc(cc, k) for k in (rng.integers(0, m, m) for _ in range(NB))])
            f = fit(np.arange(n))
            k = np.arange(m)
            ci = lambda z: [float(v) for v in np.percentile(z, [2.5, 97.5])]  # noqa: E731
            r[w] = {"acc": float(acc(fo, k)), "acc_control": float(acc(cc, k)), "diff_ci": ci(D), "own": float(f[0]), "own_ci": ci(B[:, 0]),
                    "partner": float(f[1]), "partner_ci": ci(B[:, 1]), "sd_ratio": float(fx[:, a:b].std() / fc[own, a:b].std())}
        out["May" if mon == 5 else "Nov"] = r
    return out


def check():
    sts, ym, c = control()
    rng = np.random.default_rng(1)
    p = np.array([sts.index(W.partner(sts, s)) for s in sts])
    full = np.isfinite(c).any(2).all(1).all()
    assert full and len(sts) == 78
    for nm, x, own, par in (("control itself", c, 1, 0), ("control of the partner", c[p], 0, 1), ("half and half", 0.5 * c + 0.5 * np.nanmean(c[p], 2, keepdims=True), .5, .5)):
        r = analyse(x, c, ym, sts, rng)
        for m, v in r.items():
            print(f"{nm}, {m}: own {v['4-9']['own']:+.3f}, partner {v['4-9']['partner']:+.3f}, correlation leads 4-9 {v['4-9']['acc']:.3f} (n={v['n_obs']})")
            for w in WIN:
                if abs(v[w]["own"] - own) > 0.02 or abs(v[w]["partner"] - par) > 0.02:
                    raise SystemExit("check FAILED: weights")
            if nm == "control itself" and (abs(v["4-9"]["acc"] - PUBLISHED[5 if m == "May" else 11]) > 1e-4 or abs(v["4-9"]["diff_ci"][0]) > 1e-9):
                raise SystemExit("check FAILED: published score")
    print("check PASSED")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--partial", action="store_true")
    ap.add_argument("--out", default=f"{W.C.EVAL}/results/suite-swap")
    a = ap.parse_args()
    check()
    if a.check:
        return
    sts, ym, c = control()
    rng = np.random.default_rng(20261218)
    res = {}
    L = ["# rc3 forecasts with part of the starting ocean from another year", "", "Scorer eval/s2d/score_swap.py. sub = temperature and salinity below 50 m from a start "
         "19-20 years away; top = 0-50 m and SST. 95 % bootstrap intervals over starts.", "",
         "| swapped part | start | leads | correlation with observations | control | difference | weight of own start | weight of partner start | amplitude / control |",
         "|---|---|---|---|---|---|---|---|---|"]
    for arm in W.ARMS:
        x = swapped(arm, sts, a.partial)
        if x is None:
            continue
        res[arm] = analyse(x, c, ym, sts, rng)
        for m, r in res[arm].items():
            for w in WIN:
                v = r[w]
                L.append(f"| {arm} | {m} ({r['n']}) | {w} | {v['acc']:.2f} | {v['acc_control']:.2f} | {v['acc'] - v['acc_control']:+.2f} [{v['diff_ci'][0]:+.2f}, {v['diff_ci'][1]:+.2f}] | "
                         f"{v['own']:.2f} [{v['own_ci'][0]:.2f}, {v['own_ci'][1]:.2f}] | {v['partner']:.2f} [{v['partner_ci'][0]:.2f}, {v['partner_ci'][1]:.2f}] | {v['sd_ratio']:.2f} |")
    with open(a.out + ".json", "w") as fh:
        json.dump(res, fh, indent=1)
    with open(a.out + ".md", "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
