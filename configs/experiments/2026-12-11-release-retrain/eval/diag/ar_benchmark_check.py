#!/usr/bin/env python3
"""Is the statistical benchmark of ar_predictors.py (part D) leaking, lucky or real?
1. Placebo: every season gets the predictors of another season (all 39 cyclic shifts). Without leakage the mean correlation is near or below zero.
2. Sampling: the same left-out-season regression scored on all starts within 30 days of 1 May / 1 November, not only on the hindcast dates.
  python -I eval/diag/ar_benchmark_check.py -> eval/results/ar-benchmark-check.json
"""
import json
import os
import sys

import netCDF4 as nc
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ar_predictors as P  # noqa: E402

YRS = np.arange(1979, 2019)  # the last windows of November 2019 would pass the end of the record


def setup(O, k, mm):
    off = np.arange(-30, 31, 3)
    i = np.array([[y * 365 + P.CUM[mm - 1] - O["day"][0] + d for d in off] for y in YRS])
    X, Y, doy = P.table(O, k, np.clip(i.ravel(), 37, len(O["day"]) - 42))
    assert (i >= 37).all() and (i + 42 <= len(O["day"])).all() and np.isfinite(X).all()
    return X.reshape(40, 21, 4), Y.reshape(40, 21, 6), P.base(doy, 1).reshape(40, 21, 3)


def loo(X, Y, B, c):
    """predictor part of the forecast for every season, fitted without it"""
    F = np.concatenate([B, X[..., c]], -1)
    out = np.zeros_like(Y)
    for t in range(40):
        k = np.arange(40) != t
        b = np.linalg.lstsq(F[k].reshape(-1, F.shape[-1]), Y[k].reshape(-1, 6), rcond=None)[0]
        out[t] = X[t][:, c] @ b[3:]
    return out


def main():
    with nc.Dataset(f"{P.run(P.RC[0])}/atmosphere/daily.nc") as d:
        lat, lon = np.asarray(d["lat"][:], float), np.asarray(d["lon"][:], float)
    rm = P.A.region_masks(lat, lon)
    any_ = np.where(np.any(list(rm.values()), 0).ravel())[0]
    _, O = P.load(("obs", {"any": any_, "cols": {k: np.isin(any_, np.where(m.ravel())[0]) for k, m in rm.items()}}))
    rng = np.random.default_rng(20261219)
    boot = rng.integers(0, 40, (1000, 40))
    res = {}
    for m, c in P.MODELS.items():
        c = list(c)
        centre, pooled, placebo, bs = [], [], [], []
        for k, sea in P.SEAS.items():
            X, Y, B = setup(O, k, 11 if sea == P.NH else 5)
            A = Y - (B.reshape(-1, 3) @ np.linalg.lstsq(B.reshape(-1, 3), Y.reshape(-1, 6), rcond=None)[0]).reshape(Y.shape)
            p = loo(X, Y, B, c)
            s = slice(1, 40)  # 1980-2018, the hindcast years
            centre.append(P.corr(p[s, 10], Y[s, 10]))
            q = p - p.mean(0)
            xy, xx, yy = (q * A).sum(1), (q * q).sum(1), (A * A).sum(1)  # sums by season
            pooled.append(xy.sum(0) / np.sqrt(xx.sum(0) * yy.sum(0)))
            bs.append([xy[i].sum(0) / np.sqrt(xx[i].sum(0) * yy[i].sum(0)) for i in boot])
            placebo.append([P.corr(loo(np.roll(X, h, 0), Y, B, c)[s, 10], Y[s, 10]) for h in range(1, 40)])
        pl = np.mean(placebo, 0)  # (shift, week), mean over regions
        res[m] = {"hindcast_dates": np.mean(centre, 0).tolist(), "all_dates_within_30d": np.mean(pooled, 0).tolist(),
                  "all_dates_ci90": np.percentile(np.mean(bs, 0), [5, 95], 0).tolist(),
                  "placebo_mean": pl.mean(0).tolist(), "placebo_sd": pl.std(0).tolist(), "placebo_p5_p95": np.percentile(pl, [5, 95], 0).tolist(),
                  "placebo_share_at_least_as_high": (pl >= np.mean(centre, 0)).mean(0).tolist(),
                  "regions_all_dates": {k: v.tolist() for k, v in zip(P.SEAS, pooled)}}
        print(m)
        for n, v in res[m].items():
            if n != "regions_all_dates":
                print("  ", n, np.round(v, 2).tolist(), flush=True)
    with open(f"{P.HERE}/results/ar-benchmark-check.json", "w") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
