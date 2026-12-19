#!/usr/bin/env python3
"""How well the rc3 hindcasts predict the E3SMv3 hindcasts started from the same states (not observations).

Verifying target: one E3SM member at a time.  Predictors: the rc3 ensemble mean, and the mean of the OTHER E3SM members (the
ceiling: the same model, the same number of members as rc3 uses).  Anomalies: each model's own ensemble-mean climatology for
the start month and lead removed (in-sample); for global and land temperature a linear trend over start years is also
removed.  Correlation over start years at each lead, averaged over verifying members and then over the leads of a window.
rc3 uses n-1 members (average over leaving each out in turn) so that ensemble sizes match.  Spread ratio: s.d. about the
ensemble mean, rc3 / E3SM.  Signal ratio: s.d. of the ensemble mean over start years, rc3 / E3SM (both include sampling
noise of equal size).  95% intervals: moving blocks of five start years, paired.
    python -I eval/s2d/emulation_skill.py -> eval/results/s2d-rc3-emulation-skill.json
"""
import json
import os
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
import lib_w4 as L  # noqa: E402
import scorecard as C  # noqa: E402

warnings.filterwarnings("ignore")
WIN = {"1-3": (1, 3), "4-9": (4, 9), "10-12": (10, 12), "13-24": (13, 24)}
A = C.Arms({"rc3": (f"{HERE}/skill/rc3/hindcast_emu.nc", f"{HERE}/skill/rc3/hindcast_emu_extra.nc"), "E3SM": None})
NB = 2000


def prep(x, trend):
    """(year, lead, member) -> anomalies about the ensemble-mean climatology (and trend) of each lead."""
    em = np.nanmean(x, 2)
    x = x - em.mean(0)[None, :, None]
    if trend:
        t = np.arange(len(x)) - (len(x) - 1) / 2
        x = x - (t[:, None] * (t @ (em - em.mean(0)) / (t @ t)))[:, :, None]
    return x


def loo(x):
    """mean of the other members, (year, lead, member)."""
    ok = np.isfinite(x)
    s, n = np.nansum(x, 2, keepdims=True), ok.sum(2, keepdims=True)
    return (s - np.where(ok, x, 0)) / (n - ok)


def corr(a, b):
    a, b = a - np.nanmean(a, 0), b - np.nanmean(b, 0)
    return np.nansum(a * b, 0) / np.sqrt(np.nansum(a * a, 0) * np.nansum(b * b, 0))


def scores(r, e):
    """lead series: rc3 skill, ceiling, spread ratio, signal ratio."""
    le, lr = loo(e), loo(r)
    ceil = np.nanmean(corr(le, e), 1)
    sk = np.mean([np.nanmean(corr(np.repeat(lr[:, :, [k]], e.shape[2], 2), e), 1) for k in range(r.shape[2])], 0)
    sp = np.sqrt(np.nanmean(np.nanvar(r, 2, ddof=1), 0) / np.nanmean(np.nanvar(e, 2, ddof=1), 0))
    sg = np.nanstd(np.nanmean(r, 2), 0) / np.nanstd(np.nanmean(e, 2), 0)
    return np.stack([sk, ceil, sk - ceil, sp, sg])


res = {}
for var, trend in (("nino34", False), ("gmt", True), ("lmt", True)):
    for m, mon in ((5, "May"), (11, "Nov")):
        r, e = (L.select_inits(A.load(k, var), m) for k in ("rc3", "E3SM"))
        yr, ye = (np.asarray(h.init_year.values) for h in (r, e))
        yrs = sorted(set(yr) & set(ye))
        r, e = (h.transpose("init", "lead", "member").values.astype(float)[[list(y).index(q) for q in yrs]][:, :24]
                for h, y in ((r, yr), (e, ye)))
        full = [i for i in range(len(yrs)) if np.isfinite(r[i]).all((0)).sum() >= 10 and np.isfinite(e[i]).all(0).sum() >= 2]
        r, e, yy = r[full], e[full], [int(yrs[i]) for i in full]
        good = np.isfinite(e).all((0, 1))
        e = e[:, :, good]
        x = scores(prep(r, trend), prep(e, trend))
        idx = L.block_boot_idx(len(yy))[:NB]
        bt = np.stack([scores(prep(r[i], False) if not trend else prep(r, trend)[i], prep(e[i], False) if not trend else prep(e, trend)[i])
                       for i in idx])
        d = res[f"{var}_{mon}"] = {"n_starts": len(yy), "years": [yy[0], yy[-1]], "members": [int(r.shape[2]), int(e.shape[2])],
                                   "by_lead": {k: x[j].tolist() for j, k in enumerate(("rc3", "ceiling"))}, "windows": {}}
        for w, (a, b) in WIN.items():
            v = x[:, a - 1:b].mean(1)
            lo, hi = np.percentile(bt[:, :, a - 1:b].mean(2), [2.5, 97.5], axis=0)
            d["windows"][w] = {k: [float(v[j]), float(lo[j]), float(hi[j])]
                               for j, k in enumerate(("rc3", "ceiling", "difference", "spread_ratio", "signal_ratio"))}
        print(f"\n{var} {mon}: {len(yy)} starts {yy[0]}-{yy[-1]}, members rc3 {r.shape[2]}, E3SM {e.shape[2]}")
        for w, q in d["windows"].items():
            print(f"  {w:6s} " + "  ".join(f"{k} {z[0]:.2f} [{z[1]:.2f},{z[2]:.2f}]" for k, z in q.items()))
json.dump(res, open(f"{HERE}/../results/s2d-rc3-emulation-skill.json", "w"), indent=1)
