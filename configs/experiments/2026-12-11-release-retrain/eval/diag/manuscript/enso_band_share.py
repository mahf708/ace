#!/usr/bin/env python3
"""Share of 2-7-year Nino3.4 power at 2-3 years, with the definition of ens25.py (Hann-tapered periodograms averaged over windows,
then band sums; per >= lo and < hi), for the preindustrial control and the historical runs, from the caches of
pi_enso_process.py, hist_enso_process.py and the W3 large-ensemble series.  Every window is 35 (piControl) or 36 (1979-2014)
years, climatology and linear trend removed.  95% intervals: windows (rc3 piControl: runs) resampled.  E3SM piControl has
only two independent 35-year windows, so it is also placed against the spread of two-window draws from the E3SM LE.
    python -I enso_band_share.py -> eval/results/enso-band-share-rc3.json
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pi_enso_process as P  # noqa: E402

rng = np.random.default_rng(1218)


def spec(x):
    x = P.anom(np.asarray(x, float))
    return np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2


def share(S, n):
    p = np.mean(S, 0)[1:]
    per = 1 / np.fft.rfftfreq(n, 1 / 12)[1:]
    b = lambda lo, hi: p[(per >= lo) & (per < hi)].sum()  # noqa: E731
    return float(b(2, 3) / b(2, 7))


def ci(S, n, k=None, groups=None):
    out = []
    for _ in range(4000):
        if groups is None:
            i = rng.integers(0, len(S), k or len(S))
        else:
            g = sorted(set(groups))
            i = [j for q in rng.choice(g, len(g)) for j in np.where(np.array(groups) == q)[0]]
        out.append(share([S[j] for j in i], n))
    return np.percentile(out, [2.5, 97.5]).tolist()


n = 12 * P.NY
pi, grp = [], []
for m in range(1, 7):
    x = np.load(f"{P.CA}/pi-rc3-m{m}.predictions.npz")["nino34"]
    for i in range(len(x) // n):
        pi.append(spec(x[i * n:(i + 1) * n])); grp.append(m)
x = np.load(f"{P.CA}/pi-rc3-m5.target.npz")["nino34"]
pe = [spec(x[i * n:(i + 1) * n]) for i in range(2)]


def hist(z, y0, y1):
    s = (z["ym"][:, 0] >= y0) & (z["ym"][:, 0] <= y1)
    assert s.sum() == 12 * (y1 - y0 + 1)
    return spec(z["nino34"][s])


H = [np.load(p) for p in sorted(glob.glob(f"{P.N}/eval/diag/cache/hist-enso/roll-rc3-m*.predictions.npz"))]
L = [np.load(p) for p in sorted(glob.glob("/global/cfs/cdirs/m5451/mahf708/hist-v2026.10/runs/deep/w3-mechanism/cache/e3sm/le-*.npz"))]
res = {"piControl": {"rc3": [share(pi, n), *ci(pi, n, groups=grp)], "e3sm": share(pe, n), "e3sm_windows": [share([q], n) for q in pe],
                     "rc3_windows": [share([q], n) for q in pi]}}
for y0, y1 in ((1979, 2014), (1950, 2014)):
    k = 12 * (y1 - y0 + 1)
    a, e = [hist(z, y0, y1) for z in H], [hist(z, y0, y1) for z in L]
    res[f"{y0}-{y1}"] = {"rc3_8": [share(a, k), *ci(a, k)], "e3sm_le": [share(e, k), *ci(e, k)],
                         "e3sm_two_member_draws_95": ci(e, k, 2), "rc3_members": [share([q], k) for q in a]}
# known answer: the published large-ensemble shares (periods_le-rc3.json: 0.38 and 0.52)
for w, v in (("1979-2014", .38), ("1950-2014", .52)):
    print("known answer", w, round(res[w]["e3sm_le"][0], 3), "published", v)
    assert abs(res[w]["e3sm_le"][0] - v) < .015
json.dump(res, open(f"{P.N}/eval/results/enso-band-share-rc3.json", "w"), indent=1)
for k, v in res.items():
    print(k, {a: np.round(b, 3).tolist() for a, b in v.items()})
