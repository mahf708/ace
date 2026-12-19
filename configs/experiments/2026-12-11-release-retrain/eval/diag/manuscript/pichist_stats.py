"""Trends and means of the fixed-SST historical series (pichist_series.csv) with sampling intervals, for manuscript Figure 5.
rc3 (CO2 only) against E3SMv3 piClim-histall (all forcings) and piClim-histGHG. Point estimates: mean over runs of OLS trends / means.
Intervals (95%): 10,000 draws, each resampling runs with replacement and 5-year blocks of every run's residuals from its linear fit.
Volcanic years excluded in a sensitivity: 1982-1984 and 1991-1994. Writes pichist_stats.json next to the csv.
Optional argument: atmosphere token, reads and writes the files with that suffix."""
import collections, csv, json, os, sys
import numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../out/manuscript")
SFX = f"-{sys.argv[1]}" if len(sys.argv) > 1 else ""
r = collections.defaultdict(dict)
for x in csv.DictReader(open(f"{D}/pichist_series{SFX}.csv")):
    r[x["forcing"], x["run"]][int(x["year"])] = [float(x[k]) for k in ("erf_wm2", "land_t2m_K", "global_t2m_K")]
rng = np.random.default_rng(20261218); NB, BL = 10000, 5


def block(f, a, b, drop=()):
    y = np.array([t for t in range(a, b + 1) if t not in drop])
    return y, np.array([[v[t] for t in y] for k, v in r.items() if k[0] == f and all(t in v for t in y)])  # run, year, variable


def fit(y, X):
    t = y - y.mean(); s = np.einsum("t,rtv->rv", t, X) / (t ** 2).sum()
    return s, X.mean(1), X - X.mean(1, keepdims=True) - t[None, :, None] * s[:, None]


def draws(y, X):
    s, m, e = fit(y, X); n, T, _ = X.shape; t = y - y.mean(); o1, o2 = [], []
    for _ in range(NB):
        i = rng.integers(0, n, n); st = rng.integers(0, T - BL + 1, (n, T // BL + 1))
        j = (st[..., None] + np.arange(BL)).reshape(n, -1)[:, :T]
        ee = e[i[:, None], j]
        o1.append((s[i] + np.einsum("t,rtv->rv", t, ee) / (t ** 2).sum()).mean(0) * 10); o2.append((m[i] + ee.mean(1)).mean(0))
    return np.array(o1), np.array(o2)


out = {}
for a, b, drop in ((1979, 2014, ()), (1950, 2014, ()), (1995, 2014, ()), (1979, 2014, (1982, 1983, 1984, 1991, 1992, 1993, 1994))):
    w = f"{a}-{b}" + (" no volcanic" if drop else ""); o = out[w] = {}; Z = {}
    for f in ("CO2", "histall", "histGHG"):
        y, X = block(f, a, b, drop); s, m, _ = fit(y, X); Z[f] = (s.mean(0) * 10, m.mean(0), *draws(y, X))
        o[f] = {"n_runs": len(X), "trend_members": (s * 10).round(4).tolist(), **{q: {k: [float(p[i]), *np.percentile(d[:, i], [2.5, 97.5]).tolist()] for i, k in enumerate(("erf", "land", "glob"))} for q, p, d in (("trend", Z[f][0], Z[f][2]), ("mean", Z[f][1], Z[f][3]))}}
    for g in ("histall", "histGHG"):
        o[f"CO2/{g}"] = {q: {k: [float(Z["CO2"][p][i] / Z[g][p][i]), *np.percentile(Z["CO2"][d][:, i] / Z[g][d][:, i], [2.5, 97.5]).tolist()] for i, k in enumerate(("erf", "land", "glob"))} for q, p, d in (("trend", 0, 2), ("mean", 1, 3))}
    print("==", w, {f: o[f]["n_runs"] for f in ("CO2", "histall", "histGHG")})
    for q in ("trend", "mean"):
        for k in ("erf", "land", "glob"):
            print(f"  {q:5s} {k:5s}", " | ".join(f"{f} " + "%.3f [%.3f, %.3f]" % tuple(o[f][q][k]) for f in ("CO2", "histall", "histGHG", "CO2/histall")))
json.dump(out, open(f"{D}/pichist_stats{SFX}.json", "w"), indent=1)
