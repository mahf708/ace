"""Global precipitation trends of the 25 coupled rc3 runs and of the E3SMv3 simulations on the emulator grid, beside the
prescribed-SST runs of suite_fxlong.py.  python -I eval/diag/pr_trend.py -> eval/results/pr-trend.json"""
import glob, json, os
import numpy as np
E = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PER = ((1979, 2014), (2015, 2039), (2040, 2063), (2015, 2063))
DAYS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
def yearly(f, key="A_precip"):
    d = np.load(f)
    ym, x = d["ym"], d[key][:, 0, 0]
    Y = [y for y in np.unique(ym[:, 0]) if (ym[:, 0] == y).sum() == 12]
    return np.array(Y), np.array([np.average(x[ym[:, 0] == y], weights=DAYS[ym[ym[:, 0] == y, 1] - 1]) for y in Y])
def tr(y, x, p):
    g = (y >= p[0]) & (y <= p[1])
    return 10 * float(np.polyfit(y[g], x[g], 1)[0]) if g.sum() == p[1] - p[0] + 1 else None
C = f"{E}/diag/cache"
S = {"rc3": [yearly(f"{C}/le-rc3-m{k}.npz") for k in range(1, 26)], "E3SM 0101": [yearly(f"{C}/le-rc3-m1.target.npz")],
     **{f"E3SM {m}c": [yearly(f"{C}/cb2/mem_{m}.npz")] for m in ("0051", "0151", "0251", "0301")}}
S["E3SM out-of-sample (4)"] = [S[f"E3SM {m}c"][0] for m in ("0051", "0151", "0251", "0301")]
S["E3SM five"] = S["E3SM 0101"] + S["E3SM out-of-sample (4)"]
out = {f"{a}-{b}": {k: dict(mean=round(float(np.mean(v)), 6), sd=round(float(np.std(v, ddof=1)), 6) if len(v) > 1 else None, n=len(v)) for k, v in
       ((k, [tr(*s, (a, b)) for s in ss]) for k, ss in S.items())} for a, b in PER}

rng = np.random.default_rng(0)
for a, b in PER:
    x, y = (np.array([tr(*s, (a, b)) for s in S[k]]) for k in ("rc3", "E3SM five"))
    r = rng.choice(x, (20000, x.size)).mean(1) / rng.choice(y, (20000, y.size)).mean(1)
    out[f"{a}-{b}"]["ratio rc3 / E3SM five"] = [round(float(v), 2) for v in (x.mean() / y.mean(), *np.percentile(r, [2.5, 97.5]))]
for k, v in out.items():
    print(k, {a: (b if isinstance(b, list) else (b["mean"], b["sd"])) for a, b in v.items()})
json.dump(out, open(f"{E}/results/pr-trend.json", "w"), indent=1)
