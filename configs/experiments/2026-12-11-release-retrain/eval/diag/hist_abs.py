"""Absolute warming of the rc3 runs from 1950 with rising, held and stepped CO2 (suite_hist.py gives only differences from held), and the
regression sensitivity of the step 312.82 -> 473 ppm. Keeps the annual series of every member. -> eval/results/suite-hist-abs.json
    python -I eval/diag/hist_abs.py"""
import json, os, sys
import numpy as np
N = os.path.abspath(f"{os.path.dirname(os.path.abspath(__file__))}/../.."); sys.path.insert(0, f"{N}/eval")
import suite_cpl as C
C.HALVES = "abc"
ARMS = {"held": "co2held1950", "hist": "histctl", "step": "co2step473", "rev": "co2rev"}
X = {a: {str(m): C.load_split(f"{N}/eval/runs/suite-{p}-rc3-m{m}") for m in range(1, 7)} for a, p in ARMS.items()}
K = float(np.log2(473 / 312.82))
def ms(v): return [float(np.mean(v)), float(np.std(v, ddof=1) / len(v) ** .5), len(v)]
def w(x, a, b): return float(x["t2m"][(x["year"] >= a) & (x["year"] <= b)].mean())
def greg(t, n): b, a = np.polyfit(t[:70], n[:70], 1); return {"intercept_per_doubling": float(a / K), "slope": float(b), "sensitivity": float(-a / b / K)}
d = {m: [X["step"][m][v] - X["held"][m][v] for v in ("t2m", "ntoa")] for m in X["step"]}
r = {"year": X["held"]["1"]["year"].tolist(),
     "warming_1951-1970_to_2044-2063": {a: ms([w(x, 2044, 2063) - w(x, 1951, 1970) for x in X[a].values()]) for a in ("held", "hist")},
     "step_years_1-70": {"mean": greg(np.mean([q[0] for q in d.values()], 0), np.mean([q[1] for q in d.values()], 0)), "members": {m: greg(*q) for m, q in d.items()}},
     "series": {a: {m: {v: x[v].tolist() for v in ("t2m", "ntoa")} for m, x in q.items()} for a, q in X.items()}}
json.dump(r, open(f"{N}/eval/results/suite-hist-abs.json", "w"), indent=1)
print(json.dumps({k: r[k] for k in list(r)[1:3]}, indent=1))
