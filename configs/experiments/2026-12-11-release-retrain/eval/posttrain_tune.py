"""Score the TUNING cases of the post-training protocol (notes/POSTTRAIN-BASELINE.md, section 6a).
    python -I eval/posttrain_tune.py arc3 axS1e4 axS2e4 a5e6   -> eval/results/posttrain-tune.{json,md}
damping: co2-p4kt (p4 - p0)/4, years 2-5, the formulas of eval/co2.py p4k; CO2: co2-inrt (hi - lo), years 2-10, paired by seed."""
import json
import os
import sys

import netCDF4
import numpy as np

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.abspath(__file__)) + "/diag/manuscript"]
import co2  # noqa: E402
import common as C  # noqa: E402
import fig05_pichist as P  # noqa: E402

REF = json.load(open(f"{C.EVAL}/results/posttrain-co2-reference.json"))


def means(run, wl, wg):
    with netCDF4.Dataset(f"{run}/monthly_mean_predictions.nc") as d:
        x = {v: np.asarray(d[v][0, 12:120], float) for v in ("Tat2m", "FSUTOA", "FLUT")}
    if not all(np.isfinite(a).all() and len(a) == 108 for a in x.values()):
        raise ValueError(f"{run}: incomplete or non-finite")
    g = lambda a, w: float((a.mean(0) * w).sum() / w.sum())  # noqa: E731
    sw, lw = -g(x["FSUTOA"], wg), -g(x["FLUT"], wg)  # net downward parts
    return {"N": sw + lw, "SW": sw, "LW": lw, "land": g(x["Tat2m"], wl)}


_, wl, wg = P.landmask()
out, L = {}, ["# Tuning cases for post-training: baselines", "", "Mean over four seeds [min, max]. Definitions and targets: notes/POSTTRAIN-BASELINE.md, section 6a.", "",
              "| atmosphere | surface damping | net TOA | OLR | SW | land T2m/K | marine T2m/K | CO2: net TOA | LW | SW | land T2m (K) |", "|" + "---|" * 11]
for tag in sys.argv[1:]:
    run = lambda n: f"{C.RUNS}/{n}"  # noqa: E731
    miss = [n for n in [f"co2-p4kt-{tag}-{p}-s{s}" for p in ("p0", "p4") for s in (1, 2, 3, 4)] + [f"co2-inrt-{tag}-{a}-s{s}" for a in ("lo", "hi") for s in (1, 2, 3, 4)]
            if not os.path.exists(f"{run(n)}/DONE")]
    if miss:
        print(f"{tag}: NOT scored, unfinished: {miss}")
        continue
    d = co2.p4k(lambda p, s: run(f"co2-p4kt-{tag}-{p}-s{s}"))  # noqa: B023
    assert d["n_seeds"] == 4
    d["SWout"] = [a - b for a, b in zip(d["toa"][:1], d["FLUT"][:1])]
    try:
        q = [{k: means(run(f"co2-inrt-{tag}-hi-s{s}"), wl, wg)[k] - v for k, v in means(run(f"co2-inrt-{tag}-lo-s{s}"), wl, wg).items()} for s in (1, 2, 3, 4)]
    except ValueError as e:
        q = None
        print(f"{tag}: CO2 case unstable: {e}")
    out[tag] = {"p4kt": {k: v for k, v in d.items()}, "inrt": q}
    f = lambda v: f"{v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]"  # noqa: E731
    h = lambda k: "unstable" if q is None else f"{np.mean([x[k] for x in q]):+.2f} [{min(x[k] for x in q):+.2f}, {max(x[k] for x in q):+.2f}]"  # noqa: E731,B023
    L.append(f"| {tag} | {f(d['damping'])} | {f(d['toa'])} | {f(d['FLUT'])} | {d['SWout'][0]:+.2f} | {f(d['t2m_land'])} | {f(d['t2m_ocn'])} | {h('N')} | {h('LW')} | {h('SW')} | {h('land')} |")
a = REF["histall"]
L.append("| **E3SMv3** | 1.93 | 1.85 | 2.46 | -0.61 | 1.38 | 1.01 | " + " | ".join(f"{a[k]['mean']:+.2f} ± {a[k]['se']:.2f}" for k in ("N", "LW", "SW", "land")) + " |")
json.dump(out, open(f"{C.EVAL}/results/posttrain-tune.json", "w"), indent=1, default=float)
open(f"{C.EVAL}/results/posttrain-tune.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
