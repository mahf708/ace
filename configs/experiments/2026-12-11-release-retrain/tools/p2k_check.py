"""+2 K vs +4 K damping for rc3 (arc3) and rc4 (axS1e4); criterion in notes/POSTTRAIN-BASELINE.md section 7 (12-18 12:30). Writes eval/results/p2k-check.json.
--arm p4 applies the same code to the +4 K runs: known answer 1.56 / 1.95."""
import argparse, json, os, statistics as st, sys
from scipy import stats
E = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval"); sys.path.insert(0, E)
import co2  # noqa: E402
arm = argparse.ArgumentParser(); arm.add_argument("--arm", choices=("p2", "p4"), default="p2"); arm = arm.parse_args().arm
out = {"arm": arm}
for a in ("arc3", "axS1e4"):
    per = []
    for s in (1, 2, 3, 4):
        hi, lo = (f"{E}/runs/co2-p4k-{a}-{p}-s{s}" for p in (arm, "p0"))
        assert os.path.exists(f"{hi}/DONE") and os.path.exists(f"{lo}/DONE"), (hi, lo)
        per.append(co2._p4k_response(co2._p4k_stats(hi, False), co2._p4k_stats(lo, False), float(arm[1])))
    out[a] = {k: [p[k] for p in per] for k in ("damping", "toa", "FLUT", "t2m_land", "t2m_ocn")}
    print(a, {k: f"{st.mean(v):.3f} (sd {st.stdev(v):.3f})" for k, v in out[a].items()})
x, y = out["axS1e4"]["damping"], out["arc3"]["damping"]
ci = stats.ttest_ind(x, y, equal_var=False).confidence_interval(0.95); d = st.mean(x) - st.mean(y)
out.update(diff=d, ci95=[ci.low, ci.high], passes=bool(d >= 0.20 and ci.low > 0))
print(f"rc4 - rc3 damping {d:+.3f}, 95% CI {ci.low:+.3f} to {ci.high:+.3f}; criterion (>= 0.20, CI > 0): {'PASS' if out['passes'] else 'FAIL'}")
if arm == "p2": json.dump(out, open(f"{E}/results/p2k-check.json", "w"), indent=1)
