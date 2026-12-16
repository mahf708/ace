"""X14 pre-registered verdict (notes/EXPERIMENTS.md X14): is the deterministic CFT partner (De50) needed?

For seeds 1-6 at fixed epochs e2 and e4: the 40-yr 1990-start ensembles ens-ab{D,S}<seed>e<E>-orc3-1990-m1..m8
(same ICs and noise seeds per member index, so members pair). Per seed: paired difference D - S of the Nino3.4
SD (member-wise, mean over members, SE over members) and of the 1990-2009 global-mean SST trend error
(member trend - E3SM trend).
Rule: De50 needed only if D - S Nino SD > 0 in >= 4 of 6 seeds, the pooled difference > 2 SE, and no trend
regression > 1 SE (pooled |trend error| of D not worse than S by more than 1 SE).
    python -I eval/x14_verdict.py [--out eval/results/x14-verdict]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metrics  # noqa: E402

RUNS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")


def member_stats(sysname: str) -> list[dict] | None:
    out = []
    for m in range(1, 9):
        z = metrics.reduce_run(os.path.join(RUNS, f"ens-{sysname}-orc3-1990-m{m}"))
        if z is None:
            return None
        ns = z["nino_p"].shape[0] if z["nino_p"].ndim == 2 else 1
        for s in range(ns):
            nino = z["nino_p"][s] if z["nino_p"].ndim == 2 else z["nino_p"]
            sst = z["sst_p"][s] if z["sst_p"].ndim == 2 else z["sst_p"]
            sst_t = z["sst_t"][s] if z["sst_t"].ndim == 2 else z["sst_t"]
            out.append({"nino_sd": metrics._nino_stats(nino)[0],
                        "trend_err": metrics.trend(sst, 0, 20) - metrics.trend(sst_t, 0, 20)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "x14-verdict"))
    a = ap.parse_args()
    res = {}
    lines = ["# X14 verdict: De50 vs Se50 CFT partner (40-yr 1990, 8 paired members)", "",
             "| epoch | seed | Nino SD D | Nino SD S | D-S (SE) | trend err D | trend err S | |D|-|S| trend (SE) |",
             "|---|---|---|---|---|---|---|---|"]
    for e in (2, 4):
        per = []
        for s in range(1, 7):
            d, sv = member_stats(f"abD{s}e{e}"), member_stats(f"abS{s}e{e}")
            if d is None or sv is None or len(d) != len(sv):
                lines.append(f"| e{e} | {s} | missing | | | | | |")
                continue
            dn = np.array([x["nino_sd"] for x in d]); sn = np.array([x["nino_sd"] for x in sv])
            dt = np.array([x["trend_err"] for x in d]); st = np.array([x["trend_err"] for x in sv])
            dd = dn - sn; tt = np.abs(dt) - np.abs(st)
            r = {"nino_D": dn.mean(), "nino_S": sn.mean(), "diff": dd.mean(), "se": dd.std(ddof=1) / np.sqrt(len(dd)),
                 "trend_D": dt.mean(), "trend_S": st.mean(), "trend_absdiff": tt.mean(),
                 "trend_se": tt.std(ddof=1) / np.sqrt(len(tt)), "diffs": dd.tolist(), "tdiffs": tt.tolist()}
            per.append(r)
            res[f"e{e}-s{s}"] = r
            lines.append(f"| e{e} | {s} | {r['nino_D']:.3f} | {r['nino_S']:.3f} | {r['diff']:+.3f} ({r['se']:.3f}) | "
                         f"{r['trend_D']:+.3f} | {r['trend_S']:+.3f} | {r['trend_absdiff']:+.3f} ({r['trend_se']:.3f}) |")
        if per:
            wins = sum(r["diff"] > 0 for r in per)
            seed_d = np.array([r["diff"] for r in per])
            pooled, pse = seed_d.mean(), seed_d.std(ddof=1) / np.sqrt(len(seed_d)) if len(seed_d) > 1 else np.nan
            seed_t = np.array([r["trend_absdiff"] for r in per])
            tp, tse = seed_t.mean(), seed_t.std(ddof=1) / np.sqrt(len(seed_t)) if len(seed_t) > 1 else np.nan
            ok = (wins >= 4) and (pooled > 2 * pse) and not (tp > tse)
            res[f"e{e}"] = {"n_seeds": len(per), "wins": wins, "pooled": pooled, "pooled_se": pse,
                            "trend_pooled": tp, "trend_se": tse, "verdict_De50_needed": bool(ok) if len(per) == 6 else None}
            lines += ["", f"**e{e}** ({len(per)}/6 seeds): D>S in {wins}; pooled D-S Nino SD {pooled:+.3f} (SE {pse:.3f}, "
                      f"{pooled / pse:.1f} SE); trend |err| D-S {tp:+.3f} (SE {tse:.3f}); "
                      f"rule met: {ok if len(per) == 6 else 'incomplete'}", "",
                      "| epoch | seed | Nino SD D | Nino SD S | D-S (SE) | trend err D | trend err S | |D|-|S| trend (SE) |",
                      "|---|---|---|---|---|---|---|---|"] if e == 2 else ["", f"**e{e}** ({len(per)}/6 seeds): D>S in {wins}; "
                      f"pooled D-S Nino SD {pooled:+.3f} (SE {pse:.3f}, {pooled / pse:.1f} SE); trend |err| D-S {tp:+.3f} "
                      f"(SE {tse:.3f}); rule met: {ok if len(per) == 6 else 'incomplete'}"]
    with open(a.out + ".md", "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(a.out + ".json", "w") as f:
        json.dump(res, f, indent=1, default=float)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
