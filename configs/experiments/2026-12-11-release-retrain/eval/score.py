"""Release-criteria scorer for the retrain campaign: port of the old campaign's scripts/campaign_score.py. Ranks
SYSTEMs (atmosphere x ocean x inference settings, eval/common.py) by the release criteria of the manuscript appendix
(old notes/technote/reservation-plan.tex, "Decision rules"), from the eval/make_ens.py ensembles and the
eval/make_gates.py screening gates of the system's atmosphere.

    python -I eval/score.py [SYSTEM ...] [--configs-dir D] [--runs-dir D] [--out PREFIX] [--no-write]
    python -I eval/score.py --known-answer      re-scores the old campaign's rc3 criteria runs (B4e3 + Se50, no ramp,
                                                CFS copy, read-only) with this port: expect 1990-2009 -0.090,
                                                2010-2029 +0.060, OHU ratio 1.25 (n=24), 2040-59 -0.093 (n=24)
Default: every system with configs in eval/configs (ens-<SYSTEM>-<start>-m<k>.yaml). Heavy only the first time (one
netCDF pass per run, cached in <run>/selection_reduce.npz): run it on a compute node.
Writes eval/results/<SYSTEM>.json and .md per system and PREFIX.{md,tsv} (default eval/results/score) for all.

Rows: one per SYSTEM. Columns:
  tier      1 (only the 1990 start so far) or 2 (all starts configured in eval/selection.yaml)
  score     RMS of z over score_periods: (ensemble-mean 20-yr SST trend - E3SM's) / 0.043 K/decade, and
            (heat uptake / E3SM's - 1) / 0.25, 1990 start (lower is better; ranking key)
  trends    ensemble mean ± SE (n) minus E3SM, every 20-yr period of every start
  release criteria, each PASS / FAIL / - (not available yet):
   (i)   trend: every 20-yr period's ensemble-mean trend within 2 x 0.043 K/decade of E3SM's member; "SE-aware"
         also shown: |difference| <= 2 sqrt(0.043^2 + SE^2) (E3SM's own internal variability plus ensemble error)
   (ii)  heat uptake (1990 start, 40 yr, OHC change) within 25% of E3SM's
   (iii) CO2 probe |land T2m day 1| <= 0.1 K and fixed-SST damping 1.8-2.2 W m-2 K-1 (screening gates of the
         system's atmosphere: eval/gates.py atm)
   (iv)  stable: every configured member of every start finished, finite, max |annual global SST bias| <= 1 K and
         max |annual global T2m bias| <= 2 K (a southern warm runaway shows up as global T2m +1 to +2 K)
  qualifies = all four PASS. Diagnostics (not criteria): Nino3.4 std ratio and peak period (E3SM's), Pinatubo
  FSUTOA 1992-1990 (emulator vs E3SM member; no volcanic forcing in the production recipe), sea-ice trend ratio.
  Extra columns (not criteria, added for the retrain): OHU (W m-2 of Earth surface) by depth band 0-700 / 700-2000 /
  >2000 m, emulator ensemble mean and E3SM (1990 start; ratios are in the json), spurious open-ocean ice (members with a monthly area > 0.10 Mkm2 / members, all starts), and the maximum
  number of collapse months in any member (eval/metrics.py docstring).
E3SM = each run's own target member (0101 for the 1950/1990/2040 starts, 0201 for the 0201 start), read from the
re-staged member data in /pscratch/sd/m/mahf708/e3sm-members by the evaluator.
"""
import argparse
import glob
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import common as C  # noqa: E402
import gates  # noqa: E402
import metrics  # noqa: E402

ENS = re.compile(r"^ens-(?P<system>.+)-(?P<start>1990|1950|2040|0201)-m(?P<member>\d+)$")
TOL = 2 * metrics.E3SM_TREND_SD


def groups_from_configs(configs: str, runs: str, only=None) -> dict:
    g: dict = defaultdict(lambda: defaultdict(list))
    for p in sorted(glob.glob(f"{configs}/ens-*.yaml")):
        name = os.path.basename(p)[:-5]
        m = ENS.match(name)
        if m and (not only or m["system"] in only):
            g[m["system"]][m["start"]].append(f"{runs}/{name}")
    return g


def fmt(x, f="+.3f"):
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else format(x, f)


def score_row(cfg: dict, system: str, starts: dict, gate: dict) -> dict:
    row = {"system": system, "starts": {}}
    z = []
    all_done = True
    tier2_starts = set(cfg["tier2"]["members"])
    for start, runs in sorted(starts.items()):
        s = cfg["starts"][start]
        m = metrics.ensemble_metrics(runs, int(s["time"][:4]), [tuple(p) for p in s["periods"]])
        row["starts"][start] = m
        if m.get("missing") or m["n"] == 0:
            all_done = False
        # the documented score is the 1990-start trends + the 1990-start OHU only (old 11-25 fix)
        if start in cfg["score_periods"]:
            z += metrics.z_scores(m, cfg["score_periods"][start])
    row["tier"] = 2 if tier2_starts <= set(starts) else 1
    row["score"] = metrics.rms(z)
    # (i) trends
    diffs, se_ok = [], []
    for start, m in row["starts"].items():
        for k, t in m.items():
            if k.startswith("trend ") and t:
                d = t["ensmean"] - t["e3sm"]
                diffs.append(abs(d) <= TOL)
                se = t["se"] if np.isfinite(t["se"]) else 0.0
                se_ok.append(abs(d) <= 2 * np.sqrt(metrics.E3SM_TREND_SD ** 2 + se ** 2))
    # Completeness: every tier-2 start with its configured member count and length, and every configured period
    gaps = []
    for start, n_want in cfg["tier2"]["members"].items():
        m, want = row["starts"].get(start), cfg["starts"][start]
        if m is None:
            gaps.append(f"{start}: no runs")
            continue
        if m.get("missing"):
            gaps.append(f"{start}: {len(m['missing'])} unfinished")
        if m["n"] < n_want:
            gaps.append(f"{start}: {m['n']}/{n_want} members")
        if m.get("years", 0) < want["years"]:
            gaps.append(f"{start}: {m.get('years', 0)}/{want['years']} yr")
        for p0, p1 in want["periods"]:
            if not m.get(f"trend {p0}-{p1 - 1}"):
                gaps.append(f"{start}: no {p0}-{p1 - 1} trend")
    row["gaps"] = gaps
    complete = row["tier"] == 2 and all_done and not gaps
    row["i"] = ("PASS" if all(diffs) else "FAIL") if diffs and complete else ("FAIL" if diffs and not all(diffs) else "-")
    row["i_se"] = ("PASS" if all(se_ok) else "FAIL") if se_ok and complete else "-"
    m90 = row["starts"].get("1990", {})
    if m90.get("ohu_e3sm") and not m90.get("missing"):
        row["ohu_ratio"] = m90["ohu"] / m90["ohu_e3sm"]
        row["ii"] = "PASS" if abs(row["ohu_ratio"] - 1) <= 0.25 else "FAIL"
    else:
        row["ohu_ratio"], row["ii"] = None, "-"
    l6, damp = gate.get("l6", {}).get("day1"), gate.get("probe", {}).get("damping")
    if gate.get("probe", {}).get("short"):
        damp = None  # a smoke-length probe is not a gate value
    row["l6"], row["damping"] = l6, damp
    if l6 is not None and damp is not None:
        row["iii"] = "PASS" if abs(l6) <= 0.1 and 1.8 <= damp <= 2.2 else "FAIL"
    else:
        row["iii"] = "FAIL" if (l6 is not None and abs(l6) > 0.1) or (damp is not None and not 1.8 <= damp <= 2.2) else "-"
    stab = [m.get("max_abs_sst_bias", np.inf) <= 1.0 and m.get("max_abs_t2m_bias", np.inf) <= 2.0
            for m in row["starts"].values() if m.get("n_annual")]
    row["iv"] = ("PASS" if all(stab) else "FAIL") if stab and complete else ("FAIL" if stab and not all(stab) else "-")
    row["qualifies"] = complete and all(row[c] == "PASS" for c in ("i", "ii", "iii", "iv"))
    # extras (not criteria)
    row["ohu_bands"] = {b: v["ratio"] for b, v in m90.get("ohu_bands", {}).items()}
    sp = [m for m in row["starts"].values() if "spurious_ice_n" in m]
    row["spurious_ice"] = (f"{sum(m['spurious_ice_n_over'] for m in sp)}/{sum(m['spurious_ice_n'] for m in sp)}"
                           if sp else "-")
    row["spurious_ice_max_mkm2"] = max((max(m["spurious_ice_max_mkm2"]) for m in sp), default=None)
    cm = [max(m["collapse_months"]) for m in row["starts"].values() if m.get("collapse_months")]
    row["collapse_months_max"] = max(cm) if cm else None
    return row


HEAD = ["rank", "system", "tier", "score", "trends: ens mean - E3SM (± SE, n)", "OHU ratio", "L6 day1", "damping",
        "(i)", "(i) SE-aware", "(ii)", "(iii)", "(iv)", "qualifies", "Nino3.4 std / peak (E3SM)",
        "Pinatubo FSUTOA (E3SM)", "OHU W m-2 by depth, 1990 start: emu (E3SM)", "spurious ice members >0.1 Mkm2 (max)",
        "collapse months max"]


def cells(i: int, r: dict) -> list[str]:
    tr, nino, pin = [], "-", "-"
    for start, m in sorted(r["starts"].items()):
        for k, t in m.items():
            if k.startswith("trend ") and t:
                tr.append(f"{k[6:]} {t['ensmean'] - t['e3sm']:+.3f}±{fmt(t['se'], '.3f')} (n={m['n']})")
        if start == "1990" and m.get("nino_std_ratio") is not None:
            nino = f"{m['nino_std_ratio']:.2f} / {m['nino_peak_yr']:.1f} ({m['nino_peak_yr_e3sm']:.1f}) yr"
        if start == "1990" and "pinatubo_fsutoa" in m:
            pin = f"{m['pinatubo_fsutoa']:+.2f} ({m['pinatubo_fsutoa_e3sm']:+.2f})"
        if m.get("missing"):
            tr.append(f"{start}: {len(m['missing'])} unfinished")
        if m.get("no_annual"):
            tr.append(f"{start}: {m['no_annual']} run(s) <= 2 yr (no annual diagnostics)")
    ob = r["starts"].get("1990", {}).get("ohu_bands", {})
    bands = "; ".join(f"{b} {v['emu']:.2f} ({v['e3sm']:.2f})" for b, v in ob.items()) if ob else "-"
    spur = r["spurious_ice"] + (f" ({r['spurious_ice_max_mkm2']:.3f})" if r["spurious_ice_max_mkm2"] is not None else "")
    return [str(i), r["system"], str(r["tier"]), fmt(r["score"], ".2f"), "; ".join(tr), fmt(r["ohu_ratio"], ".2f"),
            fmt(r["l6"]), fmt(r["damping"], ".2f"), r["i"], r["i_se"], r["ii"], r["iii"], r["iv"],
            "yes" if r["qualifies"] else "no", nino, pin, bands, spur,
            "-" if r["collapse_months_max"] is None else str(r["collapse_months_max"])]


def render(rows: list[dict]) -> tuple[str, str]:
    rows = sorted(rows, key=lambda r: (not r["qualifies"], -r["tier"], r["score"] if np.isfinite(r["score"]) else 9e9))
    md = ["| " + " | ".join(HEAD) + " |", "|" + "---|" * len(HEAD)]
    tsv = ["\t".join(h.split(" (")[0].split(":")[0].replace(" ", "_") for h in HEAD)]
    for i, r in enumerate(rows, 1):
        c = cells(i, r)
        md.append("| " + " | ".join(c) + " |")
        tsv.append("\t".join(c))
    return "\n".join(md) + "\n", "\n".join(tsv) + "\n"


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("systems", nargs="*")
    ap.add_argument("--configs-dir", default=C.CONFIGS)
    ap.add_argument("--runs-dir", default=C.RUNS)
    ap.add_argument("--out", default=None, help="prefix of the all-systems table (default eval/results/score)")
    ap.add_argument("--results-dir", default=C.RESULTS)
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--known-answer", action="store_true")
    a = ap.parse_args(argv)
    cfg = C.SELECTION
    if a.known_answer:
        os.environ["EVAL_NO_CACHE"] = "1"
        old = "/global/cfs/cdirs/m5451/mahf708/hist-v2026.10/runs"
        starts = {st: sorted(r for r in glob.glob(f"{old}/ens-Scft-B4-e3-{st}-S-m*") if re.search(r"-m\d+$", r))
                  for st in cfg["starts"]}
        r = score_row(cfg, "rc3", starts, {})
        r["system"] = "old rc3 criteria runs (B4e3+Se50, no ramp, code 0ed963e9d)"
        print(render([r])[0])
        return 0
    groups = groups_from_configs(a.configs_dir, a.runs_dir, set(a.systems) or None)
    rows = []
    for system, starts in sorted(groups.items()):
        s = C.parse_system(system)
        gate = gates.atm(s["atm"], a.runs_dir, short=True)
        row = score_row(cfg, system, starts, gate)
        row["atm_ckpt"], row["ocn_ckpt"], row["variant"] = s["atm_ckpt"], s["ocn_ckpt"], s["variant"] or "rc3"
        row["gates"] = gate
        rows.append(row)
    md, tsv = render(rows)
    head = ("# Release-criteria score (retrain campaign)\n\nCriteria: eval/score.py docstring (identical to the old "
            "scripts/campaign_score.py). E3SM = each run's own target member.\n\n")
    print(head + md)
    if a.no_write:
        return 0
    os.makedirs(a.results_dir, exist_ok=True)
    for r in rows:
        with open(f"{a.results_dir}/{r['system']}.json", "w") as f:
            json.dump(_jsonable(r), f, indent=1)
        with open(f"{a.results_dir}/{r['system']}.md", "w") as f:
            f.write(head + render([r])[0])
    out = a.out or f"{a.results_dir}/score"
    with open(f"{out}.md", "w") as f:
        f.write(head + md)
    with open(f"{out}.tsv", "w") as f:
        f.write(tsv)
    print(f"wrote {out}.md/.tsv and {len(rows)} system json/md in {a.results_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
