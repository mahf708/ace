"""Score one S2D hindcast set: assemble -> compute_skill (+extra) -> collapse scan -> gates G1-G5 -> W4 scorecard.
Port of the old campaign's S2D skill pipeline (O/scripts/s2d_hc/pipeline_sets.sh + s2d_cand/run_sets2.sh +
s2d_cand/s2d_extra.py + fixes_r28/score.py); see eval/README.md "S2D".

    python -I eval/s2d/score_s2d.py SET [--ref REF] [--nproc 32] [--partial] [--no-scorecard]   (CPU node: assemble
                                                                                               reads 78 x 3.4 GB)
    python -I eval/s2d/score_s2d.py --known-answer          re-score the surviving old rc3 sets (no assembly)
    python -I eval/s2d/score_s2d.py smoke-rc3 --runs-dir eval/s2d/smoke/runs/rc3 --partial      (smoke test)
    python -I eval/s2d/score_s2d.py rc3-oos [--ref old:B4e3-S]   held-out members 0051/0151/0251: dispatched to
                                                               score_oos.py (W1 design, each member's own truth)

SET: a set of eval/s2d/runs/ (rc3, a1e10-o2e50, rc3-oos0051, ...), or old:<name> for the assembled old sets copied to
eval/ref/s2d-baseline/old-sets/ (old:A-B4e3-S = rc3 without the ramp, code 0ed963e9d, seed 101; old:A-B4e3-S-r28det =
rc3 as shipped, ramp [2, 8], deterministic kernels). Intermediate files: eval/s2d/skill/<SET>/ (hindcast_emu*.nc,
skill_indices.tsv, skill_extra.tsv, skill_maps.nc, collapse_scan.json, scorecard*.tsv).
REF (G1 reference and scorecard pair): default `rc3` when eval/s2d/skill/rc3 is complete and SET != rc3, else
old:A-B4e3-S (rc3 as evaluated in the old campaign). The old campaign's G1 reference (E66S06e9-S) does not survive.
Output: eval/results/s2d-<SET>.json and .md (SET with ':' -> '-').

Gates (old PREREG-S2D-SHORTLIST-20261128 + amendment; numbers in notes/EVAL-INVENTORY.md 3.2):
  G1  May Nino3.4 ACC L4-9 and L13-24 vs REF: fail iff d <= -0.10 and its 95 % CI excludes 0 (s2d_gates.py)
  G2  spread/RMSE vs HadISST Nino3.4 x sqrt((m+1)/m), median L3-12, May/Nov mean, within 0.7-1.3
  G3  free-run ENSO amplitude: NOT computed here (needs free runs); reported from eval/results/<system>.json
      (nino_std_ratio of the criteria ensembles vs E3SM 0101) when present; the old LE / piControl form is not ported
  G4  no collapse: 0 members flagged by collapse_scan.py over all starts
  G5  shock: lead-1 Nino3.4 bias vs HadISST, and vs the 0101 model frame (scorecard), reported
--partial (smoke tests): assembles whatever starts/leads exist, scores leads available, skips gates that need > 2 starts.
"""
import argparse
import datetime as dt
import json
import os
import subprocess
import sys

import numpy as np
import xarray as xr

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
import collapse_scan as CS  # noqa: E402
import s2d_gates as G  # noqa: E402
import scorecard as SC  # noqa: E402
import skillcommon as C  # noqa: E402

EVAL = C.EVAL
RUNS = f"{HERE}/runs"
SKILL = f"{HERE}/skill"
RESULTS = f"{EVAL}/results"
OLD = f"{C.REF}/old-sets"
PY = [sys.executable, "-I"]
KNOWN = {  # old campaign numbers (notes/EVAL-INVENTORY.md 3.3; ref/s2d-baseline/tables/{s2d_extra.json, scorecard.txt})
    "old:A-B4e3-S": {"insample_may_nino_L4_9": 0.749, "w4_may_nino_L4_9": 0.749, "w4_nov_nino_L4_9": 0.775},
    "old:A-B4e3-S-r28det": {"w4_may_nino_L4_9": 0.739, "w4_nov_nino_L4_9": 0.778},
    "E3SM": {"insample_may_nino_L4_9": 0.820, "w4_may_nino_L4_9": 0.818, "w4_nov_nino_L4_9": 0.721},
}


RUNDIR = {}  # set -> run directory when not eval/s2d/runs/<set> (--runs-dir; smoke tests)


def rundir(set_):
    return RUNDIR.get(set_, f"{RUNS}/{set_}")


def files(set_):
    d = f"{OLD}/{set_[4:]}" if set_.startswith("old:") else f"{SKILL}/{set_}"
    return f"{d}/hindcast_emu.nc", f"{d}/hindcast_emu_extra.nc"


def tag(set_):
    return set_.replace(":", "-")


def sh(cmd):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def assemble(set_, nproc, partial):
    base, out = rundir(set_), f"{SKILL}/{set_}"
    p = ["--partial"] if partial else []
    sh(PY + [f"{HERE}/assemble.py", base, "--out", out, "--nproc", str(nproc)] + p)
    sh(PY + [f"{HERE}/assemble_extra.py", base, "--out", out, "--nproc", str(nproc)] + p)


def tables(set_, leads):
    m, x = files(set_)
    out = f"{SKILL}/{tag(set_)}"
    sh(PY + [f"{HERE}/compute_skill.py", "--hindcast", m, "--out", out, "--leads", str(leads)])
    sh(PY + [f"{HERE}/compute_skill_extra.py", "--hindcast", x, "--out", out, "--leads", str(leads)])


def complete(set_):
    m, x = files(set_)
    if not (os.path.exists(m) and os.path.exists(x)):
        return False
    with xr.open_dataset(m) as d:
        return not int(d.attrs.get("partial", 0)) and int((d.n_members > 0).sum()) == d.sizes["init"]


def win_mean(v, a, b):
    v = [x for x in v[a - 1:b] if x is not None]
    return round(float(np.mean(v)), 4) if v else None


def g3(set_):
    system = set_[:-8] if "-oos" in set_ else set_
    p = f"{RESULTS}/{system}.json"
    if set_.startswith("old:") or not os.path.exists(p):
        return {"status": "not available (needs free runs: eval/results/<system>.json from eval/score.py)"}
    J = json.load(open(p))
    # the 1990 start explicitly (E3SM 0101, 8 members); the other starts are reported, not used (the old string
    # search picked whichever start came first in the json, e.g. 0201)
    starts = {k: s.get("nino_std_ratio") for k, s in J.get("starts", {}).items()}
    v = starts.get("1990")
    return {"status": "reported" if v is not None else "missing", "nino_std_ratio_vs_e3sm_0101": v,
            "start": "1990", "nino_std_ratio_by_start": starts,
            "band": [0.85, 1.15], "in_band": None if v is None else bool(0.85 <= v <= 1.15),
            "note": "criteria-ensemble Nino3.4 SD ratio vs E3SM 0101, 1990 start (eval/score.py); old G3 used the LE "
                    "and piControl"}


def md(J):
    g = J["gates"]
    L = [f"# S2D {J['set']} ({J['written']})", "",
         f"Set: {J['set']} ({J['n_starts']} starts{', PARTIAL' if J['partial'] else ''}); reference: {J['reference']}.",
         "Pipeline: eval/s2d/score_s2d.py (port of the old S2D skill pipeline; eval/README.md S2D).", "",
         "| quantity | May | Nov |", "|---|---|---|"]
    for k, lab in (("insample_nino_L4_9", "Nino3.4 ACC L4-9 (in-sample, vs HadISST)"),
                   ("insample_nino_L13_24", "Nino3.4 ACC L13-24 (in-sample)"),
                   ("e3sm_insample_nino_L4_9", "E3SM hindcasts, same metric"),
                   ("w4_nino_L4_9", "Nino3.4 ACC L4-9 (W4 CV, 1980-2015)"),
                   ("e3sm_w4_nino_L4_9", "E3SM, W4 CV")):
        v = J["headline"].get(k, {})
        L.append(f"| {lab} | {v.get('May')} | {v.get('Nov')} |")
    L += ["", "| gate | result | detail |", "|---|---|---|"]
    if "G1" in g:
        d = g["G1"]["detail"]
        L.append(f"| G1 skill vs {J['reference']} | {'PASS' if g['G1']['pass'] else 'FAIL'} | L4-9 d {d['4-9']['diff']:+.3f} "
                 f"[{d['4-9']['lo']:+.3f}, {d['4-9']['hi']:+.3f}]; L13-24 d {d['13-24']['diff']:+.3f} |")
    if "bar3" in g:  # EVAL-PLAN §3 item 3 statistics (reported; the decision is holistic)
        b = g["bar3"]["insample"]
        L.append(f"| bar3 non-inferiority vs {J['reference']} (May L4-9) | reported | d {b['diff']:+.3f}, lower90 "
                 f"{b['lower90']:+.3f}, P(d >= -0.02) {b['p_diff_ge_m0.02']:.2f}; rule d>=-0.02 & lower90>=-0.05: "
                 f"{b['rule_point_lb']}; rule P>=0.9: {b['rule_p90']} |")
    if "G2" in g:
        L.append(f"| G2 spread/skill | {'PASS' if g['G2']['pass'] else 'FAIL'} | {g['G2']['median_ssr_obs']} "
                 f"(May/Nov {g['G2']['median_ssr_obs_by_start']}); per-member pm {g['G2']['median_ssr_member']} |")
    L.append(f"| G3 free-run ENSO | {g['G3'].get('status')} | {g['G3'].get('nino_std_ratio_vs_e3sm_0101')} |")
    if g.get("G4"):
        L.append(f"| G4 collapse | {'PASS' if g['G4']['pass'] else 'FAIL'} | {g['G4']['n_flagged_members']} members flagged "
                 f"of {g['G4']['n_starts']} starts |")
    if "shock_lead1" in g:
        L.append(f"| G5 shock (reported) | - | lead-1 bias vs HadISST May {g['shock_lead1']['May']['bias']} / "
                 f"Nov {g['shock_lead1']['Nov']['bias']} K |")
    if J.get("scorecard"):
        L += ["", "## W4 scorecard (port of fixes_r28/score.py)", "", "```"] + J["scorecard"] + ["```"]
    if J.get("partial_table"):
        L += ["", "## Partial set: Nino3.4 ensemble mean by start and lead (K) vs HadISST (+273.15) and the old rc3 set",
              "", "```"] + J["partial_table"] + ["```"]
    return "\n".join(L) + "\n"


def partial_table(set_):
    """Smoke tests: per available start, ensemble-mean Nino3.4 of the first leads, HadISST, and old A-B4e3-S."""
    m, _ = files(set_)
    d = xr.open_dataset(m)
    old = xr.open_dataset(files("old:A-B4e3-S")[0])
    obs = xr.open_dataset(f"{C.DATA}/obs.nc")["nino34_hadisst"]
    rows = []
    for i, s in enumerate(d.init.values):
        nl = int(d.n_leads.values[i])
        if nl == 0:
            continue
        em = np.nanmean(d.nino34.values[i], -1)[:nl]
        sp = np.nanstd(d.nino34.values[i], -1, ddof=1)[:nl]
        eo = np.nanmean(old.nino34.values[i], -1)[:nl]
        iym = int(d.init_ym.values[i])
        ob = [float(obs.sel(ym=iym + k).values) + 273.15 for k in range(nl)]
        rows.append(f"{s} members {int(d.n_members.values[i])}: " + "; ".join(
            f"L{k + 1} {em[k]:.2f} (sd {sp[k]:.2f}) old {eo[k]:.2f} obs {ob[k]:.2f}" for k in range(nl)))
    return rows


def score(set_, ref, nproc=32, partial=False, do_scorecard=True, skip_assemble=False, skip_tables=False):
    t0 = dt.datetime.now()
    if not set_.startswith("old:") and not skip_assemble:
        assemble(set_, nproc, partial)
    m, x = files(set_)
    cand = xr.open_dataset(m)
    leads = 24
    if partial:
        leads = int(cand.n_leads.values[cand.n_leads.values > 0].min())
    if not (skip_tables and os.path.exists(f"{SKILL}/{tag(set_)}/skill_extra.tsv")):
        tables(set_, leads)
    e3 = xr.open_dataset(f"{C.DATA}/hindcast_e3sm.nc")
    n_starts = int((cand.n_members > 0).sum())
    J = {"set": set_, "written": t0.strftime("%Y-%m-%d %H:%M"), "partial": partial, "n_starts": n_starts,
         "leads_scored": leads, "reference": ref, "files": {"main": m, "extra": x},
         "skill_tables": f"{SKILL}/{tag(set_)}/skill_indices.tsv", "headline": {}, "gates": {}}
    if not set_.startswith("old:"):
        with np.errstate(invalid="ignore", divide="ignore"):
            c = CS.scan(rundir(set_), partial)
        json.dump(c, open(f"{SKILL}/{tag(set_)}/collapse_scan.json", "w"), indent=1)
        J["gates"]["G4"] = {"pass": c["n_flagged_members"] == 0, "n_starts": c["n_starts"],
                            "n_flagged_members": c["n_flagged_members"], "flagged": c["flagged"],
                            "min_ratio": min([v for k, v in c.items() if k.startswith("min_member") and v is not None]
                                             or [None]) if not partial else None}
    J["gates"]["G3"] = g3(set_)
    if not partial:
        refds = xr.open_dataset(files(ref)[0]) if ref and ref != set_ else None
        with np.errstate(invalid="ignore", divide="ignore"):
            r = G.evaluate(cand, refds, e3)
            re3 = G.e3sm_scores(e3)
        J["gates"].update(r["gates"])
        J["insample"] = {k: r[k] for k in ("obs", "gmt_detr", "pm")}
        J["headline"]["insample_nino_L4_9"] = {s: win_mean(r["obs"][s]["acc"], 4, 9) for s in ("May", "Nov")}
        J["headline"]["insample_nino_L13_24"] = {s: win_mean(r["obs"][s]["acc"], 13, 24) for s in ("May", "Nov")}
        J["headline"]["e3sm_insample_nino_L4_9"] = {s: win_mean(re3["obs"][s]["acc"], 4, 9) for s in ("May", "Nov")}
        if do_scorecard:
            arms = {tag(set_): (m, x)}
            if refds is not None:
                arms[tag(ref)] = files(ref)
            arms["E3SM"] = None
            refs = ([tag(ref)] if refds is not None else []) + ["E3SM"]
            res = SC.run(arms, refs=tuple(refs))
            out = f"{SKILL}/{tag(set_)}"
            for k, df in res.items():
                df.to_csv(f"{out}/scorecard_{k}.tsv", sep="\t", index=False, float_format="%.4f")
            J["scorecard"] = SC.text(res, arms)
            s = res["scores"]
            for arm, key in ((tag(set_), "w4_nino_L4_9"), ("E3SM", "e3sm_w4_nino_L4_9")):
                J["headline"][key] = {st: round(float(SC.get(s, target="nino34", obs="hadisst", start=st, trend="raw",
                                                             arm=arm)["acc_cv_4-9"].iloc[0]), 4) for st in ("May", "Nov")}
            J["scorecard_rows"] = s[s.arm == tag(set_)].to_dict("records")
    else:
        J["partial_table"] = partial_table(set_)
    J["elapsed_s"] = round((dt.datetime.now() - t0).total_seconds())
    os.makedirs(RESULTS, exist_ok=True)
    out = f"{RESULTS}/s2d-{tag(set_)}"
    with open(out + ".json.tmp", "w") as f:
        json.dump(J, f, indent=1, default=lambda o: None if isinstance(o, float) and not np.isfinite(o) else str(o))
    os.replace(out + ".json.tmp", out + ".json")
    with open(out + ".md", "w") as f:
        f.write(md(J))
    print(md(J))
    return J


def known_answer(skip_tables=False):
    """Re-score the old rc3 sets with this port and compare with the old campaign's numbers."""
    rows = []
    for s in ("old:A-B4e3-S", "old:A-B4e3-S-r28det"):
        J = score(s, ref="old:A-B4e3-S" if s != "old:A-B4e3-S" else None, skip_tables=skip_tables)
        h = J["headline"]
        got = {"insample_may_nino_L4_9": h["insample_nino_L4_9"]["May"], "w4_may_nino_L4_9": h["w4_nino_L4_9"]["May"],
               "w4_nov_nino_L4_9": h["w4_nino_L4_9"]["Nov"]}
        e3 = {"insample_may_nino_L4_9": h["e3sm_insample_nino_L4_9"]["May"], "w4_may_nino_L4_9": h["e3sm_w4_nino_L4_9"]["May"],
              "w4_nov_nino_L4_9": h["e3sm_w4_nino_L4_9"]["Nov"]}
        for k, v in KNOWN[s].items():
            rows.append(f"{s:22s} {k:24s} old {v:.3f} port {got[k]:.4f} {'OK' if abs(got[k] - v) < 0.0006 else 'DIFF'}")
        for k, v in KNOWN["E3SM"].items():
            rows.append(f"{'E3SM (with ' + s[4:] + ')':22s} {k:24s} old {v:.3f} port {e3[k]:.4f} "
                        f"{'OK' if abs(e3[k] - v) < 0.0006 else 'DIFF'}")
    txt = "\n".join(["S2D known answer (eval/s2d/score_s2d.py --known-answer)"] + rows) + "\n"
    open(f"{RESULTS}/s2d-known-answer.txt", "w").write(txt)
    print(txt)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("set", nargs="?")
    ap.add_argument("--ref", default=None)
    ap.add_argument("--nproc", type=int, default=32)
    ap.add_argument("--partial", action="store_true")
    ap.add_argument("--no-scorecard", action="store_true")
    ap.add_argument("--skip-assemble", action="store_true", help="reuse eval/s2d/skill/<SET>/hindcast_emu*.nc")
    ap.add_argument("--skip-tables", action="store_true", help="reuse eval/s2d/skill/<SET>/skill_*.tsv if present")
    ap.add_argument("--runs-dir", default=None, help="run directory of SET if not eval/s2d/runs/SET (smoke tests)")
    ap.add_argument("--known-answer", action="store_true")
    a = ap.parse_args()
    if a.known_answer:
        return known_answer(a.skip_tables)
    if not a.set:
        ap.error("SET required")
    if a.set.endswith("-oos") or "-oos0" in a.set:  # held-out members: W1 design, own truth (score_oos.py)
        import score_oos
        system = a.set.split("-oos")[0]
        members = (a.set.split("-oos")[1],) if a.set.split("-oos")[1] else score_oos.HELD
        return score_oos.score_new(system, members, a.ref or "old:B4e3-S", a.nproc, a.partial, a.skip_assemble)
    if a.runs_dir:
        RUNDIR[a.set] = os.path.abspath(a.runs_dir)
    ref = a.ref or ("rc3" if a.set != "rc3" and complete("rc3") else "old:A-B4e3-S")
    score(a.set, ref, a.nproc, a.partial, not a.no_scorecard, a.skip_assemble, a.skip_tables)


if __name__ == "__main__":
    main()
