"""Headline numbers of the S2D paper analyses per hindcast set and a combined comparison (12-13; replaces
O/scripts/s2d_paper/summarize.py, which summarised one set).

    python -I eval/diag/s2d_paper/summarize.py            (login node, seconds; after a1/a2/a4/a7 [and a6] per set)
Reads eval/diag/out/s2d_paper/<set>/a*_*.json; writes <set>/summary.json per set and the combined
eval/diag/out/s2d_paper/summary.{json,md}. Sets: lib_paper.SETS plus old-A-B4e3-S (known-answer set) when present.

Headlines:
  a1  Niño3.4 ensemble-mean ACC, May/Nov starts, windows 1-3/4-9/13-24, kind 'mmean' (mean of the monthly ACCs: the
      old paper's 0.749 metric) and 'raw' (ACC of the window mean); E3SM and persistence; set - E3SM and set - rc3 with
      the paired start-year bootstrap 95% interval; counts of significant cells (88 per kind).
  a4  spring barrier: lowest monthly Niño3.4 ACC over leads 1-12 (lead, target month), set and E3SM, per start month.
  a2  Niño3.4 spread/RMSE x sqrt(11/10) vs reference (median over leads 3-12, 13-24), set and E3SM; spread ratio
      set/E3SM; median over the 11 indices of the set's ssr (leads 3-12).
  a7  DJF teleconnection pattern correlation with observations (global domain) and amplitude ratio, tas/pr/psl, for
      Nov starts year 1 and May starts year 1; set, E3SM and set-vs-rc3.
  a6  (if run, run_heavy.sh) detrended tas/pr/ts ACC area means, leads 1-12, and FDR area fractions below/above E3SM.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib_paper as L  # noqa: E402

MON = "JFMAMJJASOND"
WIN = ("1-3", "4-9", "13-24")


def _load(set_, name):
    p = f"{L.OUT_ROOT}/{set_}/{name}.json"
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def _f(x):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else x


def a1_head(j):
    out = {}
    for r in j["rows"]:
        if r["index"] != "nino34" or r["window"] not in WIN or r["kind"] not in ("mmean", "raw"):
            continue
        k = f"{r['kind']}_{r['start']}_{r['window']}"
        d = dict(acc=r["acc_emu"], acc_e3sm=r["acc_e3sm"], acc_pers=r["acc_pers"], d_e3sm=r["d_emu_e3sm"],
                 d_e3sm_ci=[r["d_emu_e3sm_lo"], r["d_emu_e3sm_hi"]])
        if "d_emu_rc3" in r:
            d.update(acc_rc3=r["acc_rc3"], d_rc3=r["d_emu_rc3"], d_rc3_ci=[r["d_emu_rc3_lo"], r["d_emu_rc3_hi"]])
        out[k] = d
    cnt = {kind: {k: v for k, v in s.items() if not k.endswith("_cells")} for kind, s in j["summary"].items()}
    return dict(nino34=out, sig_cell_counts=cnt)


def a4_head(j):
    out = {}
    for sm, r in j["results"].items():
        tm = r["target_month"]
        d = {}
        for s in ("emu", "e3sm"):
            a = np.array(r[f"acc_{s}"][:12], float)
            i = int(np.nanargmin(a))
            d[s] = dict(min_acc=round(float(a[i]), 4), lead=i + 1, target_month=MON[tm[i] - 1])
        d["acc_lead7"] = dict(set=r["acc_emu"][6], e3sm=r["acc_e3sm"][6], target_month=MON[tm[6] - 1])
        if "acc_rc3" in r:
            a = np.array(r["acc_rc3"][:12], float)
            i = int(np.nanargmin(a))
            d["rc3"] = dict(min_acc=round(float(a[i]), 4), lead=i + 1, target_month=MON[tm[i] - 1])
            d["leads_sig_vs_rc3_1_12"] = [k + 1 for k in range(12) if r["d_acc_rc3_lo"][k] > 0 or r["d_acc_rc3_hi"][k] < 0]
        d["leads_sig_vs_e3sm_1_12"] = [k + 1 for k in range(12) if r["d_acc_lo"][k] > 0 or r["d_acc_hi"][k] < 0]
        out[sm] = d
    return out


def a2_head(j):
    s = j["summary"]
    n = s["nino34"]
    out = {sm: {k: n[sm][k] for k in ("ssr_obs_emu_3-12", "ssr_obs_emu_13-24", "ssr_obs_e3sm_3-12", "ssr_obs_e3sm_13-24",
                                      "spread_ratio_3-12", "spread_ratio_13-24")} for sm in ("May", "Nov")}
    for sm in ("May", "Nov"):
        out[sm]["median_ssr_obs_emu_3-12_all_indices"] = float(np.nanmedian([s[i][sm]["ssr_obs_emu_3-12"] for i in s]))
        out[sm]["median_ssr_obs_e3sm_3-12_all_indices"] = float(np.nanmedian([s[i][sm]["ssr_obs_e3sm_3-12"] for i in s]))
    return out


def a7_head(j):
    out = {}
    for r in j["rows"]:
        if r["domain"] != "global" or r["season"] not in ("Nov_y1", "May_y1", "Nov_y2"):
            continue
        d = dict(r_set=_f(r["r_emu_obs"]), r_e3sm=_f(r["r_e3sm_obs"]), amp_set=_f(r["amp_emu_obs"]),
                 amp_e3sm=_f(r["amp_e3sm_obs"]), r_set_e3sm=_f(r["r_emu_e3sm"]))
        if "r_emu_rc3" in r:
            d["r_set_rc3"] = _f(r["r_emu_rc3"])
        out[f"{r['season']}_{r['field']}"] = d
    return out


def a6_head(j):
    out = {}
    for k, v in j["maps"].items():
        if "_1-12_detr" in k:
            out[k] = {kk: v[kk] for kk in v if kk in ("area_mean_emu", "area_mean_e3sm", "area_mean_rc3",
                                                      "frac_emu_below_fdr", "frac_emu_above_fdr",
                                                      "frac_emu_below_rc3_fdr", "frac_emu_above_rc3_fdr")}
    return dict(nboot=j.get("nboot"), check_vs_skill_maps=j.get("check_vs_skill_maps_nc_max_abs"), maps_1_12_detr=out)


def fmt(x, n=2):
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{n}f}"


def main():
    sets = list(L.SETS) + [s for s in ("old-A-B4e3-S",) if os.path.isdir(f"{L.OUT_ROOT}/{s}")]
    allsum = {}
    for s in sets:
        h = {"set": s}
        for name, key, fn in (("a1_scorecard", "a1", a1_head), ("a4_spring_barrier", "a4", a4_head),
                              ("a2_calibration", "a2", a2_head), ("a7_teleconnections", "a7", a7_head),
                              ("a6_maps", "a6", a6_head)):
            j = _load(s, name)
            h[key] = fn(j) if j else None
        L.write_json(h, f"{L.OUT_ROOT}/{s}/summary.json")
        allsum[s] = h
    L.write_json(dict(description=__doc__, sets=allsum), f"{L.OUT_ROOT}/summary.json")

    md = ["# S2D paper analyses (A1, A2, A4, A7; A6 if run): retrain hindcast sets vs E3SM", "",
          "Generated by eval/diag/s2d_paper/summarize.py. E3SM = E3SM S2D hindcasts (10 members). old-A-B4e3-S = old "
          "campaign set (known-answer check). Intervals: paired start-year bootstrap 95% (10,000 draws).", "",
          "## Niño3.4 ACC (mean of monthly ACCs over the window; 'mmean')", "",
          "| set | start | 1-3 | 4-9 | 13-24 | E3SM 1-3/4-9/13-24 | set−E3SM 4-9 [CI] | set−rc3 4-9 [CI] | set−rc3 13-24 [CI] |",
          "|---|---|---|---|---|---|---|---|---|"]
    for s, h in allsum.items():
        if not h["a1"]:
            continue
        n = h["a1"]["nino34"]
        for sm in ("May", "Nov"):
            g = {w: n[f"mmean_{sm}_{w}"] for w in WIN}
            e = "/".join(fmt(g[w]["acc_e3sm"]) for w in WIN)
            de = f"{fmt(g['4-9']['d_e3sm'], 3)} [{fmt(g['4-9']['d_e3sm_ci'][0], 3)}, {fmt(g['4-9']['d_e3sm_ci'][1], 3)}]"
            dr = dr2 = "–"
            if "d_rc3" in g["4-9"]:
                dr = f"{fmt(g['4-9']['d_rc3'], 3)} [{fmt(g['4-9']['d_rc3_ci'][0], 3)}, {fmt(g['4-9']['d_rc3_ci'][1], 3)}]"
                dr2 = (f"{fmt(g['13-24']['d_rc3'], 3)} [{fmt(g['13-24']['d_rc3_ci'][0], 3)}, "
                       f"{fmt(g['13-24']['d_rc3_ci'][1], 3)}]")
            md.append(f"| {s} | {sm} | {fmt(g['1-3']['acc'], 3)} | {fmt(g['4-9']['acc'], 3)} | {fmt(g['13-24']['acc'], 3)} "
                      f"| {e} | {de} | {dr} | {dr2} |")
    md += ["", "Same, ACC of the window-mean anomaly ('raw'):", "",
           "| set | start | 1-3 | 4-9 | 13-24 | E3SM 1-3/4-9/13-24 | pers 1-3/4-9/13-24 | set−rc3 4-9 [CI] |", "|---|---|---|---|---|---|---|---|"]
    for s, h in allsum.items():
        if not h["a1"]:
            continue
        n = h["a1"]["nino34"]
        for sm in ("May", "Nov"):
            g = {w: n[f"raw_{sm}_{w}"] for w in WIN}
            dr = "–"
            if "d_rc3" in g["4-9"]:
                dr = f"{fmt(g['4-9']['d_rc3'], 3)} [{fmt(g['4-9']['d_rc3_ci'][0], 3)}, {fmt(g['4-9']['d_rc3_ci'][1], 3)}]"
            md.append(f"| {s} | {sm} | " + " | ".join(fmt(g[w]["acc"], 3) for w in WIN) + " | "
                      + "/".join(fmt(g[w]["acc_e3sm"]) for w in WIN) + " | " + "/".join(fmt(g[w]["acc_pers"]) for w in WIN)
                      + f" | {dr} |")
    md += ["", "## A1 scorecard: significant cells (of 88: 11 indices x 2 start months x 4 windows)", "",
           "| set | kind | set>E3SM | set<E3SM | set>pers | set<pers | set>rc3 | set<rc3 | median set−E3SM |",
           "|---|---|---|---|---|---|---|---|---|"]
    for s, h in allsum.items():
        if not h["a1"]:
            continue
        for kind in ("raw", "detr"):
            c = h["a1"]["sig_cell_counts"][kind]
            md.append(f"| {s} | {kind} | {c['emu_gt_e3sm_sig']} | {c['emu_lt_e3sm_sig']} | {c['emu_gt_pers_sig']} | "
                      f"{c['emu_lt_pers_sig']} | {c.get('emu_gt_rc3_sig', '–')} | {c.get('emu_lt_rc3_sig', '–')} | "
                      f"{fmt(c['median_d_emu_e3sm'], 3)} |")
    md += ["", "## A4 spring barrier: lowest monthly Niño3.4 ACC over leads 1-12", "",
           "| set | start | set min (lead, target) | E3SM min (lead, target) | lead 7 set / E3SM | leads sig vs E3SM | leads sig vs rc3 |",
           "|---|---|---|---|---|---|---|"]
    for s, h in allsum.items():
        if not h["a4"]:
            continue
        for sm in ("May", "Nov"):
            d = h["a4"][sm]
            md.append(f"| {s} | {sm} | {fmt(d['emu']['min_acc'])} ({d['emu']['lead']}, {d['emu']['target_month']}) | "
                      f"{fmt(d['e3sm']['min_acc'])} ({d['e3sm']['lead']}, {d['e3sm']['target_month']}) | "
                      f"{fmt(d['acc_lead7']['set'])} / {fmt(d['acc_lead7']['e3sm'])} | "
                      f"{','.join(map(str, d['leads_sig_vs_e3sm_1_12'])) or 'none'} | "
                      f"{','.join(map(str, d.get('leads_sig_vs_rc3_1_12', []))) or ('none' if 'rc3' in d else '–')} |")
    md += ["", "## A2 calibration: Niño3.4 spread/RMSE × √(11/10) (median over leads; 1 = reliable)", "",
           "| set | start | set 3-12 | set 13-24 | E3SM 3-12 | E3SM 13-24 | spread set/E3SM 3-12 | median ssr all indices 3-12 (set / E3SM) |",
           "|---|---|---|---|---|---|---|---|"]
    for s, h in allsum.items():
        if not h["a2"]:
            continue
        for sm in ("May", "Nov"):
            d = h["a2"][sm]
            md.append(f"| {s} | {sm} | {fmt(d['ssr_obs_emu_3-12'])} | {fmt(d['ssr_obs_emu_13-24'])} | "
                      f"{fmt(d['ssr_obs_e3sm_3-12'])} | {fmt(d['ssr_obs_e3sm_13-24'])} | {fmt(d['spread_ratio_3-12'])} | "
                      f"{fmt(d['median_ssr_obs_emu_3-12_all_indices'])} / {fmt(d['median_ssr_obs_e3sm_3-12_all_indices'])} |")
    md += ["", "## A7 DJF teleconnections (global 60S-75N): pattern correlation with obs (amplitude ratio)", "",
           "psl over ocean only, emulator PS; '–' = no PS cache (raw monthly output of that set pruned).", "",
           "| set | season | tas set | tas E3SM | pr set | pr E3SM | psl set | psl E3SM | r(set, rc3) tas/pr/psl |",
           "|---|---|---|---|---|---|---|---|---|"]
    for s, h in allsum.items():
        if not h["a7"]:
            continue
        for se in ("Nov_y1", "May_y1", "Nov_y2"):
            g = {v: h["a7"][f"{se}_{v}"] for v in ("tas", "pr", "psl")}
            cells = []
            for v in ("tas", "pr", "psl"):
                cells += [f"{fmt(g[v]['r_set'])} ({fmt(g[v]['amp_set'])})", f"{fmt(g[v]['r_e3sm'])} ({fmt(g[v]['amp_e3sm'])})"]
            rr = "/".join(fmt(g[v].get("r_set_rc3")) for v in ("tas", "pr", "psl")) if "r_set_rc3" in g["tas"] else "–"
            md.append(f"| {s} | {se} | " + " | ".join(cells) + f" | {rr} |")
    if any(h["a6"] for h in allsum.values()):
        md += ["", "## A6 detrended ACC maps, leads 1-12 (area mean; FDR 0.10 area fraction set below / above E3SM, rc3)", "",
               "| set | map | set | E3SM | below/above E3SM | below/above rc3 |", "|---|---|---|---|---|---|"]
        for s, h in allsum.items():
            if not h["a6"]:
                continue
            for k, v in h["a6"]["maps_1_12_detr"].items():
                md.append(f"| {s} | {k} | {fmt(v['area_mean_emu'])} | {fmt(v['area_mean_e3sm'])} | "
                          f"{fmt(v['frac_emu_below_fdr'], 3)}/{fmt(v['frac_emu_above_fdr'], 3)} | "
                          f"{fmt(v.get('frac_emu_below_rc3_fdr'), 3)}/{fmt(v.get('frac_emu_above_rc3_fdr'), 3)} |")
    else:
        md += ["", "A6 maps not run yet (compute node: eval/diag/s2d_paper/run_heavy.sh)."]
    with open(f"{L.OUT_ROOT}/summary.md", "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
