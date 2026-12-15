#!/usr/bin/env python3
"""Manuscript fig06 on the retrain campaign: (a) internal annual variability ratios, (b) member T2m trend distributions.

(a) Port of the `own` method of O/scripts/spread/machine_effect_check.py (MACHINE-EFFECT-CHECK.md, rc3 table): per
    member, remove the set's own leave-one-out ensemble mean, then the residual linear trend; s.d. (ddof 1) x
    sqrt((n-1)/n); set value = mean over members; ratio EMU / E3SM. Indices and sources:
      index            EMU (collect.py cache)              T3 (recomputed, 25 LE members)
      Global T2m       A_t2m global (cos-lat)              le_series gmst (global TREFHT; old refhier gmst_trefht)
      Ocean surface T  O_sst global (SST, ~271.35 K ice)   le_series sst_all (TS, open water; 271.35 K under ice)
      Global-land T2m  A_t2m global, land weights          le_extra t2m_land
      Annual Nino3.4   annual mean of monthly nino34 (SST) annual mean of le_series nino34 (TS box)
    Deviation from the old check: its ocean index was refhier ts_ocn (TS over ocean incl. the ice surface); the old
    refhier files are deleted, so the open-water/freezing-point SST measure (the old ENS25 scorer's T3 SST) is used for
    T3 and EMU alike. T2 (four aigo members) cannot be recomputed (refhier deleted): the T2 denominator is
    T3_recomputed x (T2/T3)_old, with (T2/T3)_old = (EMU/T3)/(EMU/T2) read from the MACHINE-EFFECT-CHECK rc3 table
    (2-digit ratios: +-1-2 % rounding). The old T3 GMST 1970-2014 value (0.1069 K, notes/plan-1207 codex log, refhier)
    is the port check for the T3 recomputation.
(b) Per-member T2m trend 1950-2014 from ens25.py's score.json (new EMU) and the snapshot score.json (old rc3, T2, T3).

    python -I eval/diag/manuscript/fig06_ensemble.py --set le-rc3 [--label le-rc3] [--set2 le-abD2e4-orc3 ...]
Outputs eval/diag/out/manuscript/fig06_ensemble_<label>.{png,pdf}, variability_<label>.{json,md}. Run ens25.py on
the same set first (panel b). Smoke labels (SMOKE-*) are stamped on the figure. Windows the members do not cover are
replaced by the covered span (1960+ or first full year +10, to the last full year).
"""
import argparse
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import ens25 as E  # noqa: E402

ME = f"{E.EV}/notes/spread/MACHINE-EFFECT-CHECK.md"
# port check: T3 GMST 1950-2014 s.d. in MACHINE-EFFECT-CHECK.md (refhier gmst_trefht): own 0.107, linear 0.165, quadratic
# 0.116. (O/notes/plan-1207/extra-1207/codex.log:616 quotes "T3 0.1069" for own 1970-2014; the recomputation gives
# 0.1068 for 1950-2014 and 0.1031 for 1970-2014, so that log line most likely carries the 1950-2014 value.)
OLD_T3_GMST_1950_2014 = {"own": 0.107, "lin": 0.165, "quad": 0.116}
IDX = [("gmst", "Global T2m"), ("ocean", "Ocean surface T"), ("land", "Global-land T2m"), ("n34", "Annual Niño3.4")]
WINS = [(1960, 2014), (1970, 2014), (1990, 2014), (1950, 2014)]
FIGWIN = (1970, 2014)


def old_table():
    """rc3 own-forced ratios EMU/T3 (EMU/T2) by window from MACHINE-EFFECT-CHECK.md."""
    t = open(ME).read()
    cols = {"1960-2014 rc3": 2, "1970-2014 rc3": 3, "1990-2014 rc3": 4}
    rows = {"GMST": "gmst", "ocean TS": "ocean", "land T2m": "land", "Nino3.4 annual": "n34"}
    out = {}
    for line in t.splitlines():
        for lab, k in rows.items():
            if line.startswith(f"| {lab} |") and line.count("|") == 6 and "(" in line:
                cells = [c.strip() for c in line.split("|")[1:-1]]
                for cn, ci in cols.items():
                    a, b = re.search(r"([\d.]+) \(([\d.]+)\)", cells[ci]).groups()
                    w = tuple(int(x) for x in cn.split()[0].split("-"))
                    out.setdefault(k, {})[w] = (float(a), float(b))
    return out


def emu_series(prefix, cache=None, keep=None):
    S = {}
    for k, p in E.set_members(prefix, cache, keep):
        s = E.from_collect(p, maps=False)
        S[k] = {"year": s["year"], "gmst": s["t2m"], "ocean": s["sst"], "land": s["t2m_land"], "n34": s["nino34_ann"]}
    return S


def t3_series():
    S = {}
    for s in E.le_members(maps=False):
        S[s["member"]] = {"year": s["year"], "gmst": s["t2m"], "ocean": s["sst"], "land": s.get("t2m_land"),
                          "n34": s["nino34_ann"]}
    return S


def own_forced(S, index, y0, y1):
    """O/scripts/spread/machine_effect_check.py own_forced (verbatim logic)."""
    X = {}
    for k, s in S.items():
        if s.get(index) is None:
            continue
        v = E.on_years(s["year"], np.asarray(s[index], float), np.arange(y0, y1 + 1))
        if np.isfinite(v).all():
            X[k] = v
    n = len(X)
    if n < 3:
        return {}
    y = np.arange(y0, y1 + 1)
    tot = np.sum(list(X.values()), 0)
    out = {}
    for k, v in X.items():
        r = v - (tot - v) / (n - 1)
        r = r - np.polyval(np.polyfit(y, r, 1), y)
        out[k] = float(r.std(ddof=1) * np.sqrt((n - 1) / n))
    return out


def boot_ratio(a, b, nb=4000, seed=0):
    rng = np.random.default_rng(seed)
    a, b = np.array(list(a.values())), np.array(list(b.values()))
    r = [rng.choice(a, a.size).mean() / rng.choice(b, b.size).mean() for _ in range(nb)]
    return [float(np.percentile(r, 5)), float(np.percentile(r, 95))]


def variability(prefix, label, cache=None, keep=None):
    S = emu_series(prefix, cache, keep)
    T3 = t3_series()
    cov = E.coverage([{"year": s["year"], "t2m": s["gmst"]} for s in S.values()])
    old = old_table()
    wins = [w for w in WINS if w[0] >= cov[0] and w[1] <= cov[1]]
    if FIGWIN not in wins:
        wins.append((max(cov[0], 1960 if cov[0] <= 1950 else cov[0] + 10), min(cov[1], 2014)))
    rows = []
    for w in wins:
        for k, _ in IDX:
            e, t = own_forced(S, k, *w), own_forced(T3, k, *w)
            if not e or not t:
                continue
            me, m3 = np.mean(list(e.values())), np.mean(list(t.values()))
            o = old.get(k, {}).get(w)
            row = {"index": k, "window": f"{w[0]}-{w[1]}", "n_emu": len(e), "n_t3": len(t), "EMU": me, "T3": m3,
                   "EMU/T3": me / m3, "EMU/T3_ci90": boot_ratio(e, t), "old_EMU/T3": o[0] if o else None,
                   "old_EMU/T2": o[1] if o else None}
            if o:
                t2t3 = o[0] / o[1]
                row["T2_derived"] = m3 * t2t3
                row["EMU/T2"] = me / (m3 * t2t3)
                row["T2/T3_old_implied"] = t2t3
            rows.append(row)
    yy = np.arange(1950, 2015)
    G = [E.on_years(s["year"], s["gmst"], yy) for s in T3.values()]
    pc = {"own": float(np.mean(list(own_forced(T3, "gmst", 1950, 2014).values()))),
          "lin": float(np.mean([(v - np.polyval(np.polyfit(yy, v, 1), yy)).std(ddof=1) for v in G])),
          "quad": float(np.mean([(v - np.polyval(np.polyfit(yy, v, 2), yy)).std(ddof=1) for v in G]))}
    res = {"label": label, "set": prefix, "members": sorted(S), "coverage": cov, "rows": rows,
           "port_check_T3_gmst_1950_2014": {"recomputed": pc, "old_refhier": OLD_T3_GMST_1950_2014}}
    smoke = label.upper().startswith("SMOKE")
    L = [f"# fig06(a) internal annual variability, own-forced s.d., {label}" +
         ("  (SMOKE TEST: stand-in runs)" if smoke else ""), "",
         f"EMU = {prefix} (n={len(S)}), coverage {cov[0]}-{cov[1]}. T3 recomputed (25 LE members). T2 derived = "
         "T3 x (T2/T3) implied by the old rc3 table. Old = MACHINE-EFFECT-CHECK.md rc3 (ENS25, 25 members).",
         "Port check, T3 GMST 1950-2014 s.d. recomputed vs old refhier (MACHINE-EFFECT-CHECK.md): " +
         ", ".join(f"{k} {pc[k]:.4f} vs {OLD_T3_GMST_1950_2014[k]}" for k in pc) + ".", "",
         "| index | window | EMU (K) | T3 (K) | EMU/T3 new [90%] | EMU/T3 old | EMU/T2 new (derived) | EMU/T2 old |",
         "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        ci = r["EMU/T3_ci90"]
        L.append(f"| {r['index']} | {r['window']} | {r['EMU']:.4f} | {r['T3']:.4f} | {r['EMU/T3']:.2f} "
                 f"[{ci[0]:.2f}, {ci[1]:.2f}] | {r['old_EMU/T3'] if r['old_EMU/T3'] is not None else '-'} | "
                 f"{(format(r['EMU/T2'], '.2f') if r.get('EMU/T2') is not None else '-')} | {r['old_EMU/T2'] if r['old_EMU/T2'] is not None else '-'} |")
    return res, "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", required=True)
    ap.add_argument("--label", default=None)
    ap.add_argument("--cache-dir", default=E.CACHE)
    ap.add_argument("--members", default=None, help="k1-k2")
    a = ap.parse_args(argv)
    keep = None
    if a.members:
        k1, _, k2 = a.members.partition("-")
        keep = set(range(int(k1), int(k2 or k1) + 1))
    label = a.label or a.set
    smoke = label.upper().startswith("SMOKE")
    out = E.OUTROOT
    os.makedirs(out, exist_ok=True)
    res, md = variability(a.set, label, a.cache_dir, keep)
    json.dump(E.r4(res), open(f"{out}/variability_{label}.json", "w"), indent=1)
    open(f"{out}/variability_{label}.md", "w").write(md)
    print(md)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 14, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                         "savefig.bbox": "tight"})
    rows = res["rows"]
    win = f"{FIGWIN[0]}-{FIGWIN[1]}"
    if not any(r["window"] == win for r in rows):
        win = rows[-1]["window"]
    sel = {r["index"]: r for r in rows if r["window"] == win}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.08, 1]})
    ax = axes[0]
    y = np.arange(len(IDX))
    for j, (k, _) in enumerate(IDX):
        r = sel.get(k)
        if r is None:
            continue
        ax.errorbar(r["EMU/T3"], j - .1, xerr=[[r["EMU/T3"] - r["EMU/T3_ci90"][0]], [r["EMU/T3_ci90"][1] - r["EMU/T3"]]],
                    fmt="o", color=E.PURPLE, ms=7, label="new / T3" if j == 0 else None)
        if r.get("EMU/T2") is not None:
            ax.scatter(r["EMU/T2"], j + .1, color=E.GREY, s=48, label="new / T2 (derived)" if j == 0 else None)
        if r.get("old_EMU/T3") is not None:
            ax.scatter(r["old_EMU/T3"], j - .1, facecolors="none", edgecolors=E.PURPLE, s=60,
                       label="old rc3 ENS25 / T3" if j == 0 else None)
            ax.scatter(r["old_EMU/T2"], j + .1, facecolors="none", edgecolors=E.GREY, s=60,
                       label="old rc3 ENS25 / T2" if j == 0 else None)
    ax.axvline(1, color=E.GREY, lw=1, ls="--")
    ax.set(yticks=y, yticklabels=[n for _, n in IDX], xlim=(.5, 1.2), xlabel="Emulator / E3SM standard deviation",
           title=f"(a) Internal annual variability, {win.replace('-', '–')}")
    ax.invert_yaxis()
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.20), ncol=2, frameon=False, fontsize=11)
    ax.grid(axis="x", alpha=.18)
    # (b)
    ax = axes[1]
    old = json.load(open(E.OLD_SCORE))["groups"]
    sc = f"{E.OUTROOT}/ens25/{label}/score.json"
    newg = json.load(open(sc))["groups"] if os.path.exists(sc) else {}
    key = "trend_t2m_1950_2014"
    ttl = "1950–2014"
    nv = (newg.get("EMU", {}).get(key) or {}).get("values")
    groups = [(f"{label} ({len(nv) if nv else 0})", nv, E.BLUE), ("rc3 ENS25 old (25)", old["EMU"][key]["values"], "#8FB8C2"),
              ("T2 (4)", old["T2"][key]["values"], E.GREY), ("T3 (25)", old["T3"][key]["values"], E.PURPLE)]
    if not nv:  # smoke test on a short set: the covered span, against T3 recomputed on it
        ck = [k for k in newg.get("EMU", {}) if k.startswith("trend_t2m_") and k.endswith("_cov")]
        if ck:
            key = ck[0]
            a_, b_ = key.split("_")[2:4]
            ttl = f"{a_}–{b_} (covered span)"
            nv = newg["EMU"][key]["values"]
            groups = [(f"{label} ({len(nv)})", nv, E.BLUE),
                      ("T3 recomputed (25)", newg["T3_recomputed"][key]["values"], E.PURPLE)]
    for i, (g, v, col) in enumerate(groups):
        if not v:
            continue
        off = np.linspace(-.10, .10, len(v))
        ax.scatter(v, i + off, s=23, color=col, alpha=.8)
        ax.scatter(np.mean(v), i, s=90, marker="|", linewidths=2, color="black")
    ax.set(yticks=range(len(groups)), yticklabels=[g for g, _, _ in groups],
           xlabel="Individual-member T2m trend (K decade$^{-1}$)", title=f"(b) Warming distributions, {ttl}")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.18)
    if smoke:
        fig.suptitle(f"SMOKE TEST: stand-in runs {a.set} (not the 25-member LE)", color="firebrick", fontsize=13)
    fig.tight_layout(w_pad=2.3)
    fig.savefig(f"{out}/fig06_ensemble_{label}.pdf")
    fig.savefig(f"{out}/fig06_ensemble_{label}.png", dpi=180)
    plt.close(fig)
    print(f"wrote {out}/fig06_ensemble_{label}.{{png,pdf}}, variability_{label}.{{json,md}}")


if __name__ == "__main__":
    main()
