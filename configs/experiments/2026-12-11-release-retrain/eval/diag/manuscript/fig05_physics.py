#!/usr/bin/env python3
"""Manuscript fig05 (physics: AIMIP CO2 tests) on the retrain atmospheres, from the CO2 battery results.

Source of the new numbers: eval/results/co2-a<tok>.json "aimip" (eval/co2.py, a port of O/scripts/aimip/*; the
same formulas: W40 = 1990-2029 on 0101 SST/ice, seed means of s101/s102, land = LANDFRAC >= 0.5 north of 60S).
  (a) W40 land T2m trend: E3SM truth / transient CO2 (hist) / CO2 held at 1990 (held); "retained" = held/hist.
      [old figure: held = hist - [hist-held] from the difference series; identical up to rounding]
  (b) tropical (20S-20N) W40 warming profile T_0..T_7: truth / hist / held (aimip.amplification.profile).
  (c) fast response, W35 = 1990-2024: emulator [hist-held] land trend vs the E3SM piClim-histGHG fast trend
      (0.048 K/dec; eval/ref/co2/piclim_land.npz, unchanged E3SM truth); R_fast with its 90 % bootstrap.
E3SM truth is the same for every atmosphere (0101; reused). Old values (B4e3 = rc3's atmosphere) come from the
manuscript snapshot evidence/runs/aimip/{results.json, summary.txt}.

    python -I eval/diag/manuscript/fig05_physics.py [--toks rc3 a3e6 ...]   (login node; json only, seconds)
Outputs eval/diag/out/manuscript/fig05_physics.{png,pdf} and fig05_physics.md (all atmospheres with an aimip arm).
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import ens25 as E  # noqa: E402

RES = f"{E.EVAL}/results"
AIMIP_OLD = f"{E.EV}/runs/aimip"
COLS = {"arc3": "#1B5E20", "a3e6": "#B0306A"}


def old_values():
    s = open(f"{AIMIP_OLD}/summary.txt").read()
    j = json.load(open(f"{AIMIP_OLD}/results.json"))

    def profile(label):
        line = next(ln for ln in s.splitlines() if ln.startswith("   " + label) and len(re.findall(r"[+-]\d+\.\d+", ln)) == 8)
        return [float(n) for n in re.findall(r"[+-]\d+\.\d+", line)]
    hist = j["M1"]["hist_land"]
    return {"truth_land": j["M1"]["truth_land"], "hist_land": hist, "held_land": hist - j["M1"]["co2eff"]["B4e3"],
            "prof_truth": profile("truth"), "prof_hist": profile("B4e3 hist"), "prof_held": profile("B4e3 held"),
            "fast_num": j["WR"]["num"], "fast_den": j["WR"]["den"], "R_fast": j["WR"]["Rfast"], "R_fast_ci": j["WR"]["Rfast_ci"],
            "A2_ratio": j["P1"]["ratio40"]}


def new_values(tag):
    p = f"{RES}/co2-{tag}.json"
    if not os.path.exists(p):
        return None
    a = json.load(open(p)).get("aimip")
    if not a:
        return None
    w = a["windows"]["W40"]["land"]
    am = a["amplification"]
    rf = a["R_fast"]
    return {"truth_land": w["truth"], "hist_land": w["hist"], "held_land": w["held"], "co2": w["co2"],
            "co2_se": w["co2_se"], "prof_truth": am["profile"]["truth"], "prof_hist": am["profile"]["hist"],
            "prof_held": am["profile"]["held"], "fast_num": rf["num"], "fast_den": rf["den"], "R_fast": rf["R_fast"],
            "R_fast_ci": rf["ci90"], "A2_ratio": [am["ratio"]] + list(am["ratio_ci90"]), "n_hist": a["n_hist"],
            "n_held": a["n_held"], "short": json.load(open(p)).get("short")}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--toks", nargs="+", default=["arc3", "a3e6"], help="co2 result tags a<tok> (arc3 = rc3 atmosphere)")
    a = ap.parse_args(argv)
    old = old_values()
    allt = sorted(os.path.basename(p)[4:-5] for p in glob.glob(f"{RES}/co2-a*.json"))
    have = {t: new_values(t) for t in allt}
    have = {t: v for t, v in have.items() if v}
    missing = [t for t in allt if t not in have]
    # ---- table
    L = ["# fig05 (AIMIP CO2 tests) on the retrain atmospheres", "",
         "Old = manuscript (B4e3 = rc3 atmosphere, evidence/runs/aimip). New = eval/results/co2-a<tok>.json (eval/co2.py).",
         "W40 = 1990-2029 land T2m trends (K/dec); retained = held/hist; R_fast = W35 [hist-held] land / E3SM "
         "piClim-histGHG fast (0.048 K/dec); A2 = tr(T_2)/tr(T_6) 20S-20N, ratio to E3SM.", "",
         "| atmosphere | truth | hist | held | retained | [hist-held] | fast num | R_fast [90%] | A2 ratio [90%] | T_0 hist / truth |",
         "|---|---|---|---|---|---|---|---|---|---|"]

    def row(name, v):
        ci = v["R_fast_ci"]
        a2 = v["A2_ratio"]
        return (f"| {name} | {v['truth_land']:+.3f} | {v['hist_land']:+.3f} | {v['held_land']:+.3f} | "
                f"{v['held_land'] / v['hist_land']:.2f} | {v['hist_land'] - v['held_land']:+.3f} | {v['fast_num']:+.3f} | "
                f"{v['R_fast']:.2f} [{ci[0]:.2f}, {ci[1]:.2f}] | {a2[0]:.2f} [{a2[1]:.2f}, {a2[2]:.2f}] | "
                f"{v['prof_hist'][0] / v['prof_truth'][0]:.2f} |")
    L.append(row("OLD B4e3 (manuscript)", old))
    for t, v in have.items():
        L.append(row(t + (" (fig)" if t in a.toks else ""), v))
    L += ["", f"Atmospheres in eval/results without an aimip arm (CO2 core set only: erf/p4k/step), so no fig05 "
          f"values: {', '.join(missing)}.",
          "To add one (GPU, 4 x 40-yr atmosphere-only runs): python -I eval/make_co2.py <tok> --only aimip (tok = tag without the leading a, e.g. bD2e4); "
          "python -I eval/make_task.py ...; then python -I eval/co2.py <tok>.", "",
          "Tropical W40 profile T_0..T_7 (K/dec):", ""]
    L.append("| arm | " + " | ".join(f"T_{i}" for i in range(8)) + " |")
    L.append("|---|" + "---|" * 8)
    L.append("| E3SM truth (old) | " + " | ".join(f"{x:+.3f}" for x in old["prof_truth"]) + " |")
    L.append("| OLD B4e3 hist | " + " | ".join(f"{x:+.3f}" for x in old["prof_hist"]) + " |")
    L.append("| OLD B4e3 held | " + " | ".join(f"{x:+.3f}" for x in old["prof_held"]) + " |")
    for t in a.toks:
        if t in have:
            for arm in ("hist", "held"):
                L.append(f"| {t} {arm} | " + " | ".join(f"{x:+.3f}" for x in have[t][f"prof_{arm}"]) + " |")
    md = "\n".join(L) + "\n"
    os.makedirs(E.OUTROOT, exist_ok=True)
    open(f"{E.OUTROOT}/fig05_physics.md", "w").write(md)
    print(md)

    # ---- figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 14, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                         "savefig.bbox": "tight"})
    toks = [t for t in a.toks if t in have]
    sets = [("old B4e3", old, E.BLUE)] + [(t, have[t], COLS.get(t, "#444444")) for t in toks]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), gridspec_kw={"width_ratios": [1.3, 1.25, 1]})
    ax = axes[0]
    nb = len(sets)
    wdt = .8 / nb
    ax.bar(-1, old["truth_land"], color=E.GREY, width=.5)
    for i, (nm, v, col) in enumerate(sets):
        for j, key in enumerate(("hist_land", "held_land")):
            x = j + (i - (nb - 1) / 2) * wdt
            ax.bar(x, v[key], width=wdt * .95, color=col, alpha=1.0 if j == 0 else .55, hatch=None if j == 0 else "//",
                   label=nm if j == 0 else None)
            if j == 1:
                ax.text(x, v[key] + .012, f"{v['held_land'] / v['hist_land']:.0%}", ha="center", fontsize=9)
    ax.set(xticks=[-1, 0, 1], xticklabels=["E3SM", "Transient\nCO$_2$", "Held\nCO$_2$"],
           ylabel="Land T2m trend (K decade$^{-1}$)", ylim=(0, .5), title="(a) Prescribed evolving SST")
    ax.legend(fontsize=9, frameon=False, loc="upper right")
    ax = axes[1]
    ax.plot(old["prof_truth"], np.arange(8), "o-", color=E.GREY, label="E3SM", ms=4)
    for nm, v, col in sets:
        ax.plot(v["prof_hist"], np.arange(8), "o-", color=col, ms=4, label=f"{nm} transient")
        ax.plot(v["prof_held"], np.arange(8), "o--", color=col, ms=4, alpha=.7, label=f"{nm} held")
    ax.invert_yaxis()
    ax.axvline(0, color=".8", lw=.8)
    ax.set(yticks=np.arange(8), yticklabels=[f"T$_{i}$" for i in range(8)], xlabel="Tropical warming (K decade$^{-1}$)",
           title="(b) Tropical profile")
    ax.legend(loc="lower left", fontsize=8, frameon=False)
    ax = axes[2]
    ax.bar(0, old["fast_den"], color=E.GREY, width=.6)
    for i, (nm, v, col) in enumerate(sets):
        ax.bar(1 + i, v["fast_num"], color=col, width=.6)
        ci = v["R_fast_ci"]
        ax.text(1 + i, v["fast_num"] + .006, f"{v['R_fast']:.1f}\n[{ci[0]:.1f}, {ci[1]:.1f}]", ha="center", fontsize=9)
    ax.set(xticks=range(1 + nb), xticklabels=["E3SM\nfixed-SST\nGHG"] + [nm for nm, _, _ in sets], ylim=(0, .22),
           ylabel="Fast land trend (K decade$^{-1}$)", title="(c) Fast response, 1990–2024")
    ax.tick_params(axis="x", labelsize=10)
    for ax in axes:
        ax.grid(axis="y", alpha=.12)
        ax.set_axisbelow(True)
    fig.tight_layout(w_pad=1.6)
    fig.savefig(f"{E.OUTROOT}/fig05_physics.pdf")
    fig.savefig(f"{E.OUTROOT}/fig05_physics.png", dpi=180)
    plt.close(fig)
    print(f"wrote {E.OUTROOT}/fig05_physics.{{png,pdf,md}}")


if __name__ == "__main__":
    main()
