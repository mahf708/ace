#!/usr/bin/env python3
"""Fig. 7 analogue (manuscript scripts/make_overview_figures.py prediction()): S2D Nino3.4 ACC by lead, May and Nov
starts 1980-2015 (n = 36), for rc3, a3e6-orc3 and abD2e2-orc3, with the manuscript's E3SM, persistence and held-out
XRO curves.

Sources
  new systems   N/eval/s2d/skill/<SYS>/skill_indices.nc, init_acc(index=nino34 [HadISST], init_set=max, lead 1..24):
                the in-sample monthly ACC of the 10-member ensemble mean, lead-dependent in-sample climatology, 36
                starts 1980-2015. Its mean over leads 4-9 equals scorecard_scores.tsv acc_in_4-9 (W4 convention),
                and N's scorecard reproduces the old B4e3+Se50 0.749 / E3SM 0.820 (score_s2d.py KNOWN).
  E3SM, persistence, XRO-cv, earlier emulator (B4e3+Se50, no ramp)
                manuscript evidence (unchanged references): runs/deep/w4-verification/scores_all.json acc_in and
                scores_xro.tsv (XRO-cv acc_4-9). N's persist_acc is printed as a check (same HadISST, same starts).
  CIs / paired differences: N's scorecard_scores.tsv (acc_cv_4-9 95 % block bootstrap) and scorecard_diffs.tsv.
CPU: seconds (login node).
    python -I eval/diag/manuscript/fig07_prediction.py
Writes out/manuscript/fig07_prediction.{png,pdf}, fig07_prediction.json, fig07_prediction.tsv
"""
import csv
import os
import sys

import numpy as np
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import style as S  # noqa: E402
from style import plt, BLUE, ORANGE, GREY, PURPLE  # noqa: E402

SYS = ["rc3", "a3e6-orc3", "abD2e2-orc3"]
MON = {"May": 5, "Nov": 11}
SKILL = S.EVAL / "s2d" / "skill"


def tsv(path):
    return list(csv.DictReader(open(path), delimiter="\t"))


def load():
    j = S.evidence_json("runs/deep/w4-verification/scores_all.json")
    xro = tsv(S.EV / "runs/deep/w4-verification/scores_xro.tsv")
    res = {"source": {"new": "eval/s2d/skill/<SYS>/skill_indices.nc init_acc nino34 init_set=max",
                      "old": "manuscript evidence runs/deep/w4-verification/{scores_all.json,scores_xro.tsv}"},
           "acc_by_lead": {}, "summary": {}, "checks": {}}
    for mon, mi in MON.items():
        A = {}
        for s in SYS:
            d = xr.open_dataset(SKILL / s / "skill_indices.nc")
            sel = dict(index="nino34", start_month=mi, init_set="max")
            assert list(d.lead.values[:24]) == [str(i) for i in range(1, 25)]
            n = int(d.n_inits.sel(**sel))
            y0 = int(d.first_init_year.sel(**sel))
            assert (n, y0) == (36, 1980), (s, mon, n, y0)
            A[s] = d.init_acc.sel(**sel).values[:24].astype(float)
            if s == "rc3":
                pn = d.persist_acc.sel(**sel).values[:24].astype(float)
            d.close()
        for k, lab in (("B4e3+Se50", "old_emulator_B4e3+Se50_noramp"), ("E3SM", "E3SM"), ("Persistence", "Persistence")):
            A[lab] = np.array(j[f"nino34|{k}|{mon}|raw"]["acc_in"], float)
        x = next(r for r in xro if r["start"] == mon and r["trend"] == "raw" and r["system"] == "XRO-cv")
        res["acc_by_lead"][mon] = {k: [round(float(v), 4) for v in a] for k, a in A.items()}
        res["acc_by_lead"][mon]["XRO-cv_L4-9"] = float(x["acc_4-9"])
        res["checks"][f"persistence_N_minus_evidence_maxabs_{mon}"] = float(np.max(np.abs(pn - A["Persistence"])))
        # headline windows (mean of monthly ACCs, as the manuscript)
        sm = {}
        for k, a in A.items():
            sm[k] = {"L1-3": float(a[:3].mean()), "L4-9": float(a[3:9].mean()), "L13-24": float(a[12:24].mean())}
        sm["XRO-cv"] = {"L4-9": float(x["acc_4-9"]), "L4-9_lo": float(x["lo_4-9"]), "L4-9_hi": float(x["hi_4-9"])}
        for s in SYS:
            row = next(r for r in tsv(SKILL / s / "scorecard_scores.tsv") if r["target"] == "nino34"
                       and r["obs"] == "hadisst" and r["start"] == mon and r["trend"] == "raw" and r["arm"] == s)
            sm[s]["acc_cv_4-9"] = float(row["acc_cv_4-9"])
            sm[s]["acc_cv_4-9_95"] = [float(row["acc_cv_4-9_lo"]), float(row["acc_cv_4-9_hi"])]
            sm[s]["scorecard_acc_in_4-9"] = float(row["acc_in_4-9"])
            for r in tsv(SKILL / s / "scorecard_diffs.tsv"):
                if r["target"] == "nino34" and r["obs"] == "hadisst" and r["start"] == mon and r["trend"] == "raw" \
                        and r["pair"].startswith(s + "-"):
                    sm[s][f"d_4-9 {r['pair']}"] = [float(r["d_4-9"]), float(r["d_4-9_lo"]), float(r["d_4-9_hi"])]
                    sm[s][f"d_13-24 {r['pair']}"] = [float(r["d_13-24"]), float(r["d_13-24_lo"]),
                                                     float(r["d_13-24_hi"])]
            assert abs(sm[s]["scorecard_acc_in_4-9"] - sm[s]["L4-9"]) < 6e-4, (s, mon)
        res["summary"][mon] = sm
    return res


def figure(res):
    fig, axes = plt.subplots(2, 1, figsize=(7.4, 6.7), sharex=True, sharey=True)
    L = np.arange(1, 25)
    for ax, mon in zip(axes, MON):
        A = res["acc_by_lead"][mon]
        ax.plot(L, A["old_emulator_B4e3+Se50_noramp"], color=BLUE, ls=":", lw=1.4, label="Earlier emulator (no ramp)")
        for s in SYS:
            ax.plot(L, A[s], color=S.SYSCOL[s], lw=1.9, label=S.LABEL[s])
        ax.plot(L, A["E3SM"], color=ORANGE, lw=1.9, label="E3SM")
        ax.plot(L, A["Persistence"], color=GREY, ls="--", lw=1.9, label="Persistence")
        ax.plot(6.5, A["XRO-cv_L4-9"], marker="D", ms=7, color=PURPLE, ls="None", label="Held-out XRO, leads 4–9 mean")
        ax.axvspan(4, 9, color=".93", zorder=-2)
        ax.axhline(0, color=".6", lw=.8)
        ax.set(title=f"{mon} starts, 1980–2015 (n = 36)", xlim=(1, 24), ylim=(-.4, 1),
               ylabel="Niño3.4 ACC")
        ax.grid(alpha=.15)
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=10, ncol=2,
               loc="upper center", bbox_to_anchor=(.5, 1.06), frameon=False)
    axes[1].set_xlabel("Lead month (1 = start month)")
    fig.tight_layout(rect=(0, 0, 1, .90))
    S.save(fig, "fig07_prediction")


def table(res):
    cols = ["old_emulator_B4e3+Se50_noramp", "rc3", "a3e6-orc3", "abD2e2-orc3", "E3SM", "Persistence", "XRO-cv"]
    with open(S.OUT / "fig07_prediction.tsv", "w") as f:
        f.write("start\twindow\t" + "\t".join(cols) + "\n")
        for mon, sm in res["summary"].items():
            for w in ("L1-3", "L4-9", "L13-24"):
                f.write(f"{mon}\t{w}\t" + "\t".join(f"{sm[c][w]:.3f}" if w in sm[c] else "" for c in cols) + "\n")


def main():
    res = load()
    S.dump(res, "fig07_prediction.json")
    table(res)
    figure(res)
    for mon, sm in res["summary"].items():
        print(mon, {k: round(v["L4-9"], 3) for k, v in sm.items()})
    print(res["checks"])


if __name__ == "__main__":
    main()
