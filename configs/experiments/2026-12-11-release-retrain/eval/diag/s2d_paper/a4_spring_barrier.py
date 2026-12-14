"""A4 (E11): Niño3.4 spring barrier. ACC and MSSS as target month x lead, May and Nov starts, emulator, E3SM, difference.

    python -I eval/diag/s2d_paper/a4_spring_barrier.py --set <set>     (login node is fine, ~10 s)
Writes eval/diag/out/s2d_paper/<set>/a4_spring_barrier.{tsv,json}, a4_spring_barrier.png.
Port (12-13) of O/scripts/s2d_paper/a4_spring_barrier.py: paths, --set, and an added paired bootstrap of set - rc3
(d_acc_rc3_*, d_msss_rc3_*; same draws) when the set is not rc3. Definitions unchanged.

Monthly leads 1..24 (lead 1 = start month), HadISST Niño3.4, 36 starts per start month (1980-2015), lead-dependent
anomalies (as A1). With two start months, each start month is one diagonal of the target-month x lead plane: target month
= start month + lead - 1. ACC (ensemble mean), MSSS = 1 - MSE / mean(reference anomaly^2), sd_ratio = s.d. of the
ensemble-mean anomaly / s.d. of the reference anomaly; persistence for reference. Paired bootstrap over start years
(10,000) of emu - E3SM for ACC and MSSS per lead.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib_paper as L  # noqa: E402

MON = "JFMAMJJASOND"


def msss(f, o, axis=0):
    return 1 - ((f - o) ** 2).mean(axis) / (o ** 2).mean(axis)


def main():
    a = L.parser(__doc__).parse_args()
    L.set_system(a.set)
    obs = L.obs_index("nino34")
    rows, res = [], {}
    for sm in L.SM:
        he = L.select(L.hindcast("emu", "nino34"), sm, obs)
        hx = L.select(L.hindcast("e3sm", "nino34"), sm, obs)
        hr = L.select(L.hindcast("rc3", "nino34"), sm, obs)
        assert (he["init"].values == hx["init"].values).all() and (he["init"].values == hr["init"].values).all()
        fr = L.anom(np.nanmean(hr.values, 2))
        leads = he["lead"].values
        fe, fx = L.anom(np.nanmean(he.values, 2)), L.anom(np.nanmean(hx.values, 2))
        o = L.anom(L.aligned_obs(obs, he))
        p = np.repeat(L.anom(L.persistence(obs, he))[:, None], len(leads), 1)
        idx = L.boot_idx(len(o))
        r = {}
        for s, f in (("emu", fe), ("e3sm", fx), ("pers", p)):
            r[f"acc_{s}"] = L.corr(f, o)
            r[f"msss_{s}"] = msss(f, o)
            r[f"sdr_{s}"] = f.std(0) / o.std(0)
        bae, bax = L.boot_corr(fe, o, idx), L.boot_corr(fx, o, idx)
        bme = 1 - ((fe[idx] - o[idx]) ** 2).mean(1) / (o[idx] ** 2).mean(1)
        bmx = 1 - ((fx[idx] - o[idx]) ** 2).mean(1) / (o[idx] ** 2).mean(1)
        for k, d in (("acc", bae - bax), ("msss", bme - bmx)):
            r[f"d_{k}_lo"] = np.percentile(d, 2.5, 0)
            r[f"d_{k}_hi"] = np.percentile(d, 97.5, 0)
        if L.has_ref():
            r["acc_rc3"] = L.corr(fr, o)
            r["msss_rc3"] = msss(fr, o)
            bar = L.boot_corr(fr, o, idx)
            bmr = 1 - ((fr[idx] - o[idx]) ** 2).mean(1) / (o[idx] ** 2).mean(1)
            for k, d in (("acc", bae - bar), ("msss", bme - bmr)):
                r[f"d_{k}_rc3_lo"] = np.percentile(d, 2.5, 0)
                r[f"d_{k}_rc3_hi"] = np.percentile(d, 97.5, 0)
        target = (sm - 1 + leads - 1) % 12 + 1
        for j, L_ in enumerate(leads):
            rows.append(dict(start=L.SM[sm], lead=int(L_), target_month=int(target[j]), n=len(o),
                             **{k: float(v[j]) for k, v in r.items()}))
        res[L.SM[sm]] = {k: L.r4(v) for k, v in r.items()} | {"target_month": target.tolist()}
        print(L.SM[sm], "acc emu", np.round(r["acc_emu"][:12], 2), "\n   e3sm", np.round(r["acc_e3sm"][:12], 2),
              "\n msss emu", np.round(r["msss_emu"][:12], 2), "\n   e3sm", np.round(r["msss_e3sm"][:12], 2), flush=True)
    L.write_tsv(rows, f"{L.OUT}/a4_spring_barrier.tsv")
    L.write_json(dict(description=__doc__, results=res), f"{L.OUT}/a4_spring_barrier.json")
    plot(res)


def plot(res):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(16, 7.5))
    for i, sm in enumerate(("May", "Nov")):
        r = res[sm]
        tm = r["target_month"]
        for j, k in enumerate(("acc", "msss")):
            ax = axes[i, j]
            M = np.array([r[f"{k}_e3sm"], r[f"{k}_emu"], np.array(r[f"{k}_emu"]) - np.array(r[f"{k}_e3sm"]), r[f"{k}_pers"]],
                         float)
            im = ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
            for a in range(M.shape[0]):
                for b in range(M.shape[1]):
                    sig = a == 2 and (r[f"d_{k}_lo"][b] > 0 or r[f"d_{k}_hi"][b] < 0)
                    ax.text(b, a, f"{M[a, b]:.2f}" if M[a, b] > -9.95 else "<-9.9", ha="center", va="center", fontsize=6.5,
                            fontweight="bold" if sig else "normal", color="k")
                    if sig:
                        ax.add_patch(plt.Rectangle((b - 0.5, a - 0.5), 1, 1, fill=False, lw=1.2, ec="k"))
            ax.set_yticks(range(4), ["E3SM", "emulator", "emu − E3SM", "persistence"], fontsize=8)
            ax.set_xticks(range(24), [f"{L_ + 1}\n{MON[t - 1]}" for L_, t in enumerate(tm)], fontsize=6.5)
            ax.set_title(f"Niño3.4 {k.upper()}, {sm} starts (x: lead / target month)", fontsize=9)
            fig.colorbar(im, ax=ax, shrink=0.8)
    fig.suptitle(f"A4: spring barrier, emulator set {L.SET_NAME}, HadISST Niño3.4, starts 1980-2015 (36 per start month). "
                 "Boxed bold = paired bootstrap 95% interval of emu − E3SM excludes 0", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{L.OUT}/a4_spring_barrier.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
