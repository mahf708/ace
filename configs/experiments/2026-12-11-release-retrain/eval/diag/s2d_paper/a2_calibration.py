"""A2: calibration of every index: member-count-adjusted spread/RMSE vs lead, and rank histograms.

    python -I eval/diag/s2d_paper/a2_calibration.py --set <set>          (login node is fine)
Writes eval/diag/out/s2d_paper/<set>/a2_calibration.{tsv,json}, a2_spread_ratio.png, a2_rank_hist.png.
Port (12-13) of O/scripts/s2d_paper/a2_calibration.py: paths and --set only ('emu' = the selected set).

Verification as in the existing scorer (N/eval/s2d/skillmetrics.py): 'max' init set per index, member
anomalies about the lead's climatology over starts and members, reference anomalies about the mean over the same
verification months.
  ssr_obs     spread / RMSE(ensemble-mean anomaly - reference anomaly) x sqrt((m+1)/m), m = 10; spread = sqrt of the
              start-mean of the unbiased across-member variance (1 = reliable, < 1 over-confident). Emulator and E3SM.
  ssr_e3sm    'E3SM truth' (perfect-model form of O/scripts/s2d_cand/s2d_extra.perfect_model): emulator spread / RMSE(emulator
              ensemble-mean anomaly - each E3SM member anomaly) x sqrt((m+1)/m), every start (39 per start month); = 1
              when E3SM's members are statistically indistinguishable from the emulator's.
  spread_ratio  emulator spread / E3SM spread (same starts)
  rank_obs    rank of the reference anomaly among the 10 member anomalies (11 bins), starts with all members, pooled
              over May and Nov, per lead window; flatness chi2/dof (dof 10; ~1 for a flat histogram, 95% point 1.83);
              'U' shape = over-confident. Emulator and E3SM. chi2/dof grows with the sample size (the E3SM-truth
              histograms pool 10x more cases), so rank_outlier_frac = fraction in the two extreme bins (2/11 = 0.18
              for a reliable ensemble) is the size-independent summary.
  rank_e3sm   rank of each E3SM member among the emulator members (E3SM truth).
Summaries: median ssr over leads 3-12 and 13-24 (May and Nov separately).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib_paper as L  # noqa: E402

RANK_WIN = {"1-3": (1, 3), "4-9": (4, 9), "10-12": (10, 12), "13-24": (13, 24)}


def member_anoms(x):
    return x - np.nanmean(x, axis=(0, 2), keepdims=True)


def spread(ma):
    return np.sqrt(np.nanmean(np.nanvar(ma, 2, ddof=1), 0))


def ranks(ens, y):
    """ens (n, m) complete, y (n,) -> ranks 0..m."""
    return (ens < y[:, None]).sum(1)


def chi2_flat(h):
    h = np.asarray(h, float)
    e = h.sum() / h.size
    return float(((h - e) ** 2 / e).sum() / (h.size - 1)) if e > 0 else np.nan


def per_index(name):
    obs = L.obs_index(name)
    out = {}
    hist = {s: {w: np.zeros(11, int) for w in RANK_WIN} for s in ("emu", "e3sm", "emu_vs_e3sm")}
    for sm in L.SM:
        he = L.select(L.hindcast("emu", name), sm, obs)
        hx = L.select(L.hindcast("e3sm", name), sm, obs)
        leads = he["lead"].values
        oa = L.anom(L.aligned_obs(obs, he))
        row = {}
        for s, h in (("emu", he), ("e3sm", hx)):
            ma = member_anoms(h.values)
            em = np.nanmean(ma, 2)
            rmse = np.sqrt(np.mean((em - oa) ** 2, 0))
            sp = spread(ma)
            row[f"spread_{s}"] = sp
            row[f"rmse_{s}"] = rmse
            row[f"ssr_obs_{s}"] = sp / rmse * np.sqrt(11 / 10)
            full = np.isfinite(h.values).all(2).all(1)
            for w, (a, b) in RANK_WIN.items():
                for L_ in np.nonzero((leads >= a) & (leads <= b))[0]:
                    hist[s][w] += np.bincount(ranks(ma[full, L_], oa[full, L_]), minlength=11)
        # E3SM truth: every start of this start month (no reference needed)
        allm = lambda d: d.isel(init=np.nonzero(d["init_month"].values == sm)[0]).values  # noqa: E731
        e_all, x_all = allm(L.hindcast("emu", name)), allm(L.hindcast("e3sm", name))
        ea, xa = member_anoms(e_all), member_anoms(x_all)
        em_e = np.nanmean(ea, 2)
        me = np.isfinite(e_all).sum(2).mean()
        rmse_mem = np.sqrt(np.nanmean((em_e[:, :, None] - xa) ** 2, axis=(0, 2)))
        row["ssr_e3sm"] = spread(ea) / rmse_mem * np.sqrt((me + 1) / me)
        row["spread_ratio"] = spread(ea) / spread(xa)
        full = np.isfinite(e_all).all(2).all(1)
        for w, (a, b) in RANK_WIN.items():
            for L_ in np.nonzero((leads >= a) & (leads <= b))[0]:
                xe = ea[full, L_]
                for k in range(xa.shape[2]):
                    y = xa[full, L_, k]
                    ok = np.isfinite(y)
                    hist["emu_vs_e3sm"][w] += np.bincount(ranks(xe[ok], y[ok]), minlength=11)
        row["n"] = he.sizes["init"]
        out[L.SM[sm]] = row
    return out, hist, leads


def plot(res, hists, leads):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(L.INDICES)
    fig, axes = plt.subplots(3, 4, figsize=(17, 11), sharex=True)
    for ax, n in zip(axes.ravel(), names):
        for sm, ls in (("May", "-"), ("Nov", "--")):
            r = res[n][sm]
            ax.plot(leads, r["ssr_obs_emu"], color="C3", ls=ls, label=f"emulator vs ref, {sm}")
            ax.plot(leads, r["ssr_obs_e3sm"], color="k", ls=ls, label=f"E3SM vs ref, {sm}")
            ax.plot(leads, r["ssr_e3sm"], color="C0", ls=ls, label=f"emulator vs E3SM members, {sm}")
        ax.axhline(1, color="0.5", lw=0.8)
        ax.set_title(f"{L.LABEL[n]} ({L.INDICES[n][3]})", fontsize=9)
        ax.set_ylim(0, 2.2)
    axes.ravel()[-1].axis("off")
    axes.ravel()[0].legend(fontsize=6.5, loc="upper right")
    for ax in axes[-1]:
        ax.set_xlabel("lead month")
    for ax in axes[:, 0]:
        ax.set_ylabel("spread / RMSE × √(11/10)")
    fig.suptitle(f"A2: member-count-adjusted spread/RMSE (1 = reliable, < 1 over-confident); emulator set {L.SET_NAME} "
                 "and E3SM S2D hindcasts", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{L.OUT}/a2_spread_ratio.png", dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(len(names), 4, figsize=(13, 2.0 * len(names)), sharex=True)
    for i, n in enumerate(names):
        for j, w in enumerate(RANK_WIN):
            ax = axes[i, j]
            for s, c, off in (("emu", "C3", -0.27), ("e3sm", "k", 0.0), ("emu_vs_e3sm", "C0", 0.27)):
                h = np.asarray(hists[n][s][w], float)
                ax.bar(np.arange(11) + off, h / h.sum() * 11, width=0.27, color=c,
                       label={"emu": "emulator vs ref", "e3sm": "E3SM vs ref", "emu_vs_e3sm": "E3SM members in emulator"}[s])
            ax.axhline(1, color="0.5", lw=0.8)
            if i == 0:
                ax.set_title(f"leads {w}", fontsize=9)
            if j == 0:
                ax.set_ylabel(L.LABEL[n], fontsize=8)
            ax.set_yticks([0, 1, 2, 3])
            ax.set_ylim(0, 4)
    axes[0, 0].legend(fontsize=6)
    fig.suptitle(f"A2: rank histograms (normalised; 1 = flat), May and Nov pooled; emulator set {L.SET_NAME}", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{L.OUT}/a2_rank_hist.png", dpi=110)
    plt.close(fig)


def main():
    a = L.parser(__doc__).parse_args()
    L.set_system(a.set)
    res, hists, rows, summ = {}, {}, [], {}
    leads = None
    for n in L.INDICES:
        res[n], hists[n], leads = per_index(n)
        summ[n] = {}
        for sm, r in res[n].items():
            l3_12 = (leads >= 3) & (leads <= 12)
            l13 = leads >= 13
            summ[n][sm] = {f"{k}_{lab}": float(np.nanmedian(r[k][m])) for k in ("ssr_obs_emu", "ssr_obs_e3sm", "ssr_e3sm",
                                                                                  "spread_ratio")
                           for lab, m in (("3-12", l3_12), ("13-24", l13))}
            for j, L_ in enumerate(leads):
                rows.append(dict(index=n, start=sm, lead=int(L_), n=r["n"],
                                 **{k: float(r[k][j]) for k in ("ssr_obs_emu", "ssr_obs_e3sm", "ssr_e3sm", "spread_ratio",
                                                                "spread_emu", "spread_e3sm", "rmse_emu", "rmse_e3sm")}))
        summ[n]["rank_chi2"] = {s: {w: chi2_flat(hists[n][s][w]) for w in RANK_WIN} for s in hists[n]}
        summ[n]["rank_outlier_frac"] = {s: {w: float((hists[n][s][w][0] + hists[n][s][w][-1]) / hists[n][s][w].sum())
                                            for w in RANK_WIN} for s in hists[n]}
        summ[n]["rank_counts"] = {s: {w: hists[n][s][w].tolist() for w in RANK_WIN} for s in hists[n]}
        print(n, {sm: {k: round(v, 2) for k, v in d.items()} for sm, d in summ[n].items() if sm in ("May", "Nov")},
              flush=True)
    L.write_tsv(rows, f"{L.OUT}/a2_calibration.tsv")
    L.write_json(dict(description=__doc__, summary=summ), f"{L.OUT}/a2_calibration.json")
    plot(res, hists, leads)


if __name__ == "__main__":
    main()
