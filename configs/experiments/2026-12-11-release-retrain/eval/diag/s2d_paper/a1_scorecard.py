"""A1 (and A8b with --no-volcanic): full S2D scorecard, emulator vs E3SM hindcasts vs persistence, paired bootstrap.

    python -I eval/diag/s2d_paper/a1_scorecard.py --set <set> [--no-volcanic]   (login node is fine: index arrays only, ~1 min)
Writes eval/diag/out/s2d_paper/<set>/a1_scorecard[_novolc].{tsv,json} and a1_heatmap[_novolc].png.
Port (12-13) of O/scripts/s2d_paper/a1_scorecard.py: paths, --set, and the paired comparison set - rc3 (d_emu_rc3*, same
bootstrap draws) added when the set is not rc3. 'emu' below = the selected set. Definitions unchanged.

Per index (lib_paper.INDICES), start month (May, Nov) and lead window (1-3, 4-9, 10-12, 13-24): ensemble-mean ACC of the
emulator (B4e3+Se50, runs/s2d/hc/A-B4e3-S, unguarded, 10 members), of E3SM's hindcasts (10 members; 7 for May 2011) and
of persistence, raw and detrended (linear trend in start year removed from forecast and reference anomalies), against
each index's reference (HadISST, ERA5, GPCP v3.2, NSIDC, FOSIRL analysis for T300). Differences emu - E3SM and
emu - persistence with a paired bootstrap over start years (10,000 draws, the same draws for all three systems): 2.5-97.5%
interval and the fraction of draws <= 0. A difference is 'significant' when the 95% interval excludes 0.
kind: raw = ACC of the window-mean anomaly; detr = the same after detrending; mmean = mean over the window's leads of
the monthly (raw) ACC (the metric of the draft's 0.749 / 0.82 for May leads 4-9), bootstrapped the same way.
--no-volcanic drops start years 1982, 1983, 1991, 1992, 1993 (El Chichón, Pinatubo; A8b).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib_paper as L  # noqa: E402


def score(name, sm, exclude=()):
    obs = L.obs_index(name)
    he = L.select(L.hindcast("emu", name), sm, obs, exclude)
    hx = L.select(L.hindcast("e3sm", name), sm, obs, exclude)
    assert (he["init"].values == hx["init"].values).all()
    ref = L.has_ref()
    if ref:
        hr = L.select(L.hindcast("rc3", name), sm, obs, exclude)
        assert (he["init"].values == hr["init"].values).all()
        fr = L.window_values(np.nanmean(hr.values, 2), he["lead"].values)
        frm = np.nanmean(hr.values, 2)
    leads = he["lead"].values
    yrs = he["init_year"].values
    fe = L.window_values(np.nanmean(he.values, 2), leads)
    fx = L.window_values(np.nanmean(hx.values, 2), leads)
    o = L.window_values(L.aligned_obs(obs, he), leads)
    p = np.repeat(L.persistence(obs, he)[:, None], len(L.WINDOWS), 1)
    idx = L.boot_idx(len(yrs))
    # monthly values for the 'mmean' kind (mean over the window's leads of the monthly ACC: the draft's 0.749 metric)
    fem, fxm = np.nanmean(he.values, 2), np.nanmean(hx.values, 2)
    om = L.aligned_obs(obs, he)
    pm = np.repeat(L.persistence(obs, he)[:, None], len(leads), 1)
    wmask = [(leads >= a_) & (leads <= b_) for a_, b_ in L.WINDOWS.values()]
    out = []
    sysk = ("emu", "e3sm", "pers") + (("rc3",) if ref else ())
    comps = [("emu_e3sm", ("emu", "e3sm")), ("emu_pers", ("emu", "pers")), ("e3sm_pers", ("e3sm", "pers"))]
    if ref:
        comps.append(("emu_rc3", ("emu", "rc3")))
    for kind in ("raw", "detr", "mmean"):
        if kind == "mmean":
            a = {k: L.anom(v) for k, v in (("emu", fem), ("e3sm", fxm), ("obs", om), ("pers", pm))}
            if ref:
                a["rc3"] = L.anom(frm)
            accm = {k: L.corr(a[k], a["obs"]) for k in sysk}
            btm = {k: L.boot_corr(a[k], a["obs"], idx) for k in sysk}
            acc = {k: np.array([accm[k][m].mean() for m in wmask]) for k in accm}
            bt = {k: np.stack([btm[k][:, m].mean(1) for m in wmask], 1) for k in btm}
        else:
            a = {k: L.anom(v) for k, v in (("emu", fe), ("e3sm", fx), ("obs", o), ("pers", p))}
            if ref:
                a["rc3"] = L.anom(fr)
            if kind == "detr":
                a = {k: L.detrend(v, yrs) for k, v in a.items()}
            acc = {k: L.corr(a[k], a["obs"]) for k in sysk}
            bt = {k: L.boot_corr(a[k], a["obs"], idx) for k in sysk}
        for j, w in enumerate(L.WINDOWS):
            row = dict(index=name, ref=L.INDICES[name][3], start=L.SM[sm], window=w, kind=kind, n=len(yrs),
                       years=f"{yrs.min()}-{yrs.max()}", acc_emu=acc["emu"][j], acc_e3sm=acc["e3sm"][j],
                       acc_pers=acc["pers"][j])
            if ref:
                row["acc_rc3"] = acc["rc3"][j]
            for lab, (s1, s2) in comps:
                d = bt[s1][:, j] - bt[s2][:, j]
                lo, hi = L.ci(d)
                row[f"d_{lab}"] = acc[s1][j] - acc[s2][j]
                row[f"d_{lab}_lo"], row[f"d_{lab}_hi"] = lo, hi
                row[f"d_{lab}_p_le0"] = float((d <= 0).mean())
                row[f"sig_{lab}"] = int(lo > 0 or hi < 0)
            for s in ("emu", "e3sm"):
                row[f"acc_{s}_lo"], row[f"acc_{s}_hi"] = L.ci(bt[s][:, j])
            out.append(row)
    return out


def heatmap(rows, path, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(L.INDICES)
    wins = list(L.WINDOWS)
    ylab = [f"{L.LABEL[n]} {s}" for n in names for s in ("May", "Nov")]
    fig, axes = plt.subplots(1, 4, figsize=(17, 10), sharey=True)
    for ax, (kind, comp, ttl) in zip(axes, [("raw", "emu_e3sm", "raw ACC: emulator − E3SM"),
                                            ("detr", "emu_e3sm", "detrended ACC: emulator − E3SM"),
                                            ("raw", "emu_pers", "raw ACC: emulator − persistence"),
                                            ("detr", "emu_pers", "detrended ACC: emulator − persistence")]):
        D = np.full((len(ylab), len(wins)), np.nan)
        S = np.zeros_like(D, bool)
        T = np.empty(D.shape, object)
        for r in rows:
            if r["kind"] != kind:
                continue
            i = ylab.index(f"{L.LABEL[r['index']]} {r['start']}")
            j = wins.index(r["window"])
            D[i, j] = r[f"d_{comp}"]
            S[i, j] = bool(r[f"sig_{comp}"])
            other = r["acc_e3sm"] if comp == "emu_e3sm" else r["acc_pers"]
            T[i, j] = f"{r['acc_emu']:.2f}/{other:.2f}"
        im = ax.imshow(D, cmap="RdBu_r", vmin=-0.6, vmax=0.6, aspect="auto")
        for i in range(D.shape[0]):
            for j in range(D.shape[1]):
                if T[i, j]:
                    ax.text(j, i, T[i, j] + (" *" if S[i, j] else ""), ha="center", va="center", fontsize=7.5,
                            fontweight="bold" if S[i, j] else "normal")
        ax.set_xticks(range(len(wins)), [f"leads {w}" for w in wins], fontsize=8)
        ax.set_title(ttl, fontsize=10)
        for k in range(2, len(ylab), 2):
            ax.axhline(k - 0.5, color="k", lw=0.4)
    axes[0].set_yticks(range(len(ylab)), ylab, fontsize=8)
    cb = fig.colorbar(im, ax=axes, shrink=0.6, pad=0.01)
    cb.set_label("ACC difference")
    fig.suptitle(title + "\ncell text: emulator ACC / E3SM (or persistence) ACC; * and bold = paired bootstrap 95% "
                 "interval (10,000 draws over start years) excludes 0", fontsize=10)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def summarize(rows):
    s = {}
    ref = "d_emu_rc3" in rows[0]
    for kind in ("raw", "detr", "mmean"):
        sub = [r for r in rows if r["kind"] == kind]
        s[kind] = dict(n_cells=len(sub),
                       emu_gt_e3sm_sig=sum(r["sig_emu_e3sm"] and r["d_emu_e3sm"] > 0 for r in sub),
                       emu_lt_e3sm_sig=sum(r["sig_emu_e3sm"] and r["d_emu_e3sm"] < 0 for r in sub),
                       emu_gt_pers_sig=sum(r["sig_emu_pers"] and r["d_emu_pers"] > 0 for r in sub),
                       emu_lt_pers_sig=sum(r["sig_emu_pers"] and r["d_emu_pers"] < 0 for r in sub),
                       e3sm_gt_pers_sig=sum(r["sig_e3sm_pers"] and r["d_e3sm_pers"] > 0 for r in sub),
                       median_d_emu_e3sm=float(np.median([r["d_emu_e3sm"] for r in sub])),
                       lt_e3sm_cells=[f"{r['index']} {r['start']} {r['window']}" for r in sub
                                      if r["sig_emu_e3sm"] and r["d_emu_e3sm"] < 0],
                       gt_e3sm_cells=[f"{r['index']} {r['start']} {r['window']}" for r in sub
                                      if r["sig_emu_e3sm"] and r["d_emu_e3sm"] > 0],
                       lt_pers_cells=[f"{r['index']} {r['start']} {r['window']}" for r in sub
                                      if r["sig_emu_pers"] and r["d_emu_pers"] < 0])
        if ref:
            s[kind].update(emu_gt_rc3_sig=sum(r["sig_emu_rc3"] and r["d_emu_rc3"] > 0 for r in sub),
                           emu_lt_rc3_sig=sum(r["sig_emu_rc3"] and r["d_emu_rc3"] < 0 for r in sub),
                           median_d_emu_rc3=float(np.median([r["d_emu_rc3"] for r in sub])),
                           lt_rc3_cells=[f"{r['index']} {r['start']} {r['window']}" for r in sub
                                         if r["sig_emu_rc3"] and r["d_emu_rc3"] < 0],
                           gt_rc3_cells=[f"{r['index']} {r['start']} {r['window']}" for r in sub
                                         if r["sig_emu_rc3"] and r["d_emu_rc3"] > 0])
    return s


def main():
    ap = L.parser(__doc__)
    ap.add_argument("--no-volcanic", action="store_true")
    a = ap.parse_args()
    L.set_system(a.set)
    exclude = L.VOLCANIC if a.no_volcanic else ()
    sfx = "_novolc" if a.no_volcanic else ""
    rows = []
    for name in L.INDICES:
        for sm in L.SM:
            rows += score(name, sm, exclude)
            print(name, sm, flush=True)
    L.write_tsv(rows, f"{L.OUT}/a1_scorecard{sfx}.tsv")
    summ = summarize(rows)
    L.write_json(dict(description=__doc__, excluded_start_years=list(exclude), summary=summ,
                      rows=[{k: (L.r4(v) if isinstance(v, float) else v) for k, v in r.items()} for r in rows]),
                 f"{L.OUT}/a1_scorecard{sfx}.json")
    ttl = f"A1 scorecard: emulator set {L.SET_NAME} (10 members) vs E3SM S2D hindcasts vs persistence"
    if exclude:
        ttl += f" — start years {', '.join(map(str, exclude))} excluded (A8b)"
    heatmap(rows, f"{L.OUT}/a1_heatmap{sfx}.png", ttl)
    print(summ)


if __name__ == "__main__":
    main()
