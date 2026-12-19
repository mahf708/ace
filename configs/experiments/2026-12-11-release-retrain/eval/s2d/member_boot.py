"""Skill differences rc3 - E3SM hindcasts with ensemble members resampled as well as start years.

Goddard et al. (2013), Yeager et al. (2018) and Smith et al. (2019) resample both; scorecard.py resamples start years only,
so its intervals leave out the sampling error of a ten-member mean.  Same data, anomalies, leads, five-year moving blocks
and number of draws as scorecard.py.  For every draw the same start years are used for both systems, and within every
drawn start the members of each system are resampled with replacement, independently of the other system.
'years' reproduces the published interval (check); 'years+members' adds the members.
MSSS = 1 - MSE / variance of the verifying observations, averaged over the monthly values in the window.
    python -I eval/s2d/member_boot.py      -> eval/results/s2d-member-bootstrap-rc3.{json,md}
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
import lib_w4 as L  # noqa: E402
import scorecard as S  # noqa: E402

SK = f"{HERE}/skill/rc3"
OUT = os.path.join(os.path.dirname(HERE), "results", "s2d-member-bootstrap-rc3")
CASES = [("nino34", "hadisst", False, "nino"), ("nino34", "nino34_ersst", False, "nino"),
         ("nino34", "nino34_oisst", False, "nino"), ("gmt", "gmt", True, "all"), ("lmt", "lmt", True, "all"),
         ("t300_spg", "en4_t300_spg", False, "all"), ("t300_spg", "en4_t300_spg", True, "all")]


def member_means(fa, idx, rng):
    """fa (years, leads, members) -> (draws, years, leads): mean of members redrawn for every draw and drawn year."""
    ok = np.isfinite(fa).all(1)                       # (years, members)
    nv = ok.sum(1)
    order = np.argsort(~ok, axis=1, kind="stable")    # valid members first
    g = np.take_along_axis(fa, order[:, None, :], 2)
    assert (nv > 0).all()
    out = np.empty((*idx.shape, fa.shape[1]), np.float64)
    M = fa.shape[2]
    for s in range(0, len(idx), 1000):
        i = idx[s:s + 1000]
        k = nv[i]                                     # members available in the drawn year
        pick = np.floor(rng.random((*i.shape, M)) * k[..., None]).astype(int)
        acc = 0.0
        use = np.arange(M) < k[..., None]             # a start with 7 members contributes 7 draws
        for m in range(M):
            x = g[i, :, pick[..., m]]
            acc = acc + np.where(use[..., m, None], x, 0.0)
        out[s:s + 1000] = acc / k[..., None]
    return out


def acc_draws(f, o):
    f = f - f.mean(1, keepdims=True)
    o = o - o.mean(1, keepdims=True)
    return (f * o).sum(1) / np.sqrt((f * f).sum(1) * (o * o).sum(1))


def msss_draws(f, o):
    return 1 - ((f - o) ** 2).mean(1) / ((o - o.mean(1, keepdims=True)) ** 2).mean(1)


def main():
    A = S.Arms({"rc3": (f"{SK}/hindcast_emu.nc", f"{SK}/hindcast_emu_extra.nc"), "E3SM": None})
    res = []
    for target, obsname, trend, rule in CASES:
        obs = S.obs_series(obsname)
        for m in (5, 11):
            H = {a: L.select_inits(A.load(a, target), m) for a in A.files}
            yrs = L.complete_years(H["E3SM"], obs, S.LEADS, need_pre=(rule == "nino"))
            if rule == "nino":
                yrs = [y for y in yrs if 1980 <= y <= 2015]
            idx = L.block_boot_idx(len(yrs))
            rng = np.random.default_rng(20261219)
            D, P, n_mem = {}, {}, {}
            for a in A.files:
                h = L.select_inits(H[a], m, yrs)
                ob = L.verif(h, obs, S.LEADS)
                fa, oa = L.anomalies(h.values.astype(np.float64), ob, yrs, "cv", trend)
                em = np.nanmean(fa, -1)
                assert np.isfinite(em).all() and np.isfinite(oa).all()
                n_mem[a] = int(np.isfinite(fa).all(1).sum(1).min()), int(np.isfinite(fa).all(1).sum(1).max())
                P[a] = {"acc": acc_draws(em[None], oa[None])[0], "msss": msss_draws(em[None], oa[None])[0]}
                both = member_means(fa, idx, rng)
                D[a] = {"years": {"acc": S.boot_acc(em, oa, idx), "msss": msss_draws(em[idx], oa[idx])},
                        "years+members": {"acc": acc_draws(both, oa[idx]), "msss": msss_draws(both, oa[idx])}}
            for w in ("4-9", "13-24"):
                r = dict(target=target, obs=obsname, trend="detr" if trend else "raw", start=L.months_name(m), n=len(yrs),
                         window=w, members=n_mem)
                for q in ("acc", "msss"):
                    r[q] = {a: float(S.wmean(P[a][q], w)) for a in A.files}
                    r[q]["diff"] = r[q]["rc3"] - r[q]["E3SM"]
                    for how in ("years", "years+members"):
                        d = S.wmean(D["rc3"][how][q], w) - S.wmean(D["E3SM"][how][q], w)
                        r[q][how] = dict(ci95=[float(x) for x in np.percentile(d, [2.5, 97.5])],
                                         ci90=[float(x) for x in np.percentile(d, [5, 95])], p_le0=float((d <= 0).mean()),
                                         median=float(np.median(d)))
                res.append(r)
    json.dump(res, open(OUT + ".json", "w"), indent=1)
    T = ["# rc3 minus E3SM hindcast skill, start years alone and start years plus members resampled", "",
         "| field | start | leads | measure | rc3 | E3SM | difference | 95%, years | 95%, years + members |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in res:
        for q in ("acc", "msss"):
            x = r[q]
            f = [("[%+.3f, %+.3f]" % tuple(x[h]["ci95"])) for h in ("years", "years+members")]
            T.append(f"| {r['target']} {r['obs']} {r['trend']} (n={r['n']}) | {r['start']} | {r['window']} | {q} | {x['rc3']:.3f} | "
                     f"{x['E3SM']:.3f} | {x['diff']:+.3f} | {f[0]} | {f[1]} |")
    open(OUT + ".md", "w").write("\n".join(T) + "\n")
    print("\n".join(T))


main()
