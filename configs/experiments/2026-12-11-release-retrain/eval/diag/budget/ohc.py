"""B2 (global part): ocean heat content change by depth band, emulator vs E3SM target, every system and start.
Port of the old rollouts_deep/a2_ocean.py (ohc_layers, ohu, s2_ohc_layers figure); the old per-run caches are gone, so
OHC comes from ocean/annual_diagnostics.nc in the scorer metric (common.py docstring).

Bands: the scorer's 0-700 / 700-2000 / >2000 m and the old campaign's level split 0-230 / 230-1020 / 1020 m-bottom.
Per start: OHC change first->last annual mean (1e22 J) and OHU = that / span (W m-2 of Earth, eval/metrics.py ohu),
ensemble mean +- member sd, E3SM target, ratio. The 1990 start gives the 1990-2029 totals of the headline.
Writes out/budget/ohc_<start>.png, ohc_<sys>.json (via summary).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import bcommon as C  # noqa: E402

ORDER = ["0-700", "700-2000", ">2000", "total", "0-230", "230-1020", "1020-bottom"]


def compute():
    res = {}
    for s in C.SYSTEMS:
        res[s] = {}
        for st in C.STARTS:
            z = C.load(s, st)
            y = z["year"]
            r = {"years": f"{y[0]}-{y[-1]}", "n": int(z["ohc_lev"].shape[0])}
            for b in ORDER:
                o = C.band_ohc(z, b)  # (m, 2, year)
                d = (o[..., -1] - o[..., 0]) / 1e22
                u = C.ohu_endpoints(o)
                e = float(u[0, 1])  # target identical across members
                r[b] = {"dOHC_1e22J": C.stats(d[:, 0]), "dOHC_1e22J_E3SM": float(d[0, 1]),
                        "OHU_Wm2": C.stats(u[:, 0]), "OHU_Wm2_E3SM": e,
                        "ratio": C.stats(u[:, 0] / e) if abs(e) > 0.02 else None}
            # also the OLS-slope OHU (old a2 ohu()) for the total, as a robustness check
            o = C.band_ohc(z, "total")
            sl = np.polyfit(y, o[:, 0].T, 1)[0] / C.SEC_YR / C.A_EARTH
            r["total"]["OHU_ols_Wm2"] = C.stats(sl)
            r["total"]["OHU_ols_Wm2_E3SM"] = float(np.polyfit(y, o[0, 1], 1)[0] / C.SEC_YR / C.A_EARTH)
            res[s][st] = r
    return res


def figures(res):
    plt = C.plt()
    for st in C.STARTS:
        fig, axs = plt.subplots(2, 4, figsize=(16, 7), sharex=True)
        for ax, b in zip(axs.ravel(), ORDER + [None]):
            if b is None:
                ax.axis("off")
                continue
            tgt = None
            for s in C.SYSTEMS:
                z = C.load(s, st)
                y = z["year"]
                o = C.band_ohc(z, b)
                a = (o - o[..., :1]) / 1e22
                m, sd = a[:, 0].mean(0), a[:, 0].std(0, ddof=1)
                ax.fill_between(y, m - sd, m + sd, color=C.COL[s], alpha=0.18, lw=0)
                ax.plot(y, m, color=C.COL[s], label=f"{s} (n={a.shape[0]}, mean +- 1 sd)")
                tgt = a[0, 1]
            ax.plot(y, tgt, color=C.E3SM_COL, lw=1.4, label="E3SM target")
            ax.axhline(0, color="k", lw=0.5)
            lab = b if b == "total" else f"{b} m"
            e = res[C.SYSTEMS[0]][st][b]["OHU_Wm2_E3SM"]
            txt = "; ".join(f"{s} {res[s][st][b]['OHU_Wm2']['mean']:.2f}" for s in C.SYSTEMS)
            ax.set_title(f"OHC change {lab} (1e22 J vs {y[0]})\nOHU W m-2: E3SM {e:.2f}; {txt}", fontsize=7)
        axs[0, 0].legend(fontsize=7, loc="upper left")
        for ax in axs[1]:
            ax.set_xlabel("year")
        tg = "0201" if st == "0201" else "0101"
        fig.suptitle(f"Global ocean heat content change by layer, {st} start (E3SM target member {tg}); "
                     "top: 0-700/700-2000/>2000 m bands; bottom: 0-230/230-1020/1020 m-bottom", fontsize=10)
        fig.tight_layout()
        fig.savefig(f"{C.OUT}/ohc_{st}.png")
        plt.close(fig)


def main():
    res = compute()
    figures(res)
    C.dump(res, f"{C.CACHE}/ohc.json")
    return res


if __name__ == "__main__":
    r = main()
    for s in C.SYSTEMS:
        print(s, {b: (round(r[s]["1990"][b]["OHU_Wm2"]["mean"], 3), round(r[s]["1990"][b]["OHU_Wm2_E3SM"], 3)) for b in ORDER})
