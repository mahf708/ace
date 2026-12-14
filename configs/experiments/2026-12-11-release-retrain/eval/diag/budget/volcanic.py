"""C11: Pinatubo (June 1991) composite, port of the old paper_compare/refs_2_volcanic.py (Pinatubo part).

Annual composite (as refs_2): lags -1..+5 around 1991, anomalies from the year 1990 (the 1990-start runs begin
1990-01-06, so 1990 is the only pre-eruption year every source has). Sources: the 1990-start ensembles (8 members per
system), the E3SM targets 0101 (1990 start) and 0201 (0201 start), the 25-member LE (glb TREFHT; FSUTOA as
SOLIN - FSNTOA, SOLIN = the 0101 target's net TOA + FSUTOA + FLUT: the CMIP6 solar forcing is the same in every member).
Headline: the 1991-1993 mean anomaly of global T2m and reflected SW at TOA (FSUTOA).
Monthly view: global means of the monthly Tat2m / FSUTOA maps for 1990-01..1995-12, anomalies from the same calendar
month of 1990, 3-month running mean; LE from glb monthly TREFHT and -FSNTOA (+ the annual SOLIN anomaly of the target).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import bcommon as C  # noqa: E402

E = 1991
LAGS = np.arange(-1, 6)
NMON = 72  # 1990-01 .. 1995-12


def comp(years, x):
    """x (..., year) -> (..., lag) anomaly vs 1990."""
    idx = {y: i for i, y in enumerate(years)}
    b = x[..., idx[E - 1]]
    return np.stack([x[..., idx[E + l]] - b for l in LAGS], -1)


def monthly_glb(run, src, var):
    import xarray as xr

    f = f"{run}/atmosphere/monthly_mean_{'predictions' if src == 'p' else 'target'}.nc"
    with xr.open_dataset(f, decode_times=False) as d:
        x = d[var].isel(time=slice(0, NMON)).values[0].astype(np.float64)  # (month, lat, lon)
        w = np.cos(np.deg2rad(d["lat"].values))[:, None]
    return (x * w).sum((1, 2)) / (w.sum() * x.shape[2])


def monthly(s):
    cache = f"{C.CACHE}/pinatubo_monthly_{s}.npz"
    if os.path.exists(cache):
        return dict(np.load(cache))
    runs = C.run_dirs(s, "1990")
    z = {}
    for v in ("Tat2m", "FSUTOA"):
        z[f"{v}_p"] = np.array([monthly_glb(r, "p", v) for r in runs])
        z[f"{v}_t"] = monthly_glb(runs[0], "t", v)
    np.savez(cache, **z)
    return z


def manom(x):
    """monthly (..., 72) -> anomaly vs the same month of 1990, 3-month running mean."""
    a = x - np.tile(x[..., :12], 6)
    k = np.ones(3) / 3
    return np.apply_along_axis(lambda v: np.convolve(v, k, mode="same"), -1, a)


def main():
    zt = C.load("rc3", "1990")
    sol = zt["net_energy_flux_toa_into_atmosphere"][0, 1] + zt["FSUTOA"][0, 1] + zt["FLUT"][0, 1]  # 1990-2029
    le_fsn, ly = C.le_annual("FSNTOA")
    le_t2, _ = C.le_annual("TREFHT")
    s = (ly >= 1990) & (ly <= 2024)
    LE = {"t2m": le_t2[:, s], "fsutoa": sol[: s.sum()][None] - le_fsn[:, s]}
    ly = ly[s]
    out = {"lags": LAGS, "baseline": "1990", "composites": {}, "headline_1991_93": {}}
    for v in ("t2m", "fsutoa"):
        c = comp(ly, LE[v])
        d = {"LE_mean": c.mean(0), "LE_p5": np.percentile(c, 5, 0), "LE_p95": np.percentile(c, 95, 0)}
        h = {"LE": C.stats(c[:, 1:4].mean(-1))}
        h["LE"]["p5"], h["LE"]["p95"] = float(np.percentile(c[:, 1:4].mean(-1), 5)), float(np.percentile(c[:, 1:4].mean(-1), 95))
        key = "Tat2m" if v == "t2m" else "FSUTOA"
        t1 = comp(zt["year"], zt[key][0, 1])
        z2 = C.load("rc3", "0201")
        t2 = comp(z2["year"], z2[key][0, 1])
        d["E3SM_0101"], d["E3SM_0201"] = t1, t2
        h["E3SM_0101"], h["E3SM_0201"] = float(t1[1:4].mean()), float(t2[1:4].mean())
        for sy in C.SYSTEMS:
            z = C.load(sy, "1990")
            c = comp(z["year"], z[key][:, 0])
            d[sy] = {"ensmean": c.mean(0), "sd": c.std(0, ddof=1)}
            h[sy] = C.stats(c[:, 1:4].mean(-1))
        out["composites"][v] = d
        out["headline_1991_93"][v] = h

    plt = C.plt()
    fig, axs = plt.subplots(2, 2, figsize=(12, 7.5))
    for i, (v, yl) in enumerate((("t2m", "global T2m anomaly (K)"), ("fsutoa", "reflected SW at TOA, FSUTOA (W m-2)"))):
        ax = axs[i, 0]
        d = out["composites"][v]
        ax.fill_between(LAGS, d["LE_p5"], d["LE_p95"], color=C.LE_COL, alpha=0.25, lw=0, label="LE 5-95 % (25)")
        ax.plot(LAGS, d["LE_mean"], color=C.LE_COL, lw=2.5, label="LE mean")
        ax.plot(LAGS, d["E3SM_0101"], color=C.E3SM_COL, marker="o", ms=4, label="E3SM target 0101")
        ax.plot(LAGS, d["E3SM_0201"], color=C.E3SM_COL, ls="--", label="E3SM target 0201")
        for sy in C.SYSTEMS:
            ax.errorbar(LAGS, d[sy]["ensmean"], yerr=d[sy]["sd"], color=C.COL[sy], capsize=2, label=f"{sy} (8, +-1 sd)")
        ax.axhline(0, color="k", lw=0.5)
        ax.axvline(0, color="k", lw=0.6, ls=":")
        ax.set_ylabel(yl)
        ax.set_xlabel("years after 1991 (annual means; baseline 1990)")
    axs[0, 0].set_title("Pinatubo annual composite, 1990-start ensembles")
    axs[0, 0].legend(fontsize=7)
    # monthly
    le_m = {"t2m": C.le_glb("TREFHT")[0], "fsutoa": -C.le_glb("FSNTOA")[0]}
    i0 = (1990 - C.LE_Y0) * 12
    dsol = np.repeat(sol[:6] - sol[0], 12)
    t = 1990 + (np.arange(NMON) + 0.5) / 12
    M = {sy: monthly(sy) for sy in C.SYSTEMS}
    out["monthly_peak"] = {}
    for i, (v, key) in enumerate((("t2m", "Tat2m"), ("fsutoa", "FSUTOA"))):
        ax = axs[i, 1]
        L = manom(le_m[v][:, i0:i0 + NMON] + (dsol if v == "fsutoa" else 0))
        ax.fill_between(t, np.percentile(L, 5, 0), np.percentile(L, 95, 0), color=C.LE_COL, alpha=0.25, lw=0)
        ax.plot(t, L.mean(0), color=C.LE_COL, lw=2.2, label="LE mean / 5-95 %")
        tg = manom(M["rc3"][f"{key}_t"])
        ax.plot(t, tg, color=C.E3SM_COL, lw=1.2, label="E3SM target 0101")
        pk = {"LE_mean": float((L.mean(0)[17:48]).min() if v == "t2m" else L.mean(0)[17:48].max()),
              "E3SM_0101": float(tg[17:48].min() if v == "t2m" else tg[17:48].max())}
        for sy in C.SYSTEMS:
            a = manom(M[sy][f"{key}_p"]).mean(0)
            ax.plot(t, a, color=C.COL[sy], lw=1.4, label=sy)
            pk[sy] = float(a[17:48].min() if v == "t2m" else a[17:48].max())
        out["monthly_peak"][v] = pk
        ax.axvline(1991.45, color="k", ls=":", lw=0.8)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xlabel("year (monthly, anomaly vs same month of 1990, 3-month running mean)")
    axs[0, 1].set_title("Monthly global means (ensemble means)")
    axs[0, 1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{C.OUT}/pinatubo.png")
    plt.close(fig)
    C.dump(out, f"{C.CACHE}/volcanic.json")
    return out


if __name__ == "__main__":
    o = main()
    for v, h in o["headline_1991_93"].items():
        print(v, {k: (round(x["mean"], 3) if isinstance(x, dict) else round(x, 3)) for k, x in h.items()})
    print(o["monthly_peak"])
