"""B4 budget table 1985-2014, B8 TOA imbalance vs E3SM target and LE (refs_4), EB1 atmospheric energy-budget residual
(Clark), C13 stratospheric temperature series (Clark Fig 4/5 analog). Ports of the old rollouts_deep/a5_energy.py,
paper_compare/refs_4_toa.py and paper_analyses/v2/clark.py (a1, f4), rebuilt on atmosphere/annual_diagnostics.nc.

Definitions (all W m-2 of Earth, annual global means, full sphere):
  net TOA      net_energy_flux_toa_into_atmosphere (= SOLIN - FSUTOA - FLUT, down positive)
  ASR / OLR    net TOA + FLUT / FLUT
  surface net  FSNS + FLDS - FLUS - LHFLX - SHFLX - Lf * frozen precip (atmosphere-side, down positive)
  storage      total_energy_ace2_path_tendency (dE/dt of the column)
  residual     dE/dt - (net TOA - surface net)   (Clark et al. 2026 eq. A5; annual means of a linear combination)
  OHU          ocean heat uptake, scorer metric (bcommon.py), per m2 of Earth
  precip / evap surface_precipitation_rate, LHFLX / Lv  (mm/day)
1985-2014 splice (as the old refs_4 / MS tab:budget, which used uninterrupted runs that N does not have yet):
  value = (5 x 1985-89 mean of the 1950-start member k + 25 x 1990-2014 mean of the 1990-start member k) / 30; the
  same splice of the E3SM target (0101 is one continuous trajectory, so it equals the plain 1985-2014 mean).
  OHU: (5 x [OHC1989-OHC1984]/5 + 24 x [OHC2014-OHC1990]/24) / 29 years, i.e. the two segments' changes summed.
LE: glb FSNTOA - FLUT, TREFHT, PRECC + PRECL (1940-2024; 25 members).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import bcommon as C  # noqa: E402

WINDOWS = [(1950, 1969, "1950"), (1970, 1989, "1950"), (1990, 2009, "1990"), (2010, 2029, "1990"),
           (2040, 2059, "2040")]


def fields(z):
    f = {"net TOA": z["net_energy_flux_toa_into_atmosphere"], "ASR": z["net_energy_flux_toa_into_atmosphere"] + z["FLUT"],
         "OLR": z["FLUT"], "FSUTOA": z["FSUTOA"], "surface net (atm side)": C.sfc_net_atm(z),
         "net surface SW": z["FSNS"], "FLDS": z["FLDS"], "FLUS": z["FLUS"], "LH": z["LHFLX"], "SH": z["SHFLX"],
         "atm storage dE/dt": z["total_energy_ace2_path_tendency"]}
    f["atm budget residual"] = f["atm storage dE/dt"] - (f["net TOA"] - f["surface net (atm side)"])
    f["precip (mm/d)"] = z["surface_precipitation_rate"] * C.DAY
    f["evap (mm/d)"] = z["LHFLX"] / C.LV * C.DAY
    f["P-E (mm/d)"] = f["precip (mm/d)"] - f["evap (mm/d)"]
    f["T2m (K)"] = z["Tat2m"]
    f["T_0 strat (K)"] = z["T_0"]
    return f


def wmean(z, x, a, b):
    s = (z["year"] >= a) & (z["year"] <= b)
    return x[..., s].mean(-1)


def budget_table():
    res = {}
    for s in C.SYSTEMS:
        z50, z90 = C.load(s, "1950"), C.load(s, "1990")
        f50, f90 = fields(z50), fields(z90)
        rows = {}
        for k in f50:
            v = (5 * wmean(z50, f50[k], 1985, 1989) + 25 * wmean(z90, f90[k], 1990, 2014)) / 30  # (m, 2)
            rows[k] = {"emu": C.stats(v[:, 0]), "E3SM": float(v[0, 1])}
        for b in ("total", "0-700", "700-2000", ">2000"):
            o50, o90 = C.band_ohc(z50, b), C.band_ohc(z90, b)
            i84, i89 = list(z50["year"]).index(1984), list(z50["year"]).index(1989)
            i90, i14 = list(z90["year"]).index(1990), list(z90["year"]).index(2014)
            d = (o50[..., i89] - o50[..., i84]) + (o90[..., i14] - o90[..., i90])
            v = d / (29 * C.SEC_YR * C.A_EARTH)
            rows[f"OHU {b} (Earth m-2)"] = {"emu": C.stats(v[:, 0]), "E3SM": float(v[0, 1])}
        v = (rows["net TOA"]["emu"]["mean"] - rows["OHU total (Earth m-2)"]["emu"]["mean"],
             rows["net TOA"]["E3SM"] - rows["OHU total (Earth m-2)"]["E3SM"])
        rows["net TOA - OHU"] = {"emu": {"mean": v[0]}, "E3SM": v[1]}
        res[s] = rows
    # LE column
    le = {}
    for nm, vv in (("net TOA", ("FSNTOA", "FLUT")), ("T2m (K)", ("TREFHT",)), ("precip (mm/d)", ("PRECC", "PRECL"))):
        xs = [C.le_annual(v) for v in vv]
        y = xs[0][1]
        if nm == "net TOA":
            x = xs[0][0] - xs[1][0]
        elif nm == "precip (mm/d)":
            x = (xs[0][0] + xs[1][0]) * 1000 * C.DAY
        else:
            x = xs[0][0]
        w = x[:, (y >= 1985) & (y <= 2014)].mean(1)
        le[nm] = {"mean": float(w.mean()), "sd": float(w.std(ddof=1)), "p5": float(np.percentile(w, 5)),
                  "p95": float(np.percentile(w, 95)), "n": len(w)}
    return res, le


def toa_vs_le():
    le_t, ly = C.le_annual("FSNTOA")
    le_l, _ = C.le_annual("FLUT")
    le = le_t - le_l
    out = {"windows": {}, "start_0201": {}}
    for a, b, st in WINDOWS:
        d = {"start": st}
        sl = (ly >= a) & (ly <= min(b, 2024))
        if sl.any():
            w = le[:, sl].mean(1)
            d["LE"] = {"mean": float(w.mean()), "p5": float(np.percentile(w, 5)), "p95": float(np.percentile(w, 95)),
                       "years": f"{a}-{min(b, 2024)}"}
        for s in C.SYSTEMS:
            z = C.load(s, st)
            v = wmean(z, z["net_energy_flux_toa_into_atmosphere"], a, b)
            d[s] = {"emu": C.stats(v[:, 0]), "bias_vs_target": C.stats(v[:, 0] - v[:, 1])}
            d["E3SM_target"] = float(v[0, 1])
        out["windows"][f"{a}-{b}"] = d
    for a, b in ((1990, 2009), (2010, 2029)):
        d = {}
        for s in C.SYSTEMS:
            z = C.load(s, "0201")
            v = wmean(z, z["net_energy_flux_toa_into_atmosphere"], a, b)
            d[s] = {"emu": C.stats(v[:, 0]), "bias_vs_target": C.stats(v[:, 0] - v[:, 1])}
            d["E3SM_target_0201"] = float(v[0, 1])
        out["start_0201"][f"{a}-{b}"] = d
    # whole-run mean bias per start (emulator ens mean - target)
    out["mean_bias_whole_run"] = {s: {st: C.stats((lambda z: (z["net_energy_flux_toa_into_atmosphere"][:, 0]
                                                              - z["net_energy_flux_toa_into_atmosphere"][:, 1]).mean(-1))(C.load(s, st)))
                                      for st in C.STARTS} for s in C.SYSTEMS}
    # target 0101 vs LE mean over the overlap (flux-definition offset)
    tg = np.concatenate([C.load("rc3", "1950")["net_energy_flux_toa_into_atmosphere"][0, 1],
                         C.load("rc3", "1990")["net_energy_flux_toa_into_atmosphere"][0, 1]])
    ty = np.arange(1950, 2030)
    s = ty <= 2024
    lm = le.mean(0)[np.isin(ly, ty[s])]
    out["target0101_minus_LEmean_1950-2024"] = float((tg[s] - lm).mean())

    plt = C.plt()
    fig, axs = plt.subplots(2, 1, figsize=(11, 8.5), gridspec_kw={"height_ratios": [1.2, 1]})
    ax = axs[0]
    ax.fill_between(ly, np.percentile(le, 5, 0), np.percentile(le, 95, 0), color=LE_COL(), alpha=0.25, lw=0,
                    label="LE 5-95 % (25 members, FSNTOA-FLUT)")
    ax.plot(ly, le.mean(0), color=C.LE_COL, lw=2.2, label="LE mean")
    first = True
    for st in ("1950", "1990", "2040"):
        z = C.load("rc3", st)
        ax.plot(z["year"], z["net_energy_flux_toa_into_atmosphere"][0, 1], color=C.E3SM_COL, lw=1.1,
                label="E3SM target (0101)" if first else None)
        for s in C.SYSTEMS:
            z = C.load(s, st)
            ax.plot(z["year"], z["net_energy_flux_toa_into_atmosphere"][:, 0].mean(0), color=C.COL[s], lw=1.4,
                    label=f"{s} ens. mean (8)" if first else None)
        first = False
    ax.axhline(0, color="k", lw=0.5)
    ax.set_ylabel("net TOA, down (W m-2)")
    ax.set_title("(a) Annual global net TOA flux; emulator starts 1950, 1990, 2040")
    ax.legend(fontsize=7, ncol=3, loc="upper left")
    ax = axs[1]
    keys = list(out["windows"])
    for i, k in enumerate(keys):
        d = out["windows"][k]
        if "LE" in d:
            ax.add_patch(plt.Rectangle((i - 0.42, d["LE"]["p5"]), 0.84, d["LE"]["p95"] - d["LE"]["p5"],
                                       color=C.LE_COL, alpha=0.25, lw=0, label="LE 5-95 %" if i == 0 else None))
            ax.plot([i - 0.42, i + 0.42], [d["LE"]["mean"]] * 2, color=C.LE_COL, lw=2.2,
                    label="LE mean" if i == 0 else None)
        ax.plot(i - 0.3, d["E3SM_target"], "*", color=C.E3SM_COL, ms=12, label="E3SM target" if i == 0 else None)
        for j, s in enumerate(C.SYSTEMS):
            e = d[s]["emu"]
            ax.errorbar(i - 0.1 + 0.15 * j, e["mean"], yerr=e["sd"], fmt="o", color=C.COL[s], ms=7,
                        label=s if i == 0 else None)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([k + ("\n(LE to 2024)" if k == "2010-2029" else "") + ("\n(no LE)" if k == "2040-2059" else "")
                        for k in keys])
    ax.axhline(0, color="k", lw=0.5)
    ax.set_ylabel("window-mean net TOA (W m-2)")
    ax.set_title("(b) Window means (emulator: ens. mean +- member sd)")
    ax.legend(fontsize=7, ncol=3)
    fig.tight_layout()
    fig.savefig(f"{C.OUT}/toa_vs_le.png")
    plt.close(fig)
    return out


def LE_COL():
    return C.LE_COL


def residual_and_strat():
    """EB1 residual per start; C13 T_0 (and TS) series, trends and biases."""
    res = {"residual": {}, "strat": {}}
    plt = C.plt()
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.2))
    for s in C.SYSTEMS:
        res["residual"][s], res["strat"][s] = {}, {}
        for st in C.STARTS:
            z = C.load(s, st)
            f = fields(z)
            r = f["atm budget residual"]
            res["residual"][s][st] = {"emu": C.stats(r[:, 0].mean(-1)), "E3SM": float(r[0, 1].mean()),
                                      "emu_max_abs_annual": float(np.abs(r[:, 0]).max())}
            t = z["T_0"]
            y = z["year"]
            tr = np.polyfit(y, t[:, 0].T, 1)[0] * 10
            res["strat"][s][st] = {"years": f"{y[0]}-{y[-1]}", "trend_K_per_dec": C.stats(tr),
                                   "trend_E3SM": float(np.polyfit(y, t[0, 1], 1)[0] * 10),
                                   "mean_bias_K": C.stats((t[:, 0] - t[:, 1]).mean(-1))}
            if st == "0201":
                continue
            for ax, v in ((axs[0], "T_0"), (axs[1], "TS")):
                ax.plot(y, z[v][:, 0].mean(0), color=C.COL[s], lw=1.3, label=s if st == "1950" else None)
                if s == "rc3":
                    ax.plot(y, z[v][0, 1], color=C.E3SM_COL, lw=1.1, label="E3SM target" if st == "1950" else None)
            axs[2].plot(y, r[:, 0].mean(0), color=C.COL[s], lw=1.2, label=s if st == "1950" else None)
            if s == "rc3":
                axs[2].plot(y, r[0, 1], color=C.E3SM_COL, lw=1.0, label="E3SM target" if st == "1950" else None)
    axs[0].set_title("Stratospheric T_0 (top ACE layer), annual global mean (K)")
    axs[1].set_title("Surface temperature TS, annual global mean (K)")
    axs[2].set_title("Atmospheric energy-budget residual\ndE/dt - (net TOA - net surface), annual (W m-2)")
    for ax in axs:
        ax.legend(fontsize=7)
        ax.set_xlabel("year")
    fig.suptitle("Ensemble means of the 1950, 1990 and 2040 starts (8 members each)", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{C.OUT}/strat_T0_residual.png")
    plt.close(fig)
    return res


def main():
    bt, le = budget_table()
    out = {"budget_1985_2014": bt, "budget_LE_1985_2014": le, "toa": toa_vs_le(), **residual_and_strat()}
    C.dump(out, f"{C.CACHE}/energy.json")
    return out


if __name__ == "__main__":
    o = main()
    for s in C.SYSTEMS:
        print(s, {k: (round(v["emu"]["mean"], 3), round(v["E3SM"], 3)) for k, v in o["budget_1985_2014"][s].items()})
    print(o["budget_LE_1985_2014"])
    print(o["toa"]["mean_bias_whole_run"])
    print(o["strat"])
