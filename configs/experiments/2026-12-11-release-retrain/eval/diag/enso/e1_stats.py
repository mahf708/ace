"""E1 (partial): Nino3.4 amplitude, skewness, period, spectrum and phase locking of the tier-2 criteria ensembles
(notes/DIAG-PORT-PLAN.md 1A E1, Phase 1a; SD/skew/spectrum part of O/scripts/rollouts_deep/a4_variability.py).

Per run (eval/runs/ens-<SYS>-<start>-m<k>, monthly sst saved by every criteria run) and for its E3SM target (the run's
monthly_mean_target, the same for every member of a start):
  Nino3.4 = cos-lat weighted mean of monthly SST over 5S-5N, 190-240E (finite ocean cells)
  anomaly vs the run's own monthly climatology, linear trend removed (eval/metrics.py / notes/review/2026-12-13-enso)
  a4_variability convention on top: 5-month running mean -> s.d., skewness, spectral peak (periodogram, 1.2-10 yr)
  share of 1.2-10 yr variance at periods > 4 yr; lag-12 autocorrelation; phase locking = s.d. of the unsmoothed
  monthly anomaly by calendar month (month of max, max/min ratio).
Windows: the whole run (40 yr; 24 yr for 2040) and, for 40-yr runs, the two 20-yr score periods. Ensemble numbers are
member medians with the member range; ratio = emulator / E3SM. Pooled spectra = member-mean periodogram (whole run).
References from eval/ref/diag/ when present: LE (25 members, TS-based Nino3.4, le_series.npz) and the E3SM piControl
(pi_nino34.npz), in 40-yr chunks with the same estimator.

    python -I eval/diag/enso/e1_stats.py [SYS ...]      (default rc3 a3e6-orc3 a3e6-o1e50; login node is fine:
                                                         reads only the Nino3.4 box of each monthly file)
Writes eval/diag/out/enso/{e1.json, e1.md, e1_spectra.png, e1_phase.png, e1_amp.png}.
"""
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import netCDF4 as nc  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import skew  # noqa: E402

HERE = os.path.dirname(os.path.realpath(__file__))
EVAL = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, EVAL)
import common as C  # noqa: E402

OUT = f"{EVAL}/diag/out/enso"
REF = f"{EVAL}/ref/diag"
SYSTEMS = ["rc3", "a3e6-orc3", "a3e6-o1e50"]
STARTS = ["1950", "1990", "2040", "0201"]
COL = {"E3SM": "#000000", "rc3": "#0072B2", "a3e6-orc3": "#D55E00", "a3e6-o1e50": "#009E73", "LE": "#9a9a9a",
       "piControl": "#CC79A7"}
MON = "JFMAMJJASOND"


def nino34(path):
    with nc.Dataset(path) as d:
        lat, lon = d["lat"][:], d["lon"][:]
        jy = np.where((lat >= -5) & (lat <= 5))[0]
        ix = np.where((lon >= 190) & (lon <= 240))[0]
        x = d["sst"][0, :, jy[0]:jy[-1] + 1, ix[0]:ix[-1] + 1]
        x = np.ma.filled(x.astype(np.float64), np.nan)
        cnt = np.asarray(d["counts"][0]) if "counts" in d.variables else np.ones(x.shape[0])
    w = np.cos(np.deg2rad(lat[jy]))[:, None] * np.ones(len(ix))
    ok = np.isfinite(x)
    s = np.nansum(x * w, (1, 2)) / (ok * w).sum((1, 2))
    return s[cnt > 0]


def anom(s):
    n = len(s) // 12 * 12
    s = s[:n]
    a = (s.reshape(-1, 12) - s.reshape(-1, 12).mean(0)).ravel()
    t = np.arange(n)
    return a - np.polyval(np.polyfit(t, a, 1), t)


def stats(a):
    r = np.convolve(a, np.ones(5) / 5, "valid")
    f = np.fft.rfftfreq(len(r), 1 / 12)
    p = np.abs(np.fft.rfft(r - r.mean())) ** 2
    k = (f > 1 / 10) & (f < 1 / 1.2)
    lo = p[(f > 1 / 10) & (f < 1 / 4)].sum() / p[k].sum()
    acf12 = float(np.corrcoef(a[:-12], a[12:])[0, 1])
    sdm = a.reshape(-1, 12).std(0)
    return {"sd": float(r.std()), "skew": float(skew(r)), "peak_yr": float(1 / f[k][np.argmax(p[k])]),
            "gt4yr_share": float(lo), "acf12": acf12, "sd_month": sdm.tolist(), "peak_month": MON[int(np.argmax(sdm))],
            "lock_ratio": float(sdm.max() / sdm.min())}


def spectrum(a, nyr=20):
    """Welch-style: mean periodogram of 20-yr segments (half overlap), smoothed anomaly; returns (period yr, power)."""
    r = np.convolve(a, np.ones(5) / 5, "valid")
    L = nyr * 12
    segs = [r[i:i + L] for i in range(0, len(r) - L + 1, L // 2)] or [r]
    f = np.fft.rfftfreq(len(segs[0]), 1 / 12)
    p = np.mean([np.abs(np.fft.rfft((s - s.mean()) * np.hanning(len(s)))) ** 2 for s in segs], 0) / len(segs[0])
    return f[1:], p[1:]


def windows(start, n_months):
    y0 = 1990 if start == "0201" else int(start)
    w = {"all": (0, n_months)}
    if n_months >= 480:
        w["first20"], w["last20"] = (0, 240), (240, 480)
    return y0, w


def system_runs(system, start):
    runs = sorted(glob.glob(f"{C.RUNS}/ens-{system}-{start}-m[0-9]*"), key=lambda p: int(p.rsplit("-m", 1)[1]))
    return [r for r in runs if os.path.exists(f"{r}/DONE")]


def summarize(vals):
    v = np.array(vals, float)
    return {"median": float(np.median(v)), "min": float(v.min()), "max": float(v.max()), "n": int(len(v))}


def refs():
    out = {}
    p = f"{REF}/le_series.npz"
    if os.path.exists(p):
        z = np.load(p)
        if "nino34" in z:  # (25, months 1940-2024): 40-yr chunks 1950-1989, 1985-2024
            out["LE"] = [anom(z["nino34"][m, a * 12:(a + 40) * 12]) for m in range(z["nino34"].shape[0])
                         for a in (10, 45)]
    p = f"{REF}/pi_nino34.npz"
    if os.path.exists(p):
        z = np.load(p)
        s = z["nino34"].astype(float)
        bad = ~np.isfinite(s)  # 5 months whose daily MPAS records are all fill in the CFS run: interpolated
        s[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), s[~bad])
        out["piControl"] = [anom(s[i:i + 480]) for i in range(0, len(s) - 479, 480)]
    return out


def main():
    systems = sys.argv[1:] or SYSTEMS
    os.makedirs(OUT, exist_ok=True)
    res = {"definition": __doc__.split("\n\n")[1], "systems": {}, "e3sm": {}, "refs": {}}
    spec = {}  # (start, label) -> list of (f, p)
    lock = {}
    for start in STARTS:
        tgt_done = False
        for system in systems:
            runs = system_runs(system, start)
            if not runs:
                continue
            per = {}
            for r in runs:
                s = nino34(f"{r}/ocean/monthly_mean_predictions.nc")
                a = anom(s)
                y0, W = windows(start, len(a))
                for wn, (i0, i1) in W.items():
                    per.setdefault(wn, []).append(stats(a[i0:i1]))
                spec.setdefault((start, system), []).append(spectrum(a))
                if not tgt_done:
                    t = anom(nino34(f"{r}/ocean/monthly_mean_target.nc"))
                    res["e3sm"][start] = {wn: stats(t[i0:i1]) for wn, (i0, i1) in W.items()}
                    spec[(start, "E3SM")] = [spectrum(t)]
                    tgt_done = True
            d = {}
            for wn, lst in per.items():
                e = res["e3sm"][start][wn]
                d[wn] = {k: summarize([x[k] for x in lst]) for k in ("sd", "skew", "peak_yr", "gt4yr_share", "acf12",
                                                                      "lock_ratio")}
                d[wn]["sd_ratio_median"] = d[wn]["sd"]["median"] / e["sd"]
                d[wn]["sd_month_mean"] = np.mean([x["sd_month"] for x in lst], 0).tolist()
                d[wn]["peak_months"] = "".join(x["peak_month"] for x in lst)
            res["systems"].setdefault(system, {})[start] = {"runs": [os.path.basename(r) for r in runs], **d}
            lock[(start, system)] = d["all"]["sd_month_mean"]
    for name, lst in refs().items():
        st = [stats(a) for a in lst]
        res["refs"][name] = {k: summarize([x[k] for x in st]) for k in ("sd", "skew", "peak_yr", "gt4yr_share",
                                                                        "acf12", "lock_ratio")}
        res["refs"][name]["sd_month_mean"] = np.mean([x["sd_month"] for x in st], 0).tolist()
        spec[("ref", name)] = [spectrum(a) for a in lst]
    with open(f"{OUT}/e1.json", "w") as f:
        json.dump(res, f, indent=1)
    write_md(res, systems)
    plots(res, spec, lock, systems)
    print(f"wrote {OUT}/e1.json, e1.md and figures")


def write_md(res, systems):
    L = ["# E1 (partial): Nino3.4 statistics of the tier-2 criteria ensembles", "",
         "Whole-run window (40 yr; 2040: 24 yr). Member median [min, max]; E3SM = the start's own target member. "
         "SD/skew/peak on the 5-month running mean of detrended monthly anomalies; >4yr = share of the 1.2-10 yr "
         "variance at periods > 4 yr; lock = max/min of the monthly s.d. by calendar month; pk = calendar month of "
         "max s.d. per member.", "",
         "| start | system | SD (K) | ratio | skew | peak (yr) | >4yr | acf12 | lock | pk months |",
         "|---|---|---|---|---|---|---|---|---|---|"]

    def c(d, k, f="{:.2f}"):
        return f"{f.format(d[k]['median'])} [{f.format(d[k]['min'])}, {f.format(d[k]['max'])}]"
    for start in STARTS:
        if start not in res["e3sm"]:
            continue
        e = res["e3sm"][start]["all"]
        L.append(f"| {start} | E3SM | {e['sd']:.2f} | 1 | {e['skew']:+.2f} | {e['peak_yr']:.1f} | "
                 f"{e['gt4yr_share']:.2f} | {e['acf12']:+.2f} | {e['lock_ratio']:.2f} | {e['peak_month']} |")
        for s in systems:
            d = res["systems"].get(s, {}).get(start, {}).get("all")
            if not d:
                continue
            L.append(f"| {start} | {s} | {c(d, 'sd')} | {d['sd_ratio_median']:.2f} | {c(d, 'skew', '{:+.2f}')} | "
                     f"{c(d, 'peak_yr', '{:.1f}')} | {d['gt4yr_share']['median']:.2f} | {d['acf12']['median']:+.2f} | "
                     f"{d['lock_ratio']['median']:.2f} | {d['peak_months']} |")
    for name, d in res["refs"].items():
        L.append(f"| ref | {name} (40-yr chunks, n={d['sd']['n']}) | {c(d, 'sd')} | - | {c(d, 'skew', '{:+.2f}')} | "
                 f"{c(d, 'peak_yr', '{:.1f}')} | {d['gt4yr_share']['median']:.2f} | {d['acf12']['median']:+.2f} | "
                 f"{d['lock_ratio']['median']:.2f} | - |")
    L += ["", "20-yr score periods (SD ratio emulator/E3SM, member median):", "",
          "| start | system | first 20 yr | last 20 yr |", "|---|---|---|---|"]
    for start in STARTS:
        for s in systems:
            d = res["systems"].get(s, {}).get(start, {})
            if "first20" in d:
                L.append(f"| {start} | {s} | {d['first20']['sd_ratio_median']:.2f} | {d['last20']['sd_ratio_median']:.2f} |")
    with open(f"{OUT}/e1.md", "w") as f:
        f.write("\n".join(L) + "\n")


def plots(res, spec, lock, systems):
    starts = [s for s in STARTS if s in res["e3sm"]]
    fig, axs = plt.subplots(1, len(starts), figsize=(4 * len(starts), 3.4), sharey=True)
    for ax, start in zip(np.atleast_1d(axs), starts):
        for lab in ["E3SM", *systems]:
            if (start, lab) not in spec:
                continue
            f, p = spec[(start, lab)][0][0], np.mean([q for _, q in spec[(start, lab)]], 0)
            ax.loglog(1 / f, p, color=COL.get(lab, '#CC79A7'), lw=2 if lab == "E3SM" else 1.4, label=lab)
        for name in res["refs"]:
            f, p = spec[("ref", name)][0][0], np.mean([q for _, q in spec[("ref", name)]], 0)
            ax.loglog(1 / f, p, color=COL.get(name, '#CC79A7'), lw=1, ls="--", label=name)
        ax.set_xlim(1, 20)
        ax.set_title(f"start {start}")
        ax.set_xlabel("period (yr)")
        ax.grid(alpha=0.3)
    np.atleast_1d(axs)[0].set_ylabel("Nino3.4 power (K$^2$, 20-yr Welch)")
    np.atleast_1d(axs)[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{OUT}/e1_spectra.png", dpi=110)
    plt.close(fig)
    fig, axs = plt.subplots(1, len(starts), figsize=(4 * len(starts), 3.2), sharey=True)
    for ax, start in zip(np.atleast_1d(axs), starts):
        ax.plot(range(12), res["e3sm"][start]["all"]["sd_month"], color="k", lw=2, label="E3SM")
        for s in systems:
            if (start, s) in lock:
                ax.plot(range(12), lock[(start, s)], color=COL.get(s, '#CC79A7'), label=s)
        for name, d in res["refs"].items():
            ax.plot(range(12), d["sd_month_mean"], color=COL.get(name, '#CC79A7'), ls="--", label=name)
        ax.set_xticks(range(12), list(MON))
        ax.set_title(f"start {start}")
        ax.grid(alpha=0.3)
    np.atleast_1d(axs)[0].set_ylabel("Nino3.4 s.d. by calendar month (K)")
    np.atleast_1d(axs)[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{OUT}/e1_phase.png", dpi=110)
    plt.close(fig)
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.4))
    for ax, key, lab in zip(axs, ("sd", "skew", "peak_yr"), ("s.d. (K)", "skewness", "spectral peak (yr)")):
        x = 0
        ticks = []
        for start in starts:
            e = res["e3sm"][start]["all"][key]
            ax.scatter([x], [e], color="k", marker="_", s=300, zorder=3)
            for j, s in enumerate(systems):
                d = res["systems"].get(s, {}).get(start, {}).get("all")
                if d:
                    ax.errorbar([x + 0.2 * (j - 1)], [d[key]["median"]],
                                yerr=[[d[key]["median"] - d[key]["min"]], [d[key]["max"] - d[key]["median"]]],
                                fmt="o", color=COL.get(s, '#CC79A7'), ms=4, label=s if start == starts[0] else None)
            ticks.append(start)
            x += 1
        for name, d in res["refs"].items():
            ax.axhspan(d[key]["min"], d[key]["max"], color=COL.get(name, '#CC79A7'), alpha=0.12, label=f"{name} range")
        ax.set_xticks(range(len(ticks)), ticks)
        ax.set_title(lab)
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{OUT}/e1_amp.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
