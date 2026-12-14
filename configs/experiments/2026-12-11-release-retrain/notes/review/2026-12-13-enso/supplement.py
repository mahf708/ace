"""Supplement: pooled Nino3.4 spectra, amplitude vs wind-noise across systems, and equatorial mean state.

python -I supplement.py -> tables/pooled_spectra.tsv, tables/amp_vs_noise.tsv, tables/mean_state.tsv
"""
import glob
import json
import os
import sys

import netCDF4
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import anom, lagcorr  # noqa: E402

D, T = os.path.join(HERE, "data"), os.path.join(HERE, "tables")
RUNS = "/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/runs"


def spec(a, n=480):
    a = a[:n] - a[:n].mean()
    w = np.hanning(n)
    s = np.abs(np.fft.rfft(a * w)) ** 2
    return np.fft.rfftfreq(n, 1 / 12), s / s.sum()


def pooled(series):
    ss = [spec(a)[1] for a in series if len(a) >= 480]
    f = spec(np.zeros(480))[0]
    m = np.mean(ss, 0)
    # smooth with 5-bin running mean
    ms = np.convolve(m, np.ones(5) / 5, mode="same")
    k = (f > 1 / 10) & (f < 1 / 1.2)
    acf = np.mean([lagcorr(a, a, range(0, 37)) for a in series], 0)
    return dict(n=len(ss), peak_yr=float(1 / f[k][np.argmax(ms[k])]),
                frac_gt4yr=float(m[(f > 0) & (f < 1 / 4)].sum() / m[(f > 1 / 10) & (f < 1 / 1.2)].sum()),
                frac_2to3yr=float(m[(f >= 1 / 3) & (f <= 1 / 2)].sum() / m[(f > 1 / 10) & (f < 1 / 1.2)].sum()),
                acf12=float(acf[12]), acf24=float(acf[24]), acf_min_lag=int(np.argmin(acf[1:]) + 1))


def main():
    lines = ["set\tn\tpeak_yr(pooled,smoothed)\tfrac_var_>4yr\tfrac_var_2-3yr\tmean_acf12\tmean_acf24\tacf_min_lag_mo"]
    # E3SM: all members, non-overlapping 40-yr windows 1945-1984, 1985-2024, 2025-2064
    e = []
    for f in sorted(glob.glob(f"{D}/e3sm-*.npz")):
        z = np.load(f)
        ym = list(z["ym"])
        for y0 in (1945, 1985, 2025):
            if f"{y0}-01" in ym and ym.index(f"{y0}-01") + 480 <= len(ym):
                i = ym.index(f"{y0}-01")
                e.append(anom(z["sst_n34"][i : i + 480].astype(float)))
    r = pooled(e)
    lines.append("E3SM 6 members x 40-yr windows\t" + "\t".join(f"{r[k]:.2f}" for k in list(r)[1:]).replace("", "", 0))
    lines[-1] = f"E3SM-members\t{r['n']}\t" + "\t".join(f"{r[k]:.2f}" for k in list(r)[1:])
    for s in ["rc3", "a3e6-orc3", "a3e8-orc3", "a2e8-orc3", "arc3-o1e50", "a3e6-o1e50"]:
        ser = [np.load(f)["p_sst_n34"].astype(float) for st in ("1990", "1950", "0201")
               for f in glob.glob(f"{D}/ens-{s}-{st}-m*.npz")]
        r = pooled(ser)
        lines.append(f"{s}\t{r['n']}\t" + "\t".join(f"{r[k]:.2f}" for k in list(r)[1:]))
    open(f"{T}/pooled_spectra.tsv", "w").write("\n".join(lines) + "\n")

    # amplitude vs noise across system x start (tier-2 medians)
    sm = json.load(open(f"{T}/summary.json"))["tier2"]
    rows = ["system\tstart\tsd_ratio\tnoise_eqp_ratio\tnoise_n4_ratio\tmu_ratio\ta_lh_ratio"]
    X = []
    for k, v in sm.items():
        s, st = k.split("|")
        if s == "E3SM":
            continue
        t = sm[f"E3SM|{st}"]
        rr = [v["sd_n34"][0] / t["sd_n34"][0], v["noise_eqp"][0] / t["noise_eqp"][0],
              v["noise_n4"][0] / t["noise_n4"][0], v["mu"][0] / t["mu"][0], v["a_lh"][0] / t["a_lh"][0]]
        X.append((st, rr))
        rows.append(f"{s}\t{st}\t" + "\t".join(f"{x:.3f}" for x in rr))
    for st in ("1990", "1950", "2040", "0201", "all"):
        xs = np.array([r for s_, r in X if st in ("all", s_)])
        c = [np.corrcoef(xs[:, 0], xs[:, j])[0, 1] for j in range(1, 5)]
        rows.append(f"corr(sd_ratio, .) {st}\tn={len(xs)}\t-\t" + "\t".join(f"{x:.2f}" for x in c))
    open(f"{T}/amp_vs_noise.tsv", "w").write("\n".join(rows) + "\n")

    # mean state, 1990 start members 1-4: equatorial (2S-2N) zonal SST gradient and Nino4 TAUX mean
    ml = ["system\tsrc\tSST_west(150-170E)\tSST_east(240-270E)\tzonal_dSST\tTAUX_n4_mean(1e-3,+eastward)\tTAUX_eqp_mean"]
    for s in ["rc3", "a3e6-orc3", "a3e8-orc3", "a2e8-orc3"]:
        vals = {"p": [], "t": []}
        for k in (1, 2, 3, 4):
            rd = f"{RUNS}/ens-{s}-1990-m{k}"
            for src, fn in (("p", "monthly_mean_predictions.nc"), ("t", "monthly_mean_target.nc")):
                if src == "t" and k > 1:
                    continue
                with netCDF4.Dataset(f"{rd}/ocean/{fn}") as d:
                    lat, lon = d["lat"][:], d["lon"][:]
                    la = np.flatnonzero(np.abs(lat) <= 2.5)
                    sst = np.ma.filled(d["sst"][0, :480, la[0] : la[-1] + 1, :].mean(0).mean(0), np.nan)
                with netCDF4.Dataset(f"{rd}/atmosphere/{fn}") as d:
                    la5 = np.flatnonzero(np.abs(lat) <= 5)
                    tx = -np.ma.filled(d["TAUX"][0, :480, la5[0] : la5[-1] + 1, :].mean(0).mean(0), np.nan)
                w = np.nanmean(sst[(lon >= 150) & (lon <= 170)])
                eE = np.nanmean(sst[(lon >= 240) & (lon <= 270)])
                vals[src].append([w, eE, w - eE, np.nanmean(tx[(lon >= 160) & (lon <= 210)]) * 1e3,
                                  np.nanmean(tx[(lon >= 120) & (lon <= 280)]) * 1e3])
        for src in ("p", "t"):
            v = np.mean(vals[src], 0)
            ml.append(f"{s if src == 'p' else 'E3SM(0101)'}\t{src}\t" + "\t".join(f"{x:.2f}" for x in v))
    open(f"{T}/mean_state.tsv", "w").write("\n".join(ml) + "\n")


if __name__ == "__main__":
    main()
    for f in ("pooled_spectra.tsv", "amp_vs_noise.tsv", "mean_state.tsv"):
        print("==", f)
        print(open(os.path.join(T, f)).read())
