"""Thermocline, WWV and recharge-oscillator feedbacks for the paper-output (-po) runs vs E3SM (data/ocn-*.npz from
extract_ocn.py).

python -I analyze_ocn.py -> tables/ocn_feedbacks.tsv (one row per run/source/window), tables/ocn_summary.md, printed

Per 40-yr window, monthly anomalies (common.anom: monthly climatology + linear trend removed within the window):
  sd_n34    Nino3.4 SST s.d. [K]
  mu        Bjerknes: Nino4 zonal stress on the ocean regressed on Nino3 SST [1e-3 N m-2 K-1]
  a_net3    net surface heat flux into the ocean, Nino3, on Nino3 SST [W m-2 K-1]; a_net34 same over Nino3.4
            (emulator and 0101 target: atmosphere FSNS+FLDS-FLUS-LHFLX-SHFLX; raw E3SM members: surfaceHeatFluxTotal)
  z20_tx    Nino3 Z20 on Nino4 zonal stress [m per 1e-2 N m-2]   (wind -> thermocline, + = deepening for westerlies)
  tsub_tx   Nino3 80-140 m temperature on Nino4 stress [K per 1e-2 N m-2]
  ssh_tx    Nino3 SSH on Nino4 stress [m per N m-2]  (old enso_paper "ssh_wind": 0101 3.70, E3SM piCtl 3.54)
  sst_z20   Nino3 SST on Nino3 Z20 [K per 10 m]       (thermocline -> SST)
  sst_ssh   Nino3 SST on Nino3 SSH [K m-1]            (old "thermocline": 0101 20.6, E3SM piCtl 19.9)
  sst_tsub  Nino3 SST on Nino3 T(80-140 m) [K K-1]
  tilt_tx   (Z20 east 205-280E minus west 120-205E) on Nino4 stress [m per 1e-2 N m-2]; tilt_r = corr(tilt, Nino3.4)
  pivot     longitude [E] where the 5S-5N Z20 regression on Nino3.4 changes sign (west shoaling -> east deepening)
  wwv_r, wwv_lag  max corr(WWV(t), Nino3.4(t+lag)) over lag 0..24 mo and its lag (WWV = 5S-5N 120-280E mean Z20)
  wwv_rmin, wwv_lagmin  min corr over lag -24..0 (Nino3.4 leading the discharge)
  peak_yr, acf12, acf24, lowfreq_frac: common.period_stats of Nino3.4 (spectral peak, ACF at 12/24 mo, >4-yr share)
  ssh_r, ssh_lag  as wwv_r with the eq. Pacific mean SSH instead of Z20
  RO: linear inverse model on (Nino3.4, WWV Z20) as enso_paper/diag.py ro_fit (L = logm(C1 C0^-1) * 12):
      BJ = (R - eps)/2 growth rate [yr-1], F1 [K m-1 yr-1], F2 [m K-1 yr-1], period 2 pi/sqrt(F1 F2) [yr],
      period_eig [yr], xiT 1-month residual noise [K yr-1], var_index xiT^2 / (2|BJ|)
"""
import glob
import os
import sys

import numpy as np
from scipy.linalg import logm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import anom, lagcorr, period_stats, reg  # noqa: E402

D = os.path.join(HERE, "data")
T = os.path.join(HERE, "tables")
WIN = {"1950": (1950, 1989), "1990": (1990, 2029)}
KEYS = ["sd_n34", "mu", "a_net3", "a_net34", "z20_tx", "tsub_tx", "ssh_tx", "sst_z20", "sst_ssh", "sst_tsub", "tilt_tx",
        "tilt_r", "pivot", "wwv_r", "wwv_lag", "wwv_rmin", "wwv_lagmin", "ssh_r", "ssh_lag", "BJ", "R", "eps", "F1", "F2",
        "period", "period_eig", "xiT", "var_index", "peak_yr", "acf12", "acf24", "lowfreq_frac"]


def ro_fit(Tn, h, tau=1):
    """port of enso_paper/diag.py ro_fit (unchanged maths)."""
    X = np.vstack([Tn, h])
    X = X - X.mean(1, keepdims=True)
    n = X.shape[1]
    C0 = X @ X.T / n
    Ct = X[:, tau:] @ X[:, :-tau].T / (n - tau)
    G = Ct @ np.linalg.inv(C0)
    L = np.real(logm(G)) * 12.0 / tau
    R, F1 = L[0, 0], L[0, 1]
    F2, eps = -L[1, 0], -L[1, 1]
    res = X[:, tau:] - G @ X[:, :-tau]
    xiT = float(np.std(res[0]) * 12.0 / tau)
    BJ = (R - eps) / 2
    per = 2 * np.pi / np.sqrt(F1 * F2) if F1 * F2 > 0 else np.nan
    ev = np.linalg.eigvals(L)
    pe = float(2 * np.pi / np.abs(ev.imag).max()) if np.abs(ev.imag).max() > 0 else np.nan
    return {"BJ": BJ, "R": R, "eps": eps, "F1": F1, "F2": F2, "period": per, "period_eig": pe, "xiT": xiT,
            "var_index": xiT ** 2 / (2 * abs(BJ))}


def metrics(z, s, sel, lon, tag=""):
    g = lambda k: anom(z[f"{s}_{k}"][sel].astype(float))  # noqa: E731
    n3, n34, tx = g("sst_n3"), g("sst_n34"), g("taux_n4")
    z3, zw, ts3, sh3 = g("z20_n3"), g("z20_eqp"), g("tsub_n3"), g("ssh_n3")
    tilt = g("z20_he") - g("z20_hw")
    r = {"sd_n34": n34.std(), "mu": reg(tx, n3) * 1e3, "a_net3": reg(g("qnet_n3"), n3),
         "a_net34": reg(g("qnet_n34"), n34), "z20_tx": reg(z3, tx) * 1e-2, "tsub_tx": reg(ts3, tx) * 1e-2,
         "ssh_tx": reg(sh3, tx), "sst_z20": reg(n3, z3) * 10, "sst_ssh": reg(n3, sh3), "sst_tsub": reg(n3, ts3),
         "tilt_tx": reg(tilt, tx) * 1e-2, "tilt_r": np.corrcoef(tilt, n34)[0, 1]}
    zon = anom(z[f"{s}_z20_zon"][sel].astype(float))
    ok = np.isfinite(zon).all(0)
    rz = reg(zon[:, ok], n34)
    lo = lon[ok]
    k = np.flatnonzero((rz[:-1] < 0) & (rz[1:] >= 0) & (lo[:-1] > 150))
    r["pivot"] = float(lo[k[0]] + (lo[k[0] + 1] - lo[k[0]]) * (-rz[k[0]]) / (rz[k[0] + 1] - rz[k[0]])) if len(k) else np.nan
    lags = np.arange(-24, 25)
    c = lagcorr(zw, n34, lags)
    p = lags >= 0
    r["wwv_r"], r["wwv_lag"] = c[p].max(), lags[p][np.argmax(c[p])]
    r["wwv_rmin"], r["wwv_lagmin"] = c[~p | (lags == 0)].min(), lags[~p | (lags == 0)][np.argmin(c[~p | (lags == 0)])]
    c2 = lagcorr(g("ssh_eqp"), n34, lags)
    r["ssh_r"], r["ssh_lag"] = c2[p].max(), lags[p][np.argmax(c2[p])]
    r.update(ro_fit(n34, zw))
    ps = period_stats(n34)
    r.update({k: ps[k] for k in ("peak_yr", "acf12", "acf24", "lowfreq_frac")})
    if s == "t" and "e3sm-member" in tag:
        r["a_net3"] = r["a_net34"] = np.nan  # MPAS surfaceHeatFluxTotal is not the atmosphere-side net flux
    return {k: float(v) for k, v in r.items()}


def window(ym, y0, y1):
    return (ym >= y0 * 12) & (ym <= y1 * 12 + 11)


def main():
    rows = []
    for f in sorted(glob.glob(f"{D}/ocn-ens-*-po-m*.npz")):
        run = os.path.basename(f)[4:-4]
        sysn, start, mem = run[4:].rsplit("-", 3)[0], run.split("-")[-3], run.split("-")[-1]
        z = np.load(f)
        ym = z["ym"]
        y0 = ym[0] // 12
        sel = window(ym, y0, y0 + 39)
        assert sel.sum() == 480, (run, sel.sum())
        rows.append({"group": sysn, "start": start, "member": mem, **metrics(z, "p", sel, z["lon"])})
        if "t_sst_n3" in z.files and mem == "m1" and not any(r["group"] == "E3SM-0101-target" and r["start"] == start
                                                                 for r in rows):
            rows.append({"group": "E3SM-0101-target", "start": start, "member": "0101", **metrics(z, "t", sel, z["lon"])})
    for f in sorted(glob.glob(f"{D}/ocn-e3sm-*.npz")):
        mem = os.path.basename(f)[9:-4]
        z = np.load(f)
        ym = z["ym"]
        if mem == "pi":
            y0 = ym[0] // 12
            wins = {"pi-a": (y0, y0 + 39), "pi-b": (ym[-1] // 12 - 40, ym[-1] // 12 - 1)}
        else:
            wins = WIN
        for w, (a, b) in wins.items():
            sel = window(ym, a, b)
            if sel.sum() != 480:
                continue
            rows.append({"group": "E3SM-members" if mem != "pi" else "E3SM-piControl", "start": w, "member": mem,
                         **metrics(z, "t", sel, z["lon"], "e3sm-member")})
    os.makedirs(T, exist_ok=True)
    with open(f"{T}/ocn_feedbacks.tsv", "w") as fo:
        fo.write("\t".join(["group", "start", "member"] + KEYS) + "\n")
        for r in rows:
            fo.write("\t".join([r["group"], r["start"], r["member"]] + [f"{r[k]:.4g}" for k in KEYS]) + "\n")
    return rows


SHOW = ["sd_n34", "mu", "a_net3", "z20_tx", "tsub_tx", "ssh_tx", "sst_z20", "sst_ssh", "tilt_tx", "pivot", "wwv_r",
        "wwv_lag", "wwv_rmin", "wwv_lagmin", "BJ", "F1", "F2", "period", "xiT", "var_index", "peak_yr", "acf12",
        "lowfreq_frac"]


def fmt(v):
    v = [x for x in v if np.isfinite(x)]
    if not v:
        return "-"
    return f"{np.median(v):.3g} [{np.min(v):.3g}, {np.max(v):.3g}]" if len(v) > 1 else f"{v[0]:.3g}"


def summary(rows):
    out = ["| group | start | n | " + " | ".join(SHOW) + " |", "|" + "---|" * (len(SHOW) + 3)]
    order = [("E3SM-0101-target", "1950"), ("E3SM-members", "1950"), ("rc3", "1950"), ("a3e6-orc3", "1950"),
             ("E3SM-0101-target", "1990"), ("E3SM-members", "1990"), ("rc3", "1990"), ("a3e6-orc3", "1990"),
             ("E3SM-piControl", None)]
    for g, s in order:
        sub = [r for r in rows if r["group"] == g and (s is None or r["start"] == s)]
        if not sub:
            continue
        out.append(f"| {g} | {s or 'pi'} | {len(sub)} | " + " | ".join(fmt([r[k] for r in sub]) for k in SHOW) + " |")
    # pooled
    out.append("")
    out.append("Pooled over both starts (median [min, max]); E3SM pool = 0101 targets + 6 members x 2 windows + piControl x 2:")
    out.append("")
    out.append("| group | n | " + " | ".join(SHOW) + " |")
    out.append("|" + "---|" * (len(SHOW) + 2))
    for g, sel in (("E3SM (all windows)", lambda r: r["group"].startswith("E3SM")), ("rc3", lambda r: r["group"] == "rc3"),
                   ("a3e6-orc3", lambda r: r["group"] == "a3e6-orc3")):
        sub = [r for r in rows if sel(r)]
        out.append(f"| {g} | {len(sub)} | " + " | ".join(fmt([r[k] for r in sub]) for k in SHOW) + " |")
    txt = "\n".join(out)
    with open(f"{T}/ocn_summary.md", "w") as fo:
        fo.write("# Thermocline, WWV, recharge-oscillator feedbacks (paper-output runs; analyze_ocn.py)\n\n"
                 "Cells: median [min, max] over members/windows. Units and definitions: analyze_ocn.py docstring.\n\n")
        fo.write(txt + "\n")
    print(txt)




def drivers(rows):
    """across-run correlation of Nino3.4 s.d. with each feedback (emulator runs; and all windows incl. E3SM)."""
    emu = [r for r in rows if not r["group"].startswith("E3SM")]
    out = ["| metric | r(sd_n34, metric) 32 emulator runs | r incl. E3SM windows |", "|---|---|---|"]
    for k in ("mu", "a_net3", "z20_tx", "sst_z20", "tilt_tx", "pivot", "wwv_r", "BJ", "F1", "F2", "period", "xiT",
              "var_index", "acf12"):
        a = np.array([[r["sd_n34"], r[k]] for r in emu])
        b = np.array([[r["sd_n34"], r[k]] for r in rows if np.isfinite(r[k])])
        out.append(f"| {k} | {np.corrcoef(a.T)[0, 1]:+.2f} | {np.corrcoef(b.T)[0, 1]:+.2f} |")
    txt = "\n".join(out)
    with open(f"{T}/ocn_summary.md", "a") as fo:
        fo.write("\nAcross-run correlation with Nino3.4 s.d.:\n\n" + txt + "\n")
    print(txt)


if __name__ == "__main__":
    rows = main()
    summary(rows)
    drivers(rows)
