"""ENSO feedback tables from data/*.npz (made by extract_emu.py / extract_e3sm.py).

python -I analyze.py  -> tables/*.tsv, tables/summary.json, printed markdown

Feedback definitions (CLIVAR 2020 / Planton et al. 2021, monthly anomalies, clim + linear trend removed):
  mu      Bjerknes: regression of Nino4 zonal wind stress on Nino3 SST            [1e-3 N m-2 K-1]
          (emulator/E3SM-atm TAUX sign flipped so that + = westerly stress anomaly on the ocean for warm Nino3)
  a_lh    latent heat flux into the ocean in Nino3 regressed on Nino3 SST          [W m-2 K-1] (negative = damping)
  a_sw    net surface SW into the ocean (FSNS) in Nino3 on Nino3 SST
  a_swtoa -FSUTOA in Nino3 on Nino3 SST (TOA reflected SW; the only SW field in the 40-yr members)
  a_lw    FLDS - FLUS ; a_sh -SHFLX ; a_net = a_sw + a_lw + a_lh + a_sh
  thermo  Nino3 SST on Nino3 SSH [K cm-1] (E3SM only: no emulator run saved SSH/subsurface monthly)
  wwv     max corr(eq. Pacific 5S-5N 120-280E SSH(t), Nino3.4(t+lag)), lag in months (E3SM only)
  width   TAUX(Nino3.4-regression) meridional half-width: lat span where the 160-210E-mean profile >= 1/2 its max
  xcen    zonal centroid (deg E) of the positive part of the 5S-5N TAUX regression profile, 120-290E
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import anom, lagcorr, period_stats, reg  # noqa: E402

D = os.path.join(HERE, "data")
T = os.path.join(HERE, "tables")
os.makedirs(T, exist_ok=True)


def shape_metrics(mer, zon, lat, lon):
    m = mer / np.nanmax(mer)
    eqi = np.argmin(np.abs(lat))
    # half-width: walk out from the equator until profile < 0.5
    up = eqi
    while up + 1 < len(lat) and m[up + 1] >= 0.5:
        up += 1
    dn = eqi
    while dn - 1 >= 0 and m[dn - 1] >= 0.5:
        dn -= 1
    width = float(lat[up] - lat[dn])
    zp = np.where(zon > 0, zon, 0)
    xcen = float((zp * lon).sum() / zp.sum())
    xmax = float(lon[np.argmax(zon)])
    return width, xcen, xmax


def emu_feedbacks(z, src, sst_src=None, sign_taux=-1.0):
    """z: npz of one run; src 'p' or 't'. sst_src: take the SST regressor from this source (atm-alone runs: 't')."""
    ss = sst_src or src
    n3 = z[f"{ss}_sst_n3"].astype(float)
    n34 = z[f"{ss}_sst_n34"].astype(float)
    r = {}
    r["sd_n34"] = float(n34.std())
    r["mu"] = float(sign_taux * reg(z[f"{src}_TAUX_n4"].astype(float), n3) * 1e3)
    r["a_lh"] = float(-reg(z[f"{src}_LHFLX_n3"].astype(float), n3))
    for b in ("n4", "eqp"):
        tx = sign_taux * z[f"{src}_TAUX_{b}"].astype(float)
        res = tx - reg(tx, n3) * (n3 - n3.mean())
        r[f"noise_{b}"] = float(res.std() * 1e3)  # TAUX not explained by Nino3 SST [1e-3 N m-2]
        r[f"r2_{b}"] = float(np.corrcoef(tx, n3)[0, 1] ** 2)
    r["a_swtoa"] = float(-reg(z[f"{src}_FSUTOA_n3"].astype(float), n3))
    if f"{src}_FSNS_n3" in z.files:
        r["a_sw"] = float(reg(z[f"{src}_FSNS_n3"].astype(float), n3))
        r["a_lw"] = float(reg((z[f"{src}_FLDS_n3"] - z[f"{src}_FLUS_n3"]).astype(float), n3))
        r["a_sh"] = float(-reg(z[f"{src}_SHFLX_n3"].astype(float), n3))
        r["a_net"] = r["a_sw"] + r["a_lw"] + r["a_lh"] + r["a_sh"]
    # wind response to the run's own Nino3.4 (map regressions are on own sst n34 except atm-alone)
    lat, lon = z["lat"], z["lon"]
    if sst_src and sst_src != src:
        # map is regressed on the prediction's TS-based n34 (identical to prescribed SST to ~1%); fine
        pass
    mp = sign_taux * z[f"{src}_TAUX_map"].astype(float)
    mer = np.nanmean(mp[:, (lon >= 160) & (lon <= 210)], 1)
    zon = np.nanmean(mp[(lat >= -5) & (lat <= 5)], 0)
    r["width"], r["xcen"], r["xmax"] = shape_metrics(mer, zon, lat, lon)
    r["taux_n4_per_n34"] = float(np.nanmax(zon) * 1e3)
    ps = period_stats(n34)
    for k in ("peak_yr", "acf_min_lag_mo", "acf_zero_mo", "acf12", "acf24", "lowfreq_frac"):
        r[k] = ps[k]
    return r


def agg(rows, keys):
    out = {}
    for k in keys:
        v = np.array([r[k] for r in rows if k in r], float)
        if len(v):
            out[k] = (float(np.median(v)), float(v.min()), float(v.max()))
    return out


KEYS = ["sd_n34", "mu", "noise_n4", "noise_eqp", "r2_n4", "a_lh", "a_swtoa", "a_sw", "a_lw", "a_sh", "a_net", "width", "xcen", "xmax",
        "taux_n4_per_n34", "peak_yr", "acf_min_lag_mo", "acf_zero_mo", "acf12", "acf24", "lowfreq_frac"]


def fmt(t):
    return f"{t[0]:.2f} [{t[1]:.2f},{t[2]:.2f}]" if t[1] != t[2] else f"{t[0]:.2f}"


def tier2():
    systems = ["rc3", "a3e6-orc3", "a3e8-orc3", "a2e8-orc3", "a3e6-o1e50", "arc3-o1e50", "arc3-o2e50",
               "arc3-o3e50", "arc3-onr1e50"]
    res = {}
    lines = ["system\tstart\tsrc\tn\t" + "\t".join(KEYS)]
    for start in ["1990", "1950", "2040", "0201"]:
        tgt_done = False
        for s in systems:
            fs = sorted(glob.glob(f"{D}/ens-{s}-{start}-m*.npz"))
            if not fs:
                continue
            rows = [emu_feedbacks(np.load(f), "p") for f in fs]
            a = agg(rows, KEYS)
            res[f"{s}|{start}"] = a
            lines.append(f"{s}\t{start}\tp\t{len(rows)}\t" + "\t".join(fmt(a[k]) if k in a else "-" for k in KEYS))
            if not tgt_done:
                rt = emu_feedbacks(np.load(fs[0]), "t")
                res[f"E3SM|{start}"] = {k: (v, v, v) for k, v in rt.items()}
                lines.append(f"E3SM\t{start}\tt\t1\t" + "\t".join(f"{rt[k]:.2f}" if k in rt else "-" for k in KEYS))
                tgt_done = True
    open(f"{T}/tier2_feedbacks.tsv", "w").write("\n".join(lines) + "\n")
    return res


def gates():
    lines = ["run\tsrc\t" + "\t".join(KEYS)]
    res = {}
    for f in sorted(glob.glob(f"{D}/gate-a*-alone-10y.npz")):
        name = os.path.basename(f)[5:-14]
        z = np.load(f)
        rp = emu_feedbacks(z, "p", sst_src="t")
        res[name] = rp
        lines.append(f"{name}\tp\t" + "\t".join(f"{rp[k]:.2f}" if k in rp else "-" for k in KEYS))
    rt = emu_feedbacks(z, "t")
    res["E3SM"] = rt
    lines.append("E3SM\tt\t" + "\t".join(f"{rt[k]:.2f}" if k in rt else "-" for k in KEYS))
    open(f"{T}/atm_alone_feedbacks.tsv", "w").write("\n".join(lines) + "\n")
    return res


def screens():
    groups = {}
    for f in sorted(glob.glob(f"{D}/cpl-*-10y.npz")):
        name = os.path.basename(f)[4:-8]
        base = name.split("-n10")[0]
        groups.setdefault(base, []).append(f)
    lines = ["system\tn\t" + "\t".join(KEYS)]
    res = {}
    tg = None
    for b, fs in groups.items():
        rows = [emu_feedbacks(np.load(f), "p") for f in fs]
        a = agg(rows, KEYS)
        res[b] = a
        lines.append(f"{b}\t{len(rows)}\t" + "\t".join(fmt(a[k]) if k in a else "-" for k in KEYS))
        tg = fs[0]
    rt = emu_feedbacks(np.load(tg), "t")
    res["E3SM"] = {k: (v, v, v) for k, v in rt.items()}
    lines.append("E3SM\t1\t" + "\t".join(f"{rt[k]:.2f}" if k in rt else "-" for k in KEYS))
    open(f"{T}/cpl10y_feedbacks.tsv", "w").write("\n".join(lines) + "\n")
    return res


def e3sm_window(z, i0, i1):
    """feedbacks for months [i0, i1) of an e3sm-<m>.npz."""
    A = {k: anom(z[k][i0:i1].astype(float)) for k in z.files if k not in ("ym", "lat", "lon")}
    n3, n34 = A["sst_n3"], A["sst_n34"]
    r = {"sd_n34": float(n34.std())}
    r["mu"] = float(reg(A["wsz_n4"], n3) * 1e3)
    for b in ("n4", "eqp"):
        tx = A[f"wsz_{b}"]
        res = tx - reg(tx, n3) * (n3 - n3.mean())
        r[f"noise_{b}"] = float(res.std() * 1e3)
        r[f"r2_{b}"] = float(np.corrcoef(tx, n3)[0, 1] ** 2)
    r["a_net"] = float(reg(A["qnet_n3"], n3))
    r["a_sw"] = float(reg(A["sw_n3"], n3))
    r["a_lh"] = float(reg(A["lh_n3"], n3))
    r["thermo"] = float(reg(n3, A["ssh_n3"]))  # K per (ssh unit)
    lags = np.arange(0, 25)
    lc = lagcorr(A["ssh_eqp"], n34, lags)
    r["wwv_lag"], r["wwv_r"] = int(lags[np.argmax(lc)]), float(lc.max())
    mer = reg(A["wsz_mer"], n34)
    zon = reg(A["wsz_zon"], n34)
    r["width"], r["xcen"], r["xmax"] = shape_metrics(mer, zon, z["lat"], z["lon"])
    ps = period_stats(n34)
    for k in ("peak_yr", "acf_min_lag_mo", "acf_zero_mo", "acf12", "acf24", "lowfreq_frac"):
        r[k] = ps[k]
    return r


EKEYS = ["sd_n34", "mu", "noise_n4", "noise_eqp", "r2_n4", "a_net", "a_sw", "a_lh", "thermo", "wwv_lag", "wwv_r", "width", "xcen", "xmax", "peak_yr",
         "acf_min_lag_mo", "acf_zero_mo", "acf12", "acf24", "lowfreq_frac"]


def e3sm():
    res = {}
    lines = ["member\twindow\t" + "\t".join(EKEYS)]
    sd_slide = {}
    for f in sorted(glob.glob(f"{D}/e3sm-*.npz")):
        m = os.path.basename(f)[5:-4]
        z = np.load(f)
        ym = list(z["ym"])
        for w0, w1 in [(1950, 1990), (1990, 2030), (2040, 2064), (1940, 1980), (2025, 2065)]:
            if f"{w0}-01" not in ym:
                continue
            i0 = ym.index(f"{w0}-01")
            i1 = min(i0 + 12 * (w1 - w0), len(ym)) // 1
            i1 = i0 + (i1 - i0) // 12 * 12
            if (i1 - i0) < 12 * (w1 - w0) - 1:
                continue
            r = e3sm_window(z, i0, i1)
            res[f"{m}|{w0}-{w1 - 1}"] = r
            lines.append(f"{m}\t{w0}-{w1 - 1}\t" + "\t".join(f"{r[k]:.3f}" for k in EKEYS))
        # sliding 40-yr windows, step 5 yr, SD of Nino3.4
        n34 = z["sst_n34"].astype(float)
        sd_slide[m] = []
        for y0 in range(1940, 2026, 5):
            if f"{y0}-01" not in ym:
                continue
            i0 = ym.index(f"{y0}-01")
            if i0 + 480 > len(ym):
                break
            sd_slide[m].append((y0, float(anom(n34[i0 : i0 + 480]).std())))
    open(f"{T}/e3sm_members_feedbacks.tsv", "w").write("\n".join(lines) + "\n")
    sl = ["start\t" + "\t".join(sd_slide)]
    yrs = sorted({y for v in sd_slide.values() for y, _ in v})
    for y in yrs:
        sl.append(f"{y}-{y + 39}\t" + "\t".join(
            next((f"{s:.3f}" for yy, s in v if yy == y), "-") for v in sd_slide.values()))
    open(f"{T}/e3sm_nino34_sd_sliding40.tsv", "w").write("\n".join(sl) + "\n")
    return res, sd_slide


if __name__ == "__main__":
    out = {"tier2": tier2(), "atm_alone": gates(), "cpl10y": screens()}
    if glob.glob(f"{D}/e3sm-*.npz"):
        out["e3sm"], out["e3sm_sd_slide"] = e3sm()
    json.dump(out, open(f"{T}/summary.json", "w"), indent=1, default=float)
    for f in sorted(glob.glob(f"{T}/*.tsv")):
        print("==", os.path.basename(f))
        print(open(f).read())
