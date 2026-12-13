"""OHU audit (2026-12-13): window tables and correction fits from the scan_budget.py outputs.

Usage: python -I report.py <out_dir>    (reads <out_dir>/scan_<member>_<year0>.npz, writes <out_dir>/windows.json,
                                          <out_dir>/tables.md)
Units: W per m2 of Earth unless a column says "/ocn" (divided by the corrector's ocean area sum(w s mask_2d) = 0.7026
of Earth).
"""
import glob
import json
import os
import sys

import numpy as np

RHO_CP = 1026.0 * 3996.0
A_EARTH = 4 * np.pi * 6371.0e3 ** 2
IDEPTH = np.array([0, 20, 30, 40, 50, 80, 110, 140, 170, 230, 410, 530, 1020, 1080, 1720, 1980, 2820, 3380, 4620,
                   6380.0])
DZ = np.diff(IDEPTH)
DAY = 86400.0
SEC_YR = 365.0 * DAY
TRAIN_END = 2040  # ocn-s1 and atm-s3 train on 1940-01-06 .. 2040-01-01 (members 0101, 0201, 0301)

WINDOWS = [("0101", 1950, 20), ("0101", 1970, 20), ("0101", 1990, 20), ("0101", 2010, 20), ("0101", 2030, 10),
           ("0101", 2040, 20), ("0201", 1950, 20), ("0201", 1990, 20), ("0201", 2010, 20), ("0201", 2040, 16)]
REPORT = [("0101", 1950), ("0101", 1970), ("0101", 1990), ("0101", 2010), ("0101", 2030), ("0101", 2040),
          ("0201", 1950), ("0201", 1990),
          ("0201", 2010), ("0201", 2040)]
FIT = [("0101", 1950), ("0101", 1970), ("0101", 2010), ("0101", 2030), ("0201", 1950), ("0201", 2010)]  # training years, not tested
TEST = [("0101", 1990), ("0201", 1990), ("0101", 2040), ("0201", 2040)]


def scorer_level_areas(geom):
    g = np.load(geom)
    lat = g["lat"].astype(np.float64)
    dl = np.deg2rad(abs(lat[1] - lat[0]))
    band = (A_EARTH / (4 * np.pi)) * (2 * np.pi / 360) * (np.sin(np.deg2rad(lat) + dl / 2)
                                                          - np.sin(np.deg2rad(lat) - dl / 2))
    mask = g["mask"] > 0.5
    return np.array([float((mask[..., k] * band[:, None]).sum()) for k in range(19)])


def window(o, y0, ny, areas):
    t = o["t"]
    t0 = (y0 - 1940) * 365.0 + 5.0      # IC label Y-01-06 (as the coupled runs)
    t1 = (y0 + ny - 1940) * 365.0       # Y+ny-01-01
    i0, i1 = int(np.flatnonzero(np.isclose(t, t0))[0]), int(np.flatnonzero(np.isclose(t, t1))[0])
    fl = slice(i0 + 1, i1 + 1)          # flux windows ending in (t0, t1]: the steps' next-step hfds
    assert np.all(o["eam_n"][fl] == 20), "incomplete EAM windows"
    span = (t1 - t0) * DAY
    r = {"member": None, "y0": y0, "ny": ny, "n_steps": i1 - i0}
    m = lambda k: float(np.mean(o[k][fl]))  # noqa: E731
    r["C"] = m("C")
    r["M"] = m("hfds")
    H = o["ohc_corr"].sum(1)
    r["dOHC_corr"] = float((H[i1] - H[i0]) / span)
    r["dOHC_corr_0_700"] = float((o["ohc_corr"][i1, :12].sum() - o["ohc_corr"][i0, :12].sum()) / span)
    Hs = RHO_CP * (o["tmean_lev"] * DZ * areas).sum(1) / A_EARTH
    r["dOHC_scorer_step"] = float((Hs[i1] - Hs[i0]) / span)
    yrs = np.floor(t / 365.0 - 1e-9).astype(int) + 1940   # label year (a Jan-01 label belongs to the previous year)
    ann = lambda X, y: float(X[(yrs == y) & (t > t0 - 1e-6)].mean())  # noqa: E731
    r["dOHC_scorer_annual"] = (ann(Hs, y0 + ny - 1) - ann(Hs, y0)) / ((ny - 1) * SEC_YR)
    r["dOHC_corr_annual"] = (ann(H, y0 + ny - 1) - ann(H, y0)) / ((ny - 1) * SEC_YR)
    Ht = o["ohc_thick"].sum(1)
    r["dOHC_thick"] = float((Ht[i1] - Ht[i0]) / span)
    for k in o:
        if k.startswith(("term_", "fwh_", "water_", "eam_", "C_", "hfds_")) and k != "eam_n":
            r[k] = m(k)
    r["fwh_total"] = sum(r[k] for k in r if k.startswith("fwh_"))
    r["ice_storage"] = float((o["ice_lat"][i1] - o["ice_lat"][i0]) / span)     # heat taken up by ice (+ = melting)
    r["snow_storage"] = float((o["snow_lat"][i1] - o["snow_lat"][i0]) / span)
    r["ice_area"] = m("ice_area")
    r["frac_icy"] = m("frac_icy")
    r["sst_mean"] = m("sst_mean")
    r["ws_sum"] = float(o["ws_sum"])
    r["w_m0_sum"] = float(o["w_m0_sum"])
    r["w_s_sum"] = float(o["w_s_sum"])
    return r


def annual_points(o, y0, ny):
    """Per calendar-year flux means and Jan-06-to-Jan-06 OHC changes inside one window (for regressions)."""
    t = o["t"]
    H = o["ohc_corr"].sum(1)
    pts = []
    for y in range(y0, y0 + ny):
        t0, t1 = (y - 1940) * 365.0 + 5.0, (y + 1 - 1940) * 365.0 + 5.0
        i = np.flatnonzero(np.isclose(t, t0))
        j = np.flatnonzero(np.isclose(t, t1))
        if not len(i) or not len(j):
            continue
        i, j = int(i[0]), int(j[0])
        fl = slice(i + 1, j + 1)
        if not np.all(o["eam_n"][fl] == 20):
            continue
        pts.append({"y": y, "C": float(o["C"][fl].mean()), "dOHC": float((H[j] - H[i]) / ((t1 - t0) * DAY)),
                    "ice_area": float(o["ice_area"][fl].mean()), "eam_fwh": float(o["eam_fwh"][fl].mean()),
                    "ice_storage": float((o["ice_lat"][j] - o["ice_lat"][i]) / ((t1 - t0) * DAY)),
                    "sst": float(o["sst_mean"][fl].mean())})
    return pts


def fit_candidates(res, fit):
    """Correction candidates fitted (means / least squares) on the given windows only."""
    cands = {}
    # A: constant
    k0 = float(np.mean([res[k]["dOHC_corr"] - res[k]["C"] for k in fit]))
    cands["A constant"] = (lambda r, k0=k0: k0, f"k = {k0:+.4f} W m-2 Earth")
    # B: ACE-field freshwater enthalpy + constant
    kb = float(np.mean([res[k]["dOHC_corr"] - res[k]["C"] - res[k]["eam_fwh"] for k in fit]))
    cands["B fw(ACE) + constant"] = (lambda r, kb=kb: r["eam_fwh"] + kb, f"const = {kb:+.4f}")
    # C: fw(ACE) - ice storage (emulator predicts iceVolumeTotal) + constant
    kc = float(np.mean([res[k]["dOHC_corr"] - res[k]["C"] - res[k]["eam_fwh"] + res[k]["ice_storage"] for k in fit]))
    cands["C fw(ACE) - ice latent storage + constant"] = (
        lambda r, kc=kc: r["eam_fwh"] - r["ice_storage"] + kc, f"const = {kc:+.4f}")
    # D: linear in ice area (window means)
    x = np.array([res[k]["ice_area"] for k in fit])
    y = np.array([res[k]["dOHC_corr"] - res[k]["C"] for k in fit])
    bd, ad = np.polyfit(x, y, 1)
    cands["D a + b * ice area"] = (lambda r, a=ad, b=bd: a + b * r["ice_area"], f"a = {ad:+.4f}, b = {bd:+.3f}")
    # E: linear in mean SST
    x = np.array([res[k]["sst_mean"] for k in fit])
    be, ae = np.polyfit(x, y, 1)
    cands["E a + b * mean SST"] = (lambda r, a=ae, b=be: a + b * r["sst_mean"], f"a = {ae:+.4f}, b = {be:+.4f}")
    # F: fw(ACE) scaled + constant (least squares on the windows)
    X = np.array([[res[k]["eam_fwh"], 1.0] for k in fit])
    (bf, af), *_ = np.linalg.lstsq(X, y, rcond=None)
    cands["F a + b * fw(ACE)"] = (lambda r, a=af, b=bf: a + b * r["eam_fwh"], f"a = {af:+.4f}, b = {bf:+.3f}")
    # G: forcing-only, a + b ln(CO2 / 280 ppm) with the window-mean CO2 (no emulator-state feedback)
    if all("lnco2" in res[k] for k in fit):
        X = np.array([[res[k]["lnco2"], 1.0] for k in fit])
        (bg, ag), *_ = np.linalg.lstsq(X, y, rcond=None)
        cands["G a + b * ln(CO2/280)"] = (lambda r, a=ag, b=bg: a + b * r["lnco2"], f"a = {ag:+.4f}, b = {bg:+.4f}")
    return cands


def merge(a, b):
    """Concatenate two scans, keeping for each label the entry with complete EAM windows."""
    t = np.concatenate([a["t"], b["t"]])
    n = np.concatenate([a["eam_n"], b["eam_n"]])
    order = np.lexsort((-n, t))
    t_sorted = t[order]
    keep = order[np.r_[True, np.diff(t_sorted) > 1e-6]]
    out = {}
    for k in a:
        if np.ndim(a[k]) == 0:
            out[k] = a[k]
        else:
            out[k] = np.concatenate([a[k], b[k]])[keep]
    return out


def main():
    out = sys.argv[1]
    geom = f"{out}/ckpt_geometry.npz"
    areas = scorer_level_areas(geom)
    res, ann = {}, {}
    for mem, y0, ny in WINDOWS:
        f = f"{out}/scan_{mem}_{y0}.npz"
        if not os.path.exists(f):
            continue
        o = dict(np.load(f))
        r = window(o, y0, ny, areas)
        r["member"] = mem
        if os.path.exists(f"{out}/co2_by_year.json"):
            co2 = json.load(open(f"{out}/co2_by_year.json"))
            r["lnco2"] = float(np.mean([np.log(co2[str(yy)] / 280e-6) for yy in range(y0, y0 + ny)]))
        res[f"{mem}_{y0}"] = r
        ann[f"{mem}_{y0}"] = annual_points(o, y0, ny)
    L = []
    P = L.append
    key = lambda m, y: f"{m}_{y}"  # noqa: E731
    rows = [key(m, y) for m, y in REPORT if key(m, y) in res]
    ws = res[rows[0]]["ws_sum"]
    P(f"ocean area sum(w s mask_2d) = {ws:.4f} of Earth; sum(w mask_2d) = {res[rows[0]]['w_m0_sum']:.4f}; "
      f"sum(w s) all cells = {res[rows[0]]['w_s_sum']:.4f}\n")

    def win(k):
        r = res[k]
        tr = "train" if r["y0"] + r["ny"] <= TRAIN_END else "eval (beyond training)"
        return f"{r['member']} {r['y0']}-{r['y0'] + r['ny'] - 1} ({tr})"

    P("### Table 1. Budget terms per window (W m-2 of Earth; /ocn = per m2 of corrector ocean area)\n")
    P("| window | (1) coupled hfds C | /ocn | (2) MPAS hfds M | /ocn | (3) dOHC/dt corrector | /ocn | "
      "(4a) scorer metric, step-matched | (4b) scorer annual first/last | (3) 0-700 m |")
    P("|---|---|---|---|---|---|---|---|---|---|")
    for k in rows:
        r = res[k]
        P(f"| {win(k)} | {r['C']:+.3f} | {r['C'] / ws:+.3f} | {r['M']:+.3f} | {r['M'] / ws:+.3f} | "
          f"{r['dOHC_corr']:+.3f} | {r['dOHC_corr'] / ws:+.3f} | {r['dOHC_scorer_step']:+.3f} | "
          f"{r['dOHC_scorer_annual']:+.3f} | {r['dOHC_corr_0_700']:+.3f} |")
    P("\n### Table 2. Residuals (W m-2 of Earth)\n")
    P("| window | (1)-(3) | (2)-(3) | (1)-(2) | (3)-(4a) metric | (3)-(4b) metric+annual span | (4b)/(3) |")
    P("|---|---|---|---|---|---|---|")
    for k in rows:
        r = res[k]
        P(f"| {win(k)} | {r['C'] - r['dOHC_corr']:+.3f} | {r['M'] - r['dOHC_corr']:+.3f} | {r['C'] - r['M']:+.3f} | "
          f"{r['dOHC_corr'] - r['dOHC_scorer_step']:+.3f} | {r['dOHC_corr'] - r['dOHC_scorer_annual']:+.3f} | "
          f"{r['dOHC_scorer_annual'] / r['dOHC_corr']:.3f} |")
    P("\n### Table 3. Missing / mistreated terms (W m-2 of Earth, sign = heat into the liquid ocean)\n")
    P("| window | fw enthalpy evap | rain | river | snow+ice-melt+runoff water | fw total (MPAS) | fw from ACE fields "
      "cp SST (P_liq - LHFLX/Lv) | sea-ice heat flux (in M) | -ice/snow latent storage tendency | -iceRunoffLf (in M) "
      "| -Lf snow: C (PRECST) vs M (snowFlux) | iceberg |")
    P("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k in rows:
        r = res[k]
        other = r["fwh_snowFlux"] + r["fwh_seaIceFreshWaterFlux"] + r["fwh_iceRunoffFlux"]
        P(f"| {win(k)} | {r['fwh_evaporationFlux']:+.3f} | {r['fwh_rainFlux']:+.3f} | {r['fwh_riverRunoffFlux']:+.3f} | "
          f"{other:+.3f} | {r['fwh_total']:+.3f} | {r['eam_fwh']:+.3f} | {r['term_seaIceHeatFlux']:+.3f} | "
          f"{-(r['ice_storage'] + r['snow_storage']):+.3f} (ice {-r['ice_storage']:+.3f}) | "
          f"{-r['term_iceRunoffFluxLf']:+.3f} | {-r['eam_snowLf']:+.3f} vs {-r['term_snowFluxLf']:+.3f} | "
          f"{r['term_icebergHeatFlux']:+.3f} |")
    P("\n### Table 4. What the terms explain: residual (1)-(3) after adding each candidate to C (W m-2 of Earth)\n")
    P("| window | (1)-(3) | + fw enthalpy (MPAS) | + fw enthalpy (ACE fields) | ... - ice/snow storage | "
      "... - iceRunoffLf | (2)-(3) | (2)+fw MPAS -(3) |")
    P("|---|---|---|---|---|---|---|---|")
    for k in rows:
        r = res[k]
        d0 = r["C"] - r["dOHC_corr"]
        d1 = d0 + r["fwh_total"]
        d2 = d0 + r["eam_fwh"]
        d3 = d2 - r["ice_storage"] - r["snow_storage"]
        d4 = d3 - r["term_iceRunoffFluxLf"]
        P(f"| {win(k)} | {d0:+.3f} | {d1:+.3f} | {d2:+.3f} | {d3:+.3f} | {d4:+.3f} | {r['M'] - r['dOHC_corr']:+.3f} | "
          f"{r['M'] + r['fwh_total'] - r['dOHC_corr']:+.3f} |")
    P("\n### Table 5. Where C and M differ: split by cell class (W m-2 of Earth; coastal = s < 0.999, icy = MPAS-SI "
      "ice area > 0.01 in the 5-day window, open = the rest of mask_2d)\n")
    P("| window | C-M coastal | C-M icy | C-M open | C outside mask_2d (s>0) | icy area frac of Earth | "
      "ice area (Earth frac) | mean SST |")
    P("|---|---|---|---|---|---|---|---|")
    for k in rows:
        r = res[k]
        P(f"| {win(k)} | {r['C_coastal'] - r['hfds_coastal']:+.3f} | {r['C_icy'] - r['hfds_icy']:+.3f} | "
          f"{r['C_open'] - r['hfds_open']:+.3f} | {r['C_nomask'] - r['C']:+.3f} | {r["frac_icy"]:.4f} | "
          f"{r['ice_area']:.4f} | {r['sst_mean']:.2f} |")
    # ---------------------------------------------------------------- corrections fitted on training windows
    fit = [key(m, y) for m, y in FIT if key(m, y) in res]
    test = [key(m, y) for m, y in TEST if key(m, y) in res]
    P(f"\n### Table 6. Corrections fitted on training-year windows only ({', '.join(fit)}), tested on "
      f"{', '.join(test)}\n")
    P("Residual = dOHC/dt (3) - (C + correction), W m-2 of Earth; pass = |residual| <= 0.02 in every test window.\n")
    cands = fit_candidates(res, fit)
    k0 = cands["A constant"][0]({})
    P("| candidate | parameters | " + " | ".join(f"fit {k}" for k in fit) + " | " +
      " | ".join(f"TEST {k}" for k in test) + " | pass |")
    P("|---|---|" + "---|" * (len(fit) + len(test) + 1))
    summary = {}
    for name, (f, par) in cands.items():
        rf = [res[k]["dOHC_corr"] - res[k]["C"] - f(res[k]) for k in fit]
        rt = [res[k]["dOHC_corr"] - res[k]["C"] - f(res[k]) for k in test]
        ok = all(abs(v) <= 0.02 for v in rt)
        summary[name] = {"params": par, "fit": rf, "test": dict(zip(test, rt)), "pass": ok}
        P(f"| {name} | {par} | " + " | ".join(f"{v:+.3f}" for v in rf) + " | " +
          " | ".join(f"{v:+.3f}" for v in rt) + f" | {'PASS' if ok else 'FAIL'} |")
    P(f"\nConstant A in config units: ocean_forcings_from_atmosphere_offsets.hfds = k / sum(w s mask_2d) = "
      f"{k0 / ws:+.4f} W m-2 (per m2 of ocean, multiplied by s in the corrector), or "
      f"constant_unaccounted_heating = k / sum(w mask_2d) = {k0 / res[rows[0]]['w_m0_sum']:+.4f} W m-2 (per m2 of "
      f"mask_2d area, added after the global mean).")
    dpar = cands["D a + b * ice area"][1]
    a_d = float(dpar.split("a = ")[1].split(",")[0]); b_d = float(dpar.split("b = ")[1])
    P(f"\nCandidate D as a per-cell hfds term (needs code): hfds += c0 + c1 * ocean_sea_ice_fraction, per m2 of ocean, "
      f"so that sum(w s m0 (c0 + c1 a_ice)) = a + b * ice_area: c0 = a / sum(w s mask_2d) = {a_d / ws:+.4f} W m-2, "
      f"c1 = b = {b_d:+.3f} W m-2 per unit ice fraction; equivalently a global term a + b * sum(w s m0 a_ice) "
      f"(W m-2 of Earth) = constant_unaccounted_heating-like term {a_d / res[rows[0]]['w_m0_sum']:+.4f} "
      f"{b_d / res[rows[0]]['w_m0_sum']:+.3f} * ice_area_fraction_of_Earth per m2 of mask_2d area.")
    P("\n### Table 7. Robustness: candidates D (ice area) and E (mean SST) and A (constant) refitted on other "
      "training subsets; residuals on every window not used in the fit (W m-2 of Earth)\n")
    subsets = {
        "0101 training windows only": [k for k in fit if k.startswith("0101")],
        "0201 training windows only": [k for k in fit if k.startswith("0201")],
        "early (1950-89) only": [k for k in fit if int(k[5:]) < 1990],
        "late (2010-39) only": [k for k in fit if int(k[5:]) >= 2010],
    }
    P("| fit subset | candidate | parameters | max abs residual, held-out training windows | 1990 0101 / 0201 | "
      "2040 0101 / 0201 | pass (1990 & 2040, 0.02) |")
    P("|---|---|---|---|---|---|---|")
    robust = {}
    for sname, sub in subsets.items():
        cs = fit_candidates(res, sub)
        for cname in ("A constant", "D a + b * ice area", "E a + b * mean SST", "G a + b * ln(CO2/280)"):
            f, par = cs[cname]
            rr = {k: res[k]["dOHC_corr"] - res[k]["C"] - f(res[k]) for k in res}
            held = [abs(rr[k]) for k in fit if k not in sub]
            t9 = [rr.get("0101_1990", np.nan), rr.get("0201_1990", np.nan)]
            t4 = [rr.get("0101_2040", np.nan), rr.get("0201_2040", np.nan)]
            ok = all(abs(v) <= 0.02 for v in t9 + t4)
            robust[f"{sname} | {cname}"] = {"params": par, "resid": rr, "pass": ok}
            P(f"| {sname} | {cname} | {par} | {max(held) if held else float('nan'):.3f} | "
              f"{t9[0]:+.3f} / {t9[1]:+.3f} | {t4[0]:+.3f} / {t4[1]:+.3f} | {'PASS' if ok else 'FAIL'} |")
    # ------------------------------------------------ the scorer's own 40-yr windows on E3SM 0101
    P("\n### Table 8. E3SM 0101 over the scorer's 40-yr windows (the 1950 and 1990 starts; W m-2 of Earth)\n")
    P("| window | C (coupled formula) | (3) dOHC/dt corrector metric | (4a) scorer metric step-matched | "
      "(4b) scorer annual first/last (= score.py's E3SM OHU) | C-(3) | (3)-(4b) | D-corrected C-(3) | E-corrected C-(3) | G-corrected C-(3) | correction D / E / G |")
    P("|---|---|---|---|---|---|---|---|---|---|---|")
    scorer_windows = {}
    for (ya, yb) in ((1950, 1970), (1990, 2010)):
        fa, fb = f"{out}/scan_0101_{ya}.npz", f"{out}/scan_0101_{yb}.npz"
        if not (os.path.exists(fa) and os.path.exists(fb)):
            continue
        o = merge(dict(np.load(fa)), dict(np.load(fb)))
        r = window(o, ya, 40, areas)
        co2 = json.load(open(f"{out}/co2_by_year.json"))
        r["lnco2"] = float(np.mean([np.log(co2[str(yy)] / 280e-6) for yy in range(ya, ya + 40) if str(yy) in co2]))
        scorer_windows[f"0101_{ya}_40yr"] = r
        dcor = cands["D a + b * ice area"][0](r)
        ecor = cands["E a + b * mean SST"][0](r)
        gcor = cands["G a + b * ln(CO2/280)"][0](r)
        P(f"| 0101 {ya}-{ya + 39} | {r['C']:+.3f} | {r['dOHC_corr']:+.3f} | {r['dOHC_scorer_step']:+.3f} | "
          f"{r['dOHC_scorer_annual']:+.3f} | {r['C'] - r['dOHC_corr']:+.3f} | "
          f"{r['dOHC_corr'] - r['dOHC_scorer_annual']:+.3f} | {r['C'] + dcor - r['dOHC_corr']:+.3f} | "
          f"{r['C'] + ecor - r['dOHC_corr']:+.3f} | {r['C'] + gcor - r['dOHC_corr']:+.3f} | "
          f"{dcor:+.3f} / {ecor:+.3f} / {gcor:+.3f} |")
    json.dump({"windows": res, "annual": ann, "corrections": summary, "robustness": robust,
               "scorer_windows": scorer_windows}, open(f"{out}/windows.json", "w"), indent=1)
    txt = "\n".join(L)
    open(f"{out}/tables.md", "w").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
