"""Release-grade S2D scorecard (the W4 operational-standard path of the old r28 check): port of
O/scripts/fixes_r28/score.py, which imports score() / shock() of O/scripts/fixes_anominit/score.py and the CFS
runs/deep/w4-verification/scripts/lib_w4.py (copied as eval/s2d/lib_w4.py, paths only). Arithmetic unchanged:

  skill   CV (leave-3-years-out) lead-dependent drift correction of the ensemble mean and of the obs, optional CV
          linear trend ("detr"), mean of the monthly ACCs over lead windows L1-3 / L4-9 / L13-24, 10,000-draw
          moving-block (5 start years) bootstrap paired over systems (same resampled start years), seed 20261130.
          Start years: those whose 24 verification months (and, for Nino3.4, the pre-init month) are observed in the
          E3SM hindcast set; Nino3.4 additionally restricted to 1980-2015 (n = 36).
  diffs   every arm minus each reference arm (`refs`), d [2.5, 97.5 %] per window.
  spread  sqrt((M+1)/M) spread / RMSE of the ensemble mean on CV anomalies, median over leads 3-12 and 13-24.
  shock   mean over starts of lead-L ensemble-mean Nino3.4 minus the "model frame" (HadISST anomaly + E3SM 0101 1980-2018
          calendar-month climatology; eval/ref/s2d-baseline/data/truth_0101_nino34.npz = the old
          scripts/s2d/out/truth_indices.npz A_* arrays).
Targets / obs (old SHOW list): nino34 vs HadISST / ERSSTv5 / OISST; pdo, iod, sst_spg vs HadISST; gmt, lmt vs ERA5 (raw,
detr); nh/sh_extent vs NSIDC (raw, detr); t300_glob / t300_spg vs EN4. Not ported: the old fixed-climatology criterion,
the probabilistic RPSS/ROC columns, the null-flag table (needs a seed-2 rerun arm) and the free-run spurious-ice block
(eval/score.py has its own spurious-ice column).
"""
from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import lib_w4 as L  # noqa: E402

warnings.filterwarnings("ignore")
LEADS = np.arange(1, 25)
WIN = {"1-3": (1, 3), "4-9": (4, 9), "13-24": (13, 24)}
TARGETS = [  # (target, obs, trend options, year rule) -- fixes_anominit/score.py
    ("nino34", "hadisst", (False,), "nino"), ("nino34", "nino34_ersst", (False,), "nino"),
    ("nino34", "nino34_oisst", (False,), "nino"),
    ("gmt", "gmt", (False, True), "all"), ("lmt", "lmt", (False, True), "all"),
    ("nh_extent", "nsidc_nh_extent", (False, True), "all"), ("sh_extent", "nsidc_sh_extent", (False, True), "all"),
    ("pdo", "hadisst_pdo", (False,), "all"), ("iod", "hadisst_iod", (False,), "all"),
    ("sst_spg", "hadisst_sst_spg", (False,), "all"),
    ("t300_spg", "en4_t300_spg", (False, True), "all"), ("t300_glob", "en4_t300_glob", (False, True), "all"),
]
SHOW = [("nino34", "hadisst", "raw"), ("pdo", "hadisst_pdo", "raw"), ("iod", "hadisst_iod", "raw"),
        ("gmt", "gmt", "detr"), ("lmt", "lmt", "detr"), ("gmt", "gmt", "raw"), ("lmt", "lmt", "raw"),
        ("nh_extent", "nsidc_nh_extent", "raw"), ("nh_extent", "nsidc_nh_extent", "detr"),
        ("sh_extent", "nsidc_sh_extent", "raw"), ("sh_extent", "nsidc_sh_extent", "detr"),
        ("sst_spg", "hadisst_sst_spg", "raw"), ("t300_glob", "en4_t300_glob", "raw"), ("t300_spg", "en4_t300_spg", "raw"),
        ("nino34", "nino34_ersst", "raw"), ("nino34", "nino34_oisst", "raw")]
SPREAD_T = [("nino34", "hadisst"), ("pdo", "hadisst_pdo"), ("iod", "hadisst_iod"), ("gmt", "gmt"), ("lmt", "lmt"),
            ("nh_extent", "nsidc_nh_extent"), ("sh_extent", "nsidc_sh_extent"), ("t300_glob", "en4_t300_glob")]


class Arms:
    """name -> (main file, extra file); 'E3SM' = the E3SM baseline."""

    def __init__(self, arms: dict):
        self.files = {k: (L.SYSTEMS["E3SM"] if v is None else v) for k, v in arms.items()}
        self._cache = {}

    def load(self, arm, var):
        if (arm, var) not in self._cache:
            m, e = self.files[arm]
            with xr.open_dataset(m) as ds:
                if var in ds:
                    self._cache[arm, var] = ds[var].load()
                else:
                    with xr.open_dataset(e) as dx:
                        self._cache[arm, var] = dx[var].load()
        return self._cache[arm, var]


def obs_series(name):
    if name.startswith("nsidc_"):
        v = xr.open_dataset(f"{L.BASE}/obs_extra.nc")[name[len("nsidc_"):]]
        return pd.Series(v.values.astype(float), index=v.ym.values.astype(int)).dropna()
    return L.obs_series(name)


def wmean(x, w, axis=-1):
    a, b = WIN[w]
    sl = [slice(None)] * x.ndim
    sl[axis] = slice(a - 1, b)
    return np.nanmean(x[tuple(sl)], axis)


def boot_acc(fe, oa, idx):
    f, o = fe[idx], oa[idx]
    f = f - np.nanmean(f, 1, keepdims=True)
    o = o - np.nanmean(o, 1, keepdims=True)
    return np.nansum(f * o, 1) / np.sqrt(np.nansum(f * f, 1) * np.nansum(o * o, 1))


def score(A: Arms, refs=("E3SM",)):
    arms = list(A.files)
    rows, drows, store = [], [], {}
    for target, obsname, trends, rule in TARGETS:
        obs = obs_series(obsname)
        for m in (5, 11):
            H = {a: L.select_inits(A.load(a, target), m) for a in arms}
            ref = H["E3SM"] if "E3SM" in H else next(iter(H.values()))
            yrs = L.complete_years(ref, obs, LEADS, need_pre=(rule == "nino"))
            if rule == "nino":
                yrs = [y for y in yrs if 1980 <= y <= 2015]
            if len(yrs) < 10:
                continue
            idx = L.block_boot_idx(len(yrs))
            for trend in trends:
                tag = "detr" if trend else "raw"
                bt = {}
                for a in arms:
                    h = L.select_inits(H[a], m, yrs)
                    ob = L.verif(h, obs, LEADS)
                    fc = h.values.astype(np.float64)
                    fa, oa = L.anomalies(fc, ob, yrs, "cv", trend)
                    fai, oai = L.anomalies(fc, ob, yrs, "in", trend)
                    em = np.nanmean(fa, -1)
                    acc = L.corr(em, oa)
                    acc_in = L.corr(np.nanmean(fai, -1), oai)
                    bt[a] = boot_acc(em, oa, idx)
                    spread = np.sqrt(np.nanmean(np.nanvar(fa, -1, ddof=1), 0))
                    rmse = L.rmse(em, oa)
                    row = dict(target=target, obs=obsname, start=L.months_name(m), trend=tag, arm=a, n=len(yrs))
                    for w in WIN:
                        row[f"acc_cv_{w}"] = wmean(acc, w)
                        row[f"acc_cv_{w}_lo"], row[f"acc_cv_{w}_hi"] = L.ci(wmean(bt[a], w))
                        row[f"acc_in_{w}"] = wmean(acc_in, w)
                        row[f"ssr_{w}"] = wmean(spread / rmse, w)
                    rows.append(row)
                    store[(target, obsname, m, tag, a)] = acc
                for a in arms:
                    for b in refs:
                        if b == a or b not in arms or a == "E3SM":
                            continue
                        d = dict(target=target, obs=obsname, start=L.months_name(m), trend=tag, pair=f"{a}-{b}", n=len(yrs))
                        for w in WIN:
                            db = wmean(bt[a], w) - wmean(bt[b], w)
                            d[f"d_{w}"] = wmean(store[(target, obsname, m, tag, a)], w) - wmean(store[(target, obsname, m, tag, b)], w)
                            d[f"d_{w}_lo"], d[f"d_{w}_hi"] = L.ci(db)
                            d[f"p_le0_{w}"] = float(np.mean(db <= 0))
                            d[f"d_{w}_p5"] = float(np.nanpercentile(db, 5))
                        drows.append(d)
    return pd.DataFrame(rows), pd.DataFrame(drows), store


def model_frame(had):
    """HadISST anomaly (1980-2018 calendar-month climatology) + E3SM 0101 1980-2018 calendar-month climatology, degC
    (O/scripts/s2d_hc/score_variant_n.py)."""
    t = np.load(f"{L.BASE}/truth_0101_nino34.npz")
    yyyymm, v = t["A_yyyymm"], t["A_nino34"].astype(np.float64)
    ym = had["ym"].values
    cal, yr = ym % 12, ym // 12
    sel = (yr >= 1980) & (yr <= 2018)
    out = had.values.astype(np.float64).copy()
    for c in range(12):
        hclim = np.nanmean(out[sel & (cal == c)])
        tm = (yyyymm % 100 == c + 1) & (yyyymm // 100 >= 1980) & (yyyymm // 100 <= 2018)
        out[cal == c] += np.nanmean(v[tm]) - hclim
    return xr.DataArray(out, coords={"ym": ym}, dims="ym", name="nino34_model_frame")


def shock(A: Arms):
    had = xr.open_dataset(f"{L.BASE}/obs.nc")["nino34_hadisst"]
    fr = model_frame(had)
    s_had = pd.Series(had.values.astype(float), index=had.ym.values.astype(int))
    s_fr = pd.Series(fr.values, index=fr.ym.values.astype(int))
    rows = []
    for a in A.files:
        h = A.load(a, "nino34")
        for m in (5, 11):
            hm = L.select_inits(h, m)
            em = hm.mean("member").values.astype(np.float64)
            if np.nanmean(em) > 100:  # emulator files store K, obs/E3SM degC
                em = em - 273.15
            vf = L.verif(hm, s_fr, LEADS)
            vh = L.verif(hm, s_had, LEADS)
            ok = np.isfinite(vf[:, 0])
            r = dict(arm=a, start=L.months_name(m), n=int(ok.sum()))
            for ld in (1, 2, 3, 6, 9, 12, 18, 24):
                r[f"mf_L{ld}"] = float(np.nanmean(em[ok, ld - 1] - vf[ok, ld - 1]))
            r["had_L1"] = float(np.nanmean(em[ok, 0] - vh[ok, 0]))
            rows.append(r)
    return pd.DataFrame(rows)


def spread_table(A: Arms):
    rows = []
    for t, o in SPREAD_T:
        obs = obs_series(o)
        for m in (5, 11):
            ref = L.select_inits(A.load("E3SM", t), m)
            yrs = L.complete_years(ref, obs, LEADS, need_pre=(t == "nino34"))
            if t == "nino34":
                yrs = [y for y in yrs if 1980 <= y <= 2015]
            for a in A.files:
                h = L.select_inits(A.load(a, t), m, yrs)
                fc = h.values.astype(np.float64)
                fa, oa = L.anomalies(fc, L.verif(h, obs, LEADS), yrs, "cv", False)
                Mm = np.sum(np.isfinite(fa), -1).astype(float)
                Mm = np.nanmedian(np.where(Mm > 0, Mm, np.nan))
                spread = np.sqrt(np.nanmean(np.nanvar(fa, -1, ddof=1), 0))
                ssr = np.sqrt((Mm + 1) / Mm) * spread / L.rmse(np.nanmean(fa, -1), oa)
                rows.append(dict(target=t, start=L.months_name(m), arm=a, n=len(yrs), members=Mm,
                                 ssr_3_12=float(np.nanmedian(ssr[2:12])), ssr_13_24=float(np.nanmedian(ssr[12:24]))))
    return pd.DataFrame(rows)


def get(df, **kw):
    s = df
    for k, v in kw.items():
        s = s[s[k] == v]
    return s


def run(arms: dict, refs=("E3SM",)) -> dict:
    """arms: name -> (main, extra) or None for E3SM. Returns DataFrames scores / diffs / spread / shock."""
    A = Arms(arms)
    sc, dd, _ = score(A, refs)
    return dict(scores=sc, diffs=dd, spread=spread_table(A), shock=shock(A))


def text(res: dict, arms) -> list[str]:
    sc, dd, sp, sh = res["scores"], res["diffs"], res["spread"], res["shock"]
    T = ["ACC (CV drift correction, mean monthly ACC) L1-3 / L4-9 / L13-24 (year 2):"]
    for t, o, tr in SHOW:
        for st in ("May", "Nov"):
            s = get(sc, target=t, obs=o, start=st, trend=tr)
            if len(s):
                T.append(f"  {t:9s} {o:16s} {tr:4s} {st} n={int(s.n.iloc[0])}: " + "  ".join(
                    f"{r.arm} {r['acc_cv_1-3']:.2f}/{r['acc_cv_4-9']:.3f}/{r['acc_cv_13-24']:.3f}" for _, r in s.iterrows()))
    T += ["", "PAIRED DIFFERENCES (d [95% block bootstrap]) L4-9 | L13-24:"]
    for t, o, tr in SHOW[:11]:
        for st in ("May", "Nov"):
            s = get(dd, target=t, obs=o, start=st, trend=tr)
            if len(s):
                T.append(f"  {t:9s} {tr:4s} {st}: " + "; ".join(
                    f"{r.pair} {r['d_4-9']:+.3f} [{r['d_4-9_lo']:+.3f},{r['d_4-9_hi']:+.3f}] | {r['d_13-24']:+.3f}"
                    for _, r in s.iterrows()))
    T += ["", "SPREAD/ERROR (sqrt((M+1)/M) spread / RMSE, CV anomalies; median leads 3-12 | 13-24; 1 = calibrated):"]
    for t, _ in SPREAD_T:
        for st in ("May", "Nov"):
            s = get(sp, target=t, start=st)
            T.append(f"  {t:9s} {st}: " + "  ".join(f"{r.arm} {r.ssr_3_12:.2f}|{r.ssr_13_24:.2f}" for _, r in s.iterrows()))
    T += ["", "SHOCK (lead-L ens-mean Nino3.4 minus model frame, K):"]
    for _, r in sh.iterrows():
        T.append(f"  {r.arm:12s} {r.start} L1 {r.mf_L1:+.3f} L6 {r.mf_L6:+.3f} L12 {r.mf_L12:+.3f} L24 {r.mf_L24:+.3f}")
    return T
