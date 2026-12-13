"""S2D gates G1, G2, G5 (port of O/scripts/s2d_cand/s2d_extra.py, 11-28; notes of the old campaign
PREREG-S2D-SHORTLIST-20261128.md). The helpers r4 .. boot_diff are copied unchanged; evaluate() is the old main()'s
per-system gate block for one candidate against one reference system.

  G1 skill: paired bootstrap over start years (10,000 resamples, seed 20261128) of May-start Nino3.4 ACC (in-sample
     lead-dependent anomalies vs HadISST, "max" start set) averaged over leads 4-9 and 13-24, candidate minus reference;
     fails only if the difference is <= -0.10 AND its 95 % interval excludes 0, in either window. The old reference was
     E66S06e9-S; here it is a parameter (eval/s2d/score_s2d.py: the release rc3).
  G2 spread (amended rule): spread / RMSE of the ensemble mean vs HadISST Nino3.4 x sqrt((m+1)/m), median over leads
     3-12, May and Nov averaged, within 0.7-1.3. The per-member perfect-model ratio vs E3SM's hindcasts is reported.
  G5 shock: lead-1 ensemble-mean Nino3.4 bias / RMSE vs HadISST (reported), and the "ranked on spread only" flag.
  (G3 free-run ENSO and G4 collapse: eval/s2d/score_s2d.py.)
  bar3 (EVAL-PLAN section 3 item 3, reported next to G1, which is kept): the same paired May Nino3.4 ACC L4-9
     difference (candidate - reference, same starts; in-sample and cv), bootstrap over starts (1000 draws, seed
     20261212): point difference, one-sided 90 % lower bound (10th percentile), P(diff >= -0.02). Two candidate rules
     are reported without choosing: rule_p90 = P(diff >= -0.02) >= 0.9; rule_point_lb = diff >= -0.02 and lower90 >=
     -0.05.
"""
import numpy as np
import xarray as xr

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import skillcommon as _C  # noqa: E402
import skillmetrics as M  # noqa: E402

_DATA = _C.DATA

SM = {5: "May", 11: "Nov"}
NBOOT, SEED = 10000, 20261128
BAR3 = {"nboot": 1000, "seed": 20261212, "margin": -0.02, "lb_floor": -0.05, "win": (4, 9)}
WIN = {"4-9": (4, 9), "13-24": (13, 24)}


def r4(x):
    if x is None:
        return None
    a = np.asarray(x, float)
    if a.ndim == 0:
        return None if not np.isfinite(a) else round(float(a), 4)
    return [None if not np.isfinite(v) else round(float(v), 4) for v in a]


def _sel(da, sm):
    return da.isel(init=np.nonzero(da["init_month"].values == sm)[0]).astype(np.float64)


def _anom(x, axis_init=0, cv=False):
    """x (init, lead[, member]) -> anomalies about the start-mean (cv: leave-one-start-out mean). For members the
    climatology is the mean over starts and members."""
    if x.ndim == 3:
        clim = np.nanmean(x, axis=(0, 2), keepdims=True)
        if not cv:
            return x - clim
        n = np.isfinite(x).sum(0, keepdims=True).sum(2, keepdims=True)
        s = np.nansum(np.nansum(x, 0, keepdims=True), 2, keepdims=True)
        si = np.nansum(x, 2, keepdims=True)
        ni = np.isfinite(x).sum(2, keepdims=True)
        return x - (s - si) / (n - ni)
    if not cv:
        return x - np.nanmean(x, 0, keepdims=True)
    n = np.isfinite(x).sum(0, keepdims=True)
    return x - (np.nansum(x, 0, keepdims=True) - np.nan_to_num(x)) / (n - 1)


def _corr(f, o, axis=0):
    fc = f - f.mean(axis, keepdims=True)
    oc = o - o.mean(axis, keepdims=True)
    return (fc * oc).sum(axis) / np.sqrt((fc ** 2).sum(axis) * (oc ** 2).sum(axis))


def _obs(obs, h):
    ok = M.valid_inits(obs, h["init_ym"].values, h["lead"].values)
    ob = M.align(obs, h["init_ym"].values, h["lead"].values).values.astype(np.float64)
    if np.nanmean(ob) < 100:  # HadISST Nino3.4 is in degC; the hindcasts are in K
        ob = ob + 273.15
    return ok, ob


def perfect_model(emu, e3, nlead=24):
    """emu, e3: (init, lead, member) arrays for the same starts."""
    ea, xa = _anom(emu), _anom(e3)
    em_e, em_x = np.nanmean(ea, 2), np.nanmean(xa, 2)
    me = np.isfinite(emu).sum(2).mean()
    sp_e = np.sqrt(np.nanmean(np.nanvar(ea, 2, ddof=1), 0))
    sp_x = np.sqrt(np.nanmean(np.nanvar(xa, 2, ddof=1), 0))
    rmse_lit = np.sqrt(np.nanmean((em_e - em_x) ** 2, 0))
    rmse_mem = np.sqrt(np.nanmean((em_e[:, :, None] - xa) ** 2, axis=(0, 2)))
    full = np.isfinite(emu).all(2).all(1)
    ranks = []
    for L in range(nlead):
        x, y = ea[full, L, :], xa[full, L, :]
        r = (x[:, :, None] < y[:, None, :]).sum(1).ravel()
        r = r[np.isfinite(y).ravel()]
        ranks.append(np.bincount(r.astype(int), minlength=11)[:11].tolist())
    return {"mean_diff": r4(np.nanmean(np.nanmean(emu, 2) - np.nanmean(e3, 2), 0)),
            "ssr_literal": r4(sp_e / rmse_lit), "ssr_member": r4(sp_e / rmse_mem * np.sqrt((me + 1) / me)),
            "spread_ratio": r4(sp_e / sp_x), "spread": r4(sp_e), "spread_e3sm": r4(sp_x), "rank": ranks}


def obs_scores(h, obs, detrend=False):
    """h: DataArray (init, lead, member) for one start month. Returns in-sample and cv scores vs obs."""
    ok, ob = _obs(obs, h)
    x = h.values[ok]
    o = ob[ok]
    em_raw = np.nanmean(x, 2)
    out = {"n": int(ok.sum()), "bias": r4(np.nanmean(em_raw - o, 0)), "rmse_raw": r4(np.sqrt(np.nanmean((em_raw - o) ** 2, 0)))}
    m = np.isfinite(x).sum(2).mean()
    yr = h["init_ym"].values[ok] // 12
    for tag, cv in (("", False), ("_cv", True)):
        fa, oa = np.nanmean(_anom(x, cv=cv), 2), _anom(o, cv=cv)
        if detrend:
            t = (yr - yr.mean())[:, None]
            fa = fa - fa.mean(0) - (fa * t).sum(0) / (t ** 2).sum() * t
            oa = oa - oa.mean(0) - (oa * t).sum(0) / (t ** 2).sum() * t
        sp = np.sqrt(np.nanmean(np.nanvar(_anom(x, cv=cv), 2, ddof=1), 0))
        rm = np.sqrt(np.nanmean((fa - oa) ** 2, 0))
        out[f"acc{tag}"] = r4(_corr(fa, oa))
        out[f"rmse{tag}"] = r4(rm)
        out[f"ssr{tag}"] = r4(sp / rm * np.sqrt((m + 1) / m))
    out["_fa"], out["_fa_cv"], out["_oa"], out["_oa_cv"] = (np.nanmean(_anom(x), 2), np.nanmean(_anom(x, cv=True), 2),
                                                            _anom(o), _anom(o, cv=True))
    out["_inits"] = h["init"].values[ok]
    return out


def boot_diff(fc, fr, o, win, rng_idx):
    """Paired bootstrap of mean-over-leads ACC difference (candidate - reference)."""
    a, b = win[0] - 1, win[1]
    d0 = _corr(fc[:, a:b], o[:, a:b]).mean() - _corr(fr[:, a:b], o[:, a:b]).mean()
    ds = np.empty(len(rng_idx))
    for k, idx in enumerate(rng_idx):
        ds[k] = _corr(fc[idx, a:b], o[idx, a:b]).mean() - _corr(fr[idx, a:b], o[idx, a:b]).mean()
    return {"diff": r4(d0), "lo": r4(np.nanpercentile(ds, 2.5)), "hi": r4(np.nanpercentile(ds, 97.5)),
            "acc_cand": r4(_corr(fc[:, a:b], o[:, a:b]).mean()), "acc_ref": r4(_corr(fr[:, a:b], o[:, a:b]).mean())}


def bar3(fc, fr, o):
    """EVAL-PLAN section 3 item 3: paired bootstrap of the mean ACC over leads 4-9 (candidate - reference)."""
    a, b = BAR3["win"][0] - 1, BAR3["win"][1]
    n = o.shape[0]
    idx = np.random.default_rng(BAR3["seed"]).integers(0, n, size=(BAR3["nboot"], n))
    d0 = _corr(fc[:, a:b], o[:, a:b]).mean() - _corr(fr[:, a:b], o[:, a:b]).mean()
    ds = np.array([_corr(fc[i, a:b], o[i, a:b]).mean() - _corr(fr[i, a:b], o[i, a:b]).mean() for i in idx])
    ds = ds[np.isfinite(ds)]
    lo90, p = float(np.percentile(ds, 10)), float(np.mean(ds >= BAR3["margin"]))
    return {"diff": r4(d0), "lower90": r4(lo90), "p_diff_ge_m0.02": r4(p), "n_starts": int(n), "n_boot": int(len(ds)),
            "acc_cand": r4(_corr(fc[:, a:b], o[:, a:b]).mean()), "acc_ref": r4(_corr(fr[:, a:b], o[:, a:b]).mean()),
            "rule_p90": bool(p >= 0.9), "rule_point_lb": bool(d0 >= BAR3["margin"] and lo90 >= BAR3["lb_floor"])}


def system_scores(d, e3=None):
    """The old main()'s per-system block: perfect-model scores vs E3SM (skipped for E3SM itself), in-sample + cv
    Nino3.4 scores vs HadISST, detrended GMT scores vs ERA5."""
    obs = xr.open_dataset(f"{_DATA}/obs.nc")
    r = {"pm": {}, "obs": {}, "gmt_detr": {}}
    cache = {}
    for sm, smn in SM.items():
        hn, hg = _sel(d["nino34"], sm), _sel(d["gmt"], sm)
        if e3 is not None:
            xn, xg = _sel(e3["nino34"], sm), _sel(e3["gmt"], sm)
            assert (hn["init"].values == xn["init"].values).all()
            r["pm"][smn] = {"nino34": perfect_model(hn.values, xn.values), "gmt": perfect_model(hg.values, xg.values)}
        o = obs_scores(hn, obs["nino34_hadisst"])
        cache[smn] = o
        r["obs"][smn] = {kk: v for kk, v in o.items() if not kk.startswith("_")}
        g = obs_scores(hg, obs["gmt"], detrend=True)
        r["gmt_detr"][smn] = {kk: g[kk] for kk in ("n", "acc", "rmse", "ssr", "acc_cv", "ssr_cv")}
    return r, cache


def evaluate(cand: xr.Dataset, ref: xr.Dataset | None, e3: xr.Dataset) -> dict:
    """Gate block of the old main() for one candidate (ref None: no G1)."""
    r, c = system_scores(cand, e3)
    g = {}
    if ref is not None:
        _, rc = system_scores(ref)
        rr = rc["May"]
        n = rr["_oa"].shape[0]
        idx = np.random.default_rng(SEED).integers(0, n, size=(NBOOT, n))
        cc = c["May"]
        assert (cc["_inits"] == rr["_inits"]).all()
        b = {w: {"insample": boot_diff(cc["_fa"], rr["_fa"], rr["_oa"], lim, idx),
                 "cv": boot_diff(cc["_fa_cv"], rr["_fa_cv"], rr["_oa_cv"], lim, idx)} for w, lim in WIN.items()}
        r["boot_May"] = b
        fails = [w for w, v in b.items() if v["insample"]["diff"] <= -0.10 and v["insample"]["hi"] < 0]
        g["G1"] = {"pass": not fails, "detail": {w: v["insample"] for w, v in b.items()}, "failed_windows": fails}
        g["bar3"] = {"insample": bar3(cc["_fa"], rr["_fa"], rr["_oa"]),
                     "cv": bar3(cc["_fa_cv"], rr["_fa_cv"], rr["_oa_cv"]),
                     "metric": "May-start Nino3.4 ACC L4-9 vs HadISST, candidate - reference, paired over starts",
                     "rules": "rule_p90: P(diff >= -0.02) >= 0.9; rule_point_lb: diff >= -0.02 and lower90 >= -0.05 "
                              "(reported, not decided)", **{k: BAR3[k] for k in ("nboot", "seed")}}
        adv = b["4-9"]["insample"]["diff"]
        g["G5_shock"] = {"adv_insample": adv, "adv_cv": b["4-9"]["cv"]["diff"],
                         "ranked_on_spread_only": bool(adv >= 0.05 and b["4-9"]["cv"]["diff"] < 0.05)}
    lit = [np.median([v for v in r["pm"][sm]["nino34"]["ssr_literal"][2:12] if v is not None]) for sm in ("May", "Nov")]
    mem = [np.median([v for v in r["pm"][sm]["nino34"]["ssr_member"][2:12] if v is not None]) for sm in ("May", "Nov")]
    obs_ = [np.median([v for v in r["obs"][sm]["ssr"][2:12] if v is not None]) for sm in ("May", "Nov")]
    g["G2"] = {"median_ssr_obs": r4(np.mean(obs_)), "median_ssr_obs_by_start": r4(obs_),
               "pass": bool(0.7 <= np.mean(obs_) <= 1.3), "verifying_data": "HadISST Nino3.4",
               "median_ssr_member": r4(np.mean(mem)), "median_ssr_member_by_start": r4(mem),
               "pass_member": bool(0.7 <= np.mean(mem) <= 1.3),
               "median_ssr_literal_rejected": r4(np.mean(lit)), "median_ssr_literal_by_start": r4(lit)}
    g["shock_lead1"] = {sm: {"bias": r["obs"][sm]["bias"][0], "rmse_raw": r["obs"][sm]["rmse_raw"][0]} for sm in ("May", "Nov")}
    r["gates"] = g
    return r


def e3sm_scores(e3: xr.Dataset) -> dict:
    r, _ = system_scores(e3)
    r["shock_lead1"] = {sm: {"bias": r["obs"][sm]["bias"][0], "rmse_raw": r["obs"][sm]["rmse_raw"][0]} for sm in ("May", "Nov")}
    return r
