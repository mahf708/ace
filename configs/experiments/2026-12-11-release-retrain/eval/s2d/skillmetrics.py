"""(Copied unchanged from O/scripts/s2d_skill/metrics.py, 12-12.)
Reusable hindcast-skill metrics (decadal-prediction conventions).

Inputs are plain xarray objects so any system can be scored the same way:
  hindcast  DataArray (init, lead, member, ...)   raw values; needs an ``init_ym`` coord on
            ``init`` (year*12 + month-1 of the first forecast month); lead 1 = that month
  obs       DataArray (ym, ...)                    raw monthly values, NaN where missing
  uninit    DataArray (ym, ...) or None            raw monthly (ensemble-mean) values

Anomalies ("lead-dependent climatology", e.g. Boer et al. 2016 / DCPP; Yeager et al. 2018):
  hindcast  x(i, L) - mean_i x(i, L)  over the scored init set, per lead  (removes drift)
  obs/uninit/persistence  o(t(i, L)) - mean_i o(t(i, L)) over the same verification
            months, t(i, L) = init_ym(i) + L - 1
Members are anomalies about the ensemble-mean climatology of their lead. Lead windows
(e.g. months 1-12) are averaged from raw values before the anomalies (identical result).
Persistence: the obs anomaly of the month before the init (the last month known at
initialisation: April for 1 May starts), relative to that month's mean over the init
set, persisted unchanged to every lead.
"""

from __future__ import annotations

import numpy as np
import xarray as xr

WINDOWS = {"1-3": (1, 3), "1-12": (1, 12), "13-24": (13, 24)}


# ------------------------------------------------------------------ alignment
def align(series: xr.DataArray, init_ym, leads) -> xr.DataArray:
    """series(ym, ...) -> (init, lead, ...) at the verification months (NaN if absent)."""
    init_ym = np.asarray(init_ym)
    leads = np.asarray(leads)
    t = init_ym[:, None] + leads[None, :] - 1
    full = series.reindex(ym=np.arange(t.min(), t.max() + 1))
    vals = full.sel(ym=xr.DataArray(t, dims=("init", "lead"))).drop_vars("ym", errors="ignore")
    return vals.assign_coords(lead=leads)


def valid_inits(obs_index: xr.DataArray, init_ym, leads, need_preinit=True) -> np.ndarray:
    """Bool mask of inits whose verification months are all observed (and the pre-init
    month, for persistence)."""
    a = align(obs_index, init_ym, leads)
    ok = np.isfinite(a.values).all(axis=1)
    if need_preinit:
        p = obs_index.reindex(ym=np.asarray(init_ym) - 1).values
        ok &= np.isfinite(p)
    return ok


def window_mean(x: xr.DataArray, windows=WINDOWS) -> xr.DataArray:
    """Average over lead windows -> new 'lead' coord of window labels (strings)."""
    parts = [x.sel(lead=slice(a, b)).mean("lead", skipna=False) for a, b in windows.values()]
    return xr.concat(parts, dim="lead").assign_coords(lead=list(windows))


# ------------------------------------------------------------------ anomalies
def anomalies(x: xr.DataArray, dim="init") -> xr.DataArray:
    return x - x.mean(dim)


def member_anomalies(x: xr.DataArray, dim="init", member="member") -> xr.DataArray:
    return x - x.mean((dim, member))


def detrend(x: xr.DataArray, t, dim="init") -> xr.DataArray:
    """Remove a least-squares linear trend in t (e.g. init year) along dim."""
    t = xr.DataArray(np.asarray(t, float), dims=dim, coords={dim: x[dim]})
    tc = t - t.mean()
    xc = x - x.mean(dim)
    b = (xc * tc).sum(dim) / (tc**2).sum()
    return xc - b * tc


# ------------------------------------------------------------------ scores
def acc(f: xr.DataArray, o: xr.DataArray, dim="init") -> xr.DataArray:
    """Anomaly correlation (Pearson, centred over dim)."""
    return xr.corr(f, o, dim=dim)


def rmse(f, o, dim="init"):
    return np.sqrt(((f - o) ** 2).mean(dim))


def msss(f, o, dim="init"):
    """Mean-squared skill score vs the (verification-sample) climatology forecast."""
    return 1.0 - ((f - o) ** 2).mean(dim) / (o**2).mean(dim)


def spread(members: xr.DataArray, dim="init", member="member"):
    """sqrt of the init-mean of the unbiased across-member variance."""
    return np.sqrt(members.var(member, ddof=1).mean(dim))


def r_crit(n: int, alpha=0.05) -> float:
    """One-sided significance threshold of a Pearson correlation for n samples."""
    from scipy import stats

    t = stats.t.ppf(1 - alpha, n - 2)
    return float(t / np.sqrt(n - 2 + t**2))


def _scores(f, o, t, prefix=""):
    return {
        f"{prefix}acc": acc(f, o),
        f"{prefix}acc_detr": acc(detrend(f, t), detrend(o, t)),
        f"{prefix}rmse": rmse(f, o),
        f"{prefix}msss": msss(f, o),
        # amplitude ratio SD(forecast anomaly) / SD(obs anomaly); >1 = over-amplified mean signal
        f"{prefix}sd_ratio": f.std("init") / o.std("init"),
    }


def score_index(
    hindcast: xr.DataArray,
    obs: xr.DataArray,
    uninit: xr.DataArray | None = None,
    windows=WINDOWS,
    nboot: int = 1000,
    seed: int = 0,
) -> xr.Dataset:
    """Score a scalar index. hindcast (init, lead, member) for ONE start month and an
    already-chosen init set. Returns Dataset over lead (1..N plus window labels) with
    variables <system>_<metric> for system in init / uninit / persist, plus spread,
    rmse/spread ratio and bootstrap 5-95% ACC ranges for init and uninit."""
    t = hindcast["init_ym"].values // 12
    iym = hindcast["init_ym"].values
    leads = hindcast["lead"].values
    out = []
    for kind in ("month", "window"):
        hc = hindcast if kind == "month" else window_mean(hindcast, windows)
        ob = align(obs, iym, leads)
        if kind == "window":
            ob = window_mean(ob, windows)
        ob = ob.assign_coords(init=hindcast["init"])
        em = hc.mean("member")
        fa, oa = anomalies(em), anomalies(ob)
        res = _scores(fa, oa, t, "init_")
        ma = member_anomalies(hc)
        res["spread"] = spread(ma)
        res["spread_ratio"] = res["spread"] / res["init_rmse"]
        # spread-skill with the finite-ensemble factor: perfect reliability <=> 1
        m = hindcast.sizes["member"]
        res["spread_ratio_adj"] = res["spread_ratio"] * np.sqrt((m + 1) / m)
        p = obs.reindex(ym=iym - 1).values
        pa = xr.DataArray(p - p.mean(), dims="init", coords={"init": hindcast["init"]}).broadcast_like(oa)
        res.update(_scores(pa, oa, t, "persist_"))
        if uninit is not None:
            ua = align(uninit, iym, leads)
            if kind == "window":
                ua = window_mean(ua, windows)
            ua = anomalies(ua.assign_coords(init=hindcast["init"]))
            res.update(_scores(ua, oa, t, "uninit_"))
        if nboot:
            rng = np.random.default_rng(seed)
            n = hindcast.sizes["init"]
            idx = rng.integers(0, n, size=(nboot, n))
            fv, ov = fa.transpose("init", "lead").values, oa.transpose("init", "lead").values
            bi = np.stack([_corr_np(fv[k], ov[k]) for k in idx])
            res["init_acc_p05"] = xr.DataArray(np.nanpercentile(bi, 5, 0), dims="lead", coords={"lead": fa.lead})
            res["init_acc_p95"] = xr.DataArray(np.nanpercentile(bi, 95, 0), dims="lead", coords={"lead": fa.lead})
            if uninit is not None:
                uv = ua.transpose("init", "lead").values
                bu = np.stack([_corr_np(uv[k], ov[k]) for k in idx])
                res["uninit_acc_p05"] = xr.DataArray(np.nanpercentile(bu, 5, 0), dims="lead", coords={"lead": fa.lead})
                res["uninit_acc_p95"] = xr.DataArray(np.nanpercentile(bu, 95, 0), dims="lead", coords={"lead": fa.lead})
                res["p_init_gt_uninit"] = xr.DataArray((bi > bu).mean(0), dims="lead", coords={"lead": fa.lead})
        ds = xr.Dataset({k: v.drop_vars([c for c in v.coords if c != "lead"]) for k, v in res.items()})
        ds = ds.assign_coords(lead=[str(x) for x in ds.lead.values])
        out.append(ds)
    ds = xr.concat(out, dim="lead")
    ds.attrs.update(n_inits=int(hindcast.sizes["init"]), init_years=f"{t.min()}-{t.max()}", n_members=int(hindcast.sizes["member"]))
    return ds


def _corr_np(f, o):
    """Column-wise Pearson correlation of (n, k) arrays."""
    fc = f - f.mean(0)
    oc = o - o.mean(0)
    return (fc * oc).sum(0) / np.sqrt((fc**2).sum(0) * (oc**2).sum(0))


def score_map(
    hindcast_em: xr.DataArray,
    obs: xr.DataArray,
    uninit: xr.DataArray | None = None,
    windows=WINDOWS,
) -> xr.Dataset:
    """Grid-point ACC (raw and detrended) for lead windows. hindcast_em (init, lead, lat, lon)
    ensemble mean for one start month / init set; obs, uninit (ym, lat, lon)."""
    iym = hindcast_em["init_ym"].values
    t = iym // 12
    leads = hindcast_em["lead"].values
    fa = anomalies(window_mean(hindcast_em, windows))
    oa = anomalies(window_mean(align(obs, iym, leads), windows).assign_coords(init=hindcast_em["init"]))
    res = {"init_acc": acc(fa, oa), "init_acc_detr": acc(detrend(fa, t), detrend(oa, t)), "init_rmse": rmse(fa, oa)}
    if uninit is not None:
        ua = anomalies(window_mean(align(uninit, iym, leads), windows).assign_coords(init=hindcast_em["init"]))
        res.update(uninit_acc=acc(ua, oa), uninit_acc_detr=acc(detrend(ua, t), detrend(oa, t)), uninit_rmse=rmse(ua, oa))
    ds = xr.Dataset({k: v.drop_vars([c for c in v.coords if c not in ("lead", "lat", "lon")]) for k, v in res.items()})
    ds.attrs.update(n_inits=int(hindcast_em.sizes["init"]), init_years=f"{t.min()}-{t.max()}", r_crit_95=r_crit(len(t)))
    return ds
