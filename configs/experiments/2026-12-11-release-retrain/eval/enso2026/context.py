"""2026 forecasts beside the hindcasts of past strong events (notes/ENSO2026.md section 10). Reads the score files only.
   python -I eval/enso2026/context.py -> eval/results/enso2026-context.json and .png"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
import score as S  # noqa: E402

ym, ob = S.obs()
R = os.path.join(os.path.dirname(HERE), "results")
F = {v: json.load(open(f"{R}/enso2026-fcst-{v}.json")) for v in ("full", "early")}
d = xr.open_dataset(f"{S.D}/scores/full.nc").load()
d = d.sel(run=[r for r in d.run.values if len(r) == 6])
out = {"forecast": {}, "past_strong": {}}
WIN = {"May": (slice(5, 8), "OND"), "Nov": (slice(1, 4), "DJF")}
q = lambda x: dict(mean=round(float(x.mean()), 2), p5=round(float(np.percentile(x, 5)), 2), p95=round(float(np.percentile(x, 95)), 2))
for v, n in (("full", "May"), ("early", "May"), ("full", "Nov")):
    for k in ("nino34", "relative"):
        x = np.array(F[v][n][k]["members"])
        out["forecast"][f"{v} {n} {k}"] = {"OND 2026" if n == "May" else "DJF 2026-27": q(x[:, WIN[n][0]].mean(1)), **({"DJF 2026-27": q(x[:, 7:10].mean(1))} if n == "May" else {})}
H = {}
for m, n in ((5, "May"), (11, "Nov")):
    a, t = (S.anomalies(d, v, m, ym, ob[v]) for v in ("nino34", "trop"))
    H[n] = a
    s, season = WIN[n]
    for k, (yr, f, o) in (("nino34", a), ("relative", S.relative(a, t))):
        fs, os_ = f[..., s].mean(-1), o[:, s].mean(-1)
        e = fs.mean(1) - os_
        g = np.isfinite(os_)
        top = [i for i in np.argsort(-np.where(g, os_, -9))[:6]]
        out["past_strong"][f"{n} {k} {season}"] = {
            "events": {int(yr[i]): dict(obs=round(float(os_[i]), 2), **q(fs[i])) for i in sorted(top)},
            "mean_error_top6": round(float(e[top].mean()), 2), "rmse_all": round(float(np.sqrt(np.nanmean(e ** 2))), 2),
            "error_per_decade": round(float(10 * np.polyfit(yr[g], e[g], 1)[0]), 2)}
# added after review (19 Dec): baselines and calibration at the target season, promised in section 5
rm = lambda z: round(float(np.sqrt(np.nanmean(z ** 2))), 3)
for m, n in ((5, "May"), (11, "Nov")):
    b = [S.anomalies(d, v, m, ym, ob[v]) for v in ("nino34", "trop")]
    s, season = WIN[n]
    for k, (yr, f, o) in (("nino34", b[0]), ("relative", S.relative(*b))):
        full = ob["nino34"] - S.normal(ym, ob["nino34"])[ym % 12]
        if k == "relative":
            full = full - (ob["trop"] - S.normal(ym, ob["trop"])[ym % 12])
        fs, os_ = f[..., s].mean(-1), o[:, s].mean(-1)
        e, M = fs.mean(1) - os_, fs.shape[1]
        before, first = full[yr * 12 + m - 2 - ym[0]], o[:, 0]
        damp = np.array([np.polyval(np.polyfit(before[abs(yr - y) > 1], os_[abs(yr - y) > 1], 1), x) for y, x in zip(yr, before)])
        ratio = float(np.sqrt((M + 1) / M * fs.var(1, ddof=1).mean() / np.mean(e ** 2)))
        lo, hi = np.percentile(fs, [5, 95], 1)
        x = np.array(F["full"][n][k]["members"])
        xs = x[:, s].mean(1)
        wide = xs.mean() + (xs - xs.mean()) / ratio
        e1 = f[:, :, 0].mean(1) - first
        c = dict(rmse=rm(e), persist_month_before_start=rm(before - os_), damped_persistence=rm(damp - os_), persist_first_month=rm(first - os_),
                 spread_over_error=round(ratio, 2), obs_inside_5_95=f"{int(((os_ >= lo) & (os_ <= hi)).sum())}/{yr.size}",
                 bias_2019_2025=round(float(e[yr >= 2019].mean()), 2), corr_first_month_error=round(float(np.corrcoef(e1, e)[0, 1]), 2),
                 forecast_2026=q(xs), forecast_2026_widened=q(wide), share_strong_2026=round(float((xs >= 1.5).mean()), 2), share_strong_2026_widened=round(float((wide >= 1.5).mean()), 2),
                 month_before_2026=round(float(full[2026 * 12 + m - 2 - ym[0]]), 2))
        if n == "May":
            sh, st = (fs >= 1.5).mean(1), os_ >= 1.5
            c.update(mean_share_strong=round(float(sh.mean()), 3), starts_with_share_ge_half={int(y): [round(float(u), 2), round(float(w_), 2)] for y, u, w_ in zip(yr, sh, os_) if u >= .5}, observed_strong=[int(y) for y in yr[st]])
            c["jun_aug_obs_minus_member_max"] = [round(float(full[2026 * 12 + j - ym[0]] - x[:, j - 4].max()), 2) for j in (5, 6, 7)]
            c["obs_may_nov_2026"] = [round(float(v), 2) for v in full[2026 * 12 + 4 - ym[0]:2026 * 12 + 11 - ym[0]]]
            c["mean_may_nov_2026"] = np.round(x.mean(0)[:7], 2).tolist()
        out.setdefault("checks", {})[f"{n} {k} {season}"] = c
        print(n, k, season, json.dumps(c))
# calendar-year global temperature after November starts (leads 3-14), drift removed, about 1991-2020
yr, f, o = S.anomalies(d, "gmt", 11, ym, ob["gmt"])
w = slice(2, 14)
fy, oy = f[..., w].mean(-1), o[:, w].mean(-1)
g = np.isfinite(oy)
e = fy.mean(1)[g] - oy[g]
p = np.polyfit(yr[g], oy[g], 1)
r = d["gmt"].sel(run=[x for x in d.run.values if x.endswith("11") and S.BASE[0] <= int(x[:4]) <= S.BASE[1]])
g26 = F["full"]["Nov"]["gmt"]
det = lambda x: x - np.polyval(np.polyfit(yr[g], x, 1), yr[g])
out["gmt_next_year"] = dict(forecast_2027=round(float(np.mean(g26["mean"][w])), 2), corr=round(float(np.corrcoef(fy.mean(1)[g], oy[g])[0, 1]), 2),
    corr_detrended=round(float(np.corrcoef(det(fy.mean(1)[g]), det(oy[g]))[0, 1]), 2), rmse=round(float(np.sqrt((e ** 2).mean())), 2),
    error_per_decade=round(float(10 * np.polyfit(yr[g], e, 1)[0]), 3), errors_last={int(y): round(float(x), 2) for y, x in zip(yr[g][-6:], e[-6:])},
    observed={int(y) + 1: round(float(x), 2) for y, x in zip(yr[g][-6:], oy[g][-6:])})
json.dump(out, open(f"{R}/enso2026-context.json", "w"), indent=1)

# figure: forecast paths, and past strong events with the same method
BL, OR, GR = "#007C91", "#C66A16", "#565B61"
fig, ax = plt.subplots(1, 3, figsize=(13, 4), sharey=True, gridspec_kw=dict(width_ratios=[1.3, 1.3, 1]))
mon = "JFMAMJJASOND"
for i, (n, m) in enumerate((("May", 5), ("Nov", 11))):
    x = np.array(F["full"][n]["nino34"]["members"])
    h = np.arange(24)
    late = 10 if n == "May" else 4
    lo, hi = np.percentile(x, [5, 95], 0)
    ax[i].fill_between(h[:late], lo[:late], hi[:late], color=BL, alpha=.25, lw=0, label="90% of members")
    ax[i].fill_between(h[late - 1:], lo[late - 1:], hi[late - 1:], color=GR, alpha=.12, lw=0, label="after the first winter")
    ax[i].plot(h[:late], x.mean(0)[:late], color=BL, lw=2, label="SamudrACE mean")
    ax[i].plot(h[late - 1:], x.mean(0)[late - 1:], color=GR, lw=1.2, ls="--")
    ob_ = np.array([np.nan if v is None else v for v in F["full"][n]["obs_nino34"]], float)
    ax[i].plot(h, ob_, "ko-", ms=4, lw=1.2, label="observed (to Nov 2026)")
    ax[i].set_xticks(h[::2], [mon[(m - 1 + k) % 12] for k in h[::2]])
    ax[i].set_title(f"Started 1 {n} 2026 (50 members)", fontsize=11)
    ax[i].axhline(0, color="k", lw=.5)
ax[0].set_ylabel("Nino3.4 anomaly (°C, about 1991-2020)")
ax[0].legend(fontsize=8, frameon=False, loc="lower left")
ev = out["past_strong"]["Nov nino34 DJF"]["events"]
ks = list(ev) + ["2026"]
vals = [ev[k] for k in ev] + [out["forecast"]["full Nov nino34"]["DJF 2026-27"]]
for j, v in enumerate(vals):
    ax[2].errorbar(j, v["mean"], [[v["mean"] - v["p5"]], [v["p95"] - v["mean"]]], fmt="o", color=BL, capsize=3, label="forecast, 90%" if j == 0 else None)
    if "obs" in v:
        ax[2].plot(j + .22, v["obs"], "kD", ms=5, label="observed" if j == 0 else None)
ax[2].set_xticks(range(len(ks)), [f"{k}-{(int(k) + 1) % 100:02d}" for k in ks], rotation=45)
ax[2].axhline(0, color="k", lw=.5)
ax[2].set_title("Dec-Feb from 1 Nov starts", fontsize=11)
ax[2].legend(fontsize=8, frameon=False, loc="lower left")
for a_ in ax:
    a_.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(f"{R}/enso2026-context.png", dpi=160)
