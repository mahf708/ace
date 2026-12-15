#!/usr/bin/env python3
"""ENS25 scorer on the retrain campaign (N): port of O/scripts/ens25/score.py (manuscript fig03 ens25_timeseries,
fig06(b) trend distributions, SI le_nino34_members, claims C11/C12/C14/C16/C18).

What is recomputed and what is reused
  EMU      the N ensemble, read from the collect.py caches eval/diag/cache/<run>.npz (same reduction code and cache
           layout as the old rollouts_deep/collect.py that fed the old scorer). Metrics M1-M6 are the old code verbatim.
  T1/T2/T3 E3SM references do not change: their per-member statistics are taken from the manuscript snapshot
           e3sm-v3lr-emus/manuscript/evidence/runs/ens25/score/score.json (old refhier reductions are deleted).
           T3 is ALSO recomputed from eval/ref/diag/le_series.npz (port of the old le_collect.py, same LE files; the old
           T3 source for SST and the fallback for everything else) to (a) check the port against the snapshot and
           (b) give time series (fig03) and windows the snapshot does not have (smoke tests). T3 2-degree maps come from
           the old le_extra.npz (CFS copy, read-only). T1 0101 trajectory: the set's own target cache
           (<set>-m1.target.npz) or the old CFS E3SM-0101.npz collect. No T2 time series survive (refhier deleted).
  OLD      the old EMU group (rc3 ENS25, 25 members) from the same snapshot, for old-vs-new tables.

Usage (login node is fine: npz caches only, ~1-2 min, ~3 GB RAM with the LE maps)
    python -I eval/diag/manuscript/ens25.py --set le-rc3 [--label le-rc3] [--expect 25]
    python -I eval/diag/manuscript/ens25.py --set roll-rc3 --label SMOKE-roll-rc3     (stand-in: 8 x 1940-2064)
    python -I eval/diag/manuscript/ens25.py --set ens-rc3-1950-po --label SMOKE-ens-rc3-1950-po (8 x 1950-1989)
  --set PREFIX: members are eval/diag/cache/PREFIX-m<k>.npz. Missing members are listed with the collect command.
Outputs: eval/diag/out/manuscript/ens25/<label>/{score.json, summary.txt, compare_old.md, ens25_timeseries.png,
  le_nino34_members.png}. Windows the members do not cover are skipped; the run's own covered span is added as an
  extra window (suffix _cov) and scored against T3 recomputed on the same span.
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
EVAL = os.path.dirname(os.path.dirname(HERE))
CACHE = f"{EVAL}/diag/cache"
OUTROOT = f"{EVAL}/diag/out/manuscript"
EV = "/pscratch/sd/m/mahf708/e3sm-v3lr-emus/manuscript/evidence"   # READ ONLY
OLD_SCORE = f"{EV}/runs/ens25/score/score.json"
LE_SERIES = f"{EVAL}/ref/diag/le_series.npz"
CFS_CACHE = "/global/cfs/cdirs/m5451/mahf708/hist-v2026.10/runs/paper-analyses/rollouts-deep/cache"  # READ ONLY
LE_EXTRA = f"{CFS_CACHE}/le_extra.npz"
E3SM_0101_OLD = f"{CFS_CACHE}/E3SM-0101.npz"
Y = np.arange(1940, 2065)
WIN_TREND = [(1950, 2014), (1979, 2014), (2015, 2024), (2015, 2063)]
WIN_VAR = [(1950, 1989), (1990, 2014)]
TIERS = ("T1", "T2", "T3")
BLUE, ORANGE, GREY, PURPLE = "#007C91", "#C66A16", "#565B61", "#7861A9"
COL = {"EMU": BLUE, "OLD": "#8FB8C2", "T1": "#000000", "T2": GREY, "T3": PURPLE}


# ------------------------------------------------------------------ helpers (verbatim from O/scripts/manuscript_part4/le_compare_25.py)
def annual(d, x):
    ym = d["ym"]
    yrs = d["year"]
    return yrs, np.array([np.nanmean(x[ym[:, 0] == y], axis=0) for y in yrs])


def on_years(yrs, x, Yo):
    x = np.asarray(x)
    out = np.full((len(Yo),) + x.shape[1:], np.nan)
    pos = {int(y): i for i, y in enumerate(yrs)}
    for i, y in enumerate(Yo):
        if int(y) in pos:
            out[i] = x[pos[int(y)]]
    return out


def c2(x):
    s = x.shape
    return np.nanmean(x.reshape(*s[:-2], s[-2] // 2, 2, s[-1] // 2, 2), axis=(-3, -1))


def trend(Yo, x, a, b):
    s = (Yo >= a) & (Yo <= b)
    t = Yo[s] - Yo[s].mean()
    xs = x[s]
    ok = np.isfinite(xs).all(0)
    return np.where(ok, (t.reshape((-1,) + (1,) * (xs.ndim - 1)) * (xs - np.nanmean(xs, 0))).sum(0) / (t ** 2).sum() * 10,
                    np.nan)


def nino_sd(nino, Yo, a, b):
    """per-member s.d. of monthly Nino3.4 anomalies (own monthly climatology, linear detrend) over [a, b]."""
    out = []
    i0, i1 = (a - int(Yo[0])) * 12, (b - int(Yo[0]) + 1) * 12
    for v in nino:
        x = v[i0:i1]
        if not np.isfinite(x).all():
            out.append(np.nan)
            continue
        x = x.reshape(-1, 12)
        x = (x - x.mean(0)).ravel()
        t = np.arange(len(x))
        x = x - np.polyval(np.polyfit(t, x, 1), t)
        out.append(float(x.std()))
    return np.array(out)


def toe(maps, Yo, landw, nsub=None, rng=None):
    """land-area fraction emerged by each year (Lin et al. def. on annual-mean T2m)."""
    if nsub is not None and maps.shape[0] > nsub:
        maps = maps[rng.choice(maps.shape[0], nsub, replace=False)]
    b = (Yo >= 1950) & (Yo <= 1990)
    an = maps - np.nanmean(maps[:, b], axis=1, keepdims=True)
    em = np.nanmean(an, axis=0)
    res = an[:, b] - em[None, b]
    noise = np.nanpercentile(np.abs(res), 95, axis=(0, 1))
    ok = em >= noise[None]
    after = Yo > 1990
    toey = np.full(noise.shape, np.nan)
    yy = Yo[after]
    o = ok[after]
    run = np.zeros(noise.shape, int)
    for i, y in enumerate(yy):
        run = np.where(o[i], run + 1, 0)
        hit = (run >= 3) & np.isnan(toey)
        toey[hit] = yy[i - 2]
    w = landw / landw.sum()
    yend = int(Yo[np.isfinite(em).reshape(len(Yo), -1).any(1)].max())
    frac = {int(y): float((w * (toey <= y)).sum()) for y in (2000, 2010, 2024, 2040, 2050, 2064) if y <= yend}
    return toey, frac


# ------------------------------------------------------------------ series
def from_collect(p, maps=True):
    """collect.py cache -> series dict (old score.py _from_collect, verbatim except the maps switch)."""
    d = np.load(p)
    yrs = d["year"]
    ym = d["ym"]
    mm = {(int(a), int(b)): i for i, (a, b) in enumerate(ym)}
    full = np.array([sum((int(y), m) in mm for m in range(1, 13)) == 12 for y in yrs])
    _, t2 = annual(d, d["A_t2m"][:, 0, 0])
    _, ss = annual(d, d["O_sst"][:, 0])
    _, tl = annual(d, d["A_t2m"][:, 0, 1])
    ice = np.array([[d["ice_area_nh"][mm[(y, m)]] if (y, m) in mm else np.nan for m in range(1, 13)] for y in yrs])
    nino = np.array([d["nino34"][mm[(y, m)]] if (y, m) in mm else np.nan for y in yrs for m in range(1, 13)])
    # partial first/last years (runs start 01-06 and end 01-06): annual means only from complete years
    t2, ss, tl = (np.where(full, v, np.nan) for v in (t2, ss, tl))
    s = {"year": yrs, "t2m": t2, "sst": ss, "t2m_land": tl, "ice_nh": ice, "nino34": nino,
         "nino34_ann": np.where(full, np.nanmean(nino.reshape(-1, 12), 1), np.nan)}
    if maps:
        s["t2m_map2"] = c2(d["ann_t2m"]).astype(np.float32)
        s["sst_map2"] = c2(d["ann_sst"]).astype(np.float32)
        s["t2m_map2"][~full] = np.nan
        s["sst_map2"][~full] = np.nan
    return s


def le_members(maps=True):
    """T3 recomputed: 25 LE members, 1940-2024 (le_series.npz; maps from the old le_extra.npz)."""
    L = dict(np.load(LE_SERIES))
    X = np.load(LE_EXTRA) if os.path.exists(LE_EXTRA) else None
    out = []
    yrs = L["years"]
    xi = {str(m): i for i, m in enumerate(X["members"])} if X is not None else {}
    for i, mb in enumerate(L["members"]):
        s = {"year": yrs, "t2m": L["gmst"][i], "sst": L["sst_all"][i], "ice_nh": L["nh_area"][i].reshape(-1, 12),
             "nino34": L["nino34"][i], "nino34_ann": L["nino34"][i].reshape(-1, 12).mean(1), "member": str(mb)}
        j = xi.get(str(mb))
        if X is not None and j is not None:
            s["t2m_land"] = on_years(X["years"], X["t2m_land"][j], yrs)
            if maps:
                s["t2m_map2"] = on_years(X["years"], X["t2m_ann2"][j], yrs).astype(np.float32)
                s["sst_map2"] = on_years(X["years"], X["sst_ann2"][j], yrs).astype(np.float32)
        out.append(s)
    return out


def stack(members, key):
    rows = []
    for s in members:
        x = s.get(key)
        if x is None:
            continue
        if key == "nino34":
            o = np.full(len(Y) * 12, np.nan)
            i0 = (int(s["year"][0]) - Y[0]) * 12
            n = min(len(x), len(o) - i0)
            o[i0:i0 + n] = x[:n]
            rows.append(o)
        else:
            rows.append(on_years(s["year"], np.asarray(x, float), Y))
    return np.array(rows) if rows else None


# ------------------------------------------------------------------ metrics (old score.py, verbatim unless marked)
def _trends(x, a, b):
    s = (Y >= a) & (Y <= b)
    if x is None or not np.isfinite(x[:, s]).all(1).any():
        return np.array([])
    ok = np.isfinite(x[:, s]).all(1)
    return np.array([trend(Y, v, a, b) for v in x[ok]])


def nino_spectrum(nino, a=1950, b=2014):
    i0, i1 = (a - Y[0]) * 12, (b - Y[0] + 1) * 12
    P = []
    for v in nino:
        x = v[i0:i1]
        if not np.isfinite(x).all():
            continue
        x = x.reshape(-1, 12)
        x = (x - x.mean(0)).ravel()
        t = np.arange(len(x))
        x = (x - np.polyval(np.polyfit(t, x, 1), t)) * np.hanning(len(x))
        P.append(np.abs(np.fft.rfft(x)) ** 2)
    if not P:
        return None
    P = np.mean(P, 0)
    f = np.fft.rfftfreq(i1 - i0, 1 / 12)
    per = np.where(f > 0, 1 / np.maximum(f, 1e-9), np.inf)
    band = lambda lo, hi: P[(per >= lo) & (per < hi)].sum()  # noqa: E731
    sel = (per >= 1.5) & (per <= 10)
    k = np.argmax(np.where(sel, P, -1))
    return {"peak_period_yr": float(per[k]), "share_2_3yr_of_2_7yr": float(band(2, 3) / band(2, 7)),
            "share_3_7yr_of_2_7yr": float(band(3, 7) / band(2, 7))}


def ice_metrics(ice, trend_wins):
    out = {}
    if ice is None:
        return out
    for mon, mi in (("Sep", 8), ("Mar", 2)):
        x = ice[:, :, mi]
        s = (Y >= 1981) & (Y <= 2010)
        ok = np.isfinite(x[:, s]).all(1)
        if ok.any():
            out[f"ice_{mon}_mean_1981_2010"] = x[ok][:, s].mean(1)
        for a, b, sfx in trend_wins:
            out[f"ice_{mon}_trend_{a}_{b}{sfx}"] = _trends(x, a, b)
    return out


def resid_sd_members(x, a, b):
    s = (Y >= a) & (Y <= b)
    if x is None or len(x) < 3:
        return np.nan
    xs = x[:, s]
    ok = np.isfinite(xs).all(1)
    if ok.sum() < 3:
        return np.nan
    r = xs[ok] - xs[ok].mean(0)
    return float(np.sqrt((r ** 2).sum(0) / (ok.sum() - 1)).mean())


def map_resid_sd(maps, a, b):
    s = (Y >= a) & (Y <= b)
    if maps is None or len(maps) < 3:
        return None
    m = maps[:, s]
    if not np.isfinite(m).reshape(len(m), m.shape[1], -1).any(2).all():
        return None  # [port] a member does not cover the whole window
    return np.nanstd(m - np.nanmean(m, 0), axis=0, ddof=1).mean(0)


def windows(cov):
    """standard windows plus the covered span (suffix _cov) when a standard window is not covered."""
    a, b = cov
    tw = [(x, y, "") for x, y in WIN_TREND]
    vw = [(x, y, "") for x, y in WIN_VAR]
    tc = (max(a, 1950), min(b, 2063))
    if tc[1] - tc[0] >= 9 and not (a <= 1950 and b >= 2014):
        tw.append((tc[0], tc[1], "_cov"))
        vw.append((tc[0], tc[1], "_cov"))
    return tw, vw


def nino_win(cov):
    return (1950, 2014) if cov[0] <= 1950 and cov[1] >= 2014 else (max(cov[0], 1950), min(cov[1], 2014))


def metrics(members, cov, maps=True):
    out = {"n": len(members)}
    if not members:
        return out
    tw, vw = windows(cov)
    t2, ss = stack(members, "t2m"), stack(members, "sst")
    for nm, x in (("t2m", t2), ("sst", ss)):
        for a, b, sfx in tw:
            out[f"trend_{nm}_{a}_{b}{sfx}"] = _trends(x, a, b)
        for a, b, sfx in vw:
            out[f"resid_sd_{nm}_{a}_{b}{sfx}"] = resid_sd_members(x, a, b)
    ice = [on_years(s["year"], s["ice_nh"], Y) for s in members if s.get("ice_nh") is not None]
    iw = [(1979, 2014, ""), (2015, 2063, ""), (2015, 2024, "")] + [w for w in tw if w[2]]
    out.update(ice_metrics(np.array(ice) if ice else None, iw))
    nino = stack(members, "nino34")
    if nino is not None:
        a, b = nino_win(cov)
        sfx = "" if (a, b) == (1950, 2014) else "_cov"
        out[f"nino34_sd_{a}_{b}{sfx}"] = nino_sd(nino, Y, a, b)
        out[f"nino34_spectrum_{a}_{b}{sfx}"] = nino_spectrum(nino, a, b)
    if maps:
        for key in ("t2m_map2", "sst_map2"):
            have = [s for s in members if s.get(key) is not None]
            if have:
                mp = np.array([on_years(s["year"], s[key], Y) for s in have]).astype(np.float32)
                a, b = (1950, 2014) if cov[0] <= 1950 and cov[1] >= 2014 else (max(cov[0], 1950), min(cov[1], 2014))
                out[f"_{key}_resid_sd_win"] = (a, b)
                out[f"_{key}_resid_sd"] = map_resid_sd(mp, a, b)
                if key == "t2m_map2" and len(members) >= 8 and cov[0] <= 1950 and cov[1] >= 2024:
                    out["_t2m_maps"] = mp
    return out


def summarize(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return None
    if v.size == 1:
        return {"value": float(v[0]), "n": 1}
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)), "p05": float(np.percentile(v, 5)),
            "p95": float(np.percentile(v, 95)), "n": int(v.size), "values": [round(float(x), 4) for x in v]}


def r4(o):
    if isinstance(o, dict):
        return {str(k): r4(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [r4(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else round(float(o), 4)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return r4(o.tolist())
    return o


# ------------------------------------------------------------------ members of a set
def set_members(prefix, cache=None, keep=None):
    cache = cache or CACHE
    ps = [p for p in glob.glob(f"{cache}/{prefix}-m*.npz") if not p.endswith(".target.npz")]
    rx = re.compile(re.escape(prefix) + r"-m(\d+)\.npz$")
    ps = sorted((int(rx.search(p).group(1)), p) for p in ps if rx.search(p))
    return [(k, p) for k, p in ps if keep is None or k in keep]


def coverage(members):
    t = stack(members, "t2m")
    ok = np.isfinite(t).all(0)
    return int(Y[ok].min()), int(Y[ok].max())


# ------------------------------------------------------------------ plots
def plot_timeseries(emu, t3, t1, out, label, smoke):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(2, 2, figsize=(13, 7.5))
    b = (Y >= 1950) & (Y <= 1979)
    panels = [("t2m", None, "global 2-m air temperature, K vs 1950-1979"), ("sst", None, "global SST, K vs 1950-1979"),
              ("ice_nh", 8, "NH sea-ice area, September (1e6 km2)"), ("ice_nh", 2, "NH sea-ice area, March (1e6 km2)")]
    lab = {"EMU": f"emulator {label} (n={len(emu)})", "T3": f"T3: E3SM large ensemble (n={len(t3)})"}
    cov = coverage(emu)
    for ax, (key, mi, title) in zip(axs.ravel(), panels):
        def series(mems):
            if mi is None:
                x = stack(mems, key)
                return None if x is None else x - np.nanmean(x[:, b], 1, keepdims=True)
            rows = [on_years(s["year"], s["ice_nh"][:, mi], Y) for s in mems if s.get("ice_nh") is not None]
            return np.array(rows) if rows else None
        for g, mems in (("T3", t3), ("EMU", emu)):
            x = series(mems)
            if x is None:
                continue
            m, s = np.nanmean(x, 0), np.nanstd(x, 0)
            ax.fill_between(Y, m - 2 * s, m + 2 * s, color=COL[g], alpha=0.18, lw=0)
            ax.plot(Y, m, color=COL[g], lw=1.6, label=lab[g])
        if t1 is not None:
            x = series([t1])
            ax.plot(Y, x[0], color="k", lw=0.6, alpha=0.8, label="T1 trajectory (E3SM 0101)")
        ax.set_title(title, fontsize=10)
        ax.set_xlim(1950, max(2024, min(2064, cov[1])))
        ax.grid(alpha=0.3)
    axs[0, 0].legend(fontsize=8, loc="upper left")
    if smoke:
        fig.suptitle(f"SMOKE TEST (stand-in runs {label}, not ENS25); mean +/- 2 s.d.", color="firebrick", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{out}/ens25_timeseries.png", dpi=110)
    plt.close(fig)


def plot_nino_members(groups, win, out, smoke, label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(20261129)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    names = list(groups)
    for i, g in enumerate(names):
        ns = np.asarray(groups[g][1], float)
        ns = ns[np.isfinite(ns)]
        ax.scatter(np.full(len(ns), i) + rng.uniform(-0.15, 0.15, len(ns)), ns, s=12, color=groups[g][0])
        if len(ns):
            ax.plot([i - 0.25, i + 0.25], [ns.mean()] * 2, color="k", lw=1.2)
    ax.set_xticks(range(len(names)), names, rotation=15, fontsize=8)
    ax.set_ylabel(f"Nino3.4 s.d. (K), {win[0]}-{win[1]}")
    ax.set_title("ENSO amplitude per member" + (" [SMOKE TEST: stand-in runs]" if smoke else ""),
                 color="firebrick" if smoke else "k", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{out}/le_nino34_members.png", dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ main
KEYS_TABLE = ["trend_t2m_1950_2014", "trend_t2m_1979_2014", "trend_t2m_2015_2063", "trend_sst_1950_2014",
              "trend_sst_1979_2014", "resid_sd_t2m_1950_1989", "resid_sd_t2m_1990_2014", "resid_sd_sst_1950_1989",
              "ice_Sep_mean_1981_2010", "ice_Sep_trend_1979_2014", "ice_Mar_mean_1981_2010", "ice_Mar_trend_1979_2014",
              "ice_Sep_trend_2015_2063", "nino34_sd_1950_2014", "nino34_spectrum_1950_2014"]


def fmt(v):
    if v is None:
        return "-"
    if isinstance(v, dict) and "mean" in v:
        return f"{v['mean']:+.4f} (sd {v['sd']:.4f}, n={v['n']})"
    if isinstance(v, dict) and "value" in v:
        return f"{v['value']:+.4f} (n=1)"
    if isinstance(v, dict) and "peak_period_yr" in v:
        return f"peak {v['peak_period_yr']:.2f} yr, 2-3yr share {v['share_2_3yr_of_2_7yr']:.3f}"
    if isinstance(v, dict):
        return ", ".join(f"{k} {x:.3f}" for k, x in v.items() if isinstance(x, (int, float)))
    if isinstance(v, (int, float)):
        return f"{v:.4f}"
    return str(v)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", required=True, help="run-name prefix, e.g. le-rc3 (members <prefix>-m<k>)")
    ap.add_argument("--label", default=None)
    ap.add_argument("--expect", type=int, default=None, help="expected member count (warn if fewer caches)")
    ap.add_argument("--no-maps", action="store_true", help="skip the 2-degree map metrics (faster, less memory)")
    ap.add_argument("--cache-dir", default=CACHE, help="collect caches (default eval/diag/cache; port tests: old caches)")
    ap.add_argument("--members", default=None, help="k1-k2: restrict to these member numbers")
    a = ap.parse_args(argv)
    label = a.label or a.set
    smoke = label.upper().startswith("SMOKE")
    out = f"{OUTROOT}/ens25/{label}"
    os.makedirs(out, exist_ok=True)
    keep = None
    if a.members:
        k1, _, k2 = a.members.partition("-")
        keep = set(range(int(k1), int(k2 or k1) + 1))
    mem = set_members(a.set, a.cache_dir, keep)
    if a.expect:
        have = {k for k, _ in mem}
        miss = [k for k in range(1, a.expect + 1) if k not in have]
        if miss:
            print(f"WARNING: {len(miss)} member caches missing for {a.set}: m{miss}. Collect them on a compute node:\n"
                  f"  python -I eval/diag/collect.py --nproc 26 " + " ".join(f"{a.set}-m{k}" for k in miss), flush=True)
    if len(mem) < 3:
        sys.exit(f"only {len(mem)} member caches for {a.set} in {CACHE}; need >= 3")
    maps = not a.no_maps
    emu = [from_collect(p, maps) for _, p in mem]
    cov = coverage(emu)
    print(f"{a.set}: {len(emu)} members {[k for k, _ in mem]}, all-member coverage {cov[0]}-{cov[1]}", flush=True)
    t3 = le_members(maps)
    t3cov = (1940, 2024)
    # T1 0101 trajectory
    t1 = None
    tp = f"{a.cache_dir}/{a.set}-m1.target.npz"
    for p in (tp, E3SM_0101_OLD):
        if os.path.exists(p):
            s = from_collect(p, maps=False)
            if t1 is None or (s["year"].max() - s["year"].min()) > (t1["year"].max() - t1["year"].min()):
                t1, t1src = s, p
    M = {"EMU": metrics(emu, cov, maps), "T3_recomputed": metrics(t3, t3cov, maps)}
    # T3 recomputed on the EMU's covered span too (for _cov windows)
    if cov != t3cov:
        extra = metrics(t3, cov, maps=False)
        for k, v in extra.items():
            if k.endswith("_cov") or "_cov" in k:
                M["T3_recomputed"][k] = v
    old = json.load(open(OLD_SCORE))
    res = {"label": label, "smoke_test": smoke, "set": a.set, "members": [k for k, _ in mem], "coverage": cov,
           "sources": {"EMU": f"{a.cache_dir}/{a.set}-m*.npz (eval/diag/collect.py)",
                       "T1/T2/T3, OLD": f"{OLD_SCORE} (snapshot; values not recomputed)",
                       "T3_recomputed": f"{LE_SERIES} + {LE_EXTRA}",
                       "T1 trajectory": t1src if t1 is not None else None},
                "groups": {}}
    for g, m in M.items():
        res["groups"][g] = {k: (summarize(v) if isinstance(v, np.ndarray) and v.ndim == 1 else v)
                            for k, v in m.items() if not k.startswith("_")}
    # map ratios vs T3 (recomputed LE maps, same as the old scorer's le_extra maps) and ToE
    if maps:
        X = np.load(LE_EXTRA)
        lf2 = c2(X["landfrac"])
        lat2 = X["lat"].reshape(-1, 2).mean(1)
        w = np.cos(np.deg2rad(lat2))[:, None] * np.ones_like(lf2)

        def wmed(x, msk):
            x, ww = x[msk & np.isfinite(x)], w[msk & np.isfinite(x)]
            o = np.argsort(x)
            c = np.cumsum(ww[o])
            return float(x[o][np.searchsorted(c, c[-1] / 2)]) if x.size else np.nan

        for key in ("t2m_map2", "sst_map2"):
            ea = M["EMU"].get(f"_{key}_resid_sd")
            win = M["EMU"].get(f"_{key}_resid_sd_win")
            if ea is None:
                continue
            t3m = np.array([on_years(s["year"], s[key], Y) for s in t3]).astype(np.float32)
            tb = map_resid_sd(t3m, *win)
            r = ea / tb
            sfx = "" if tuple(win) == (1950, 2014) else "_cov"
            res["groups"]["EMU"][f"{key}_resid_sd_ratio_T3_{win[0]}_{win[1]}{sfx}"] = {
                "land_median": wmed(r, lf2 > 0.5), "ocean_median": wmed(r, lf2 < 0.5),
                "trop_ocean_median": wmed(r, (lf2 < 0.5) & (np.abs(lat2)[:, None] < 30))}
        if "_t2m_maps" in M["EMU"]:
            nsub = min(25, len(emu))
            _, frac = toe(M["EMU"]["_t2m_maps"], Y, lf2 * np.cos(np.deg2rad(lat2))[:, None] * (lf2 > 0.5),
                          nsub=nsub, rng=np.random.default_rng(0))
            res["groups"]["EMU"]["toe_land_fraction_emerged"] = frac
            if nsub < 25:
                res["groups"]["EMU"]["toe_note"] = f"{nsub} members (old: 25); noise threshold not size-matched"
    # ratios of the new EMU to the snapshot tiers (old score.py logic) and to T3 recomputed (_cov windows)
    rat = {}
    OG = old["groups"]
    ref = {t: OG[t] for t in TIERS}
    ref["T3r"] = res["groups"]["T3_recomputed"]
    E = res["groups"]["EMU"]
    for t, R in ref.items():
        for k, v in E.items():
            rv = R.get(k)
            if k.startswith("resid_sd_") and isinstance(v, (int, float)) and isinstance(rv, (int, float)) and rv \
                    and np.isfinite(v) and np.isfinite(rv):
                rat[f"EMU/{t}:{k}"] = v / rv
            if (k.startswith("trend_") or k.startswith("ice_")) and isinstance(v, dict) and "values" in v \
                    and isinstance(rv, dict) and "values" in rv:
                ev, r = np.array(v["values"]), np.array(rv["values"])
                lo, hi = np.percentile(ev, [5, 95])
                rat[f"EMU/{t}:{k}:ref_inside_5_95"] = f"{int(((r >= lo) & (r <= hi)).sum())}/{len(r)}"
                rat[f"EMU/{t}:{k}:mean_ratio"] = float(np.mean(ev) / np.mean(r)) if np.mean(r) != 0 else None
                if len(r) > 2:
                    rat[f"EMU/{t}:{k}:sd_ratio"] = float(np.std(ev, ddof=1) / np.std(r, ddof=1))
            if k.startswith("nino34_sd") and isinstance(v, dict) and isinstance(rv, dict) and "mean" in rv:
                rat[f"EMU/{t}:{k}:mean_ratio"] = v["mean"] / rv["mean"]
    res["ratios"] = rat
    json.dump(r4(res), open(f"{out}/score.json", "w"), indent=1)

    # ---- old vs new table, port check (T3 recomputed vs snapshot T3)
    L = [f"# ENS25 metrics, {label}" + ("  (SMOKE TEST: stand-in runs, NOT the ENS25 design)" if smoke else ""), "",
         f"EMU = {a.set} (n={len(emu)}, members {res['members']}), all-member coverage {cov[0]}-{cov[1]}.",
         "OLD = manuscript rc3 ENS25 (25 x 1950-2064 from 0101), T1/T2/T3 = snapshot score.json (not recomputed);",
         "T3r = T3 recomputed here from le_series/le_extra (port check). Values: mean (sd, n) over members.", "",
         "| metric | EMU new | OLD rc3 ENS25 | T1 | T2 | T3 (snapshot) | T3r (recomputed) |", "|---|---|---|---|---|---|---|"]
    keys = list(KEYS_TABLE) + sorted(k for k in E if k.endswith("_cov"))
    for k in keys:
        L.append(f"| {k} | {fmt(E.get(k))} | {fmt(OG['EMU'].get(k))} | {fmt(OG['T1'].get(k))} | {fmt(OG['T2'].get(k))} | "
                 f"{fmt(OG['T3'].get(k))} | {fmt(res['groups']['T3_recomputed'].get(k))} |")
    for k in sorted(k for k in E if ("map2" in k or k.startswith("toe")) and not k.endswith("_cov")):
        ko = k.replace("_cov", "")
        L.append(f"| {k} | {fmt(E.get(k))} | {fmt(OG['EMU'].get(ko))} | | | {fmt(OG['T3'].get(ko))} | |")
    L += ["", "## Ratios (new EMU vs references; old ratios from the snapshot for the same key)", "",
          "| key | new | old (rc3 ENS25) |", "|---|---|---|"]
    oldrat = old.get("ratios", {})
    for k, v in rat.items():
        if not any(s in k for s in (":sd_ratio", ":mean_ratio", "resid_sd")) and "inside" not in k:
            continue
        ko = k.replace("EMU/", "EMU/").replace("T3r", "T3")
        ov = oldrat.get(ko)
        L.append(f"| {k} | {v if isinstance(v, str) else (f'{v:.3f}' if v is not None else '-')} | "
                 f"{ov if isinstance(ov, str) or ov is None else f'{ov:.3f}'} |")
    open(f"{out}/compare_old.md", "w").write("\n".join(L) + "\n")
    # plain summary
    S = [f"ENS25 score {label}: n={len(emu)}, coverage {cov}", f"sources: {res['sources']}", ""]
    for k in sorted(E):
        S.append(f"{k}: new {fmt(E[k])} | old {fmt(OG['EMU'].get(k))} | T3 {fmt(OG['T3'].get(k))} | "
                 f"T3r {fmt(res['groups']['T3_recomputed'].get(k))}")
    open(f"{out}/summary.txt", "w").write("\n".join(S) + "\n")

    # ---- figures
    plot_timeseries(emu, t3, t1, out, label, smoke)
    win = nino_win(cov)
    k = f"nino34_sd_{win[0]}_{win[1]}" + ("" if win == (1950, 2014) else "_cov")
    groups = {f"{label} (new)": (BLUE, (E.get(k) or {}).get("values", []))}
    if win == (1950, 2014):
        groups["rc3 ENS25 (old)"] = (COL["OLD"], OG["EMU"]["nino34_sd_1950_2014"]["values"])
        groups["T1 (snapshot)"] = (COL["T1"], OG["T1"]["nino34_sd_1950_2014"]["values"])
        groups["T2 (snapshot)"] = (COL["T2"], OG["T2"]["nino34_sd_1950_2014"]["values"])
        groups["E3SMv3-LE T3 (snapshot)"] = (COL["T3"], OG["T3"]["nino34_sd_1950_2014"]["values"])
    else:
        groups["E3SMv3-LE T3 (recomputed, same span)"] = (COL["T3"], (res["groups"]["T3_recomputed"].get(k) or {}).get("values", []))
    plot_nino_members(groups, win, out, smoke, label)
    print(open(f"{out}/compare_old.md").read())
    print(f"wrote {out}/{{score.json, summary.txt, compare_old.md, ens25_timeseries.png, le_nino34_members.png}}")
    return res


if __name__ == "__main__":
    main()
