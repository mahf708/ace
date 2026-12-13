"""Held-out-member (W1 / "OOS") S2D scoring: perfect-model hindcasts started from the NEVER-TRAINED E3SM members
0051 / 0151 / 0251 (sets made by `make_s2d.py SYSTEM --set oos0051,oos0151,oos0251`), verified against each member's
own E3SM trajectory. Port (12-12) of O/scripts/deep_w1/score.py (W1, 11-30; O = the old campaign
configs/experiments/2026-10-30-e3sm-hist-v2026.10.0). The variant-A scorer (score_s2d.py: HadISST / E3SM-baseline
truth, the 78 FOSIRL inits) does not apply to these sets; `score_s2d.py SYSTEM-oos` dispatches here.

    python -I eval/s2d/score_oos.py SYSTEM [--members 0051,0151,0251] [--ref old:B4e3-S] [--nproc 16] [--partial]
                                     [--skip-assemble]                 -> eval/results/s2d-SYSTEM-oos.{json,md}
    python -I eval/s2d/score_oos.py --known-answer                    -> eval/results/s2d-oos-known-answer.txt
    python -I eval/s2d/score_oos.py assemble RUNDIR --out FILE [--partial]   (one set; check against an old set)

Old design, unchanged (O/scripts/deep_w1/score.py docstring; prereg O/notes/PREREG-DEEP-20261130.md W1):
  assemble  per start, 24 monthly leads x 10 members, leads chosen from valid_time (lead 1 = the start month of a
            1st-of-month 00Z start; atmosphere counts must be 4 x days-in-month, minus 1 at lead 1; ocean >= 5 records;
            O/scripts/s2d_hc/assemble_seasons.py + assemble_pm.py): nino34, sst6060 (60S-60N), spg (45-60N, 310-340E)
            = ocean `sst` cos-lat mean over finite cells; gmt, lmt (Tat2m conservatively to 2 degrees + E3SM landfrac2,
            skillcommon.indices_from_2deg); sia_nh (ocean_sea_ice_fraction x 1-degree cell area, 1e6 km2); t300
            (0-300 m thickness-weighted temperatureCoarsened_0..9, cos-lat over finite cells, degC).
  truth     each held-out member's own monthly E3SM indices (O/scripts/deep_w1/prep.py truth, never trained on);
            copies in eval/ref/s2d-baseline/w1/truth/truth_<m>.npz (CFS hist-v2026.10/runs/deep/w1-generalisation,
            md5 in ../MD5SUMS). truth_0101.npz verifies the in-sample (training member 0101) variant-P set.
  score     s2d_gates.obs_scores (= old s2d_extra.obs_scores: ensemble-mean anomalies about the lead-dependent start
            mean, leave-one-start-out cv) + extra_scores (= old score_seasons_p.extra_scores: fair CRPSS_cv vs the
            LOO climatological ensemble, persistence ACC_cv), separately for May and Nov starts. Window ACC_cv = mean
            over leads of the per-lead ACC, windows 1-3 / 4-9 / 13-24, start-resampling bootstrap 95 % CIs (5000,
            seed 20261130). POOLED held-out: the members' cv anomalies concatenated (each member keeps its own
            climatology), bootstrap stratified by member. MATCHED in-sample: the in-sample 0101 variant-P set
            restricted to each member's start years, concatenated the same way, paired (same resampled rows) ->
            diff = held-out - matched in-sample. Pre-registered W1 test: falsified if pooled May Nino3.4 L4-9 ACC_cv
            < in-sample - 0.10 (B4e3-S: registered 0.94) or its 95 % CI lies entirely below 0.80.

Port additions (new, not in the old scorer; the old block above runs first with the old RNG stream, so its numbers do
not depend on them):
  - REF comparison: candidate minus a reference held-out system on the SAME starts (each member's set restricted to the
    starts both systems have, both re-scored on exactly those starts, so both cv climatologies use the same starts),
    paired stratified bootstrap (5000, seed 20261130 + 1), per member and pooled. Default REF old:B4e3-S = the old
    campaign's W1 sets P<m>-B4e3-S (B4e3+Se50 = rc3's networks, no ramp, old code 0ed963e9d).
  - in-sample block for a new SYSTEM: no variant-P 0101 set of the new system exists; the old in-sample set of REF
    (P-B4e3-S) is used and labelled as such (it is the old system's in-sample skill, not SYSTEM's).
Sets: SYSTEM-oos<m> under eval/s2d/runs/ (assembled to eval/s2d/skill/SYSTEM-oos<m>/w1_indices.nc), or old:<sys> ->
eval/ref/s2d-baseline/w1/assembled/P<m>-<sys>.nc (+ in-sample P-<sys>.nc). Old W1 systems: B4e3-S, E66S06e9-J.
"""
import argparse
import datetime as dt
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import cftime
import numpy as np
import xarray as xr

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
import assemble as AS  # noqa: E402  (helpers: _edges, _overlap, _regrid, BASE_E3SM)
import s2d_gates as X  # noqa: E402  (= old scripts/s2d_cand/s2d_extra.py: _sel, _anom, _corr, _obs, obs_scores, r4)
import skillcommon as C  # noqa: E402

EVAL = C.EVAL
RUNS = f"{HERE}/runs"
SKILL = f"{HERE}/skill"
CONFIGS = f"{HERE}/configs"
RESULTS = f"{EVAL}/results"
W = f"{C.REF}/w1"  # old W1 truth, assembled sets and scores (copies from CFS)
NLEAD, NMEM = 24, 10
DPM = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
BOXES = {"nino34": lambda la, lo: (np.abs(la) <= 5)[:, None] & ((lo >= 190) & (lo <= 240))[None, :],
         "sst6060": lambda la, lo: (np.abs(la) <= 60)[:, None] & np.ones(lo.size, bool)[None, :],
         "spg": lambda la, lo: ((la >= 45) & (la <= 60))[:, None] & ((lo >= 310) & (lo <= 340))[None, :]}
VARS = ("nino34", "sst6060", "spg", "gmt", "lmt", "sia_nh", "t300")
K300 = range(10)
EMU_BOUNDS = np.array([0, 20, 30, 40, 50, 80, 110, 140, 170, 230, 410])
W300 = np.clip(np.minimum(EMU_BOUNDS[1:], 300.0) - EMU_BOUNDS[:-1], 0, None)
HELD = ("0051", "0151", "0251")
OLD_SYSTEMS = {"B4e3-S": ("B4e3+Se50", 0.94), "E66S06e9-J": ("E66s6e9+O3e4 (J)", None)}
WINS = {"1-3": (1, 3), "4-9": (4, 9), "13-24": (13, 24)}
SM = X.SM
NBOOT, SEED = 5000, 20261130
REG_REF, REG_MARGIN, REG_FLOOR = 0.94, 0.10, 0.80


# ------------------------------------------------------------------------------------------------------------ assemble
def _ym(t):
    return t.year * 12 + t.month - 1


def _lead_index(ds, ym1, comp, first_of_month, partial=False):
    vt = ds.valid_time.values[0]
    yms = np.array([_ym(t) for t in vt])
    idx = np.array([int(np.nonzero(yms == ym1 + k)[0][0]) if (yms == ym1 + k).any() else -1 for k in range(NLEAD)])
    if not partial:
        assert (idx >= 0).all(), f"{comp}: missing target months {[ym1 + k for k in range(NLEAD) if idx[k] < 0]}"
    cnt = np.where(idx >= 0, ds.counts.values[:, np.maximum(idx, 0)][0], 0)
    if comp == "atmosphere":
        need = np.array([4 * DPM[(ym1 + k) % 12] for k in range(NLEAD)])
        if first_of_month:
            need[0] -= 1
        ok = cnt == need
    else:
        ok = cnt >= 5
    if not partial:
        assert ok.all(), f"{comp} counts {cnt.tolist()} (need {'4 x days' if comp == 'atmosphere' else '>= 5'})"
    idx = np.where(ok & (idx >= 0), idx, -1)
    return idx, cnt.tolist()


def _take(da, idx):
    """da (sample, time, ...) -> (sample, NLEAD, ...) with NaN at idx < 0 (partial runs)."""
    x = da.isel(time=np.maximum(idx, 0)).values.astype(np.float64)
    x[:, idx < 0] = np.nan
    return x


def _one(args):
    run, landfrac2, partial = args
    a = xr.open_dataset(f"{run}/atmosphere/monthly_mean_predictions.nc")
    o = xr.open_dataset(f"{run}/ocean/monthly_mean_predictions.nc")
    ic = cftime.num2date(a.init_time.values[0], a.init_time.attrs.get("units"),
                         a.init_time.attrs.get("calendar", "noleap")) \
        if np.issubdtype(np.asarray(a.init_time.values).dtype, np.number) else a.init_time.values[0]
    first = ic.day == 1 and ic.hour == 0
    ym1 = _ym(ic) + (0 if first else 1)
    ia, ca = _lead_index(a, ym1, "atmosphere", first, partial)
    io, co = _lead_index(o, ym1, "ocean", first, partial)
    lat, lon = a.lat.values, a.lon.values
    Wlat = AS._overlap(AS._edges(lat), C.LAT_EDGES, sin=True)
    Wlon = AS._overlap(np.concatenate([lon - 0.5, [lon[-1] + 0.5]]), C.LON_EDGES)
    tas2 = AS._regrid(_take(a.Tat2m, ia), Wlat, Wlon)
    out = dict(C.indices_from_2deg({"tas": tas2}, landfrac2))
    sst = o.sst
    v = _take(sst, io)
    olat, olon = sst.lat.values, sst.lon.values % 360
    for name, box in BOXES.items():
        w = np.cos(np.deg2rad(olat))[:, None] * box(olat, olon)
        m = np.isfinite(v) & (w > 0)
        with np.errstate(invalid="ignore"):
            out[name] = (np.where(m, v, 0) * w).sum((-2, -1)) / (m * w).sum((-2, -1))
    cw = np.cos(np.deg2rad(olat))[:, None]
    area = 6.371e6**2 * np.deg2rad(1.0) ** 2 * cw / 1e12 * np.ones(olon.size)
    ice = _take(o.ocean_sea_ice_fraction, io)
    out["sia_nh"] = (np.nan_to_num(ice) * area * (olat > 0)[:, None]).sum((-2, -1))
    out["sia_nh"][:, io < 0] = np.nan
    num = den = 0.0
    for k in K300:
        x = _take(o[f"temperatureCoarsened_{k}"], io)
        f = np.isfinite(x)
        num = num + (np.where(f, x, 0) * cw).sum((-2, -1)) * W300[k]
        den = den + (f * cw).sum((-2, -1)) * W300[k]
    with np.errstate(invalid="ignore"):
        out["t300"] = num / den
    n = v.shape[0]
    pad = lambda x: np.concatenate([x, np.full((NMEM - n,) + x.shape[1:], np.nan)]) if n < NMEM else x  # noqa: E731
    return dict(name=os.path.basename(run), ic=str(ic), ym1=ym1, n=n, **{k: pad(out[k]) for k in VARS})


def _expected(base):
    """Starts of a set: configs of eval/s2d/configs/<set>/ (new layout) or <base>/configs (old layout)."""
    for d in (f"{CONFIGS}/{os.path.basename(base)}", f"{base}/configs"):
        names = sorted(os.path.basename(f)[:-5] for f in glob.glob(f"{d}/[0-9]*.yaml"))
        if names:
            return names
    return sorted(n for n in os.listdir(base) if n.isdigit() and len(n) == 6)


def assemble(base, out, partial=False, nproc=16):
    base = os.path.abspath(base)
    names = _expected(base)
    done = [n for n in names if os.path.exists(f"{base}/{n}/DONE") or os.path.exists(f"{base}/done/{n}")]
    if not partial:
        assert len(done) == len(names), f"not done: {sorted(set(names) - set(done))}"
    lf = xr.open_dataset(AS.BASE_E3SM).landfrac2.values.astype(np.float64)
    with ProcessPoolExecutor(nproc) as ex:
        res = list(ex.map(_one, [(f"{base}/{n}", lf, partial) for n in done]))
    ym1 = np.array([r["ym1"] for r in res])
    ds = xr.Dataset(
        {v: (("init", "lead", "member"), np.stack([r[v] for r in res]).transpose(0, 2, 1)) for v in VARS}
        | {"n_members": (("init",), np.array([r["n"] for r in res]))},
        coords={"init": [r["name"] for r in res], "init_ym": ("init", ym1), "init_year": ("init", ym1 // 12),
                "init_month": ("init", ym1 % 12 + 1), "lead": np.arange(1, NLEAD + 1), "member": np.arange(NMEM)},
        attrs=dict(source=base, created_by="eval/s2d/score_oos.py assemble (port of O/scripts/deep_w1/score.py)",
                   partial=int(len(done) < len(names) or partial), n_configs=len(names)))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    ds.to_netcdf(out + ".tmp", format="NETCDF4")
    os.replace(out + ".tmp", out)
    print(out, len(done), "/", len(names), "starts", {v: round(float(np.nanmean(ds[v])), 3) for v in VARS}, flush=True)
    return out


# ------------------------------------------------------------------------------------------------------------- scoring
OFFSET = {"sia_nh": 1000.0, "t300": 1000.0}  # s2d_gates._obs adds 273.15 to series with mean < 100: shift both sides


def truth(m):
    d = np.load(f"{W}/truth/truth_{m}.npz")
    out = {}
    for k in ("nino34", "sst6060", "spg", "sia_nh", "t300"):
        yyyymm = d["yyyymm"]
        out[k] = xr.DataArray(np.asarray(d[k], np.float64) + OFFSET.get(k, 0.0),
                              coords={"ym": (yyyymm // 100) * 12 + yyyymm % 100 - 1}, dims="ym")
    yyyymm = d["t2m_yyyymm"]
    for k in ("gmt", "lmt"):
        out[k] = xr.DataArray(np.asarray(d[k], np.float64), coords={"ym": (yyyymm // 100) * 12 + yyyymm % 100 - 1},
                              dims="ym")
    return out


# old score_seasons_p.extra_scores (crpss_cv, persistence acc_cv), verbatim
def _crps_fair(ens, y):
    out = np.full(len(y), np.nan)
    for i in range(len(y)):
        x = ens[i][np.isfinite(ens[i])]
        m = x.size
        if m < 2 or not np.isfinite(y[i]):
            continue
        out[i] = np.mean(np.abs(x - y[i])) - np.abs(x[:, None] - x[None, :]).sum() / (2 * m * (m - 1))
    return out


def extra_scores(h, ver):
    ok, ob = X._obs(ver, h)
    x = h.values[ok]
    o = ob[ok]
    fa = X._anom(x, cv=True)
    oa = X._anom(o, cv=True)
    n = x.shape[0]
    crpss = []
    for L in range(x.shape[1]):
        cf = _crps_fair(fa[:, L, :], oa[:, L])
        clim = np.array([np.delete(o[:, L], i) - np.delete(o[:, L], i).mean() for i in range(n)])
        cr = _crps_fair(clim, oa[:, L])
        crpss.append(1 - np.nanmean(cf) / np.nanmean(cr))
    p = ver.reindex(ym=h["init_ym"].values[ok] - 1).values.astype(np.float64)
    pa = p - (p.sum() - p) / (len(p) - 1)
    pacc = [X._corr(pa, oa[:, L]) for L in range(x.shape[1])]
    return {"crpss_cv": X.r4(np.array(crpss)), "persist_acc_cv": X.r4(np.array(pacc))}


def _acc_win(fa, oa, a, b):
    return float(np.nanmean([X._corr(fa[:, L], oa[:, L]) for L in range(a - 1, b)]))


def _acc_win_boot(fa, oa, a, b, IDX):
    """_acc_win for every bootstrap row set IDX (nboot, n) at once."""
    f, o = fa[:, a - 1:b][IDX], oa[:, a - 1:b][IDX]  # (nboot, n, nlead)
    fc = f - f.mean(1, keepdims=True)
    oc = o - o.mean(1, keepdims=True)
    r = (fc * oc).sum(1) / np.sqrt((fc ** 2).sum(1) * (oc ** 2).sum(1))
    return np.nanmean(r, 1)


def _boot(groups, a, b, rng, paired=None):
    """groups: list of (fa, oa) per member; stratified bootstrap of the pooled window ACC (and of pooled - paired)."""
    fa = np.concatenate([g[0] for g in groups])
    oa = np.concatenate([g[1] for g in groups])
    v0 = _acc_win(fa, oa, a, b)
    offs = np.cumsum([0] + [len(g[0]) for g in groups])
    if paired is not None:
        pf = np.concatenate([g[0] for g in paired])
        po = np.concatenate([g[1] for g in paired])
        d0 = v0 - _acc_win(pf, po, a, b)
    # the old loop drew, for i in range(NBOOT), one rng.integers(0, n_j, n_j) per member j: same draws, same order,
    # then all resamples scored at once (identical to the old per-resample loop up to float summation order)
    IDX = np.stack([np.concatenate([offs[j] + rng.integers(0, len(g[0]), len(g[0])) for j, g in enumerate(groups)])
                    for _ in range(NBOOT)])
    with np.errstate(invalid="ignore", divide="ignore"):
        bs = _acc_win_boot(fa, oa, a, b, IDX)
        if paired is not None:
            ds = bs - _acc_win_boot(pf, po, a, b, IDX)
    r = {"acc_cv": v0, "lo": float(np.nanpercentile(bs, 2.5)), "hi": float(np.nanpercentile(bs, 97.5)), "n": int(len(fa))}
    if paired is not None:
        r.update(diff=d0, diff_lo=float(np.nanpercentile(ds, 2.5)), diff_hi=float(np.nanpercentile(ds, 97.5)))
    return r


def _years(o):
    return np.array([int(str(i)[:4]) for i in o["_inits"]])


def _scores(h, ver):
    with np.errstate(invalid="ignore", divide="ignore"):
        o = X.obs_scores(h, ver)
        o.update(extra_scores(h, ver))
    return o


def _load(path):
    ds = xr.open_dataset(path)
    for k, off in OFFSET.items():
        ds[k] = ds[k] + off
    return ds


def score_system(held, ins, tr, rng, rows=None, name=""):
    """The old W1 loop for one system. held: {member: Dataset}; ins: in-sample 0101 Dataset (or None)."""
    res = {}
    for idx in VARS:
        for sm, smn in SM.items():
            key = f"{idx}|{smn}"
            res[key] = {}
            o_in = None
            if ins is not None:
                o_in = _scores(X._sel(ins[idx], sm), tr["0101"][idx])
                win_in = {w: _boot([(o_in["_fa_cv"], o_in["_oa_cv"])], a, b, rng) for w, (a, b) in WINS.items()}
                res[key]["in_sample_0101"] = {"n": o_in["n"], "acc_cv": o_in["acc_cv"], "windows": win_in,
                                              "bias": o_in["bias"], "ssr_cv": o_in["ssr_cv"]}
            groups, matched = [], []
            for m, ds in held.items():
                h = X._sel(ds[idx], sm)
                if h.sizes["init"] < 3:
                    continue
                o = _scores(h, tr[m][idx])
                r = {"n": o["n"], "inits": [str(i) for i in o["_inits"]], "acc_cv": o["acc_cv"], "bias": o["bias"],
                     "rmse_cv": o["rmse_cv"], "ssr_cv": o["ssr_cv"], "crpss_cv": o.get("crpss_cv"),
                     "persist_acc_cv": o.get("persist_acc_cv"), "partial": int(ds.attrs.get("partial", 0))}
                g = (o["_fa_cv"], o["_oa_cv"])
                if o_in is not None:
                    yrs, yin = _years(o), _years(o_in)
                    common = np.intersect1d(yrs, yin)
                    ia = np.array([np.nonzero(yrs == y)[0][0] for y in common])
                    ib = np.array([np.nonzero(yin == y)[0][0] for y in common])
                    g = (o["_fa_cv"][ia], o["_oa_cv"][ia])
                    p = (o_in["_fa_cv"][ib], o_in["_oa_cv"][ib])
                    matched.append(p)
                    r["n_paired"] = len(common)
                    r["windows"] = {w: _boot([g], a, b, rng, paired=[p]) for w, (a, b) in WINS.items()}
                else:
                    r["windows"] = {w: _boot([g], a, b, rng) for w, (a, b) in WINS.items()}
                groups.append(g)
                res[key][m] = r
                if rows is not None:
                    for L in range(NLEAD):
                        rows.append([name, idx, smn, m, L + 1, o["n"], o["bias"][L], o["acc_cv"][L], o["ssr_cv"][L],
                                     o_in["acc_cv"][L] if o_in is not None else None])
            if groups:
                pooled = {w: _boot(groups, a, b, rng, paired=matched if o_in is not None else None)
                          for w, (a, b) in WINS.items()}
                fa = np.concatenate([g[0] for g in groups])
                oa = np.concatenate([g[1] for g in groups])
                with np.errstate(invalid="ignore", divide="ignore"):
                    pooled["acc_by_lead"] = [float(X._corr(fa[:, L], oa[:, L])) for L in range(NLEAD)]
                res[key]["pooled"] = pooled
    return res


def compare_ref(held, ref, tr, rng):
    """Port addition: candidate - reference held-out system on the same starts (both re-scored on those starts)."""
    res = {}
    for idx in VARS:
        for sm, smn in SM.items():
            gc, gr, per = [], [], {}
            for m in held:
                if m not in ref:
                    continue
                common = sorted(set(held[m].init.values.tolist()) & set(ref[m].init.values.tolist()))
                hc = X._sel(held[m][idx].sel(init=common), sm)
                hr = X._sel(ref[m][idx].sel(init=common), sm)
                if hc.sizes["init"] < 3:
                    continue
                oc, orf = _scores(hc, tr[m][idx]), _scores(hr, tr[m][idx])
                assert list(oc["_inits"]) == list(orf["_inits"])
                g, p = (oc["_fa_cv"], oc["_oa_cv"]), (orf["_fa_cv"], orf["_oa_cv"])
                per[m] = {w: _boot([g], a, b, rng, paired=[p]) for w, (a, b) in WINS.items()}
                per[m]["n"] = oc["n"]
                gc.append(g)
                gr.append(p)
            if gc:
                per["pooled"] = {w: _boot(gc, a, b, rng, paired=gr) for w, (a, b) in WINS.items()}
            res[f"{idx}|{smn}"] = per
    return res


def verdict(r, ref=REG_REF, label=""):
    p = r["nino34|May"]["pooled"]["4-9"]
    fail_a, fail_b = p["acc_cv"] < ref - REG_MARGIN, p["hi"] < REG_FLOOR
    return dict(label=label, in_sample_ref=ref, pooled=p["acc_cv"], lo=p["lo"], hi=p["hi"], n=p["n"],
                threshold=ref - REG_MARGIN, falsified=bool(fail_a or fail_b),
                reason=("pooled < in-sample - 0.10; " if fail_a else "") + ("CI below 0.80" if fail_b else ""),
                members=[m for m in HELD if m in r["nino34|May"]])


def summary_lines(sysname, res):
    """Old summary.txt line format."""
    lines = []
    for k, r in res.items():
        idx, smn = k.split("|")
        if "in_sample_0101" in r:
            wi = r["in_sample_0101"]["windows"]
            line = (f"{sysname:11s} {idx:7s} {smn} in-sample 0101 n={r['in_sample_0101']['n']:2d} L4-9 "
                    f"{wi['4-9']['acc_cv']:.2f} [{wi['4-9']['lo']:.2f},{wi['4-9']['hi']:.2f}] L13-24 {wi['13-24']['acc_cv']:.2f}")
        else:
            line = f"{sysname:11s} {idx:7s} {smn}"
        for m in HELD:
            if m in r:
                w = r[m]["windows"]["4-9"]
                line += f" | {m} n={r[m]['n']:2d} L4-9 {w['acc_cv']:.2f} [{w['lo']:.2f},{w['hi']:.2f}]"
                if "diff" in w:
                    line += f" d {w['diff']:+.2f} [{w['diff_lo']:+.2f},{w['diff_hi']:+.2f}]"
        if "pooled" in r:
            p = r["pooled"]
            line += f" | POOLED n={p['4-9']['n']} L4-9 {p['4-9']['acc_cv']:.2f} [{p['4-9']['lo']:.2f},{p['4-9']['hi']:.2f}]"
            if "diff" in p["4-9"]:
                line += f" vs matched in-sample d {p['4-9']['diff']:+.2f} [{p['4-9']['diff_lo']:+.2f},{p['4-9']['diff_hi']:+.2f}]"
            line += f" L13-24 {p['13-24']['acc_cv']:.2f} [{p['13-24']['lo']:.2f},{p['13-24']['hi']:.2f}]"
            if "diff" in p["13-24"]:
                line += f" d {p['13-24']['diff']:+.2f} [{p['13-24']['diff_lo']:+.2f},{p['13-24']['diff_hi']:+.2f}]"
        lines.append(line)
    return lines


def verdict_line(v):
    return (f"PREREG W1 {v['label']}: pooled held-out May Nino3.4 L4-9 ACC_cv {v['pooled']:.3f} [{v['lo']:.3f},"
            f"{v['hi']:.3f}] (n={v['n']}, members {','.join(v['members'])}) vs in-sample {v['in_sample_ref']:.3f}"
            f" ({v['ref_source']}); threshold {v['threshold']:.3f}, CI floor 0.80 -> "
            f"{'FALSIFIED: ' + v['reason'] if v['falsified'] else 'HELD'}")


def _jsonable(o):
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


# ----------------------------------------------------------------------------------------------------- known answer
def known_answer():
    """Re-run the old W1 score() on the surviving old assembled sets and truths; compare with the old summary.txt."""
    rng = np.random.default_rng(SEED)
    tr = {m: truth(m) for m in HELD + ("0101",)}
    lines, verd, allres = [], {}, {}
    for sysname, (label, reg) in OLD_SYSTEMS.items():
        held = {m: _load(f"{W}/assembled/P{m}-{sysname}.nc") for m in HELD}
        ins = _load(f"{W}/assembled/P-{sysname}.nc")
        allres[sysname] = score_system(held, ins, tr, rng)
    # the old scorer iterated system -> idx -> start month, with one RNG: same order as above
    for sysname, (label, reg) in OLD_SYSTEMS.items():
        res = allres[sysname]
        lines += summary_lines(sysname, res)
        ref = reg if reg is not None else res["nino34|May"]["in_sample_0101"]["windows"]["4-9"]["acc_cv"]
        v = verdict(res, ref, label)
        v["ref_source"] = "registered 0.94" if reg else "own in-sample P (0101) computed here"
        verd[sysname] = v
    lines += [verdict_line(v) for v in verd.values()]
    old = open(f"{W}/scores/summary.txt").read().rstrip("\n").split("\n")
    same = sum(a == b for a, b in zip(lines, old))
    oj = json.load(open(f"{W}/scores/score.json"))["results"]
    md = 0.0
    for sysname in OLD_SYSTEMS:
        for k, r in allres[sysname].items():
            ko = f"{sysname}|{k}"
            for m in HELD + ("pooled",):
                if m in r:
                    for w in WINS:
                        for f in ("acc_cv", "lo", "hi", "diff", "diff_lo", "diff_hi"):
                            a = (r[m]["windows"][w] if m != "pooled" else r[m][w]).get(f)
                            b = (oj[ko][m]["windows"][w] if m != "pooled" else oj[ko][m][w]).get(f)
                            if a is not None and b is not None and np.isfinite(a) and np.isfinite(b):
                                md = max(md, abs(a - b))
    hdr = [f"W1 held-out S2D known answer (eval/s2d/score_oos.py --known-answer, {dt.datetime.now():%Y-%m-%d %H:%M})",
           "inputs: old assembled sets + truths copied from CFS hist-v2026.10/runs/deep/w1-generalisation "
           "(eval/ref/s2d-baseline/w1, md5 in MD5SUMS); old output: w1/scores/{summary.txt,score.json}",
           f"summary.txt lines identical: {same} / {len(old)} (port {len(lines)} lines)",
           f"max |port - old| over every window ACC_cv, CI bound and paired diff in score.json: {md:.2e}", ""]
    txt = "\n".join(hdr + [ln for ln in lines if "nino34" in ln or "PREREG" in ln]) + "\n"
    diffs = [f"OLD  {b}\nPORT {a}" for a, b in zip(lines, old) if a != b]
    if diffs:
        txt += "\nDIFFERING LINES\n" + "\n".join(diffs) + "\n"
    open(f"{RESULTS}/s2d-oos-known-answer.txt", "w").write(txt)
    print(txt)


# ------------------------------------------------------------------------------------------------------- new system
def _md(J):
    L = [f"# S2D held-out members (W1 design): {J['system']}", "",
         f"Written {J['written']} by eval/s2d/score_oos.py (port of O/scripts/deep_w1/score.py). Truth = each held-out "
         f"member's own E3SM trajectory (never trained on). Starts per member: "
         + ", ".join(f"{m} {n}" for m, n in J["n_starts"].items())
         + f". Reference system on the same starts: {J['ref']} ({J['ref_label']}).", ""]
    if J.get("caveats"):
        L += ["Caveats:"] + [f"- {c}" for c in J["caveats"]] + [""]
    v = J["prereg_style"]
    L += [f"**Old W1 criterion applied to {J['system']}:** pooled May Nino3.4 L4-9 ACC_cv {v['pooled']:.3f} "
          f"[{v['lo']:.3f}, {v['hi']:.3f}] (n={v['n']}); threshold {v['threshold']:.2f} (registered in-sample 0.94 - "
          f"0.10), CI floor 0.80 -> {'FAIL: ' + v['reason'] if v['falsified'] else 'PASS'}", ""]
    for idx in VARS:
        L += [f"## {idx}", "", "| start | set | n | ACC_cv L1-3 | L4-9 [95 % CI] | L13-24 [95 % CI] | "
              f"d vs {J['ref']} L4-9 [CI] | d L13-24 [CI] | d vs matched in-sample ({J['insample']}) L4-9 [CI] |",
              "|---|---|---|---|---|---|---|---|---|"]
        for smn in SM.values():
            k = f"{idx}|{smn}"
            r, c = J["results"].get(k, {}), J["vs_ref"].get(k, {})
            for m in HELD + ("pooled",):
                if m not in r:
                    continue
                w = r[m]["windows"] if m != "pooled" else r[m]
                n = r[m]["n"] if m != "pooled" else w["4-9"]["n"]
                f = lambda x: f"{x['acc_cv']:.3f} [{x['lo']:.2f}, {x['hi']:.2f}]"  # noqa: E731
                dd = lambda x: f"{x['diff']:+.3f} [{x['diff_lo']:+.2f}, {x['diff_hi']:+.2f}]" if x and "diff" in x else "-"  # noqa: E731
                cr = c.get(m, {})
                L.append(f"| {smn} | {m} | {n} | {w['1-3']['acc_cv']:.3f} | {f(w['4-9'])} | {f(w['13-24'])} | "
                         f"{dd(cr.get('4-9'))} | {dd(cr.get('13-24'))} | {dd(w['4-9'])} |")
        L.append("")
    L += ["Columns: ACC_cv = ensemble-mean anomaly correlation with leave-one-start-out climatology, mean over the "
          "window's leads; CIs = start-resampling bootstrap (5000; pooled: stratified by member). d vs REF = "
          f"{J['system']} - REF on identical starts (both re-scored on them), paired. d vs matched in-sample = held-out - "
          "the in-sample 0101 variant-P set on the same start years (old design; here the OLD system's in-sample set).",
          "Per-lead ACC_cv, bias, SSR_cv, CRPSS_cv and persistence ACC_cv per member: the .json."]
    return "\n".join(L) + "\n"


def score_new(system, members=HELD, ref="old:B4e3-S", nproc=16, partial=False, skip_assemble=False):
    t0 = dt.datetime.now()
    held = {}
    for m in members:
        s = f"{system}-oos{m}"
        out = f"{SKILL}/{s}/w1_indices.nc"
        if not (skip_assemble and os.path.exists(out)):
            assemble(f"{RUNS}/{s}", out, partial, nproc)
        held[m] = _load(out)
    refsys = ref[4:] if ref.startswith("old:") else ref
    if ref.startswith("old:"):
        refheld = {m: _load(f"{W}/assembled/P{m}-{refsys}.nc") for m in members}
        ins = _load(f"{W}/assembled/P-{refsys}.nc")
        insample = f"old P-{refsys}"
    else:
        refheld = {m: _load(f"{SKILL}/{ref}-oos{m}/w1_indices.nc") for m in members}
        ins, insample = _load(f"{W}/assembled/P-B4e3-S.nc"), "old P-B4e3-S"
    tr = {m: truth(m) for m in tuple(members) + ("0101",)}
    rows = []
    res = score_system(held, ins, tr, np.random.default_rng(SEED), rows, system)
    vs = compare_ref(held, refheld, tr, np.random.default_rng(SEED + 1))
    v = verdict(res, REG_REF, system)
    v["ref_source"] = "registered 0.94 (B4e3-S in-sample, old prereg)"
    names = {m: sorted(held[m].init.values.tolist()) for m in members}
    oldnames = {m: sorted(refheld[m].init.values.tolist()) for m in members}
    caveats = [
        f"{system}-oos starts per member (May + Nov): "
        + ", ".join(f"{m} {sum(n[4:] == '05' for n in names[m])} + {sum(n[4:] == '11' for n in names[m])}" for m in members)
        + " (the starts whose variant-P ICs were restored, eval/restore/old-runs/s2d/ic/oos); old W1 sets of REF: "
        + ", ".join(f"{m} {sum(n[4:] == '05' for n in oldnames[m])} + {sum(n[4:] == '11' for n in oldnames[m])}"
                    for m in members)
        + ". Scored n (table) = starts whose 24 leads are inside the member's truth record. Where the scored May starts "
        "equal the old W1 ones, May numbers are start-for-start comparable with the old W1 table; Nov rests on a small "
        "subset (absolute Nov ACC_cv not comparable with the old table, CIs wide). 'd vs REF' always uses identical starts.",
        f"REF {ref} = {OLD_SYSTEMS.get(refsys, (refsys,))[0]} run in the old campaign (code 0ed963e9d, no ramp); "
        f"{system} runs with this campaign's inference settings (eval/common.py).",
        f"matched in-sample = {insample} (the old system's in-sample variant-P set on 0101); no 0101 variant-P set of "
        f"{system} exists.",
        "Old W1 headline (variant P, B4e3-S, 71/66/58 starts): pooled May Nino3.4 L4-9 0.853 [0.795, 0.896]; per member "
        "0.81 / 0.87 / 0.88; in-sample 0.94 (eval/results/s2d-oos-known-answer.txt).",
    ]
    J = {"system": system, "written": t0.strftime("%Y-%m-%d %H:%M"), "members": list(members), "ref": ref,
         "ref_label": OLD_SYSTEMS.get(refsys, (refsys,))[0] + (" (old campaign W1 set)" if ref.startswith("old:") else ""),
         "insample": insample, "n_starts": {m: len(names[m]) for m in members}, "starts": names,
         "partial": partial, "results": res, "vs_ref": vs, "prereg_style": v, "caveats": caveats,
         "files": {m: f"{SKILL}/{system}-oos{m}/w1_indices.nc" for m in members}}
    J["elapsed_s"] = round((dt.datetime.now() - t0).total_seconds())
    os.makedirs(RESULTS, exist_ok=True)
    out = f"{RESULTS}/s2d-{system}-oos" + ("" if tuple(members) == HELD else "".join(members))
    for r in res.values():
        for m in HELD:
            if m in r:
                r[m].pop("inits", None)
    with open(out + ".json.tmp", "w") as f:
        json.dump(J, f, indent=1, default=_jsonable)
    os.replace(out + ".json.tmp", out + ".json")
    with open(f"{SKILL}/{system}-oos-score_leads.tsv", "w") as f:
        f.write("system\tindex\tstart_month\tmember\tlead\tn_starts\tbias\tacc_cv\tssr_cv\tacc_cv_in_sample_0101_old\n")
        for r in rows:
            f.write("\t".join(str(round(x, 4)) if isinstance(x, float) else str(x) for x in r) + "\n")
    txt = _md(J)
    open(out + ".md", "w").write(txt)
    print("\n".join(summary_lines(system, res)))
    print(verdict_line(v))
    return J


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "assemble":
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd")
        ap.add_argument("base")
        ap.add_argument("--out", required=True)
        ap.add_argument("--partial", action="store_true")
        ap.add_argument("--nproc", type=int, default=16)
        a = ap.parse_args()
        return assemble(a.base, a.out, a.partial, a.nproc)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("system", nargs="?")
    ap.add_argument("--members", default=",".join(HELD))
    ap.add_argument("--ref", default="old:B4e3-S")
    ap.add_argument("--nproc", type=int, default=16)
    ap.add_argument("--partial", action="store_true")
    ap.add_argument("--skip-assemble", action="store_true", help="reuse eval/s2d/skill/SYSTEM-oos<m>/w1_indices.nc")
    ap.add_argument("--known-answer", action="store_true")
    a = ap.parse_args()
    if a.known_answer:
        return known_answer()
    if not a.system:
        ap.error("SYSTEM required")
    system = a.system[:-4] if a.system.endswith("-oos") else a.system
    score_new(system, tuple(a.members.split(",")), a.ref, a.nproc, a.partial, a.skip_assemble)


if __name__ == "__main__":
    main()
