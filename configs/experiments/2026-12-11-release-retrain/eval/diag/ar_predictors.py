#!/usr/bin/env python3
"""Atmospheric rivers (ARs) and their predictors, EXPLORATORY. Plan, written first: notes/AR-PREDICTORS.md.
  python -I eval/diag/ar_predictors.py prep     # masks and RMM for rc3's free runs with the ice limiter (CPU node)
  python -I eval/diag/ar_predictors.py redetect # hindcast masks with the thresholds of the free runs
  python -I eval/diag/ar_predictors.py score    # parts A-D -> eval/results/ar-predictors.{json,md}, eval/ref/s2s/ar_maps.npz
"""
import json
import os
import shutil
import sys
from multiprocessing import Pool

import netCDF4 as nc
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [HERE, f"{HERE}/s2d"]
import s2s_lib as L  # noqa: E402
import suite_s2s_ar as A  # noqa: E402
from suite_s2s import W9  # noqa: E402

WORK, TMP, REF = f"{W9}/work", "/dev/shm/ar-ivt", f"{HERE}/ref/s2s"
RC = [f"rc3_m{i}" for i in (1, 2, 3, 4)]
E3 = ["tape_0101", "tape_0201", "tape_0301"]
NH, SH = (11, 12, 1, 2, 3), (5, 6, 7, 8, 9)
SEAS = {"US_West_Coast": NH, "Western_Europe": NH, "East_Asia": NH, "Chile": SH, "NZ_S_Australia": SH}
CUM = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
NB = 1000


def run(n):
    return f"{HERE}/runs/suite-mjofree-rc3-{n[4:]}"


def dayno(ymd):
    return ymd[:, 0] * 365 + CUM[ymd[:, 1] - 1] + ymd[:, 2] - 1


# ------------------------------------------------------------------------------------------------ prep
def ivt_chunk(a):
    n, i0, i1 = a
    f = f"{run(n)}/atmosphere/daily.nc"
    with nc.Dataset(f.replace("daily.nc", "restart.nc")) as d:
        ak, bk = np.asarray(d["ak"][:], float), np.asarray(d["bk"][:], float)
    with nc.Dataset(f) as d:
        ps = np.asarray(d["PS"][0, i0:i1], np.float32)
        u, v = np.zeros_like(ps), np.zeros_like(ps)
        for k in range(8):
            dp = ((ak[k + 1] - ak[k]) + (bk[k + 1] - bk[k]) * ps).astype(np.float32)
            q = np.asarray(d[f"STW_{k}"][0, i0:i1], np.float32) * dp / np.float32(L.G)
            u += q * np.asarray(d[f"U_{k}"][0, i0:i1], np.float32)
            v += q * np.asarray(d[f"V_{k}"][0, i0:i1], np.float32)
        ymd = A.ymd_noleap(np.asarray(d["valid_time"][0, i0:i1], float) / 86400e6)
    if not (np.isfinite(u).all() and np.isfinite(v).all()):
        raise ValueError(f"{n} {i0}: non-finite transport")
    for k, x in (("u", u), ("v", v), ("ymd", ymd)):
        np.save(f"{TMP}/{n}-{i0:05d}-{k}.npy", x)


def thr_rows(a):
    files, j0, j1 = a
    x, mon = [], []
    for f in files:
        u, v = (np.load(f"{f}-{k}.npy", mmap_mode="r")[:, j0:j1] for k in ("u", "v"))
        ymd = np.load(f"{f}-ymd.npy")
        k = ymd[:, 0] <= 2009
        x.append(np.hypot(u, v)[k])
        mon.append(ymd[k, 1])
    return j0, L.ivt_thresholds(np.concatenate(x), np.concatenate(mon))


def det(a):
    f, thr, lat, lon = a
    u, v, ymd = (np.load(f"{f}-{k}.npy") for k in ("u", "v", "ymd"))
    out = {"gw": [], "f250": []}
    ivs = np.zeros(2)
    w = np.cos(np.deg2rad(lat))[:, None] * ((np.abs(lat) >= 20) & (np.abs(lat) <= 60))[:, None] * np.ones(360)
    for t in range(len(u)):
        m = L.detect_ars(u[t], v[t], thr[ymd[t, 1] - 1], lat, lon)[0]
        out["gw"].append(np.packbits(m.ravel()))
        out["f250"].append(np.packbits(L.detect_ars(u[t], v[t], None, lat, lon, fixed=250.0)[0].ravel()))
        if ymd[t, 0] <= 2009:
            ivs += (np.hypot(u[t], v[t]) * m * w).sum(), (m * w).sum()
    return {**{k: np.array(x) for k, x in out.items()}, "ymd": ymd, "ivs": ivs}


def rmm(n):
    import suite_mjo as J
    D = J.reduce_file(f"{run(n)}/atmosphere/daily.nc")
    with np.load(f"{J.W9}/rmm_eofs.npz", allow_pickle=False) as z:
        E = {k: z[k] for k in z.files}
    r = L.rmm_project(J.W.continuous_rmm_fields(D)[0], E)
    m = J.W.years_mask(D["ymd"], 1990, 2009)
    return n, np.asarray(r), D["ymd"], J.W.rmm_var_novapr(r[m, 0], r[m, 1], D["ymd"][m])


def prep():
    os.makedirs(TMP, exist_ok=True)
    with nc.Dataset(f"{run(RC[0])}/atmosphere/daily.nc") as d:
        lat, lon = np.asarray(d["lat"][:], float), np.asarray(d["lon"][:], float)
    jobs = []
    for n in RC:
        with nc.Dataset(f"{run(n)}/atmosphere/daily.nc") as d:
            t = d.dimensions["time"].size
        jobs += [(n, i, min(i + 122, t)) for i in range(0, t, 122)]
    files = [f"{TMP}/{n}-{i:05d}" for n, i, _ in jobs]
    try:
        with Pool(64) as p, Pool(4) as q:
            rm = q.map_async(rmm, RC, chunksize=1)
            p.map(ivt_chunk, jobs, chunksize=1)
            print("transport written", flush=True)
            thr = np.empty((12, 180, 360), np.float32)
            for j0, x in p.imap_unordered(thr_rows, [(files, j, j + 5) for j in range(0, 180, 5)]):
                thr[:, j0:j0 + 5] = x
            np.savez(f"{REF}/thr_rc3_daily.npz", thr=thr)
            parts = p.map(det, [(f, thr, lat, lon) for f in files], chunksize=1)
            print("detected", flush=True)
            rm = {r[0]: r[1:] for r in rm.get()}
    finally:
        shutil.rmtree(TMP)
    with open(f"{HERE}/results/suite-mjo.json") as fh:
        st = json.load(fh)["rc3"]
    for n in RC:
        if abs(rm[n][2] - st[n[4:]]["rmm_var_novapr"]) > 1e-6:
            raise SystemExit(f"known answer FAILED: {n} RMM variance {rm[n][2]}")
        ps = [x for x, j in zip(parts, jobs) if j[0] == n]
        ymd = np.concatenate([x["ymd"] for x in ps])
        assert (np.diff(dayno(ymd)) == 1).all()
        np.savez(f"{REF}/ar_free_{n}.npz", ymd=ymd, gw=np.concatenate([x["gw"] for x in ps]), f250=np.concatenate([x["f250"] for x in ps]),
                 ivs=sum(x["ivs"] for x in ps), rmm=rm[n][0], rmm_ymd=rm[n][1])
    print("known answer, RMM variance of the four runs: PASS", flush=True)


def redetect():
    """hindcast masks with the same thresholds as the free runs (daily means); suite_s2s_ar.py used thresholds from 6-hourly transport"""
    files = [f"{HERE}/runs/suite-s2sb-rc3-{y}{m}/atmosphere/daily.nc" for y in range(1980, 2019) for m in ("05", "11")]
    thr = np.load(f"{REF}/thr_rc3_daily.npz")["thr"]
    with Pool(39) as p:
        old = p.map_async(A.forecast, [(f, np.load(f"{WORK}/thr_fr_pooled.npz")["thr"]) for f in files], chunksize=1)
        fc = p.map(A.forecast, [(f, thr) for f in files], chunksize=1)
        old = old.get()
    with np.load(f"{REF}/rc3_ar.npz") as z:
        assert z["starts"].tolist() == [f.split("/")[-3][-6:] for f in files] and z["nmem"].tolist() == [len(q[0]) for q in fc]
        assert (z["ymd"] == np.array([q[1] for q in fc])).all()
        # 12-19: 77 of 78 repeats are identical; 2005-05 drifts from rounding (equal at first, then chaotic growth), which is allowed for one run
        ndiff = 0
        for i, q in enumerate(old):
            d = np.unpackbits(z["gw"][i, :len(q[0])] ^ q[0], axis=-1).sum((0, 2))
            n = np.unpackbits(q[0], axis=-1).sum((0, 2))
            if d.any():
                ndiff += 1
                print(f"{files[i].split('/')[-3]}: differing AR cells / AR cells, days 1-5 {d[:5].sum() / n[:5].sum():.5f}, 1-10 {d[:10].sum() / n[:10].sum():.5f}, 46-60 {d[45:].sum() / n[45:].sum():.3f}", flush=True)
                if d[:5].any() or d[:10].sum() > 2e-3 * n[:10].sum():
                    raise SystemExit("known answer FAILED: a repeated hindcast differs from the start")
        print(f"known answer, repeated runs with the old thresholds: {len(files) - ndiff} of {len(files)} identical to the stored masks", flush=True)
        if ndiff > 1:
            raise SystemExit("known answer FAILED: more than one repeated hindcast differs")
    gw = np.array([np.concatenate([q[0], np.zeros((10 - len(q[0]), *q[0].shape[1:]), np.uint8)]) for q in fc])
    np.savez_compressed(f"{REF}/rc3_ar_daily.npz", starts=[f.split("/")[-3][-6:] for f in files], gw=gw, nmem=[len(q[0]) for q in fc],
                        ymd=np.array([q[1] for q in fc]), area=np.mean([q[2] for q in fc], 0))
    print("hindcast masks written", flush=True)


# ------------------------------------------------------------------------------------------------ inputs for scoring
def trail5(ym, x):
    """anomaly from the calendar-month mean of 1990-2009, then the 5-month mean ending with that month"""
    x = x.copy()
    for m in range(12):
        k = ym % 12 == m
        x[k] -= np.nanmean(x[k & (ym >= 1990 * 12) & (ym < 2010 * 12)])
    y = np.full(len(x), np.nan)
    y[4:] = np.mean([x[4 - i:len(x) - i] for i in range(5)], 0)
    return dict(zip(ym.tolist(), y.tolist()))


def nino_tape(mem):
    tag = f"v3.LR.historical_{mem}.aigo" + ("" if mem == "0101" else "_cpl")
    ym = np.arange(1989 * 12 + 7, 2010 * 12)
    v = []
    for q in ym:
        with nc.Dataset(f"/pscratch/sd/m/mahf708/e3sm-members/{tag}/run/{tag}.eam.h0.{q // 12}-{q % 12 + 1:02d}.nc") as d:
            la, lo = np.asarray(d["lat"][:], float), np.asarray(d["lon"][:], float)
            w = (np.cos(np.deg2rad(la)) * (np.abs(la) <= 5))[:, None] * ((lo >= 190) & (lo <= 240))[None]
            v.append((np.asarray(d["TS"][0], float) * w).sum() / w.sum())
    return trail5(ym, np.array(v))


def nino(n):
    if n == "obs":
        import lib_w4
        s = lib_w4.obs_series("nino34_ersst")
        s = s[(s.index >= 1978 * 12) & (s.index < 2020 * 12)]
        return trail5(s.index.values, s.values)
    if n in E3:
        return nino_tape(n[5:])
    with nc.Dataset(f"{run(n)}/ocean/enso_index_diagnostics.nc") as d:
        x = np.ma.filled(d["sst"][:].astype(float), np.nan)
    return {1990 * 12 + i: v for i, v in enumerate(x[1, 0].tolist())}


def load(a):
    """regional daily landfall fraction, RMM and dates; masks stay packed"""
    n, reg = a
    with np.load(f"{REF}/ar_free_{n}.npz" if n in RC else f"{WORK}/ar_{n}.npz") as z:
        D = {"ymd": z["ymd"], "gw": z["gw"], "f250": z["f250"]}
        if n in RC:
            D.update(ivs=z["ivs"], rmm=z["rmm"], rmm_ymd=z["rmm_ymd"])
    if n not in RC:
        with np.load(f"{WORK}/rmm_{n}.npz") as z:
            D.update(rmm=z["rmm"], rmm_ymd=z["ymd"])
    D["day"] = dayno(D["ymd"])
    assert (np.diff(D["day"]) == 1).all()
    r = np.full((len(D["day"]), 2), np.nan)
    j = dayno(D["rmm_ymd"]) - D["day"][0]
    k = (j >= 0) & (j < len(r))
    r[j[k]] = D["rmm"][k]
    D["rmm"] = r
    for v in ("gw", "f250"):
        M = np.concatenate([A.unpack(D[v][i:i + 1000])[:, reg["any"]] for i in range(0, len(r), 1000)])
        D[f"land_{v}"] = {k: M[:, reg["cols"][k]].mean(1) for k in SEAS}
    D["nino"] = nino(n)
    return n, D


# ------------------------------------------------------------------------------------------------ B: regressions
MODELS = {"persistence": (0,), "MJO": (1, 2), "ENSO": (3,), "all": (0, 1, 2, 3)}


def table(D, k, starts):
    """starts: indices of the first day of week 1. -> X (n, 4), Y (n, 6), day of year"""
    c = np.concatenate([[0], np.cumsum(D["land_gw"][k])])
    i = np.asarray(starts)
    Y = np.stack([(c[i + 7 * w + 7] - c[i + 7 * w]) / 7 for w in range(6)], 1)
    ym = D["ymd"][i, 0] * 12 + D["ymd"][i, 1] - 2  # previous calendar month
    X = np.column_stack([(c[i] - c[i - 7]) / 7, D["rmm"][i - 1], [D["nino"].get(int(q), np.nan) for q in ym]])
    return X, Y, D["day"][i] % 365


def base(doy, nh=2):
    t = 2 * np.pi * doy / 365
    return np.column_stack([np.ones(len(t))] + [f(h * t) for h in range(1, nh + 1) for f in (np.sin, np.cos)])


def cv(X, Y, B, g):
    """squared errors by season: base model, with predictors"""
    S = np.unique(g)
    e0, e1 = np.zeros((len(S), Y.shape[1])), np.zeros((len(S), Y.shape[1]))
    F = np.column_stack([B, X])
    for s, q in enumerate(S):
        te, tr = g == q, g != q
        e0[s] = ((Y[te] - B[te] @ np.linalg.lstsq(B[tr], Y[tr], rcond=None)[0]) ** 2).sum(0)
        e1[s] = ((Y[te] - F[te] @ np.linalg.lstsq(F[tr], Y[tr], rcond=None)[0]) ** 2).sum(0)
    return e0, e1


def partB(a):
    n, D = a
    out = {}
    for k, sea in SEAS.items():
        y0 = 1990 if sea == NH else 1991
        st, g = [], []
        for y in range(y0, y0 + 19):
            s = y * 365 + CUM[sea[0] - 1] - D["day"][0]
            z = np.arange(s, s + sum(CUM[m] - CUM[m - 1] for m in sea) - 42 + 1, 5)
            st += z.tolist()
            g += [y] * len(z)
        X, Y, doy = table(D, k, st)
        if not np.isfinite(X).all():
            raise ValueError(f"{n} {k}: missing predictor")
        g, B = np.array(g), base(doy)
        out[k] = {m: cv(X[:, c], Y, B, g) for m, c in MODELS.items()}
        Z = X[:, 1:] / X[:, 1:].std(0)
        out[k]["beta"] = np.linalg.lstsq(np.column_stack([B, Z]), Y, rcond=None)[0][B.shape[1]:] / Y.mean(0)  # relative, per SD of the predictor
        out[k]["sd"] = (Y - B @ np.linalg.lstsq(B, Y, rcond=None)[0]).std(0)
    return n, out


def skill(e, idx=slice(None)):
    return 1 - e[1][idx].sum(0) / e[0][idx].sum(0)


# ------------------------------------------------------------------------------------------------ C: maps
def wc(a, b, w):
    a, b = a - np.average(a, weights=w), b - np.average(b, weights=w)
    return float((w * a * b).sum() / np.sqrt((w * a * a).sum() * (w * b * b).sum()))


def maps(a):
    n, gw, ymd, rm, ni = a
    sel = np.where((ymd[:, 0] >= 1990) & (ymd[:, 0] <= 2009))[0]
    cum = np.concatenate([np.zeros((1, 64800), np.int32), np.cumsum(A.unpack(gw[sel]), 0, dtype=np.int32)])
    out = {"freq": cum[-1] / len(sel)}
    for nm, sea in (("NDJFM", NH), ("MJJAS", SH)):
        F, x = [], []
        y0 = 1990 if sea == NH else 1991
        for y in range(y0, y0 + 19):
            s = y * 365 + CUM[sea[0] - 1] - dayno(ymd[sel[:1]])[0]
            e = s + sum(CUM[m] - CUM[m - 1] for m in sea)
            F.append((cum[e] - cum[s]) / (e - s))
            x.append(np.mean([ni[y * 12 + sea[0] - 1 + i] for i in range(5)]))
        F, x = np.array(F), np.array(x) - np.mean(x)
        out[f"enso_{nm}"] = (x[:, None] * F).sum(0) / (x ** 2).sum()  # per K
        out[f"nino_sd_{nm}"] = x.std(ddof=1)
    rm = rm[sel]
    amp, ang = np.hypot(*rm.T), np.rad2deg(np.arctan2(rm[:, 1], rm[:, 0]))
    ph = np.where(np.isfinite(ang), np.floor((np.nan_to_num(ang) + 180) / 45).astype(int) % 8 + 1, 0)
    nd = np.isin(ymd[sel, 1], NH)
    cl = (cum[1:] - cum[:-1])[nd].mean(0)
    for nm, q in (("2-3", (2, 3)), ("6-7", (6, 7))):
        b = np.where(nd & (amp >= 1) & np.isin(ph, q))[0]
        out[f"mjo{nm}_lag0"] = (cum[b + 1] - cum[b]).mean(0) - cl
        h = b[b + 15 <= len(sel)]
        out[f"mjo{nm}_lag7-14"] = (cum[h + 15] - cum[h + 7]).mean(0) / 8 - cl
        # December's version, for the known answer only: days past the end of the record were set to its last day
        out[f"clip{nm}_lag7-14"] = np.mean([(cum[j + 1] - cum[j]).mean(0) for j in (np.minimum(b + i, len(sel) - 1) for i in range(7, 15))], 0) - cl
        out[f"mjo{nm}_days"] = len(b)
    return n, out


# ------------------------------------------------------------------------------------------------ D: hindcasts
def corr(a, b):
    a, b = a - a.mean(0), b - b.mean(0)
    return (a * b).sum(0) / np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0))


def partD(O, reg):
    with np.load(f"{REF}/rc3_ar_daily.npz") as z:
        H = {k: z[k] for k in z.files}
    rng = np.random.default_rng(20261219)
    yrs = np.array([int(s[:4]) for s in H["starts"]])
    mon = np.array([s[4:] for s in H["starts"]])
    boot = rng.integers(0, 39, (NB, 39))
    res, acc = {}, {}
    for k, sea in SEAS.items():
        mm = "11" if sea == NH else "05"
        s = np.where(mon == mm)[0]
        assert (yrs[s] == np.arange(1980, 2019)).all()
        cells = reg["any"][reg["cols"][k]]
        i0 = np.array([dayno(H["ymd"][j, :1])[0] for j in s]) - O["day"][0]
        ob = np.array([A.unpack(O["gw"][i:i + 42])[:, cells] for i in i0])
        fc = [A.unpack(H["gw"][j, :H["nmem"][j], :42])[:, :, cells] for j in s]
        wk = [slice(7 * w, 7 * w + 7) for w in range(6)] + [slice(14, 28)]
        Fm = np.array([[f[:, w].mean() for w in wk] for f in fc])
        Om = np.array([[o[w].mean() for w in wk] for o in ob])
        # benchmark: starts within 30 days of the hindcast date in every year of ERA5, the target season left out
        st, g = [], []
        for y in range(1979, 2020):
            c = y * 365 + CUM[int(mm) - 1] - O["day"][0]
            z = np.arange(c - 30, c + 31, 3)
            z = z[(z >= 37) & (z + 42 <= len(O["day"]))]
            st += z.tolist()
            g += [y] * len(z)
        X, Y, doy = table(O, k, st)
        Xh, Yh, dh = table(O, k, i0)
        assert np.allclose(Yh, Om[:, :6]) and np.isfinite(X).all() and np.isfinite(Xh).all()
        Y, g, B = np.column_stack([Y, Y[:, 2:4].mean(1)]), np.array(g), base(doy, 1)
        P = {m: np.zeros((39, 7)) for m in MODELS}
        for t, y in enumerate(range(1980, 2019)):
            for m, c in MODELS.items():
                b = np.linalg.lstsq(np.column_stack([B, X[:, c]])[g != y], Y[g != y], rcond=None)[0]
                P[m][t] = (Xh[t, c] - Xh[:, c].mean(0)) @ b[B.shape[1]:]
        Q = {"rc3": Fm, **P}
        r = {q: corr(v, Om) for q, v in Q.items()}
        bs = {q: np.array([corr(v[i], Om[i]) for i in boot]) for q, v in Q.items()}
        # Brier scores of 'any AR day in the week', cell by cell; fair = minus p(1-p)/(M-1)
        oc = np.array([[o[w].any(0) for w in wk[:6]] for o in ob], float)
        pr = np.array([[f[:, w].any(1).mean(0) for w in wk[:6]] for f in fc])
        M = H["nmem"][s][:, None, None]
        cl = (oc.sum(0) - oc) / 38
        bf, pen = ((pr - oc) ** 2).mean(2), (pr * (1 - pr) / (M - 1)).mean(2)
        b0 = ((cl - oc) ** 2).mean(2)
        bc = b0 - (cl * (1 - cl) / 37).mean(2)
        fb = np.array([1 - (bf - pen)[i].sum(0) / bc[i].sum(0) for i in boot])
        res[k] = {"corr": {q: v.tolist() for q, v in r.items()}, "corr_ci90": {q: np.nanpercentile(v, [5, 95], 0).tolist() for q, v in bs.items()},
                  "bss_raw": (1 - bf.sum(0) / b0.sum(0)).tolist(), "bss_fair": (1 - (bf - pen).sum(0) / bc.sum(0)).tolist(),
                  "bss_fair_ci90": np.percentile(fb, [5, 95], 0).tolist()}
        acc[k] = {**bs, "fair": fb}
    K = list(SEAS)
    mean = {"corr": {q: np.mean([res[k]["corr"][q] for k in K], 0).tolist() for q in res[K[0]]["corr"]}}
    mean["corr_ci90"] = {q: np.nanpercentile(np.mean([acc[k][q] for k in K], 0), [5, 95], 0).tolist() for q in mean["corr"]}
    mean["rc3_minus"] = {}
    for q in MODELS:
        d = np.mean([acc[k]["rc3"] - acc[k][q] for k in K], 0)
        mean["rc3_minus"][q] = {"diff": (np.array(mean["corr"]["rc3"]) - mean["corr"][q]).tolist(), "ci90": np.nanpercentile(d, [5, 95], 0).tolist()}
    for q in ("bss_fair", "bss_raw"):
        mean[q] = np.mean([res[k][q] for k in K], 0).tolist()
    mean["bss_fair_ci90"] = np.percentile(np.mean([acc[k]["fair"] for k in K], 0), [5, 95], 0).tolist()
    area = {"rc3": H["area"].tolist()}
    la = np.repeat(np.arange(-89.5, 90), 360)
    w = np.cos(np.deg2rad(la)) * (np.abs(la) >= 20) * (np.abs(la) <= 60)
    area["ERA5"] = np.mean([[A.unpack(O["gw"][dayno(y[:1])[0] - O["day"][0] + t]) @ w / w.sum() for t in range(60)] for y in H["ymd"]], 0).tolist()
    return {"regions": res, "mean": mean, "area_by_lead": area}


# ------------------------------------------------------------------------------------------------ score
def score():
    with nc.Dataset(f"{run(RC[0])}/atmosphere/daily.nc") as d:
        lat, lon = np.asarray(d["lat"][:], float), np.asarray(d["lon"][:], float)
    rm = A.region_masks(lat, lon)
    any_ = np.where(np.any(list(rm.values()), 0).ravel())[0]
    reg = {"any": any_, "cols": {k: np.isin(any_, np.where(m.ravel())[0]) for k, m in rm.items()}}
    names = ["obs"] + E3 + RC
    with open(f"{WORK}/ar.json") as fh:
        old = json.load(fh)
    with Pool(8) as p:
        D = dict(p.map(load, [(n, reg) for n in names], chunksize=1))
        with nc.Dataset(f"{run(RC[0])}/ocean/enso_index_diagnostics.nc") as d:
            t = np.ma.filled(d["sst"][0, 0].astype(float), np.nan)[:240]
        x = np.array([D["tape_0101"]["nino"].get(1990 * 12 + i, np.nan) for i in range(240)])
        k = np.isfinite(t) & np.isfinite(x)
        c = float(np.corrcoef(t[k], x[k])[0, 1]), float(x[k].std() / t[k].std())
        print(f"known answer, Nino3.4 of 0101 here against the index in the run's diagnostics: r {c[0]:.4f}, SD ratio {c[1]:.3f}", flush=True)
        if c[0] < 0.995 or abs(c[1] - 1) > 0.05:
            raise SystemExit("known answer FAILED: Nino3.4")
        out = {"A": {}, "nino_check": c}
        for n in names:
            y = D[n]["ymd"]
            s = (y[:, 0] >= 1990) & (y[:, 0] <= 2009)
            out["A"][n] = {v: {q: float(D[n][f"land_{v}"][q][s & np.isin(y[:, 1], A.REGIONS[q][4])].mean()) for q in SEAS} for v in ("gw", "f250")}
            for q in SEAS if n not in RC else ():
                e = old["clim"]["gw"]["regions"][q]
                e = e["era5"] if n == "obs" else e["e3sm"][E3.index(n)]
                if abs(out["A"][n]["gw"][q] - e) > 1e-6:
                    raise SystemExit(f"known answer FAILED: landfall {n} {q}")
        print("known answer, stored landfall frequencies of ERA5 and E3SMv3: PASS", flush=True)
        mp = p.map_async(maps, [(n, D[n]["gw"], D[n]["ymd"], D[n]["rmm"], D[n]["nino"]) for n in names], chunksize=1)
        pb = dict(p.map(partB, [(n, {k: v for k, v in D[n].items() if k not in ("gw", "f250")}) for n in names], chunksize=1))
        mp = dict(mp.get())
    # A and C
    W = (np.cos(np.deg2rad(lat))[:, None] * np.ones(360)).ravel()
    la, lo = np.repeat(lat, 360), np.tile(lon, 180)
    nhx, shx = (la >= 20) & (la <= 60), (la <= -20) & (la >= -60)
    sector = nhx & (lo >= 160) & (lo <= 250)
    grp = {"rc3": RC, "E3SMv3": E3, "ERA5": ["obs"]}
    mean = {g: {k: np.mean([mp[n][k] for n in v], 0) for k in mp["obs"]} for g, v in grp.items()}
    dom = {"freq": np.abs(la) >= 10, "enso_NDJFM": nhx, "enso_MJJAS": shx, **{f"mjo{q}_{g}": sector for q in ("2-3", "6-7") for g in ("lag0", "lag7-14")}}
    C = {}
    for k, dm in dom.items():
        w = W * dm
        two = {z: np.mean([mp[q][k] for q in E3 if q != z], 0) for z in E3}
        rms = {n: float(np.sqrt(np.average(mp[n][k] ** 2, weights=w))) for n in names}
        C[k] = {"r_rc3_e3sm": wc(mean["rc3"][k], mean["E3SMv3"][k], w), "r_rc3_era5": wc(mean["rc3"][k], mean["ERA5"][k], w),
                "r_e3sm_era5": wc(mean["E3SMv3"][k], mean["ERA5"][k], w),
                "r_e3sm_member_vs_others": [wc(mp[n][k], two[n], w) for n in E3],
                "r_rc3_member_vs_e3sm_pairs": [wc(mp[n][k], two[z], w) for n in RC for z in E3],
                "rms": {g: float(np.sqrt(np.average(mean[g][k] ** 2, weights=w))) for g in grp},
                "rms_member": {g: [rms[n] for n in v] for g, v in grp.items()}}
    for q, o in (("2-3", "phase2-3"), ("6-7", "phase6-7")):
        for g in ("lag0", "lag7-14"):
            e, h = old["ar_mjo"][f"{o}_{g}"]["pattern_r_e3sm_vs_era5"], C[f"mjo{q}_{g}"]["r_e3sm_era5"]
            if g == "lag7-14":
                k, h1 = f"clip{q}_{g}", h
                h = wc(mean["E3SMv3"][k], mean["ERA5"][k], W * sector)
                print(f"phases {q}, lag 7-14: without the repeated last day {h1:.4f}", flush=True)
            print(f"known answer, MJO composite E3SMv3 against ERA5, phases {q} {g}: {h:.4f}, stored {e:.4f}", flush=True)
            if abs(h - e) > 0.01:
                raise SystemExit("known answer FAILED: MJO composites")
    out["C"] = C
    out["nino_sd"] = {g: {s: [float(mp[n][f"nino_sd_{s}"]) for n in v] for s in ("NDJFM", "MJJAS")} for g, v in grp.items()}
    out["area_2060"] = {g: [float(np.average(mp[n]["freq"], weights=W * (nhx | shx))) for n in v] for g, v in grp.items()}
    out["area_global"] = {g: [float(np.average(mp[n]["freq"], weights=W)) for n in v] for g, v in grp.items()}
    out["ivt_in_ar"] = {"rc3": [float(D[n]["ivs"][0] / D[n]["ivs"][1]) for n in RC], "E3SMv3": old["clim"]["gw"]["ivt_in_ar_e3sm"]}
    # B. Seasons are drawn separately for every run and shared between regions
    rng = np.random.default_rng(20261219)
    boot = {n: rng.integers(0, 19, (NB, 19)) for n in names}
    B = {}
    for g, v in grp.items():
        B[g] = {}
        for m in MODELS:
            one = {k: np.mean([skill(pb[n][k][m]) for n in v], 0) for k in SEAS}
            bs = {k: np.mean([[skill(pb[n][k][m], i) for i in boot[n]] for n in v], 0) for k in SEAS}
            B[g][m] = {"regions": {k: {"skill": one[k].tolist(), "ci90": np.percentile(bs[k], [5, 95], 0).tolist(),
                                       "runs": [skill(pb[n][k][m]).tolist() for n in v]} for k in SEAS},
                       "mean": np.mean(list(one.values()), 0).tolist(), "ci90": np.percentile(np.mean(list(bs.values()), 0), [5, 95], 0).tolist()}
        B[g]["beta"] = {k: {"mean": np.mean([pb[n][k]["beta"] for n in v], 0).tolist(), "runs": [pb[n][k]["beta"].tolist() for n in v]} for k in SEAS}
        B[g]["sd"] = {k: np.mean([pb[n][k]["sd"] for n in v], 0).tolist() for k in SEAS}
    out["B"] = B
    out["D"] = partD(D["obs"], reg)
    out["D"]["stored_E3SM_bss"] = {k: old["ar_skill"]["E3SM"][k]["bss_week1_6"] for k in list(SEAS) + ["all_regions"]}
    with open(f"{HERE}/results/ar-predictors.json", "w") as fh:
        json.dump(out, fh, indent=1)
    np.savez_compressed(f"{REF}/ar_maps.npz", lat=lat, lon=lon, **{f"{g}__{k}": np.asarray(x, np.float32) for g in mean for k, x in mean[g].items() if not k.startswith("clip")})
    report(out)


def report(o):
    def f(x):
        return " / ".join(f"{v:+.2f}" for v in x)

    G = ("rc3", "E3SMv3", "ERA5")
    T = ["# Atmospheric rivers and their predictors (exploratory)", "", "Script eval/diag/ar_predictors.py, plan notes/AR-PREDICTORS.md.", "",
         "## A. Landfall, percent of days, 1990-2009 (own threshold; in brackets: fixed 250 kg/m/s)", "", "| region | rc3 | E3SMv3 | ERA5 |", "|---|---|---|---|"]
    for k in SEAS:
        c = [[" ".join(f"{100 * o['A'][n][t][k]:.1f}" for n in v) for t in ("gw", "f250")] for v in (RC, E3, ["obs"])]
        T.append(f"| {k} | " + " | ".join(f"{x} ({y})" for x, y in c) + " |")
    for k in ("area_2060", "area_global", "ivt_in_ar"):
        T += ["", f"{k}: " + "; ".join(f"{g} " + " ".join(f"{v:.4g}" for v in x) for g, x in o[k].items())]
    T += ["", "## B. Skill of simple predictors, weeks 1-6, mean of the five regions, per 20-year run", ""]
    for m in MODELS:
        T.append(f"- {m}: " + "; ".join(f"{g} {f(o['B'][g][m]['mean'])} (90% {f(o['B'][g][m]['ci90'][0])} to {f(o['B'][g][m]['ci90'][1])})" for g in G))
    T += ["", "By region, all predictors:", ""]
    T += [f"- {k}: " + "; ".join(f"{g} {f(o['B'][g]['all']['regions'][k]['skill'])}" for g in G) for k in SEAS]
    T += ["", "## C. Maps", "", "| map | r rc3-E3SMv3 | r rc3-ERA5 | r E3SMv3-ERA5 | E3SMv3 member vs other two | rc3 run vs two E3SMv3 | amplitude rc3 / E3SMv3 / ERA5 (%) |",
          "|---|---|---|---|---|---|---|"]
    for k, c in o["C"].items():
        T.append(f"| {k} | {c['r_rc3_e3sm']:.2f} | {c['r_rc3_era5']:.2f} | {c['r_e3sm_era5']:.2f} | " + " ".join(f"{x:.2f}" for x in c["r_e3sm_member_vs_others"])
                 + f" | {np.mean(c['r_rc3_member_vs_e3sm_pairs']):.2f} | " + " / ".join(f"{100 * c['rms'][g]:.2f}" for g in G) + " |")
    T += ["", "Nino3.4 SD by season: " + json.dumps(o["nino_sd"]), "", "## D. Hindcasts against ERA5: correlation, weeks 1-6 and weeks 3-4", "",
          "| region | rc3 | all predictors | persistence | fair BSS | raw BSS |", "|---|---|---|---|---|---|"]
    m = o["D"]["mean"]
    for k, c in list(o["D"]["regions"].items()) + [("mean", m)]:
        T.append(f"| {k} | {f(c['corr']['rc3'])} | {f(c['corr']['all'])} | {f(c['corr']['persistence'])} | {f(c['bss_fair'])} | {f(c['bss_raw'])} |")
    T += ["", "Mean of regions with 90% intervals:", ""]
    T += [f"- correlation {q}: {f(v)} (90% {f(m['corr_ci90'][q][0])} to {f(m['corr_ci90'][q][1])})" for q, v in m["corr"].items()]
    T += [f"- rc3 minus {q}: {f(v['diff'])} (90% {f(v['ci90'][0])} to {f(v['ci90'][1])})" for q, v in m["rc3_minus"].items()]
    T += [f"- fair BSS: {f(m['bss_fair'])} (90% {f(m['bss_fair_ci90'][0])} to {f(m['bss_fair_ci90'][1])})"]
    with open(f"{HERE}/results/ar-predictors.md", "w") as fh:
        fh.write("\n".join(T) + "\n")
    print("\n".join(T))


if __name__ == "__main__":
    {"prep": prep, "redetect": redetect, "score": score}[sys.argv[1]]()
