#!/usr/bin/env python3
"""rc3 suite: weekly skill for atmospheric rivers (ARs) at five coasts in the 78 sub-seasonal starts, EXPLORATORY.

Same method as the old release's W9 analysis (scripts/deep_w9/w9_{ar,ar_analysis}.py; detection in s2s_lib.detect_ars, 'gw').
Moisture transport = sum over 8 layers of water x wind x dp / g. Thresholds: rc3's pooled December free runs (thr_fr_pooled, 6-hourly transport;
here daily means, so slightly too strict). Truth: stored ERA5 masks (ar_obs). Reference: each start month's
observed frequency over all years. The December rc3 (same checkpoints and seed) and E3SM S2D numbers are the stored ones (work/ar.json).
Known answers, checked before scoring: ERA5 landfall frequencies 1990-2009 (region masks) and re-detected ERA5 masks of 1990.
  python -I eval/suite_s2s_ar.py [--nproc 60]
"""
import argparse
import glob
import json
import os
import sys
from multiprocessing import Pool

import netCDF4 as nc
import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s2s_lib as L  # noqa: E402
from suite_s2s import W9, noleap_days, ymd_noleap  # noqa: E402

WORK = f"{W9}/work"
LF = "/pscratch/sd/m/mahf708/e3sm-members/v3.LR.historical_0101.aigo/run/v3.LR.historical_0101.aigo.eam.h0.1990-01.nc"
REGIONS = {"US_West_Coast": (32, 50, 235, 245, (12, 1, 2)), "Western_Europe": (36, 60, 350, 10, (12, 1, 2)),
           "East_Asia": (25, 45, 115, 145, (12, 1, 2)), "Chile": (-50, -30, 285, 290, (6, 7, 8)),
           "NZ_S_Australia": (-47, -32, 114, 179, (6, 7, 8))}


def region_masks(lat, lon):
    with nc.Dataset(LF) as d:
        land = np.asarray(d["LANDFRAC"][0], float) > 0.5
    near = ndimage.binary_dilation(~land, structure=np.ones((5, 5), bool))
    near |= np.roll(near, 1, 1) | np.roll(near, -1, 1)
    out = {}
    for k, (a, b, l0, l1, _) in REGIONS.items():
        lo = (lon >= l0) & (lon <= l1) if l0 <= l1 else (lon >= l0) | (lon <= l1)
        out[k] = ((lat >= a) & (lat <= b))[:, None] & lo[None] & land & near
    return out


def unpack(p):
    return np.unpackbits(p, axis=-1, count=180 * 360).astype(bool)


def forecast(a):
    """-> packed AR masks (member, lead, bytes), dates, AR area fraction 20-60 deg by lead, mean IVT in ARs"""
    path, thr = a
    with nc.Dataset(path.replace("daily.nc", "restart.nc")) as d:
        ak, bk = np.asarray(d["ak"][:], float), np.asarray(d["bk"][:], float)
    with nc.Dataset(path) as d:
        lat, lon = np.asarray(d["lat"][:], float), np.asarray(d["lon"][:], float)
        ps = np.asarray(d["PS"][:], np.float32)
        u, v = np.zeros_like(ps), np.zeros_like(ps)
        for k in range(8):
            q = np.asarray(d[f"STW_{k}"][:], np.float32) * ((ak[k + 1] - ak[k]) + (bk[k + 1] - bk[k]) * ps).astype(np.float32) / np.float32(L.G)
            u += q * np.asarray(d[f"U_{k}"][:], np.float32)
            v += q * np.asarray(d[f"V_{k}"][:], np.float32)
        ymd = ymd_noleap(np.asarray(d["valid_time"][0], float) / 86400e6)
    if not (np.isfinite(u).all() and np.isfinite(v).all()):
        raise ValueError(f"{path}: non-finite moisture transport")
    w = np.cos(np.deg2rad(lat))[:, None] * ((np.abs(lat) >= 20) & (np.abs(lat) <= 60))[:, None] * np.ones(360)
    M = np.zeros((*u.shape[:2], 180 * 360 // 8), np.uint8)
    area, ivt = np.zeros(u.shape[:2]), [0.0, 0.0]
    for m in range(u.shape[0]):
        for t in range(u.shape[1]):
            x, _ = L.detect_ars(u[m, t], v[m, t], thr[ymd[t, 1] - 1], lat, lon)
            M[m, t] = np.packbits(x.ravel())
            area[m, t] = (x * w).sum() / w.sum()
            ivt[0] += (np.hypot(u[m, t], v[m, t]) * x * w).sum()
            ivt[1] += (x * w).sum()
    return M, ymd, area.mean(0), ivt, lat, lon


def obs_check(a):
    thr, lat, lon = a
    with nc.Dataset(f"{W9}/obs/era5/ivt_1990.nc") as d:
        k, ymd = noleap_days(d["time"])
        u, v = (np.asarray(d[n][:], np.float32)[k] for n in ("ivtu", "ivtv"))
    return ymd, np.array([np.packbits(L.detect_ars(u[i], v[i], thr[ymd[i, 1] - 1], lat, lon)[0].ravel()) for i in range(len(k))])


def weekly(M):
    return np.stack([M[..., 7 * w:7 * w + 7, :].any(-2) for w in range(6)], -2)


def scores(F, O, C, c):
    bss = 1 - ((F - O)[..., c] ** 2).mean((0, 2)) / np.maximum(((C - O)[..., c] ** 2).mean((0, 2)), 1e-12)
    yes, ob = F[..., c] >= 0.5, O[..., c] > 0.5
    h, m, f = (yes & ob).sum((0, 2)), (~yes & ob).sum((0, 2)), (yes & ~ob).sum((0, 2))
    r = (h + m) * (h + f) / yes[:, 0].size
    return bss, (h - r) / np.maximum(h + m + f - r, 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nproc", type=int, default=60)
    ap.add_argument("--out", default=f"{HERE}/results/suite-s2s-ar")
    a = ap.parse_args()
    files = sorted(glob.glob(f"{HERE}/runs/suite-s2s-rc3-*/atmosphere/daily.nc"))
    assert len(files) == 78 and all(os.path.exists(f.replace("atmosphere/daily.nc", "DONE")) for f in files)
    with nc.Dataset(files[0]) as d:
        lat, lon = np.asarray(d["lat"][:], float), np.asarray(d["lon"][:], float)
    old = json.load(open(f"{WORK}/ar.json"))
    z = np.load(f"{WORK}/ar_obs.npz")
    ogw, oy = z["gw"], z["ymd"]
    reg = region_masks(lat, lon)
    sel = np.where((oy[:, 0] >= 1990) & (oy[:, 0] <= 2009))[0]
    for k, m in reg.items():
        i = sel[np.isin(oy[sel, 1], REGIONS[k][4])]
        f = unpack(ogw[i])[:, m.ravel()].mean()
        e = old["clim"]["gw"]["regions"][k]["era5"]
        print(f"known answer {k}: ERA5 landfall frequency {f:.5f}, stored {e:.5f}", flush=True)
        if abs(f - e) > 1e-6:
            raise SystemExit("known answer FAILED: region masks")
    thr = np.load(f"{WORK}/thr_fr_pooled.npz")["thr"]
    with Pool(a.nproc) as p:
        chk = p.apply_async(obs_check, ((np.load(f"{WORK}/thr_obs.npz")["thr"], lat, lon),))
        fc = p.map_async(forecast, [(f, thr) for f in files], chunksize=1)
        y90, m90 = chk.get()
        i90 = np.where(oy[:, 0] == 1990)[0]
        bad = int((unpack(m90) != unpack(ogw[i90])).sum())
        print(f"known answer: re-detected ERA5 masks of 1990 differ from the stored ones in {bad} of {m90.shape[0] * 64800} cells", flush=True)
        if not (y90 == oy[i90]).all() or bad > 1e-5 * m90.shape[0] * 64800:
            raise SystemExit("known answer FAILED: detection")
        fc = fc.get()
    allc = np.where(np.any(list(reg.values()), 0).ravel())[0]
    idx = {tuple(q): i for i, q in enumerate(oy.tolist())}
    F = np.array([weekly(unpack(q[0][:, :42])[..., allc]).mean(0) for q in fc])
    at = [[idx[tuple(y)] for y in q[1].tolist()] for q in fc]
    O = np.array([weekly(unpack(ogw[i[:42]])[..., allc]) for i in at], float)
    mon = np.array([f.split("/")[-3][-2:] for f in files])
    C = np.zeros_like(O)
    for m in ("05", "11"):
        C[mon == m] = O[mon == m].mean(0)
    cols = {k: np.isin(allc, np.where(m.ravel())[0]) for k, m in reg.items()}
    cols["all_regions"] = np.ones(len(allc), bool)
    rng = np.random.default_rng(20261201)
    out = {}
    for k, c in cols.items():
        b, e = scores(F, O, C, c)
        bs = []
        for _ in range(1000):
            i = rng.integers(0, 78, 78)
            bs.append(scores(F[i], O[i], C[i], c)[0])
        out[k] = {"bss": b.tolist(), "ets": e.tolist(), "bss_ci90": np.percentile(bs, [5, 95], 0).tolist()}
    w = np.cos(np.deg2rad(lat))[:, None] * ((np.abs(lat) >= 20) & (np.abs(lat) <= 60))[:, None] * np.ones(360)
    oa = np.mean([[(unpack(ogw[j]).reshape(180, 360) * w).sum() / w.sum() for j in i] for i in at], 0)
    area = np.mean([q[2] for q in fc], 0)
    out["area_by_lead"] = {"rc3": area.tolist(), "era5": oa.tolist()}
    out["ivt_in_ar"] = sum(q[3][0] for q in fc) / sum(q[3][1] for q in fc)
    s = old["ar_skill"]

    def f2(x):
        return " / ".join(f"{v:+.2f}" for v in x)

    T = ["# Sub-seasonal forecasts: weekly atmospheric river occurrence at five coasts", "",
         "Scorer eval/suite_s2s_ar.py. 78 starts, 10 members (2011-05: 7), truth ERA5. Brier skill score (BSS) against the observed frequency of the "
         "start month; weeks 1 to 6. December rc3 and E3SM S2D are stored results. Thresholds come from rc3's December free runs. "
         "The December run is rc3 itself (same checkpoints, starts and seed, old code) with moisture transport computed every 6 h; here it comes from daily means, which gives about 5% less AR area against the same thresholds. Where they differ, use the December numbers.", "",
         "| region | rc3 BSS | rc3 December BSS | E3SM S2D BSS | rc3 week 1 90% interval |", "|---|---|---|---|---|"]
    for k in cols:
        q = out[k]["bss_ci90"]
        T.append(f"| {k} | {f2(out[k]['bss'])} | {f2(s['A'][k]['bss_week1_6'])} | {f2(s['E3SM'][k]['bss_week1_6'])} | {q[0][0]:+.2f} to {q[1][0]:+.2f} |")
    T += ["", "ETS, all regions: rc3 " + f2(out["all_regions"]["ets"]) + "; December rc3 " + f2(s["A"]["all_regions"]["ets_week1_6"])
          + "; E3SM S2D " + f2(s["E3SM"]["all_regions"]["ets_week1_6"]) + ".",
          "AR area, 20-60 degrees, percent, at day 1/3/6/30/60: rc3 " + " / ".join(f"{100 * area[i]:.1f}" for i in (0, 2, 5, 29, 59))
          + "; ERA5 " + " / ".join(f"{100 * oa[i]:.1f}" for i in (0, 2, 5, 29, 59)) + ".",
          f"Mean moisture transport inside ARs, 20-60 degrees: {out['ivt_in_ar']:.0f} kg/m/s."]
    with open(a.out + ".json", "w") as fh:
        json.dump(out, fh, indent=1)
    with open(a.out + ".md", "w") as fh:
        fh.write("\n".join(T) + "\n")
    np.savez_compressed(f"{HERE}/ref/s2s/rc3_ar.npz", starts=[f.split("/")[-3][-6:] for f in files],
                        gw=np.array([np.concatenate([q[0], np.zeros((10 - len(q[0]), *q[0].shape[1:]), np.uint8)]) for q in fc]),
                        nmem=[len(q[0]) for q in fc], ymd=np.array([q[1] for q in fc]))
    print("\n".join(T))


if __name__ == "__main__":
    main()
