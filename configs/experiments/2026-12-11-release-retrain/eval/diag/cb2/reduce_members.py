#!/usr/bin/env python3
"""Monthly regional series and annual maps of the E3SMv3 high-frequency reruns from their 6-hourly eam.h0 files.

Members: 0051, 0151, 0251, 0301 from CFS/pscratch e3sm-members (the four never used to train rc3; 0301 here is the CFS
run, "0301c", NOT the pscratch 0301 that rc3's atmosphere was trained on) and 0201 (a training member, to 2055).
Regions and area weights are those of eval/diag/collect.py, so the numbers compare directly with eval/diag/cache.
Ice here comes from the atmosphere's ICEFRAC and differs from the ocean emulator's ice field (up to 1e6 km2 in extent for
0101): do NOT compare ice_* with the rc3 caches. The ice check is printed, not enforced.
Check first: member 0101, two months, against le-rc3-m1.target.npz; the script stops if they differ.
    python reduce_members.py [nproc]  -> eval/diag/cache/cb2/mem_<m>.npz   (yearly parts kept, so it can be resumed)
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import netCDF4 as nc
import numpy as np

EVAL = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
sys.path.insert(0, f"{EVAL}/diag")
from collect import LV, REG, grid  # noqa: E402

C = f"{EVAL}/diag/cache"
OUT = f"{C}/cb2"
P = "/pscratch/sd/m/mahf708/e3sm-members"
CASE = {m: f"v3.LR.historical_{m}.aigo_cpl" for m in ("0051", "0151", "0251", "0301", "0201")}
CASE["0101"] = "v3.LR.historical_0101.aigo"
LAST = {"0201": 2055}
FLD = {"t2m": "Tat2m", "ts": "TS", "precip": "PRECT", "flut": "FLUT", "fsutoa": "FSUTOA", "solin": "SOLIN",
       "ice": "ICEFRAC", "evap": "LHFLX"}


_WET = []


def wet():
    if not _WET:
        x = np.load(f"{C}/le-rc3-m1.target.npz")["ann_sst"][0]
        _WET.append(np.isfinite(x) & (x > 200))
    return _WET[0]


def month(m, y, mo):
    f = f"{P}/{CASE[m]}/run/{CASE[m]}.eam.h0.{y:04d}-{mo:02d}.nc"
    with nc.Dataset(f) as d:
        lat, lon = np.asarray(d["lat"][:], np.float64), np.asarray(d["lon"][:], np.float64)
        F = {k: np.asarray(d[v][:], np.float64).mean(0) for k, v in FLD.items()}
    g = grid(lat, lon)
    F["precip"] *= 86400e3
    F["evap"] *= 86400.0 / LV
    W = [g["cos"], g["cos"] * g["land"], g["cos"] * (1 - g["land"])]
    s = {}
    for v in ("t2m", "ts", "precip", "evap", "flut", "fsutoa", "solin"):
        r = np.empty((len(REG), 3))
        for j, (a, b) in enumerate(REG.values()):
            sel = ((lat >= a) & (lat < b)) if b < 90 else (lat >= a)
            for q, w in enumerate(W):
                r[j, q] = (F[v][sel] * w[sel]).sum() / w[sel].sum()
        s[f"A_{v}"] = r
    sea = g["sea"]
    n = (g["LON"] >= 190) & (g["LON"] <= 240) & (np.abs(g["LAT"]) <= 5) & (sea > 0.5)
    s["nino34"] = (F["ts"][n] * g["cos"][n]).sum() / g["cos"][n].sum()
    conc = np.where(sea > 0, F["ice"] / np.maximum(sea, 1e-6), 0)
    # two masks: "wet" = cells the ocean emulator carries (as in collect.py, comparable with the rc3 caches);
    # "all" = every cell with sea (as in eval/ref/diag/le_collect.py, comparable with the 25-member ensemble)
    for tag, msk in (("", wet()), ("_all", sea > 0.01)):
        A = g["area"] * sea * msk
        for h, sel in (("nh", lat > 0), ("sh", lat < 0)):
            s[f"ice_area_{h}{tag}"] = (np.clip(conc, 0, 1)[sel] * A[sel]).sum() / 1e12
            s[f"ice_ext_{h}{tag}"] = ((conc[sel] >= 0.15) * A[sel]).sum() / 1e12
    return s, F["t2m"], F["precip"], lat


def year(a):
    m, y = a
    p = f"{OUT}/parts/{m}_{y}.npz"
    if os.path.exists(p):
        return a
    import calendar
    R = [month(m, y, mo) for mo in range(1, 13)]
    nd = np.array([28 if mo == 2 else calendar.monthrange(2001, mo)[1] for mo in range(1, 13)], float)
    z = {k: np.stack([r[0][k] for r in R]) for k in R[0][0]}
    z["ann_t2m"] = np.average([r[1] for r in R], 0, nd).astype(np.float32)
    z["ann_precip"] = np.average([r[2] for r in R], 0, nd).astype(np.float32)
    np.savez(p + ".tmp.npz", lat=R[0][3], **z)
    os.replace(p + ".tmp.npz", p)
    return a


def check():
    t = np.load(f"{C}/le-rc3-m1.target.npz")
    tol = {"A_t2m": 0.02, "A_precip": 0.01, "A_flut": 0.1, "A_fsutoa": 0.1, "nino34": 0.1, "ice_area_nh": 0.15,
           "ice_ext_nh": 0.3, "ice_ext_sh": 0.3}   # ocean fields: 5-day means straddle month ends, so not exact
    bad = []
    for y, mo in ((1980, 1), (1990, 9)):
        s, *_ = month("0101", y, mo)
        print("   ice extent, all sea cells minus wet cells, 1e6 km2: NH %.3f SH %.3f" % (s["ice_ext_nh_all"] - s["ice_ext_nh"], s["ice_ext_sh_all"] - s["ice_ext_sh"]))
        i = np.where((t["ym"][:, 0] == y) & (t["ym"][:, 1] == mo))[0][0]
        for k, e in tol.items():
            a, b = (s[k][0, 0], t[k][i, 0, 0]) if k.startswith("A_") else (s[k], t[k][i])
            print(f"check 0101 {y}-{mo:02d} {k}: here {a:.4f} cache {b:.4f} diff {a - b:+.4f} (tol {e})", flush=True)
            if not abs(a - b) <= e and not k.startswith('ice'):
                bad.append((y, mo, k))
    if bad:
        sys.exit(f"CHECK FAILED {bad}")


def main():
    check()
    if sys.argv[1:] == ["check"]:
        return
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    os.makedirs(f"{OUT}/parts", exist_ok=True)
    mem = ["0051", "0151", "0251", "0301", "0201"]
    yrs = list(range(1979, 2064)) + list(range(1950, 1979))
    tasks = [(m, y) for y in yrs for m in mem if y <= LAST.get(m, 2063)]
    with ProcessPoolExecutor(n) as ex:
        fs = [ex.submit(year, t) for t in tasks]
        for i, f in enumerate(as_completed(fs)):
            f.result()
            if i % 40 == 0:
                print("done", i + 1, "of", len(tasks), flush=True)
    for m in mem:
        ys = [y for y in range(1950, 2064) if y <= LAST.get(m, 2063)]
        Z = [np.load(f"{OUT}/parts/{m}_{y}.npz") for y in ys]
        z = {k: (np.stack if k.startswith("ann_") else np.concatenate)([q[k] for q in Z]) for k in Z[0].files if k != "lat"}
        np.savez(f"{OUT}/mem_{m}.npz", year=np.array(ys), lat=Z[0]["lat"],
                 ym=np.array([(y, mo) for y in ys for mo in range(1, 13)]), **z)
        print(m, ys[0], ys[-1], "T2m 1979-2014", z["A_t2m"][[(1979 <= y <= 2014) for y in ys for _ in range(12)], 0, 0].mean(), flush=True)


if __name__ == "__main__":
    main()
