"""Two small prescribed-SST sets for the rc3 atmosphere alone (notes/INRANGE.md has the questions and the reading rules).

inr  CO2, SST and sea ice of E3SM 0101 changed separately between 1950-59 and 2030-39, i.e. inside the training years and the training
     CO2 range. The 2030s ocean is put on the 1950s dates (80 no-leap years = 29200 days = whole 5-day steps), so insolation, land and
     initial state are the same in every arm. 10 years from 1950-01-06, 4 seeds.
pat  +4 K on the 1990-94 ocean of 0101, in the tropics only, outside the tropics only, and everywhere but capped at the
     99th percentile (by area) of open-sea SST in 2030-39. 5 years, seeds of suite-amip-p0/p4, which are the controls.
    python eval/make_inrange.py --forcing   (CPU node)      python -I eval/make_inrange.py   (configs)"""
import json
import os
import sys
from multiprocessing import Pool

import netCDF4
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import common as C  # noqa: E402
import make_co2 as M  # noqa: E402
import make_suite as S  # noqa: E402

SRC = "/pscratch/sd/m/mahf708/e3sm-members/v3.LR.historical_0101.aigo/run"
K = "v3.LR.historical_0101.aigo"
OCN, ICE = f"{K}.mpaso.hist.am.fmeDerivedFields5D", f"{K}.mpassi.hist.am.fmeSeaiceDerivedFields5D"
OUT, SHIFT = f"{C.EVAL}/ref/inrange", 80
INR = {"base": ("50", "50", "lo"), "all": ("30", "30", "hi"), "co2": ("50", "50", "hi"), "sstice": ("30", "30", "lo"),
       "sst": ("30", "50", "lo"), "uni": ("50", "50", "lo")}  # ocean, ice, CO2; uni = 50 plus the mean open-sea warming
PAT = ("tr4", "ex4", "cap4", "hot4", "cap4m4")  # hot4: only what cap4 leaves out; cap4m4: cap4's change added to suite-amip-m4


def copy(src, dst, names, shift_days=0.0, fn=None):
    if os.path.exists(dst):
        return 0
    with netCDF4.Dataset(src) as s, netCDF4.Dataset(dst + ".tmp", "w", format="NETCDF3_CLASSIC") as d:
        s.set_auto_mask(False)
        for k, v in s.dimensions.items():
            d.createDimension(k, None if v.isunlimited() else len(v))
        for k in ("lon", "lat", "time", "time_bnds", *names):
            at = {q: s[k].getncattr(q) for q in s[k].ncattrs()}
            o = d.createVariable(k, s[k].dtype, s[k].dimensions, fill_value=at.pop("_FillValue", None))
            o.setncatts(at)
            x = s[k][:]
            if k in ("time", "time_bnds"):
                x = x - shift_days
            elif fn and k == names[0]:
                x = np.where(np.abs(x) > 1e19, x, fn(x)).astype(x.dtype)
            o[:] = x
    os.replace(dst + ".tmp", dst)
    return 1


BINS = np.arange(-3, 40.001, 0.01)


def hist(x, f, sea):  # area-weighted distribution of open-sea SST (deg C)
    w = np.broadcast_to(np.cos(np.deg2rad(np.arange(-89.5, 90)))[None, :, None], x.shape)
    k = sea & (f < 0.01)
    return np.histogram(x[k], BINS, weights=w[k])[0]


def quantile(h, q):
    return float(BINS[1 + np.searchsorted(np.cumsum(h) / h.sum(), q)])


def rd(a):
    y, m = a
    with netCDF4.Dataset(f"{SRC}/{OCN}.{y}-{m:02d}.remapped.nc") as o, netCDF4.Dataset(f"{SRC}/{ICE}.{y}-{m:02d}.remapped.nc") as i:
        x, f = np.ma.filled(o["sst"][:].astype(float), np.nan), np.ma.filled(i["iceAreaTotal"][:].astype(float), 0.0)
    with netCDF4.Dataset(f"{SRC}/{K}.eam.h0.{y}-{m:02d}.nc") as h:
        c = float(np.asarray(h["co2vmr"][:], float).mean())
    sea = np.isfinite(x)
    return np.where(sea, x, 0).sum(0), sea.sum(0), np.where(sea, 1 - np.clip(f, 0, 1), 0).sum(0), hist(x, f, sea), c


def capped(x, cap):
    return np.minimum(x + 4.0, np.maximum(x, cap))


def job(a):
    kind, y, m, p = a
    if kind == "shift":
        return sum(copy(f"{SRC}/{st}.{y + SHIFT}-{m:02d}.remapped.nc", f"{OUT}/s30/{st}.{y}-{m:02d}.remapped.nc", v, SHIFT * 365.0)
                   for st, v in ((OCN, ("sst", "mask_2d")), (ICE, ("iceAreaTotal",))))
    with netCDF4.Dataset(f"{SRC}/{OCN}.1990-01.remapped.nc") as d:
        L = np.abs(np.asarray(d["lat"][:], float))[None, :, None]
    tr = np.where(L <= 25, 1.0, np.where(L >= 35, 0.0, 0.5 * (1 + np.cos(np.pi * (L - 25) / 10))))
    fn = {"tr4": lambda x: x + 4 * tr, "ex4": lambda x: x + 4 * (1 - tr), "cap4": lambda x: capped(x, p),
          "hot4": lambda x: 2 * x + 4 - capped(x, p), "cap4m4": lambda x: capped(x, p) - 4}[kind]
    return copy(f"{SRC}/{OCN}.{y}-{m:02d}.remapped.nc", f"{OUT}/{kind}/{OCN}.{y}-{m:02d}.remapped.nc", ("sst", "mask_2d"), 0.0, fn)


def forcing():
    for k in ("s30", *PAT):
        os.makedirs(f"{OUT}/{k}", exist_ok=True)
    with netCDF4.Dataset(f"{SRC}/{OCN}.1990-01.remapped.nc") as d:
        w = np.cos(np.deg2rad(np.asarray(d["lat"][:], float)))[:, None]
    with Pool(32) as p:
        A, B = (p.map(rd, [(y, m) for y in range(y0, y0 + 10) for m in range(1, 13)]) for y0 in (1950, 2030))
        mean = [sum(r[0] for r in q) / np.maximum(sum(r[1] for r in q), 1) for q in (A, B)]
        op = sum(r[2] for r in A + B) * w  # open-sea weight of both decades together
        info = {"dT_open_sea": float(((mean[1] - mean[0]) * op).sum() / op.sum()), "co2_lo": float(np.mean([r[4] for r in A])),
                "co2_hi": float(np.mean([r[4] for r in B])), "cap": quantile(sum(r[3] for r in B), 0.99), "q999": quantile(sum(r[3] for r in B), 0.999)}
        jobs = [("shift", y, m, None) for y in range(1950, 1970) for m in range(1, 13)]
        jobs += [(k, y, m, info["cap"]) for k in PAT for y in range(1990, 1996) for m in range(1, 13)]
        print("files written:", sum(p.map(job, jobs)), info)
    with open(f"{OUT}/info.json", "w") as f:
        json.dump(info, f, indent=1)
    for y, m in ((1950, 1), (1955, 7), (1960, 1)):  # the written files against the originals
        for st, v in ((OCN, "sst"), (ICE, "iceAreaTotal")):
            with netCDF4.Dataset(f"{SRC}/{st}.{y}-{m:02d}.remapped.nc") as a, netCDF4.Dataset(f"{SRC}/{st}.{y + SHIFT}-{m:02d}.remapped.nc") as b, \
                    netCDF4.Dataset(f"{OUT}/s30/{st}.{y}-{m:02d}.remapped.nc") as c:
                for q in (a, b, c):
                    q.set_auto_mask(False)
                assert np.array_equal(a["time"][:], c["time"][:]) and a["time"].units == c["time"].units, (y, m, "time")
                assert np.array_equal(b[v][:], c[v][:]), (y, m, v)
    print("shifted files: times equal the 1950s originals, values equal the 2030s originals")
    for k in PAT:
        with netCDF4.Dataset(f"{SRC}/{OCN}.1992-06.remapped.nc") as a, netCDF4.Dataset(f"{OUT}/{k}/{OCN}.1992-06.remapped.nc") as b:
            dx = np.ma.filled(b["sst"][:].astype(float) - a["sst"][:], np.nan)
            assert np.array_equal(a["time"][:], b["time"][:])
            lat = np.abs(np.asarray(a["lat"][:], float))
            print(k, "change: 25S-25N", round(float(np.nanmean(dx[:, lat < 25])), 3), "poleward of 35", round(float(np.nanmean(dx[:, lat > 35])), 3),
                  "max SST", round(float(np.nanmax(np.ma.filled(b["sst"][:].astype(float), np.nan))), 2))


def configs():
    with open(f"{OUT}/info.json") as f:
        info = json.load(f)
    cp, n = C.atm_ckpt("rc3"), 0

    def atm(t0, years, seed):
        c = S.atm_alone(cp, years, t0)
        c["seed"] = seed
        c["data_writer"] = {"save_prediction_files": False, "save_monthly_files": True, "names": list(M.ERF_NAMES)}
        return c, c["loader"]["dataset"]["source"]["merge"]

    def narrow(m, years):  # merged files must share their times
        assert m["file_pattern"].count("5D.*.") == 1
        m["file_pattern"] = m["file_pattern"].replace("5D.*.", f"5D.{years}-*.")

    for s, seed in M.P4K_SEEDS.items():
        for arm, (o, i, q) in INR.items():
            c, mg = atm("1950-01-06T00:00:00", 10.0, seed)
            sst, ice = M._sst_entry(c), [m for m in mg if "iceAreaTotal" in m.get("rename", {})][0]
            for m, dec in ((sst, o), (ice, i)):
                narrow(m, "19[56][0-9]")
                if dec == "30":
                    m["data_path"] = f"{OUT}/s30"
            if arm == "uni":
                sst["overwrite"]["add_scalar"]["sst"] = 273.15 + info["dT_open_sea"]
            ppm = info[f"co2_{q}"]
            S.set_co2(c["loader"]["dataset"], "base", {"const": ppm})
            extra = f", SST {info['dT_open_sea']:+.3f} K everywhere" if arm == "uni" else ""
            C.write_config(f"inr-{arm}-arc3-s{s}", c, f"make_inrange.py: 0101 on 1950-59 dates, SST {o}s, ice {i}s, CO2 {1e6 * ppm:.1f} ppm{extra}, seed {seed}")
            n += 1
        for arm in PAT:
            c, mg = atm(S.GATE_START, 5.0, seed)
            M._sst_entry(c)["data_path"] = f"{OUT}/{arm}"
            for m in mg:
                narrow(m, "199[0-5]")
            C.write_config(f"pat-{arm}-arc3-s{s}", c, f"make_inrange.py: suite-amip-p0 with changed SST, pattern {arm}, seed {seed}")
            n += 1
    print(n, "configs")


if __name__ == "__main__":
    forcing() if "--forcing" in sys.argv else configs()
