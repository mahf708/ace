"""El Nino / La Nina SST files for the suite's `enso` arms (eval/make_suite.py). Never overwrites.

Pattern: E3SMv3 historical_0101 monthly SST, 1980-2014, climatology and linear trend removed, regressed on its own Nino3.4
index (5S-5N, 170W-120W). Kept in the tropical Pacific only (120E to the American coast; full weight to 20 deg, cosine
taper to 0 at 30 deg), scaled to exactly 1 K in Nino3.4. Each arm is 0101's 5-day SST plus amp x pattern, constant in
time, 1990-1995, one file per month with the original times. Arm z0 (amp 0) exists to test the file path against p0.
    python eval/make_sst_pattern.py      (CPU node; ~420 + 72 monthly files read in 16 processes)
"""
import os
from multiprocessing import Pool

import netCDF4
import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
SRC = "/pscratch/sd/m/mahf708/e3sm-members/v3.LR.historical_0101.aigo/run"
STEM = "v3.LR.historical_0101.aigo.mpaso.hist.am.fmeDerivedFields5D"
OUT = f"{HERE}/ref/sst-enso"
ARMS = {"z0": 0.0, "p1": 1.0, "p2": 2.0, "m1": -1.0, "m2": -2.0}
Y0, Y1 = 1980, 2014


def read(ym):
    with netCDF4.Dataset(f"{SRC}/{STEM}.{ym[0]}-{ym[1]:02d}.remapped.nc") as d:
        return np.ma.filled(d["sst"][:].astype(np.float64), np.nan).mean(0)


def pattern():
    yms = [(y, m) for y in range(Y0, Y1 + 1) for m in range(1, 13)]
    with Pool(16) as p:
        x = np.stack(p.map(read, yms))
    with netCDF4.Dataset(f"{SRC}/{STEM}.1990-01.remapped.nc") as d:
        lat, lon = np.asarray(d["lat"][:]), np.asarray(d["lon"][:])
    n = len(x)
    x = (x.reshape(-1, 12, *x.shape[1:]) - x.reshape(-1, 12, *x.shape[1:]).mean(0)).reshape(x.shape)
    t = np.arange(n) - (n - 1) / 2
    x = x - t[:, None, None] * np.tensordot(t, x, 1) / (t ** 2).sum()
    w = np.cos(np.deg2rad(lat))[:, None] * np.ones(len(lon))
    box = (np.abs(lat)[:, None] <= 5) & (lon >= 190) & (lon <= 240)
    idx = (x * w)[:, box].sum(1) / w[box].sum()
    r = np.tensordot(idx, x, 1) / (idx ** 2).sum()
    L = lat[:, None] * np.ones(len(lon))
    pac = (lon >= 120) & (lon <= 290) & ~((L > 18) & (lon > 262)) & ~((L > 9) & (lon > 276)) & ~((L > 14) & (lon > 268))
    a = np.abs(L)
    tap = np.where(a <= 20, 1.0, np.where(a >= 30, 0.0, 0.5 * (1 + np.cos(np.pi * (a - 20) / 10))))
    r = np.where(pac, r * tap, 0.0)
    r = np.where(np.isfinite(r), r, 0.0)
    r /= (r * w)[box].sum() / w[box].sum()
    print(f"Nino3.4 SD {idx.std():.2f} K; pattern min {r.min():.2f} max {r.max():.2f} K per K; global-sea mean "
          f"{(r * w).sum() / w[np.isfinite(x[0])].sum():.4f}")
    return lat, lon, r


def write(job):
    arm, amp, y, m, r = job
    src, dst = f"{SRC}/{STEM}.{y}-{m:02d}.remapped.nc", f"{OUT}/{arm}/{STEM}.{y}-{m:02d}.remapped.nc"
    if os.path.exists(dst):
        return 0
    with netCDF4.Dataset(src) as s, netCDF4.Dataset(dst + ".tmp", "w", format="NETCDF3_CLASSIC") as d:
        s.set_auto_mask(False)
        for k, v in s.dimensions.items():
            d.createDimension(k, None if v.isunlimited() else len(v))
        for k in ("lon", "lat", "time", "time_bnds", "mask_2d", "sst"):
            at = {q: s[k].getncattr(q) for q in s[k].ncattrs()}
            o = d.createVariable(k, s[k].dtype, s[k].dimensions, fill_value=at.pop("_FillValue", None))
            o.setncatts(at)
            x = s[k][:]
            if k == "sst" and amp:
                x = np.where(x > 1e19, x, (x + amp * r).astype(x.dtype))
            o[:] = x
    os.replace(dst + ".tmp", dst)
    return 1


def main():
    for a in ARMS:
        os.makedirs(f"{OUT}/{a}", exist_ok=True)
    pf = f"{OUT}/pattern.nc"
    if not os.path.exists(pf):
        lat, lon, r = pattern()
        with netCDF4.Dataset(pf, "w") as d:
            for k, v in (("lat", lat), ("lon", lon)):
                d.createDimension(k, len(v))
                d.createVariable(k, "f8", (k,))[:] = v
            d.createVariable("pattern", "f8", ("lat", "lon"))[:] = r
            d.source = "eval/make_sst_pattern.py"
    with netCDF4.Dataset(pf) as d:
        r = np.asarray(d["pattern"][:])
        lat, lon = np.asarray(d["lat"][:]), np.asarray(d["lon"][:])
    jobs = [(a, amp, y, m, r) for a, amp in ARMS.items() for y in range(1990, 1996) for m in range(1, 13)]
    with Pool(16) as p:
        print("files written:", sum(p.map(write, jobs)), "of", len(jobs))
    box = (np.abs(lat)[:, None] <= 5) & (lon >= 190) & (lon <= 240)
    w = (np.cos(np.deg2rad(lat))[:, None] * np.ones(len(lon)))[box]
    for a, amp in ARMS.items():
        with netCDF4.Dataset(f"{SRC}/{STEM}.1992-06.remapped.nc") as s, netCDF4.Dataset(f"{OUT}/{a}/{STEM}.1992-06.remapped.nc") as d:
            x, y = np.ma.filled(s["sst"][:], np.nan), np.ma.filled(d["sst"][:], np.nan)
            assert np.array_equal(np.ma.filled(s["mask_2d"][:], -1), np.ma.filled(d["mask_2d"][:], -1))  # the loader needs it
            assert np.array_equal(s["time"][:], d["time"][:]) and np.array_equal(np.isnan(x), np.isnan(y))
            dn = ((y - x).mean(0)[box] * w).sum() / w.sum()
            assert abs(dn - amp) < 1e-3, (a, dn)
            print(a, f"Nino3.4 change {dn:+.4f} K, outside 30S-30N max {np.nanmax(np.abs((y - x)[:, np.abs(lat) > 30])):.1e}")


if __name__ == "__main__":
    main()
