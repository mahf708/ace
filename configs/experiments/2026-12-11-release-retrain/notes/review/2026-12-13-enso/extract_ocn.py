"""Equatorial-Pacific ocean series (thermocline, WWV, slope) + net surface heat flux, for the paper-output (-po) runs
and for the raw E3SM members (read-only).

usage: python -I extract_ocn.py [--nproc K] RUN|e3sm:<member>|e3sm:pi [...]
  RUN       dir under eval/runs with ocean/ and atmosphere/ monthly_mean_{predictions,target}.nc
            -> data/ocn-<RUN>.npz with keys p_* (prediction) and, if the run has a target, t_* (E3SM 0101)
  e3sm:0101 raw MPAS-O fmeDepthCoarsening5D (temperature) + fmeDerivedFields5D (ssh, sst) 5-day files, monthly mean of
            the records in each monthly file -> data/ocn-e3sm-<member>.npz; taux = windStressZonal, qnet =
            surfaceHeatFluxTotal (ocean-side, + into ocean) for these

Raw monthly series (not anomalies; analysis applies common.anom), per source <s>:
  <s>_z20_<box>   depth of the 20 C isotherm [m], from the monthly-mean layer temperatures (layers 0-11, centres of the
                  coarsened MPAS interfaces 0,20,30,40,50,80,110,140,170,230,410,530,1020 m; linear in depth, as the old
                  enso_paper/extract.py d20_from_profile). Boxes: n3, n34, n4, eqp (5S-5N 120-280E = WWV box),
                  hw (5S-5N 120-205E), he (5S-5N 205-280E). WWV = mean z20 over eqp x box area (1.5e13 m2 at 5S-5N, 160 deg).
  <s>_t100_<box>  0-100 m mean temperature [C];  <s>_tsub_<box> 80-140 m mean (layers 5-6, centres 95/125 m) [C]
  <s>_ssh_<box>, <s>_sst_<box>
  <s>_qnet_<box>  FSNS + FLDS - FLUS - LHFLX - SHFLX [W m-2, + into ocean] (emulator runs only; atmosphere file)
  <s>_taux_<box>  -TAUX (stress on the ocean, + eastward) [N m-2] (emulator runs only)
  <s>_z20_zon     (T, nlon) 5S-5N mean z20 profile, lon 120-290E;  <s>_tsub_zon likewise
  ym              year*12 + month-1 of each month (whole months only; a trailing partial month is dropped)
"""
import glob
import os
import sys
from multiprocessing import Pool

import netCDF4
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import box_index, wmean  # noqa: E402

RUNS = "/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/runs"
E3 = "/pscratch/sd/m/mahf708/e3sm-members"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
IDEPTH = np.array([0, 20, 30, 40, 50, 80, 110, 140, 170, 230, 410, 530, 1020.0])  # idepth_0..12 in the MPAS files
ZC = 0.5 * (IDEPTH[1:] + IDEPTH[:-1])
DZ = np.diff(IDEPTH)
NL = 12
W100 = np.array([20, 10, 10, 10, 30, 20, 0, 0, 0, 0, 0, 0], float)
WSUB = np.array([0, 0, 0, 0, 0, 30, 30, 0, 0, 0, 0, 0], float)
OBOX = {"n3": (-5, 5, 210, 270), "n34": (-5, 5, 190, 240), "n4": (-5, 5, 160, 210), "eqp": (-5, 5, 120, 280),
        "hw": (-5, 5, 120, 205), "he": (-5, 5, 205, 280)}
BAND = (-5, 5, 120, 290)
FLX = ["FSNS", "FLDS", "FLUS", "LHFLX", "SHFLX"]


def d20(T):
    """T (..., L) layer-centre temperatures [C] -> depth of the 20 C isotherm [m] (NaN if SST < 20 or no crossing)."""
    out = np.full(T.shape[:-1], np.nan)
    done = ~(T[..., 0] >= 20)
    for k in range(T.shape[-1] - 1):
        t0, t1 = T[..., k], T[..., k + 1]
        hit = (~done) & (t0 >= 20) & (t1 < 20)
        f = np.where(hit, (t0 - 20) / np.where(hit, t0 - t1, 1), 0)
        out = np.where(hit, ZC[k] + f * (ZC[k + 1] - ZC[k]), out)
        done |= hit
    return out


def _f(x):
    return np.ma.filled(np.ma.asarray(x).astype(np.float64), np.nan)


def series(fields, lat, lon, src, out):
    """fields: dict name -> (T, ny, nx) on the band grid; writes box means and zonal profiles into out."""
    prof = fields.pop("prof")  # (T, ny, nx, L)
    if np.nanmean(prof[..., 0]) > 100:
        prof = prof - 273.15
    fields["z20"] = d20(prof)
    fields["t100"] = (prof * W100).sum(-1) / W100.sum()
    fields["tsub"] = (prof * WSUB).sum(-1) / WSUB.sum()
    if "sst" in fields and np.nanmean(fields["sst"]) > 100:
        fields["sst"] = fields["sst"] - 273.15
    for v, x in fields.items():
        for b, bb in OBOX.items():
            bl, bo = box_index(lat, lon, bb)
            out[f"{src}_{v}_{b}"] = wmean(x[:, bl][:, :, bo], lat[bl]).astype(np.float32)
        if v in ("z20", "tsub", "ssh"):
            with np.errstate(invalid="ignore"):
                out[f"{src}_{v}_zon"] = np.nanmean(x, 1).astype(np.float32)


def emu(run):
    rd = os.path.join(RUNS, run)
    out = {}
    for src, kind in (("p", "predictions"), ("t", "target")):
        fo, fa = f"{rd}/ocean/monthly_mean_{kind}.nc", f"{rd}/atmosphere/monthly_mean_{kind}.nc"
        if not os.path.exists(fo):
            continue
        with netCDF4.Dataset(fo) as do, netCDF4.Dataset(fa) as da:
            lat, lon = do["lat"][:].data, do["lon"][:].data
            la, lo = box_index(lat, lon, BAND)
            s = (0, slice(None), slice(la[0], la[-1] + 1), slice(lo[0], lo[-1] + 1))
            co, ca = _f(do["counts"][0]), _f(da["counts"][0])
            nt = len(co)
            if co[-1] < 0.5 * np.median(co) or ca[-1] < 0.5 * np.median(ca):
                nt -= 1
            vt = do["valid_time"]
            t = netCDF4.num2date(vt[0, :nt], vt.units, vt.calendar)
            ym = np.array([x.year * 12 + x.month - 1 for x in t])
            F = {"sst": _f(do["sst"][s])[:nt], "ssh": _f(do["ssh"][s])[:nt],
                 "prof": np.stack([_f(do[f"temperatureCoarsened_{k}"][s])[:nt] for k in range(NL)], -1)}
            q = 0.0
            for v, sg in zip(FLX, (1, 1, -1, -1, -1)):
                q = q + sg * _f(da[v][s])[:nt]
            F["qnet"] = q
            F["taux"] = -_f(da["TAUX"][s])[:nt]
        series(F, lat[la], lon[lo], src, out)
        out["ym"] = ym
        out["lat"], out["lon"] = lat[la], lon[lo]
    return out


def e3sm(mem):
    if mem == "pi":
        d = glob.glob(f"{E3}/v3.LR.piControl.*/run")[0]
    else:
        d = glob.glob(f"{E3}/v3.LR.historical_{mem}.*/run")[0]
    fd = sorted(glob.glob(f"{d}/*fmeDepthCoarsening5D.*.remapped.nc"))
    acc = {k: [] for k in ("sst", "ssh", "prof", "taux", "qnet")}
    yms = []
    lat = lon = la = lo = None
    for f in fd:
        tag = f.split("fmeDepthCoarsening5D.")[1][:7]
        g = f.replace("fmeDepthCoarsening5D", "fmeDerivedFields5D")
        if not os.path.exists(g):
            continue
        with netCDF4.Dataset(f) as dd, netCDF4.Dataset(g) as dg:
            if lat is None:
                lat, lon = dd["lat"][:].data, dd["lon"][:].data
                la, lo = box_index(lat, lon, BAND)
            s = (slice(None), slice(la[0], la[-1] + 1), slice(lo[0], lo[-1] + 1))
            acc["prof"].append(np.stack([np.nanmean(_f(dd[f"temperatureCoarsened_{k}"][s]), 0) for k in range(NL)], -1))
            acc["sst"].append(np.nanmean(_f(dg["sst"][s]), 0))
            acc["ssh"].append(np.nanmean(_f(dg["ssh"][s]), 0))
            acc["taux"].append(np.nanmean(_f(dg["windStressZonal"][s]), 0))
            acc["qnet"].append(np.nanmean(_f(dg["surfaceHeatFluxTotal"][s]), 0))
        y, m = tag.split("-")
        yms.append(int(y) * 12 + int(m) - 1)
    F = {k: np.array(v) for k, v in acc.items()}
    out = {}
    series(F, lat[la], lon[lo], "t", out)
    out["ym"] = np.array(yms)
    out["lat"], out["lon"] = lat[la], lon[lo]
    return out


def one(r):
    name = "ocn-" + (r.replace(":", "-") if r.startswith("e3sm:") else r)
    path = os.path.join(OUT, name + ".npz")
    if os.path.exists(path):
        return f"skip {r}"
    try:
        o = e3sm(r.split(":")[1]) if r.startswith("e3sm:") else emu(r)
        np.savez_compressed(path, **o)
        return f"ok {r} {len(o['ym'])} months"
    except Exception as e:  # noqa: BLE001
        return f"FAIL {r} {e!r}"


if __name__ == "__main__":
    a = sys.argv[1:]
    npr = 1
    if a and a[0] == "--nproc":
        npr, a = int(a[1]), a[2:]
    os.makedirs(OUT, exist_ok=True)
    with Pool(npr) as p:
        for msg in p.imap_unordered(one, a):
            print(msg, flush=True)
