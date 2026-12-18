"""Surface heat-flux damping of Nino SST anomalies: emulated atmosphere vs E3SM member 0101 under the SAME SST.

Runs: co2-aimip-<atm>-hist-s101/102 (1990-2029, 0101 SST/ice, transient CO2). "target" in the same run directory is E3SM 0101.
Monthly means, 480 full months; mean seasonal cycle and linear trend removed. Index = target TS over the Nino box (open ocean, = SST).
Slope of area-mean flux on the index, W m-2 K-1, POSITIVE = heat out of the ocean (damping) or out of the TOA:
  net = LHFLX + SHFLX + (FLUS - FLDS) - FSNS ;  toa = FLUT + FSUTOA
CI: 2-yr block bootstrap, same blocks for emulator and target (paired). Run as a pool task (reads ~1 GB per file).
usage: nino_flux.py [--atms a,b] [--nproc 16]
"""
import argparse, glob, json, os, re
from concurrent.futures import ProcessPoolExecutor
import netCDF4
import numpy as np

E = os.path.dirname(os.path.abspath(__file__))
V = ["LHFLX", "SHFLX", "FLUS", "FLDS", "FSNS", "FLUT", "FSUTOA", "Tat2m", "TS"]
BOX = {"nino34": (-5, 5, 190, 240), "nino3": (-5, 5, 210, 270), "nino4": (-5, 5, 160, 210), "tropics": (-30, 30, 0, 360), "glob": (-90, 90, 0, 360)}
NT = 480
TERMS = {"net": lambda d: d["LHFLX"] + d["SHFLX"] + d["FLUS"] - d["FLDS"] - d["FSNS"], "latent": lambda d: d["LHFLX"], "sensible": lambda d: d["SHFLX"],
         "lw": lambda d: d["FLUS"] - d["FLDS"], "sw": lambda d: -d["FSNS"], "toa": lambda d: d["FLUT"] + d["FSUTOA"], "olr": lambda d: d["FLUT"],
         "toa_sw": lambda d: d["FSUTOA"], "t2m": lambda d: d["Tat2m"]}


def reduce(path):
    out = {}
    with netCDF4.Dataset(path) as nc:
        lat, lon = np.asarray(nc["lat"][:], float), np.asarray(nc["lon"][:], float) % 360
        w0 = np.cos(np.deg2rad(lat))[:, None] * np.ones(lon.size)
        W = {b: w0 * ((lat >= s) & (lat <= n))[:, None] * ((lon >= a) & (lon <= e))[None] for b, (s, n, a, e) in BOX.items()}
        assert nc[V[0]].shape[1] >= NT, path
        for v in V:
            for b in BOX: out[f"{b}/{v}"] = np.empty(NT)
            for t in range(0, NT, 60):
                x = np.ma.filled(nc[v][0, t:t + 60], np.nan).astype(float)
                for b, w in W.items(): out[f"{b}/{v}"][t:t + 60] = (x * w).sum((1, 2)) / w.sum()
    for k, x in out.items(): assert np.isfinite(x).all(), (path, k)
    return out


def anom(x):
    x = (x.reshape(-1, 12) - x.reshape(-1, 12).mean(0)).ravel()
    t = np.arange(x.size) - (x.size - 1) / 2
    return x - t * (t @ x) / (t @ t)


def slope(i, y): i = i - i.mean(); return i @ (y - y.mean()) / (i @ i)


def main():
    p = argparse.ArgumentParser(); p.add_argument("--atms"); p.add_argument("--nproc", type=int, default=16); a = p.parse_args()
    runs = {}
    for d in sorted(glob.glob(f"{E}/runs/co2-aimip-*-hist-s10[12]")):
        m = re.fullmatch(r"co2-aimip-(.+)-hist-s\d+", os.path.basename(d))
        if os.path.exists(f"{d}/DONE") and (not a.atms or m[1] in a.atms.split(",")): runs.setdefault(m[1], []).append(d)
    paths = [f"{d}/monthly_mean_predictions.nc" for r in runs.values() for d in r]
    tp = [f"{r[0]}/monthly_mean_target.nc" for r in list(runs.values())[:2]]   # two copies, to confirm the target is the same
    with ProcessPoolExecutor(a.nproc) as ex: red = dict(zip(paths + tp, ex.map(reduce, paths + tp)))
    T = red[tp[0]]
    for q in tp[1:]:
        for k in T: assert np.allclose(T[k], red[q][k], atol=2e-2), ("targets differ", q, k)
    rng = np.random.default_rng(0)
    B = [np.concatenate([np.arange(24 * b, 24 * b + 24) for b in rng.integers(0, 20, 20)]) for _ in range(2000)]
    res = {"runs": runs, "regions": {}}
    for idx, regs in (("nino34", ["nino34", "tropics", "glob"]), ("nino3", ["nino3"]), ("nino4", ["nino4"])):
        I = anom(T[f"{idx}/TS"])
        for reg in regs:
            for lag in ((0,) if reg in ("nino34", "nino3", "nino4") else (0, 3)):   # lag: flux after the index, months
                i = I[:NT - lag] if lag else I
                blocks = [b[b < i.size] for b in B]
                R = res["regions"][f"{reg}|{idx}|lag{lag}"] = {}
                for term, f in TERMS.items():
                    ser = lambda d: anom(f({v: d[f"{reg}/{v}"] for v in V}))[lag:]
                    yt = ser(T); st = slope(i, yt); bt = np.array([slope(i[b], yt[b]) for b in blocks])
                    warm, cold = i > 0.5, i < -0.5
                    R[term] = {"E3SM": {"slope": st, "ci": np.percentile(bt, [2.5, 97.5]).tolist(), "warm": slope(i[warm], yt[warm]), "cold": slope(i[cold], yt[cold])}}
                    for atm, ds in runs.items():
                        Y = [ser(red[f"{d}/monthly_mean_predictions.nc"]) for d in ds]; ym = np.mean(Y, 0)
                        db = np.array([slope(i[b], ym[b]) for b in blocks]) - bt
                        R[term][atm] = {"slope": slope(i, ym), "seeds": [slope(i, y) for y in Y], "diff": slope(i, ym) - st,
                                        "diff_ci": np.percentile(db, [2.5, 97.5]).tolist(), "warm": slope(i[warm], ym[warm]), "cold": slope(i[cold], ym[cold])}
    json.dump(res, open(f"{E}/results/nino-flux.json", "w"), indent=1)
    L = ["# Nino heat-flux damping under identical SST (eval/nino_flux.py)", "", "W m-2 per K of index (t2m: K/K), positive = heat out. * = 95% paired interval of the difference from E3SM excludes 0.", ""]
    for key, R in res["regions"].items():
        L += [f"## {key} (region, index, lag in months)", "", "| | " + " | ".join(R) + " | net warm / cold |", "|---" * (len(R) + 2) + "|"]
        for s in ["E3SM"] + list(runs):
            c = [f"{R[t][s]['slope']:.2f}" + ("*" if s != "E3SM" and np.prod(R[t][s]["diff_ci"]) > 0 else "") for t in R]
            L.append(f"| {s} | " + " | ".join(c) + f" | {R['net'][s]['warm']:.1f} / {R['net'][s]['cold']:.1f} |")
        e = R["net"]["E3SM"]; L += ["", f"E3SM net 95% CI {e['ci'][0]:.2f} to {e['ci'][1]:.2f}", ""]
    open(f"{E}/results/nino-flux.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
