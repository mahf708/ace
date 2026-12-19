"""Cyclone tracks 1995-2004 of one E3SM member or emulator run, with the detection of v2/daily/tc_track.py unchanged.
   python -I tc_ens.py e3sm:<m>|run:<name>"""
import os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, netCDF4 as nc
EXP = "/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval"; B = f"{EXP}/ref/extremes/ens-extremes"; NEW = f"{EXP}/ref/extremes/new"
sys.path.insert(0, f"{EXP}/ext"); import tc_track as T
kind, name = sys.argv[1].split(":"); os.makedirs(f"{NEW}/red", exist_ok=True); out = f"{NEW}/red/tc_{kind}_{name}.npz"
lat = np.load(f"{B}/lat.npy"); lon = np.arange(360) + 0.5
P = nc.Dataset("/pscratch/sd/m/mahf708/e3sm-members/v3.LR.historical_0101.aigo/run/v3.LR.historical_0101.aigo.eam.h0.1990-01.nc")
lon = np.asarray(P["lon"][:], float); zs = np.asarray(P["PHIS"][0], float) / T.G
mask = (np.abs(lat) <= 50)[:, None] & np.ones((1, 360), bool); V = ("PS", "Uat10m", "Vat10m", "TS")
def one(i):
    if kind == "e3sm":
        d = np.load(f"{B}/e3sm/tc_{name}_{1995+i}.npz"); A = {k: d[k] for k in V}
    else:
        with nc.Dataset(f"{EXP}/runs/suite-{name}/atmosphere/tc6h.nc") as d:
            s = slice(i * 1460, (i + 1) * 1460); A = {k: np.asarray(d[k][0, s] if d[k].ndim == 4 else d[k][s], np.float32) for k in V}
    ws = np.hypot(A["Uat10m"], A["Vat10m"])
    return [T.detect(A["PS"][k], ws[k], A["TS"][k], lat, lon, zs, mask) for k in range(len(ws))]
if __name__ == "__main__":
    if os.path.exists(out): sys.exit()
    with ProcessPoolExecutor(10) as ex: c = sum(ex.map(one, range(10)), [])
    tr = T.stitch(c); g = np.array([t[0] for t in tr]); ag = abs(g[:, 1]); k = (ag >= 5) & (ag <= 25)
    np.savez(out, gen=g, life_wmax=np.array([t[:, 4].max() for t in tr]), life_pmin=np.array([t[:, 3].min() for t in tr]), dur=np.array([(t[-1, 0] - t[0, 0]) / 4 for t in tr]),
             pts=np.concatenate(tr), tid=np.concatenate([np.full(len(t), i) for i, t in enumerate(tr)]))
    print("done", name, "tracks/yr", len(tr) / 10, "genesis 5-25 deg", k.sum() / 10)
