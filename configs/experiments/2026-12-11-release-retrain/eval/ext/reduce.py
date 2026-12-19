"""Extremes and variability of one 30-year run (1981-2010) -> runs/ens-extremes/red/<name>.npz
   python -I reduce.py e3sm:<member> | run:<name>"""
import os, sys
import numpy as np, netCDF4 as nc
EXP = "/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval"
B = f"{EXP}/ref/extremes/ens-extremes"; NEW = f"{EXP}/ref/extremes/new"  # B = December reference files
kind, name = sys.argv[1].split(":"); NY, Y0 = 30, 1981
out = f"{NEW}/red/{kind}_{name}.npz"; os.makedirs(f"{NEW}/red", exist_ok=True)
if os.path.exists(out): sys.exit()
N = NY * 365
if kind == "e3sm":
    F = {k: np.empty((N, 180, 360), np.float32) for k in ("tmax", "tmin", "tmean", "pr")}
    for i in range(NY):
        d = np.load(f"{B}/e3sm/{name}_{Y0+i}.npz")
        for k in F: F[k][i*365:(i+1)*365] = d[k]
else:
    a = f"{EXP}/runs/suite-{name}/atmosphere"; assert os.path.exists(f"{EXP}/runs/suite-{name}/DONE"), name; F = {}
    off = 360   # days from 1980-01-06 to 1981-01-01 (noleap)
    with nc.Dataset(f"{a}/t2m6h_predictions.nc" if os.path.exists(f"{a}/t2m6h_predictions.nc") else f"{a}/t2m6h.nc") as d:
        v = d["Tat2m"]; i0 = off * 4
        if v.ndim == 4: get = lambda s: np.asarray(v[0, s], np.float32)
        else: get = lambda s: np.asarray(v[s], np.float32)
        vt = d["valid_time"] if "valid_time" in d.variables else d["time"]
        tt = np.asarray(vt[0] if vt.ndim == 2 else vt[:])
        t = nc.num2date(tt[i0:i0+2], vt.units, getattr(vt, "calendar", "noleap")); print(name, t)
        assert (t[0].year, t[0].month, t[0].day, t[0].hour) == (Y0, 1, 1, 6), t
        for k in ("tmax", "tmin", "tmean"): F[k] = np.empty((N, 180, 360), np.float32)
        for i in range(NY):
            x = get(slice(i0 + i*1460, i0 + (i+1)*1460)).reshape(365, 4, 180, 360)
            F["tmax"][i*365:(i+1)*365] = x.max(1); F["tmin"][i*365:(i+1)*365] = x.min(1); F["tmean"][i*365:(i+1)*365] = x.mean(1)
    with nc.Dataset(f"{a}/daily_predictions.nc" if os.path.exists(f"{a}/daily_predictions.nc") else f"{a}/daily.nc") as d:
        v = d["surface_precipitation_rate"]; s = slice(off, off + N)
        F["pr"] = np.asarray(v[0, s] if v.ndim == 4 else v[s], np.float32) * 86400
assert all(np.isfinite(F[k]).all() for k in F)
r = {}; yr = lambda x: x.reshape(NY, 365, 180, 360)
r["TXx"] = yr(F["tmax"]).max(1); r["TNn"] = yr(F["tmin"]).min(1); r["Rx1"] = yr(F["pr"]).max(1)
r["tmean"] = F["tmean"].mean(0); r["prmean"] = F["pr"].mean(0); r["wet"] = (F["pr"] > 1).mean(0)
p = np.sort(F["pr"], 0)[int(0.99 * N)]; r["R99"] = p
# calendar climatology (15-day circular smoothing) and day-to-day / interannual variability by season
T = yr(F["tmean"]); cl = T.mean(0); cl = sum(np.roll(cl, k, 0) for k in range(-7, 8)) / 15
doy = np.arange(365)
SE = {"DJF": (doy < 59) | (doy >= 334), "JJA": (doy >= 151) & (doy < 243)}
yy = np.arange(NY) - (NY - 1) / 2
for s, m in SE.items():
    a = T[:, m] - cl[m]; sm = a.mean(1)
    r[f"sd_day_{s}"] = np.sqrt(((a - sm[:, None]) ** 2).mean((0, 1)))
    b = (yy[:, None, None] * sm).sum(0) / (yy ** 2).sum()
    r[f"sd_ia_{s}"] = (sm - sm.mean(0) - yy[:, None, None] * b).std(0, ddof=2)
# heat waves over land: daily max above the own calendar 90th percentile (15-day window), spells >= 3 days
lf = np.load(f"{B}/landfrac.npy"); J = np.where((lf > 0.5))
X = F["tmax"][:, J[0], J[1]].reshape(NY, 365, -1); hot = np.zeros((N, X.shape[2]), bool); H = hot.reshape(NY, 365, -1)
for d in range(365):
    w = X[:, (d + np.arange(-7, 8)) % 365].reshape(NY * 15, -1)
    H[:, d] = X[:, d] > np.partition(w, int(0.9 * NY * 15), 0)[int(0.9 * NY * 15)]
run = np.zeros_like(hot); run[:-2] = hot[:-2] & hot[1:-1] & hot[2:]
in3 = run.copy(); in3[1:] |= run[:-1]; in3[2:] |= run[:-2]
hw = np.full((180, 360), np.nan, np.float32); hw[J] = in3.sum(0) / NY; r["HWdays"] = hw
L = np.full((180, 360), np.nan, np.float32); st = run.copy(); st[1:] &= ~in3[:-1]; L[J] = in3.sum(0) / np.maximum(st.sum(0), 1); r["HWlen"] = L
# precipitation histogram (log bins), area weighted: land, tropical ocean (20S-20N), global
lat = np.load(f"{B}/lat.npy"); w = np.cos(np.deg2rad(lat))[:, None] * np.ones((180, 360))
bi = np.clip(((np.log10(np.maximum(F["pr"], 1e-9)) + 2) * 50).astype(int) + 1, 0, 300)
for k, m in {"land": (lf > 0.5) & (abs(lat)[:, None] < 60), "tocn": (lf < 0.01) & (abs(lat)[:, None] < 20), "glob": lf > -1}.items():
    ww = np.broadcast_to(w[m], (N, m.sum())); r[f"h_{k}"] = np.bincount(bi[:, m].ravel(), ww.ravel(), 301)
for k in r: r[k] = np.asarray(r[k], np.float64 if k.startswith("h_") else np.float32)
np.savez(out + ".tmp.npz", **r); os.replace(out + ".tmp.npz", out); print("done", out)
