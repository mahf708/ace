"""Steadiness of the six preindustrial runs against E3SM piControl over the same years (annual_diagnostics.nc, source 0/1).
Optional argument: the system token (default rc3; rc4 is axS1e4-orc3). First two years dropped. Trend per century (OLS), 95% interval from AR(1)-adjusted residuals. Prints source order check."""
import json
import sys
import netCDF4 as nc, numpy as np
SYS = sys.argv[1] if len(sys.argv) > 1 else "rc3"
R = f"eval/runs/pi-{SYS}-m%d/%s/annual_diagnostics.nc"
AT = {"t2m K": "Tat2m", "precip": "surface_precipitation_rate", "OLR": "FLUT", "SW up": "FSUTOA", "net TOA*": "net_energy_flux_toa_into_atmosphere", "TWP": "total_water_path"}
OC = {"sst K": "sst", "ice frac": "ocean_sea_ice_fraction", "ice vol": "iceVolumeTotal", **{f"T lev{k}": f"temperatureCoarsened_{k}" for k in (0, 8, 11, 14, 16, 18)}, "S lev0": "salinityCoarsened_0", "S lev14": "salinityCoarsened_14"}
def tr(x):
    t = np.arange(len(x)); b, a = np.polyfit(t, x, 1); r = x - a - b * t
    p = np.clip(np.corrcoef(r[1:], r[:-1])[0, 1], 0, .95); n = max(len(x) * (1 - p) / (1 + p), 3)
    return b * 100, 196 * np.sqrt((r ** 2).sum() / (n - 2) / ((t - t.mean()) ** 2).sum()) if n > 3 else np.inf, r.std(ddof=2)
D = {}
for c, V in (("atmosphere", AT), ("ocean", OC)):
    for m in range(1, 7):
        with nc.Dataset(R % (m, c)) as d:
            D[m, c] = ([str(z) for z in d["source"][:]], {v: np.ma.filled(d[v][:, 0], np.nan).astype(float) for v in V.values() if v in d.variables})
out = {}
for c, V in (("atmosphere", AT), ("ocean", OC)):
    for q, v in V.items():
        rows = []
        for m in range(1, 7):
            s, d = D[m, c]
            if v not in d: continue
            x = d[v]
            ok = np.isfinite(x).all(0); ok[:2] = False
            ip = [i for i, z in enumerate(s) if "pred" in z or "gen" in z][0]
            pr, tg = x[ip][ok], x[1 - ip][ok]
            rows.append((m, ok.sum(), pr.mean(), tg.mean(), *tr(pr), *tr(tg))); out[f"{q} m{m}"] = [float(z) for z in rows[-1]]
        if not rows: print(q, v, "missing"); continue
        a = np.array(rows)
        print(f"{q:9s} mean {a[:,2].mean():.5g} | {a[:,3].mean():.5g}  trend/century emul: " + " ".join(f"{z[4]:+.3g}±{z[5]:.2g}" for z in rows) + " || E3SM: " + " ".join(f"{z[7]:+.3g}" for z in rows) + f" || sd {a[:,6].mean():.3g} | {a[:,9].mean():.3g}")
print("n years", [int(out[f't2m K m{m}'][1]) for m in range(1, 7)], "sources", s)
json.dump(out, open(f"eval/results/pi-steady-{SYS}.json", "w"), indent=1)
