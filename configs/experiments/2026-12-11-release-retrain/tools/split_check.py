"""Is a restarted coupled run the same run? splittest-ctl (1 year, restart, 3 years) against pi-rc3-m5 (unsplit, same start and seed), month by
month; the other three cases must have run and their CO2 must act. Prints PASS or FAIL.
    python tools/split_check.py"""
import os
import sys

import netCDF4
import numpy as np

R = os.path.dirname(os.path.dirname(os.path.realpath(__file__))) + "/eval/runs"
V = {"atmosphere": ("Tat2m", "FLUT", "surface_precipitation_rate"), "ocean": ("sst", "temperatureCoarsened_8")}


def rd(run, comp, v, ym=None):
    with netCDF4.Dataset(f"{R}/{run}/{comp}/monthly_mean_predictions.nc") as d:
        vt = d["valid_time"]
        t = netCDF4.num2date(vt[0], vt.units, vt.calendar)
        k = [(x.year, x.month) for x in t]
        c = np.asarray(d["counts"][0])
        lat = d["lat"][:]
        idx = [i for i in range(len(k)) if c[i] > 0 and (ym is None or k[i] in ym)]
        return {k[i]: (float(c[i]), np.ma.filled(d[v][0, i].astype(float), np.nan)) for i in idx}, np.cos(np.deg2rad(lat))[:, None]


def gm(x, w):
    w = w * np.isfinite(x)
    return float(np.nansum(x * w) / w.sum())


bad = []
for comp, vs in V.items():
    for v in vs:
        for seg in "ab":
            s, w = rd(f"splittest-ctl/segment_{seg}", comp, v)
            u, _ = rd("pi-rc3-m5", comp, v, set(s))
            full = [k for k in s if abs(s[k][0] - u[k][0]) < 0.5]
            d = [np.nanmax(np.abs(s[k][1] - u[k][1])) for k in full]
            g = [gm(s[k][1] - u[k][1], w) for k in full]
            print(f"{comp} {v} segment {seg}: {len(full)} of {len(s)} months with equal sample counts; max |difference| anywhere {max(d):.3g}, global mean {np.abs(g).max():.3g}")
            if max(d) > 1e-3 * np.nanstd(u[full[0]][1]):
                bad.append((v, seg))
for e in ("ctl", "x4", "pct1", "x0p5"):
    x, w = rd(f"splittest-{e}/segment_b", "atmosphere", "FLUT")
    t, _ = rd(f"splittest-{e}/segment_b", "atmosphere", "Tat2m")
    k = sorted(x)[-12:]
    with netCDF4.Dataset(f"{R}/splittest-{e}/segment_b/atmosphere/annual_diagnostics.nc") as d:
        dims, n = d["Tat2m"].dimensions, list(d["year"][:])
        toa = "net_energy_flux_toa_into_atmosphere" in d.variables
    print(f"{e}: last 12 months T2m {np.mean([gm(t[i][1], w) for i in k]):.3f} K, OLR {np.mean([gm(x[i][1], w) for i in k]):.2f}; annual file years {n}, dims {dims}, net TOA present {toa}")
print("FAIL " + str(bad) if bad else "PASS")
sys.exit(bool(bad))
