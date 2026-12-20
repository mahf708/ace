#!/usr/bin/env python3
"""Recompute published numbers from the archive's own NetCDF files and compare with the manuscript."""
import sys
import numpy as np, xarray as xr
D = sys.argv[1] + "/data/"; ok = True


def chk(n, got, want, tol):
    global ok; g = abs(got - want) <= tol; ok &= g; print("ok  " if g else "FAIL", n, round(float(got), 4), "paper", want)


def annual(v, y0, y1):
    """Month-length weighted annual means (noleap)."""
    w = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31.])
    s = v.isel(time=((v.year >= y0) & (v.year <= y1)).values)
    a = s.values.reshape(s.shape[0], y1 - y0 + 1, 12)
    return (a * w).sum(-1) / 365


tr = lambda a: 10 * np.polyfit(np.arange(a.shape[-1]), a.T, 1)[0]
e = xr.open_dataset(D + "samudrace_ensemble_1950-2063.nc"); a1 = xr.open_dataset(D + "e3smv3_member0101.nc")
m = xr.open_dataset(D + "e3smv3_members.nc"); le = xr.open_dataset(D + "e3smv3_large_ensemble.nc")
g = dict(region="global", surface="all")
chk("SamudrACE T2m trend 1979-2014", tr(annual(e.t2m.sel(g), 1979, 2014)).mean(), .169, .0006)
chk("SamudrACE T2m trend 2015-2063", tr(annual(e.t2m.sel(g), 2015, 2063)).mean(), .380, .0006)
chk("large ensemble T2m trend 1979-2014", tr(le.t2m.sel(year=slice(1979, 2014)).values).mean(), .257, .0006)
out4 = m.sel(member=["0051c", "0151c", "0251c", "0301c"])
chk("out-of-sample T2m trend 2015-2063", tr(annual(out4.t2m.sel(g), 2015, 2063)).mean(), .328, .0006)
chk("in-sample 0101 T2m trend 2015-2063", tr(annual(a1.t2m.sel(g), 2015, 2063)).mean(), .335, .0006)
pe = tr(annual(e.precip.sel(g), 2015, 2063)).mean()
p5 = np.r_[tr(annual(out4.precip.sel(g), 2015, 2063)), tr(annual(a1.precip.sel(g), 2015, 2063))].mean()
chk("precipitation trend ratio 2015-2063", pe / p5, .80, .006)
sep = lambda v: v.isel(time=((v.year >= 1979) & (v.year <= 2014) & (v.month == 9)).values).mean("time").values
chk("SamudrACE September ice area", sep(e.ice_area_nh).mean(), 4.15, .006)
chk("E3SMv3 September ice area, six runs", np.r_[sep(a1.ice_area_nh), sep(m.ice_area_nh)].mean(), 3.45, .006)
chk("E3SMv3 September ice area, out-of-sample", sep(out4.ice_area_nh).mean(), 3.53, .006)
s = xr.open_dataset(D + "hindcast_skill.nc"); print({k: s[k].values.tolist() for k in s.coords if s[k].size < 30})
q = s.init_acc.sel(index="nino34", init_set="max")  # the 36 starts of 1980-2015
for i, w in enumerate((.73, .79)):
    chk(f"Nino3.4 skill, leads 4-9, start month {s.start_month.values[i]}", float(q.isel(start_month=i).sel(lead=slice(4, 9) if s.lead.dtype.kind != "U" else [str(x) for x in range(4, 10)]).mean()), w, .006)
print("ALL OK" if ok else "SOME FAILED"); sys.exit(not ok)
