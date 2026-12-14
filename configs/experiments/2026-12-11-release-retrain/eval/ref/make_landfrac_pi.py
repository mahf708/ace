"""landfrac5d on the E3SM piControl 5-day ocean axis (take-2 / pm-trintbilin piControl restored to
/pscratch/sd/m/mahf708/e3sm-members/v3.LR.piControl.aigo.pm-trintbilin/run, 0500-01 .. 0571-01), for the coupled
piControl runs of eval/make_long.py (port of O/scripts/picontrol/make_landfrac5d.py, 11-27).

The coupled ocean merges landfrac5d (LANDFRAC, sea_surface_fraction, atmosphere_flux_fraction on the 5-day axis; merge
members must share sample times), which exists only for 1940-2065. The three fields are time-invariant there, and the
piControl LANDFRAC equals the historical one (checked below, as in the old script), so the piControl files are the
1990 fields broadcast onto the piControl fmeDerivedFields5D times. Writes eval/ref/landfrac5d-pi/landfrac5d.<yyyy>.nc;
existing files are kept (re-run fills gaps only).

    python -I eval/ref/make_landfrac_pi.py [Y0 Y1]      (default 500 571)
(The CFS copy e3smdata/simulations/v3.LR.piControl.aigo fails the LANDFRAC check: different EAM remap.)
"""
import glob
import os
import sys

import numpy as np
import xarray as xr

OUT = os.path.join(os.path.dirname(os.path.realpath(__file__)), "landfrac5d-pi")
PIC = "/pscratch/sd/m/mahf708/e3sm-members/v3.LR.piControl.aigo.pm-trintbilin/run"
CASE = "v3.LR.piControl.aigo"
HIST = "/pscratch/sd/m/mahf708/e3sm-hist-inputs/landfrac5d/landfrac5d.1990.nc"


def main():
    y0, y1 = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) == 3 else (500, 570)  # MPAS 5-day data end 0570-12-27
    os.makedirs(OUT, exist_ok=True)
    h = xr.open_dataset(HIST, decode_times=False)
    fields = {}
    for v in h.data_vars:
        a = h[v].values
        assert float(np.abs(a.max(0) - a.min(0)).max()) == 0.0, f"{v} is not time-invariant in {HIST}"
        fields[v] = (a[0].astype("float32"), dict(h[v].attrs))
    with xr.open_dataset(f"{PIC}/{CASE}.eam.h0.{y0:04d}-01.nc", decode_times=False) as pe:
        d = float(np.abs(pe["LANDFRAC"].isel(time=0).clip(0, 1).values - fields["LANDFRAC"][0]).max())
    assert d == 0.0, f"piControl LANDFRAC differs from historical by {d}"
    n = 0
    for y in range(y0, y1 + 1):
        dst = f"{OUT}/landfrac5d.{y:04d}.nc"
        if os.path.exists(dst):
            continue
        files = sorted(glob.glob(f"{PIC}/{CASE}.mpaso.hist.am.fmeDerivedFields5D.{y:04d}-*.remapped.nc"))
        assert files, y
        t = []
        for f in files:
            with xr.open_dataset(f, decode_times=xr.coders.CFDatetimeCoder(use_cftime=True)) as ds:
                t.append(ds["time"].values)
        t = np.concatenate(t)
        assert len(t) == 73 or y == y1, (y, len(t))
        ds = xr.Dataset({v: (("time", "lat", "lon"), np.broadcast_to(a, (len(t),) + a.shape), at)
                         for v, (a, at) in fields.items()},
                        coords={"time": t, "lat": h["lat"], "lon": h["lon"]})
        ds.attrs["history"] = "eval/ref/make_landfrac_pi.py: historical landfrac5d.1990 fields (time-invariant) on piControl times"
        tmp = dst + ".tmp"
        ds.to_netcdf(tmp, encoding={"time": {"units": f"days since {y:04d}-01-01 00:00:00", "calendar": "noleap"},
                                    **{v: {"zlib": True, "complevel": 4} for v in fields}})
        os.replace(tmp, dst)
        n += 1
        print(y, len(t), str(t[0]), str(t[-1]), flush=True)
    print(f"wrote {n} files to {OUT}")


if __name__ == "__main__":
    main()
