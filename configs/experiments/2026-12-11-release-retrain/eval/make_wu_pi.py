"""Wu et al. (2026, arXiv 2608.10277) SamudrACE-E3SMv3 preindustrial runs matching pi-rc3-m1..m6.

Model, cyclic forcing and settings as shipped (allenai/SamudrACE-E3SMv3): coupled checkpoint with its own correctors, one-year
repeating forcing on its own grid masks. Starting states come from the CFS piControl copy, whose LANDFRAC and ocean masks equal
those of the Wu package (the pm-trintbilin copy used for rc3 was regridded differently, so it must not be fed to this model).
Recipe, checked against the published starting state of year 0425 (check()):
  ocean       5-day mean of 1-6 January; sst in K; ocean_sea_ice_fraction = mean ICEFRAC / (1 - LANDFRAC); labelled at the midpoint
  atmosphere  snapshot of 3 January 12:00; PS, T, STW, U, V through a Legendre-Gauss harmonic round trip; near-surface fields as they are;
              TS = roundtrip(TS) * (1 - OCNFRAC) + sst * OCNFRAC
Every start is labelled 0425-01-03 12:00 so that it lies in the cyclic forcing; true year = label year + (start year - 425).
m1-m4 start 0500/0510/0520/0530 (40 yr), m5, m6 0500 (70 yr), seeds 601-606, as for rc3.

    python -I eval/make_wu_pi.py            (build starting states, check, write configs)
"""
import os

import cftime
import netCDF4 as nc
import numpy as np
import torch
import torch_harmonics as th
import xarray as xr
import yaml

N = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
W = "/pscratch/sd/m/mahf708/wu2026-samudrace-pi"
C = "/global/cfs/cdirs/e3smdata/simulations/v3.LR.piControl.aigo/run/v3.LR.piControl.aigo."
IC = f"{W}/pkg/initial_conditions/SamudrACE-E3SMv3-ICx3-train_%s_ic.nc"
DEPTH = [f"{v}_{k}" for v in ("salinityCoarsened", "temperatureCoarsened", "velocityZonalCoarsened", "velocityMeridionalCoarsened") for k in range(19)]
SMOOTH = ["PS"] + [f"{v}_{k}" for v in ("T", "STW", "U", "V") for k in range(8)]
NEAR = ["Tat2m", "Qat2m", "Uat10m", "Vat10m"]
S = th.RealSHT(180, 360, grid="legendre-gauss").double()
V = th.InverseRealSHT(180, 360, grid="legendre-gauss").double()
LABEL = cftime.DatetimeNoLeap(425, 1, 3, 12)


def arr(x):
    return np.ma.filled(np.ma.masked_invalid(x), np.nan).astype("f8")


def smooth(x):
    return V(S(torch.from_numpy(np.ascontiguousarray(x)))).numpy()


def state(y):
    """(ocean, atmosphere) dicts of 2-D fields for the first coupled step of year y."""
    with xr.open_dataset(IC % "ocean", decode_times=False) as p:
        land = np.asarray(p["LANDFRAC"].values, "f8"); land = land[0] if land.ndim == 3 else land
    o, a = {}, {}

    def five_day(stream, names):
        with nc.Dataset(f"{C}{stream}.{y:04d}-01.remapped.nc") as d:
            b = d["time_bnds"][:]; t0 = (y - 401) * 365
            i = int(np.where((b[:, 0] == t0) & (b[:, 1] == t0 + 5))[0][0])
            return {n: arr(d[n][i]) for n in names}
    o.update(five_day("mpaso.hist.am.fmeDepthCoarsening5D", DEPTH))
    q = five_day("mpaso.hist.am.fmeDerivedFields5D", ["sst", "ssh"]); o["ssh"] = q["ssh"]; o["sst"] = q["sst"] + 273.15
    o["iceVolumeTotal"] = five_day("mpassi.hist.am.fmeSeaiceDerivedFields5D", ["iceVolumeTotal"])["iceVolumeTotal"]
    with nc.Dataset(f"{C}eam.h0.{y:04d}-01.nc") as d:
        t = d["time"][:24] - (y - 1) * 365; k = int(np.where(np.isclose(t, 2.5))[0][0]); w = (t > 0) & (t <= 5 + 1e-6)
        assert w.sum() == 20, (y, t)
        ice = arr(d["ICEFRAC"][:24])[w].mean(0)
        for n in SMOOTH: a[n] = smooth(arr(d[n][k]))
        for n in NEAR: a[n] = arr(d[n][k])
        ts = smooth(arr(d["TS"][k]))
    sea = 1 - land; ok = np.isfinite(o["sst"]) & (sea > 0)
    sic = np.where(ok, np.clip(ice / np.where(sea > 0, sea, 1), 0, 1), np.nan)
    with nc.Dataset(f"{W}/pkg/forcing_data/ocean-forcing-1yr.nc") as d:  # the package's own sea ice masks
        m = {v: np.ma.filled(d["mask_" + v][:], 0) > 0 for v in ("ocean_sea_ice_fraction", "iceVolumeTotal")}
    o["ocean_sea_ice_fraction"] = np.where(m["ocean_sea_ice_fraction"], np.nan_to_num(sic), np.nan)
    o["iceVolumeTotal"] = np.where(m["iceVolumeTotal"], o["iceVolumeTotal"], np.nan)
    # the surface fractions are not part of the starting state: the coupler derives them from the ocean at every step
    ocn = sea * (1 - np.nan_to_num(sic))
    a["TS"] = ts * (1 - ocn) + np.where(ok, o["sst"], ts) * ocn
    return o, a


def check():
    o, a = state(425)
    for name, mine in (("ocean", o), ("atmosphere", a)):
        with xr.open_dataset(IC % name, decode_times=False) as p:
            miss = [v for v in mine if v not in p]; rows = []
            for v, x in mine.items():
                if v in miss: continue
                r = np.asarray(p[v].values, "f8"); r = r[0] if r.ndim == 3 else r
                f = np.isfinite(r) & np.isfinite(x); sd = r[np.isfinite(r)].std() or 1
                rows.append((float(np.sqrt(((r - x)[f] ** 2).mean()) / sd), float(abs(r - x)[f].max()), int((np.isfinite(r) != np.isfinite(x)).sum()), v))
            rows.sort(reverse=True)
            print(name, "not in package:", miss, "\n  worst (rms/sd, max diff, NaN mismatch):", rows[:4], "\n  NaN mismatches:", [(z[3], z[2]) for z in rows if z[2]])
            assert rows[0][0] < 0.02 and not any(z[2] for z in rows), "starting state not reproduced"


def main():
    check()
    os.makedirs(f"{W}/ic", exist_ok=True); os.makedirs(f"{N}/eval/configs/wu-pi", exist_ok=True)
    with nc.Dataset(IC % "ocean") as d: lat, lon = d["lat"][:], d["lon"][:]
    for y in (500, 510, 520, 530):
        for name, s in zip(("ocean", "atmosphere"), state(y)):
            xr.Dataset({v: (("time", "lat", "lon"), x[None].astype("f4")) for v, x in s.items()}, coords={"time": [LABEL], "lat": lat, "lon": lon},
                       attrs={"history": f"eval/make_wu_pi.py: E3SMv3 piControl year {y:04d}, time relabelled to 0425"}).to_netcdf(
                f"{W}/ic/{name}_{y:04d}.nc", encoding={"time": {"units": "days since 0001-01-01", "calendar": "noleap", "dtype": "f8"}})
        print("wrote", y)
    ck = torch.load(f"{W}/pkg/SamudrACE-E3SMv3.tar", map_location="cpu", weights_only=False, mmap=True)["stepper"]["config"]
    out = {c: ck[c]["stepper"]["step"]["config"]["out_names"] for c in ("ocean", "atmosphere")}
    for m, (y, n, seed) in enumerate([(500, 2920, 601), (510, 2920, 602), (520, 2920, 603), (530, 2920, 604), (500, 5110, 605), (500, 5110, 606)], 1):
        with open(f"{N}/eval/runs/pi-rc3-m{m}/config.yaml") as f: ref = yaml.safe_load(f)
        assert ref["n_coupled_steps"] == n and ref["seed"] == seed and ref["loader"]["start_indices"]["times"] == [f"{y:04d}-01-06T00:00:00"], m
        names = {c: [v for v in ref["data_writer"][c]["names"] + (["FSUS"] if c == "atmosphere" else []) if v in out[c]] for c in out}
        if m == 1: print("saved by rc3 but not predicted here:", {c: sorted(set(ref["data_writer"][c]["names"]) - set(names[c])) for c in out})
        fc = lambda f: {"dataset": {"data_path": f"{W}/pkg/forcing_data", "file_pattern": f, "n_repeats": 72}}
        for tag, steps in (("", n), ("-smoke", 146)):
            if tag and m != 1: continue
            cfg = {"experiment_dir": f"{N}/eval/runs/pi-wu-m{m}{tag}", "n_coupled_steps": steps, "coupled_steps_in_memory": 1, "seed": seed,
                   "checkpoint_path": f"{W}/pkg/SamudrACE-E3SMv3.tar", "logging": {"log_to_screen": True, "log_to_wandb": False, "log_to_file": True},
                   "forcing_loader": {"atmosphere": fc("atmosphere-forcing-1yr.nc"), "ocean": fc("ocean-forcing-1yr.nc"), "num_data_workers": 1},
                   "initial_condition": {"ocean": {"path": f"{W}/ic/ocean_{y:04d}.nc"}, "atmosphere": {"path": f"{W}/ic/atmosphere_{y:04d}.nc"}},
                   "data_writer": {c: {"save_prediction_files": False, "save_monthly_files": True, "names": names[c]} for c in names},
                   "aggregator": {"log_global_mean_time_series": True}}
            with open(f"{N}/eval/configs/wu-pi/pi-wu-m{m}{tag}.yaml", "w") as f: yaml.safe_dump(cfg, f, sort_keys=False)
    print("configs written")


if __name__ == "__main__":
    main()
