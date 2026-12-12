"""Area-weighted global means of the 1-year mean of the monthly predictions, per run; compare
|torch 2.10 - torch 2.14.1| (same seed) against the spread between seeds under one torch version."""
import sys, numpy as np, xarray as xr
runs = {"210s0": "out/t210-73", "2141s0": "out/t2141-73", "210s1": "out/t210-73-seed1", "210s2": "out/t210-73-seed2",
        "2141s1": "out/t2141-73-seed1", "2141s2": "out/t2141-73-seed2"}
VARS = {"atmosphere": ["TS", "Tat2m", "surface_precipitation_rate", "FLUT", "FSUTOA", "PS", "LHFLX"],
        "ocean": ["sst", "ssh", "ocean_sea_ice_fraction", "temperatureCoarsened_0", "temperatureCoarsened_10", "salinityCoarsened_0", "hfds"]}
for comp, vs in VARS.items():
    gm = {}
    for k, p in runs.items():
        ds = xr.open_dataset(f"{p}/{comp}/monthly_mean_predictions.nc")
        w = np.cos(np.deg2rad(ds["lat"])); m = ds.isel(time=slice(0, 12)).mean(("sample", "time"))
        gm[k] = {v: float(m[v].weighted(w).mean(("lat", "lon"), skipna=True)) for v in vs if v in m}
    print(f"== {comp}: 1-yr global mean; version diff (same seed 0) vs seed spread (std of 3 seeds) per torch")
    for v in vs:
        if v not in gm["210s0"]: continue
        dv = abs(gm["210s0"][v] - gm["2141s0"][v])
        s210 = np.std([gm[k][v] for k in ("210s0", "210s1", "210s2")], ddof=1)
        s214 = np.std([gm[k][v] for k in ("2141s0", "2141s1", "2141s2")], ddof=1)
        print(f"  {v:26s} 2.10 {gm['210s0'][v]:12.5g}  2.14.1 {gm['2141s0'][v]:12.5g}  |diff| {dv:9.3g}  seed-std 2.10 {s210:9.3g}  2.14.1 {s214:9.3g}")
