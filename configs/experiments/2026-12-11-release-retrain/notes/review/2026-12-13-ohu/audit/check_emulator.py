"""OHU audit (b): does the scorer's OHU equal the corrector-metric integral of the coupled hfds for one emulator member?

Usage: python -I check_emulator.py <run_dir> <ckpt_geometry.npz> <out_json>

Reads only files the evaluator already wrote:
  ocean/initial_condition.nc (state at the IC label, 1990-01-06) and ocean/restart.nc (state after 2920 steps,
  2030-01-06): OHC in the corrector metric (fme/core/corrector/ocean.py:1233-1247: rho cp sum_k dz_k T_k, NaN -> 0,
  times s, mask_2d, cos-lat weights) and in the scorer metric (eval/metrics.py:68-85,137-151: rho cp sum_k dz_k A_k
  mean_k(T), A_k from the regular-band cell area over finite cells);
  atmosphere/time_mean_diagnostics.nc gen_map-*: the run-mean maps of FSNS, FLDS, FLUS, LHFLX, SHFLX,
  frozen_precipitation_rate, from which the run-mean coupled hfds is rebuilt exactly as the coupler does (linear, so
  the time mean of the combination is the combination of the time means; s is static);
  selection_reduce.npz: the scorer's own annual OHC series (eval/metrics.py:137-151) and OHU (eval/metrics.py:171-173).
"""
import json
import sys

import numpy as np
import xarray as xr

RHO_CP = 1026.0 * 3996.0
A_EARTH = 4 * np.pi * 6371.0e3 ** 2
SEC_YR = 365.0 * 86400.0
LF5D = "/pscratch/sd/m/mahf708/e3sm-hist-inputs/landfrac5d/landfrac5d.1990.nc"
IDEPTH = np.array([0, 20, 30, 40, 50, 80, 110, 140, 170, 230, 410, 530, 1020, 1080, 1720, 1980, 2820, 3380, 4620,
                   6380.0])
DZ = np.diff(IDEPTH)


def main():
    run, geom, out_json = sys.argv[1:4]
    g = np.load(geom)
    lat = g["lat"].astype(np.float64)
    cos = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, 360))
    w = cos / cos.sum()
    mask = np.moveaxis(g["mask"] > 0.5, -1, 0)
    m0 = g["mask_2d"] > 0.5
    s = xr.open_dataset(LF5D)["sea_surface_fraction"].values[0].astype(np.float64)
    ws = w * s * m0
    dz = np.diff(g["idepth"].astype(np.float64))
    assert np.allclose(dz, DZ)

    ic = xr.open_dataset(f"{run}/ocean/initial_condition.nc", decode_times=False)
    rs = xr.open_dataset(f"{run}/ocean/restart.nc", decode_times=False)
    # scorer level areas (eval/metrics.py:_level_areas, from the run's initial condition)
    dl = np.deg2rad(abs(lat[1] - lat[0]))
    band = (A_EARTH / (4 * np.pi)) * (2 * np.pi / 360) * (np.sin(np.deg2rad(lat) + dl / 2)
                                                          - np.sin(np.deg2rad(lat) - dl / 2))
    areas = []
    for k in range(19):
        x = ic[f"temperatureCoarsened_{k}"].values[0]
        areas.append(float((np.isfinite(x) * band[:, None]).sum()))
    areas = np.array(areas)

    def ohc(ds):
        corr = 0.0
        scor = 0.0
        for k in range(19):
            T = ds[f"temperatureCoarsened_{k}"].values[0].astype(np.float64)
            fin = np.isfinite(T)
            corr += RHO_CP * dz[k] * float((np.where(fin, T, 0) * ws * mask[k]).sum())       # J per m2 of Earth
            tm = float((np.where(fin, T, 0) * w).sum() / (w * fin).sum())
            scor += RHO_CP * DZ[k] * areas[k] * tm / A_EARTH                                 # J per m2 of Earth
        return corr, scor

    c0, s0 = ohc(ic)
    c1, s1 = ohc(rs)
    import re
    nsteps = int(re.search(r"^n_coupled_steps: (\d+)", open(f"{run}/config.yaml").read(), re.M).group(1))
    span = nsteps * 5 * 86400.0
    tm = xr.open_dataset(f"{run}/atmosphere/time_mean_diagnostics.nc")
    gm = {v: tm[f"gen_map-{v}"].values.astype(np.float64) for v in
          ("FSNS", "FLDS", "FLUS", "LHFLX", "SHFLX", "frozen_precipitation_rate")}
    comb = gm["FSNS"] + gm["FLDS"] - gm["FLUS"] - gm["LHFLX"] - gm["SHFLX"] - 334000.0 * gm["frozen_precipitation_rate"]
    F = float((comb * ws).sum())
    tgm = {v: tm[f"gen_map-{v}"].values.astype(np.float64) - tm[f"bias_map-{v}"].values.astype(np.float64)
           for v in gm}
    combt = tgm["FSNS"] + tgm["FLDS"] - tgm["FLUS"] - tgm["LHFLX"] - tgm["SHFLX"] \
        - 334000.0 * tgm["frozen_precipitation_rate"]
    Ft = float((combt * ws).sum())
    z = np.load(f"{run}/selection_reduce.npz")
    ohc_p = z["ohc_p"][0]
    ohu_scorer = float((ohc_p[-1] - ohc_p[0]) / ((len(ohc_p) - 1) * SEC_YR) / A_EARTH)
    ohc_t = z["ohc_t"][0]
    ohu_scorer_t = float((ohc_t[-1] - ohc_t[0]) / ((len(ohc_t) - 1) * SEC_YR) / A_EARTH)
    # the scorer's annual series re-expressed in J/m2 Earth, to compare against our scorer-metric replication
    res = {
        "run": run,
        "n_coupled_steps": nsteps,
        "X1_scorer_ohu_annual_first_last": ohu_scorer,
        "X3_scorer_metric_ic_to_end": (s1 - s0) / span,
        "X2_corrector_metric_ic_to_end": (c1 - c0) / span,
        "X4_runmean_coupled_hfds_corrector_weighting": F,
        "E3SM_runmean_coupled_formula_hfds_same_window": Ft,
        "E3SM_scorer_ohu_annual": ohu_scorer_t,
        "scorer_ohc_1990_annual_J_per_m2_earth": float(ohc_p[0] / A_EARTH),
        "scorer_metric_ic_J_per_m2_earth": s0,
        "corrector_metric_ic_J_per_m2_earth": c0,
        "ratio_scorer_to_corrector_dOHC_ic_to_end": (s1 - s0) / (c1 - c0),
        "ws_sum_fraction_of_earth": float(ws.sum()),
    }
    res["X2_minus_X4_corrector_identity"] = res["X2_corrector_metric_ic_to_end"] - F
    res["X3_minus_X2_metric"] = res["X3_scorer_metric_ic_to_end"] - res["X2_corrector_metric_ic_to_end"]
    res["X1_minus_X3_annual_vs_endpoints"] = ohu_scorer - res["X3_scorer_metric_ic_to_end"]
    res["X1_minus_X4_total"] = ohu_scorer - F
    json.dump(res, open(out_json, "w"), indent=1)
    for k, v in res.items():
        print(f"{k:50s} {v:+.4f}" if isinstance(v, float) else f"{k:50s} {v}")


if __name__ == "__main__":
    main()
