#!/usr/bin/env python3
"""Prescribed-SST land-warming test on the manuscript's common period (rule of 12-18): the aimip arm of eval/make_co2.py with
E3SM 0101 SST and sea ice for 1979-2014 instead of 1990-2029. hist = E3SM CO2; held = CO2 of the first 1979-01 record. 4 seeds.
    python -I eval/make_aimip79.py"""
import os
import sys

import netCDF4

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import common as C  # noqa: E402
import make_co2 as M  # noqa: E402

START, YEARS, SEEDS = "1979-01-06T00:00:00", 36.0, (101, 102, 103, 104)
with netCDF4.Dataset("/pscratch/sd/m/mahf708/e3sm-members/v3.LR.historical_0101.aigo/run/v3.LR.historical_0101.aigo.eam.h0.1979-01.nc") as d:
    HELD = float(d["co2vmr"][0])
for arm in ("hist", "held"):
    for s in SEEDS:
        c = M.atm_alone(C.atm_ckpt("rc3"), YEARS, START)
        c["n_forward_steps"] = int(round(YEARS * 365 * C.ATM_STEPS_PER_DAY))
        c["seed"] = s
        c["data_writer"] = {"save_prediction_files": False, "save_monthly_files": True, "names": list(M.AIMIP_MONTHLY)}
        if arm == "held":
            c["loader"]["dataset"]["base"]["overwrite"]["constant"] = {"global_mean_co2": HELD}
        print(C.write_config(f"suite-aimip79-{arm}-arc3-s{s}", c, f"make_aimip79.py: 0101 SST/ice 1979-2014, CO2 {arm} ({HELD * 1e6:.1f} ppm if held), seed {s}"))
