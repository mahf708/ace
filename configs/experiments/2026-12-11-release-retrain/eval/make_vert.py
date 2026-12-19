"""Vertical structure of the CO2 and SST responses of the rc3 atmosphere alone (notes/VERTICAL.md has the questions and the reading rules).
Every config is a copy of one that is already scored (same start, seed, forcing); only length and output change, so annual means of years 1-5 must
reproduce the stored run.

long   vert-{x1,x1p65,x2,x4,p1,p2,p4,p4x4}-arc3-s{1,2}: 5 years, monthly means, all 8 layers of T and total water
fast   vertf-{x1,x2,x4,p4}-arc3-s{1..4}: 30 days, 6-hourly
    python -I eval/make_vert.py"""
import os
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import common as C  # noqa: E402

SRC = {"x1": "co2-erf-arc3-x1", "x2": "co2-erf-arc3-x2", "x4": "co2-erf-arc3-x4", "x1p65": "suite-erf-x1p65-arc3", "p1": "suite-pisst-p1-arc3",
       "p2": "suite-pisst-p2-arc3", "p4": "suite-pisst-p4-arc3", "p4x4": "suite-pisst-p4x4-arc3"}
LAYERS = [f"{v}_{k}" for v in ("T", "STW") for k in range(8)]
FAST = ["TS", "Tat2m", "FLUT", "FSUTOA", "FSNS", "FLDS", "FLUS", "LHFLX", "SHFLX", "PS"] + LAYERS


def load(name):
    c = yaml.safe_load(open(f"{C.EVAL}/configs/{name}.yaml"))
    c.pop("experiment_dir")
    return c


if __name__ == "__main__":
    n = 0
    for arm, src in SRC.items():
        for s in (1, 2):
            c = load(f"{src}-s{s}")
            c["n_forward_steps"] = 5 * 365 * C.ATM_STEPS_PER_DAY
            c["data_writer"]["names"] = c["data_writer"]["names"] + LAYERS
            C.write_config(f"vert-{arm}-arc3-s{s}", c, f"make_vert.py: {src}-s{s}, 5 years, with all layers", f"{C.EVAL}/configs", C.RUNS)
            n += 1
    for arm in ("x1", "x2", "x4", "p4"):
        for s in (1, 2, 3, 4):
            c = load(f"{SRC[arm]}-s1")
            c["seed"] = 1000 + s
            c["n_forward_steps"] = 30 * C.ATM_STEPS_PER_DAY
            c["data_writer"].update(save_prediction_files=True, save_monthly_files=False, names=list(FAST))
            C.write_config(f"vertf-{arm}-arc3-s{s}", c, f"make_vert.py: {SRC[arm]}, 30 days, 6-hourly, seed {1000 + s}", f"{C.EVAL}/configs", C.RUNS)
            n += 1
    print(n, "configs")
