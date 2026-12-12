"""Write the S2D (seasonal-to-decadal) hindcast configs (fme.coupled.inference) of one SYSTEM.

    python -I eval/s2d/make_s2d.py [SYSTEM] [--set A | --set oos0051,oos0151,oos0251] [--starts 199005,198011]
                                   [--months M] [--configs-dir D] [--runs-dir D]

SYSTEM: eval/common.py naming (default rc3 = the release as shipped: torchcmp/rc3 checkpoints, ramp [2, 8] ON, no 277 K
guard, noise_scale 1.0, OHC additive_profile e-fold 250 m; `-vnoramp` / `-vg277` variants as in the criteria pipeline).

Sets (old campaign protocol, notes/EVAL-INVENTORY.md 3.1; port of O/scripts/s2d_hc/make_configs.py):
  A        variant A, the default: E3SM's FOSIRL S2D initial states (STW swapped from the 0101 tape), 78 starts
           (1 May and 1 Nov, 1980-2018), 10 members (201105: 7) as the samples of one IC file, all run together in one
           process; forcing = historical 0101 (eam.h0 + landfrac5d).
  oos<m>   W1 never-trained members 0051/0151/0251 (O/scripts/deep_w1/make_configs.py): variant P (the member's own
           tape state at each start, 10 samples) and the member's own eam.h0 as atmosphere forcing; 44-45 starts each.
Per start: 24 months = 146 coupled 5-day steps, n_ensemble_per_ic 1, seed 101, monthly-mean files only (the old A-set
output list, needed by eval/s2d/assemble*.py). Nov starts read the ocean forcing (landfrac5d) shifted by -1 day
(restore/old-runs/s2d/ic/forcing/landfrac5d-minus1d): the 5-day grid must contain Nov 1.
Output: <configs-dir>/<set name>/<YYYYMM>.yaml, experiment_dir <runs-dir>/<set name>/<YYYYMM>; set name = SYSTEM for A,
SYSTEM-oos<m> for oos. Defaults eval/s2d/configs, eval/s2d/runs. --months shortens every run (smoke tests; write those
to a separate --configs-dir/--runs-dir).

Restored files (eval/restore/old-runs/s2d/ic, HPSS r3-033-s2d): the A ocean ICs are symlinks into the old campaign's
runs/s2d/ic/full/<ym>/ocean_ic.nc (deleted there); any IC path under the old runs/ is mapped to restore/old-runs/.
"""
import argparse
import math
import os
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import common as C  # noqa: E402

S2D = HERE
CONFIGS = f"{S2D}/configs"
RUNS = f"{S2D}/runs"
RESTORE = f"{C.EVAL}/restore/old-runs"
IC = f"{RESTORE}/s2d/ic"
NOV_FORCING = f"{IC}/forcing/landfrac5d-minus1d"
OLD_RUNS = f"{C.OLD_EXP}/runs"
N_STEPS = 146  # 24 months of 5-day coupled steps (noleap: 730 days)
SEED = 101
OOS_MEMBERS = ("0051", "0151", "0251")

# Monthly-mean outputs of the old A sets (copied from the CFS config of A-B4e3-S/198011): assemble.py needs Tat2m, TS,
# surface_precipitation_rate, TAUX/TAUY (collapse scan); assemble_extra.py needs sst, ice and temperatureCoarsened_0..12.
ATM_NAMES = ["TS", "Tat2m", "PS", "FLUT", "FSUTOA", "surface_precipitation_rate", "frozen_precipitation_rate", "LHFLX",
             "SHFLX", "FSNS", "FLDS", "FLUS", "TAUX", "TAUY", "Qat2m", "FSDS", "Uat10m", "Vat10m", "U_0", "U_1", "U_2",
             "U_3", "U_6", "V_6", "T_0", "STW_0"]
OCN_NAMES = (["sst", "ssh", "ocean_sea_ice_fraction", "iceVolumeTotal", "salinityCoarsened_0"]
             + [f"temperatureCoarsened_{k}" for k in range(19)]
             + ["velocityZonalCoarsened_0", "velocityMeridionalCoarsened_0"])


def remap(path: str) -> str:
    """Restored IC paths: follow a symlink into the old campaign's (deleted) runs/ to its restored copy."""
    p = os.readlink(path) if os.path.islink(path) else path
    if p.startswith(OLD_RUNS + "/"):
        p = RESTORE + p[len(OLD_RUNS):]
    if not os.path.isfile(p):
        raise FileNotFoundError(f"{path} -> {p} (restore it from HPSS r3-033-s2d, see eval/README.md S2D)")
    return p


def starts(set_: str) -> list[str]:
    d = f"{IC}/A" if set_ == "A" else f"{IC}/oos/{set_[3:]}"
    return sorted(s for s in os.listdir(d) if s.isdigit() and len(s) == 6)


def ic_dir(set_: str, ym: str) -> str:
    return f"{IC}/A/{ym}" if set_ == "A" else f"{IC}/oos/{set_[3:]}/{ym}"


def forcing_member(set_: str) -> str:
    return "0101" if set_ == "A" else set_[3:]


def s2d_config(system: dict, set_: str, ym: str, n_steps: int = N_STEPS) -> dict:
    m = forcing_member(set_)
    case = C.MEMBERS[m]["case"]
    run = f"{C.MEMBER_ROOT}/{case}/{C.MEMBERS[m]['segments'][0][0]}"
    d = ic_dir(set_, ym)
    ocean_forcing = NOV_FORCING if ym.endswith("11") else C.LANDFRAC5D
    return {
        "n_coupled_steps": n_steps,
        "coupled_steps_in_memory": 1,
        "seed": SEED,
        "n_ensemble_per_ic": 1,
        "checkpoint_path": C.coupled_checkpoint_block(system),
        "logging": dict(C.LOGGING),
        "initial_condition": {comp: {"path": remap(f"{d}/{comp}_ic.nc")} for comp in ("ocean", "atmosphere")},
        "forcing_loader": {"num_data_workers": 4,
                           "atmosphere": {"dataset": C._eam(run, case)},
                           "ocean": {"dataset": {"data_path": ocean_forcing, "file_pattern": "landfrac5d.*.nc"}}},
        "data_writer": {"atmosphere": {"save_prediction_files": False, "save_monthly_files": True,
                                       "names": list(ATM_NAMES)},
                        "ocean": {"save_prediction_files": False, "save_monthly_files": True,
                                  "names": list(OCN_NAMES)}},
        "aggregator": {"log_global_mean_time_series": True},
    }


def set_name(system: str, set_: str) -> str:
    return system if set_ == "A" else f"{system}-{set_}"


def main(argv=None) -> list[str]:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("system", nargs="?", default="rc3")
    ap.add_argument("--set", default="A", help="A (default) or a comma list of oos0051,oos0151,oos0251")
    ap.add_argument("--starts", default=None, help="comma list of YYYYMM (default: every start of the set)")
    ap.add_argument("--months", type=float, default=None, help="shorten every run to ~M months (smoke tests)")
    ap.add_argument("--configs-dir", default=CONFIGS)
    ap.add_argument("--runs-dir", default=RUNS)
    a = ap.parse_args(argv)
    system = C.parse_system(a.system)
    n_steps = N_STEPS if a.months is None else math.ceil(a.months * 365 / 12 / 5) + 1
    out = []
    for set_ in a.set.split(","):
        if set_ != "A" and set_[3:] not in OOS_MEMBERS:
            sys.exit(f"set {set_!r}: want A or oos0051/oos0151/oos0251")
        sts = starts(set_) if a.starts is None else [s for s in a.starts.split(",") if s in starts(set_)]
        name = set_name(a.system, set_)
        cdir, rdir = os.path.abspath(f"{a.configs_dir}/{name}"), os.path.abspath(f"{a.runs_dir}/{name}")
        hdr = (f"s2d/make_s2d.py {a.system} --set {set_}{'' if a.months is None else f' --months {a.months:g}'}: "
               f"S2D hindcast, all members of the start in one process")
        for ym in sts:
            out.append(C.write_config(ym, s2d_config(system, set_, ym, n_steps), hdr, configs_dir=cdir, runs_dir=rdir))
        print(f"{cdir}: {len(sts)} configs ({n_steps} coupled steps), runs in {rdir}")
    return out


if __name__ == "__main__":
    main()
