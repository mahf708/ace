"""Write the per-epoch screening-gate configs of the old campaign, for this campaign's checkpoints and member data.

    python -I eval/make_gates.py atm <tok> [--only alone,probe,l6] [--years Y] [--days D]
        tok = rc3 or <seed>e<epoch> (runs/atm-s<seed> EMA epoch); tag a<tok>, e.g. a1e10
        gate-a<tok>-alone-10y        fme.ace.evaluator, 10 yr (14600 steps) from 0101 1990-01-06, E3SM SST/ice held
        sstprobe-a<tok>-{p0,p1,m1}   the same for 2 yr (2920 steps), seed 950, SST +0 / +1 / -1 K (sea ice held):
                                     damping = (p1 - m1)/2 of LHFLX+SHFLX+FLUS-FLDS-FSNS, days 365-730
        l6-a<tok>-co2x{1.0,1.2}      10 days (40 steps) from 1985-07-01, seed 1, global_mean_co2 x1.0 / x1.2
    python -I eval/make_gates.py ocn <tok> [--years Y]
        tok = rc3, <seed>e<epoch> (ocn-s<seed>) or nr<seed>e<epoch> (ocn-noramp-s<seed>); tag o<tok>
        gate-o<tok>-alone-10y-r      fme.ace.evaluator, 730 steps from 0101 1990-01-06 with E3SM 5-day fluxes, and
                                     stepper_override = the release's ocean settings (common.ocean_stepper_override:
                                     ramp [2, 8] ON, no 277 K guard, noise_scale 1.0), as in the coupled runs.
                                     The earlier gate-o<tok>-alone-10y runs (12-12, results gates-o<tok>.json) had no
                                     override: each checkpoint ran its own training corrector, i.e. orc3 and
                                     ocn-noramp-s* WITHOUT the ramp, ocn-s* with it. Kept for reference.
    python -I eval/make_gates.py cpl <SYSTEM> [--years Y]
        cpl-<SYSTEM>-10y             fme.coupled.evaluator, 10 yr from 0101 1990-01-06, seed 101, the SYSTEM's own
                                     ocean and inference settings (the old gate used a fixed reference ocean with
                                     hfds offset -0.57 and unaccounted heating -0.25; here the candidate pair runs as
                                     it would ship)
--years / --days shorten runs (smoke tests; use a separate --configs-dir / --runs-dir).
Configs: eval/configs/<name>.yaml, runs: eval/runs/<name>/ (defaults). Scored by eval/gates.py.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import common as C  # noqa: E402
from make_ens import coupled_config  # noqa: E402

ALONE_NAMES = ["TS", "Tat2m", "LHFLX", "SHFLX", "TAUX", "TAUY", "FLUT", "FSUTOA", "FSNS", "FLDS", "FLUS",
               "surface_precipitation_rate", "PS"]
OCN_NAMES = ["sst", "ocean_sea_ice_fraction"] + [f"temperatureCoarsened_{k}" for k in range(19)]
CPL_MONTHLY = {"ocean": ["sst", "ocean_sea_ice_fraction"],
               "atmosphere": ["Tat2m", "TS", "FSNS", "FLDS", "FLUS", "LHFLX", "SHFLX", "TAUX", "TAUY", "FSUTOA", "FLUT"]}
GATE_START, GATE_MEMBER = "1990-01-06T00:00:00", "0101"
L6_START = "1985-07-01T00:00:00"
PROBES = {"p0": 0.0, "p1": 1.0, "m1": -1.0}


def atm_alone(ckpt: str, years: float, t0: str = GATE_START) -> dict:
    return {"n_forward_steps": int(round(years * 365 * C.ATM_STEPS_PER_DAY)), "forward_steps_in_memory": 20,
            "checkpoint_path": ckpt, "logging": dict(C.LOGGING), "loader": C.atm_alone_loader(GATE_MEMBER, t0, years),
            "data_writer": {"save_prediction_files": False, "save_monthly_files": True, "names": list(ALONE_NAMES)}}


def atm_gates(tok: str, only: set, years: float, days: float | None, cd: str, rd: str,
              l6_seeds: tuple = (1,)) -> list[str]:
    ckpt, tag, out = C.atm_ckpt(tok), f"a{tok}", []
    if "alone" in only:
        out.append(C.write_config(f"gate-{tag}-alone-10y", atm_alone(ckpt, years),
                                  f"make_gates.py atm {tok}: atmosphere alone, {years:g} yr", cd, rd))
    if "probe" in only:
        for p, dk in PROBES.items():
            c = atm_alone(ckpt, 2.0)
            c["n_forward_steps"] = int(round((days or 730) * C.ATM_STEPS_PER_DAY))
            c["seed"] = 950
            c["data_writer"]["save_monthly_files"] = False
            (sst,) = [m for m in c["loader"]["dataset"]["source"]["merge"] if "sst" in m.get("overwrite", {}).get("add_scalar", {})]
            sst["overwrite"]["add_scalar"]["sst"] = 273.15 + dk
            out.append(C.write_config(f"sstprobe-{tag}-{p}", c, f"make_gates.py atm {tok}: fixed-SST probe {dk:+g} K, "
                                      f"{c['n_forward_steps']} steps, seed 950", cd, rd))
    if "l6" in only:
        # Seed 1 is the gate. Extra seeds (--l6-seeds) measure the noise spread of L6: l6-<tag>n<seed>-<arm>.
        for seed in l6_seeds:
            name = tag if seed == 1 else f"{tag}n{seed}"
            for arm, scale in (("co2x1.0", 1.0), ("co2x1.2", 1.2)):
                c = atm_alone(ckpt, 1.0, L6_START)
                c["n_forward_steps"] = int(round((days or 10) * C.ATM_STEPS_PER_DAY))
                c["seed"] = seed  # the same noise in both arms: differences are the CO2 response
                c["loader"]["dataset"]["base"]["overwrite"]["multiply_scalar"]["global_mean_co2"] = scale
                c["data_writer"] = {"save_prediction_files": True, "save_monthly_files": False,
                                    "names": ["Tat2m", "TS"]}
                out.append(C.write_config(f"l6-{name}-{arm}", c, f"make_gates.py atm {tok}: CO2 probe L6 {arm}, "
                                          f"{c['n_forward_steps']} steps from {L6_START}, seed {seed}", cd, rd))
    return out


OCN_GATE_SUFFIX = "-r"  # gate-o<tok>-alone-10y-r: release ocean settings via stepper_override (12-12 rerun)


def ocn_gate(tok: str, years: float, cd: str, rd: str) -> list[str]:
    c = {"n_forward_steps": int(round(years * C.STEPS_PER_YEAR)), "forward_steps_in_memory": 10,
         "checkpoint_path": C.ocn_ckpt(tok), "stepper_override": C.ocean_stepper_override(),
         "logging": dict(C.LOGGING),
         "loader": C.ocn_alone_loader(GATE_MEMBER, GATE_START, years),
         "data_writer": {"save_prediction_files": False, "save_monthly_files": True, "names": list(OCN_NAMES)}}
    return [C.write_config(f"gate-o{tok}-alone-10y{OCN_GATE_SUFFIX}", c,
                           f"make_gates.py ocn {tok}: ocean alone, {years:g} yr; inference settings = rc3 as shipped "
                           "(stepper_override: ramp [2, 8] ON, no 277 K guard, noise_scale 1.0, OHC e-fold 250 m)",
                           cd, rd)]


def cpl_gate(system: str, years: float, cd: str, rd: str, seeds: tuple = (101,)) -> list[str]:
    # Seed 101 is the screen itself (cpl-<SYSTEM>-10y). Extra noise seeds replicate it for paired noise estimates:
    # cpl-<SYSTEM>-n<seed>-10y, scored as `gates.py cpl <SYSTEM>-n<seed>`.
    s = C.parse_system(system)
    out = []
    for seed in seeds:
        c = coupled_config(s, GATE_MEMBER, GATE_START, years, seed, monthly=CPL_MONTHLY)
        name = f"cpl-{system}-10y" if seed == 101 else f"cpl-{system}-n{seed}-10y"
        out.append(C.write_config(name, c, f"make_gates.py cpl {system}: coupled screen, {years:g} yr, seed {seed}", cd, rd))
    return out


def main(argv=None) -> list[str]:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("kind", choices=("atm", "ocn", "cpl"))
    ap.add_argument("tok", nargs="+", help="atm/ocn tokens or SYSTEM names")
    ap.add_argument("--only", default="alone,probe,l6")
    ap.add_argument("--years", type=float, default=10.0)
    ap.add_argument("--days", type=float, default=None, help="probe/L6 length in days (default 730 / 10)")
    ap.add_argument("--configs-dir", default=C.CONFIGS)
    ap.add_argument("--runs-dir", default=C.RUNS)
    ap.add_argument("--l6-seeds", default="1", help="comma list of L6 noise seeds (1 = the gate itself)")
    ap.add_argument("--cpl-seeds", default="101", help="comma list of coupled-screen noise seeds (101 = the screen itself)")
    a = ap.parse_args(argv)
    out = []
    for t in a.tok:
        if a.kind == "atm":
            out += atm_gates(t, set(a.only.split(",")), a.years, a.days, a.configs_dir, a.runs_dir,
                             tuple(int(x) for x in a.l6_seeds.split(",")))
        elif a.kind == "ocn":
            out += ocn_gate(t, a.years, a.configs_dir, a.runs_dir)
        else:
            out += cpl_gate(t, a.years, a.configs_dir, a.runs_dir, tuple(int(x) for x in a.cpl_seeds.split(",")))
    for p in out:
        print(p)
    return out


if __name__ == "__main__":
    main()
