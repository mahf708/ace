"""Write the CO2-response battery of the old campaign for one atmosphere checkpoint (scored by eval/co2.py).

    python -I eval/make_co2.py <tok> [...] [--only aimip,step,erf,p4k] [--smoke] [--configs-dir D] [--runs-dir D]
        tok = rc3, <seed>e<epoch> (runs/atm-s<seed>) or an OLD_ATM token (E66S06e9); tag a<tok>

All runs are fme.ace.evaluator (atmosphere alone, SST and sea ice prescribed). Old sources in brackets
(O = the old campaign dir, common.OLD_EXP); deviations in eval/README.md section 6.

  1 aimip  co2-aimip-a<tok>-{hist,held}-s{101,102}   [O/scripts/deficit/make_amip.py "DEF" arms, scored by
           O/scripts/aimip/analyze.py (PREREG-AIMIP-CONSISTENCY-20261208 W40)]: E3SM 0101 SST/ice, 40 yr
           (58400 steps) from 1990-01-06, seeds 101/102; hist = E3SM co2vmr, held = global_mean_co2 constant
           3.5407e-4 (0101 eam.h0 1990-01 first record) via base.overwrite.constant. Monthly maps (old DEF list).
  2 step   co2-step-a<tok>-ic<i>-{ctl,co2x1.2,co2x2,co2x4,sst1}   [O/scripts/lit1206/grad_co2_sst.py]: 8 ICs
           (1991/1996/2001/2006 Jan 16 and Jul 15, 0101), seed 7000+i in every arm of an IC, 240 steps (60 days;
           old 56), global_mean_co2 x1.2 / x2 / x4 at load time (x2, x4 new: linearity) or SST +1 K; 6-hourly
           Tat2m/TS prediction files.
  3 erf    co2-erf-a<tok>-x{0p5,1,1p25,1p5,2,4}-s{1,2}   [O/scripts/idealized_co2/make_configs5.erf10 via
           make_configs2.alone_base]: E3SM piControl SST/ice (v3.LR.piControl.aigo, read from CFS; the old copy
           on scratch is gone), 10 yr (14600 steps) from 0500-01-06, seeds 1001/1002, piControl co2vmr x k.
  5 piclim co2-piclim-a<tok>-y<YYYY>-s{1,2} (new 12-15; manuscript fig05c): the ERF setup (piControl SST/ice, 10 yr
           from 0500-01-06, seeds 1001/1002) with global_mean_co2 = the 0101 annual-mean CO2 of year YYYY (PICLIM_CO2;
           y1850 = piControl CO2). Scored as ERF rungs against y1850: the rc3 land T2m at preindustrial SST and that
           year's CO2, the like-for-like counterpart of E3SM piClim-histall/histGHG (preindustrial SST, evolving forcing).
  6 pichist co2-pichist{1940,1850}-a<tok>-{hist,held}-s{1,2} (new 12-15; manuscript fig05c, supersedes the piclim
           ladder): ACE on piControl SST/ice (0401-0531 on CFS), global_mean_co2 = E3SM inputdata CO2 on the piControl
           axis (eval/make_pichist_forcing.py), seeds 1101/1102 (same in both arms). 1940: start 0440 = 1940, 85 yr to
           2025, held at 1940 (311.357 ppm, in the training range). 1850: start 0401 = 1850, 129 yr to 1979 (the SST/ice
           on disk ends 0531), held = piControl 284.317 ppm. hist - held = the transient fast response to historical CO2
           at preindustrial SST, like E3SM piClim-histall minus piClim-control.
  4 p4k    co2-p4k-a<tok>-{p0,p4}-s{1..4}   [O/configs/sstprobe5-Scft-B4-e3-p{0,4}-s{1..4}.yaml]: 0101 SST
           +0 / +4 K (sea ice held), 5 yr (7300 steps) from 1990-01-06, seeds 951-954, no monthly files.

  7 p4kt   co2-p4kt-a<tok>-{p0,p4}-s{1..4} (12-19): the TUNING copy of p4k for post-training (notes/POSTTRAIN-BASELINE.md
           section 6): out-of-sample member 0051 from 2000-01-06, seeds 961-964. p4k itself is for judging only.
  8 inrt   co2-inrt-a<tok>-{lo,hi}-s{1..4} (12-19): the CO2 TUNING case: fixed CO2 at the 1950-62 and 2005-19 means (inside
           the training range, no major eruptions) on piControl SST/ice, 10 yr from 0510-01-06, seeds 1003-1006. Reference:
           piClim-histall, eval/results/posttrain-co2-reference.json.

--smoke: short versions for a 1-node debug test (aimip hist/held s101 1 yr; step = the old 14-day design for
8 ICs ctl + co2x1.2, plus IC 0 x2/x4/sst; erf x1/x1p25/x4 s1 1 yr; p4k p0/p4 s1 1 yr). Use separate dirs.
"""
import argparse
import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import common as C  # noqa: E402
from make_gates import ALONE_NAMES, GATE_START, atm_alone  # noqa: E402

HEADER = "make_co2.py"
AIMIP_START, AIMIP_YEARS, AIMIP_SEEDS = "1990-01-06T00:00:00", 40.0, (101, 102)
CO2_HELD_1990 = 0.00035407293701171874  # O/scripts/deficit/make_amip.py CO2_HELD[1990]
AIMIP_MONTHLY = ["Tat2m", "TS", "FLUT", "FSUTOA", "SOLIN", "FSNS", "FSDS", "FLDS", "FLUS", "LHFLX", "SHFLX", "PS",
                 "total_water_path"]
STEP_ICS = [f"{y}-{md}T00:00:00" for y in (1991, 1996, 2001, 2006) for md in ("01-16", "07-15")]
STEP_ARMS = {"ctl": None, "co2x1.2": 1.2, "co2x2": 2.0, "co2x4": 4.0, "sst1": "sst"}
STEP_STEPS = 240
PIC_RUN = "/global/cfs/cdirs/e3smdata/simulations/v3.LR.piControl.aigo/run"
PIC_CASE = "v3.LR.piControl.aigo"
PIC_START = "0500-01-06T00:00:00"
ERF_K = {"x0p5": 0.5, "x1": 1.0, "x1p25": 1.25, "x1p5": 1.5, "x2": 2.0, "x4": 4.0}
ERF_SEEDS = {1: 1001, 2: 1002}
ERF_NAMES = ["TS", "Tat2m", "Qat2m", "PS", "FLUT", "FSUTOA", "FSNS", "FLDS", "FLUS", "FSDS", "LHFLX", "SHFLX",
             "surface_precipitation_rate", "frozen_precipitation_rate", "TAUX", "TAUY", "DTENDTTW"]
P4K = {"p0": 0.0, "p4": 4.0}
P4K_SEEDS = {1: 951, 2: 952, 3: 953, 4: 954}
P4K_ARMS = {**P4K, "p2": 2.0}  # p2 only on request (--p4k-arms p2); its control is the same-seed p0 run
P4K_USE: tuple = ()  # --p4k-arms: restrict the arms (empty = p0,p4)


def _sst_entry(cfg):
    (m,) = [m for m in cfg["loader"]["dataset"]["source"]["merge"] if "sst" in m.get("overwrite", {}).get("add_scalar", {})]
    return m


def aimip(tok, cd, rd, smoke):
    out = []
    years = 1.0 if smoke else AIMIP_YEARS
    for arm in ("hist", "held"):
        for seed in AIMIP_SEEDS[:1] if smoke else AIMIP_SEEDS:
            c = atm_alone(C.atm_ckpt(tok), AIMIP_YEARS, AIMIP_START)
            c["n_forward_steps"] = int(round(years * 365 * C.ATM_STEPS_PER_DAY))
            c["seed"] = seed
            c["data_writer"] = {"save_prediction_files": False, "save_monthly_files": True, "names": list(AIMIP_MONTHLY)}
            if arm == "held":
                c["loader"]["dataset"]["base"]["overwrite"]["constant"] = {"global_mean_co2": CO2_HELD_1990}
            out.append(C.write_config(f"co2-aimip-a{tok}-{arm}-s{seed}", c,
                                      f"{HEADER} {tok}: AIMIP-style W40 arm {arm} (CO2 {'held 1990' if arm == 'held' else 'E3SM'}),"
                                      f" 0101 SST/ice, {c['n_forward_steps']} steps from 1990-01-06, seed {seed}", cd, rd))
    return out


def step(tok, cd, rd, smoke):
    out = []
    for i, ic in enumerate(STEP_ICS):
        for arm, how in STEP_ARMS.items():
            if smoke and arm not in ("ctl", "co2x1.2") and i != 0:
                continue
            c = atm_alone(C.atm_ckpt(tok), 1.0, ic)
            c["n_forward_steps"] = 56 if smoke else STEP_STEPS
            c["forward_steps_in_memory"] = 8
            c["seed"] = 7000 + i  # the same noise in every arm of one IC
            if how == "sst":
                _sst_entry(c)["overwrite"]["add_scalar"]["sst"] = 273.15 + 1.0
            elif how is not None:
                c["loader"]["dataset"]["base"]["overwrite"]["multiply_scalar"]["global_mean_co2"] = how
            c["data_writer"] = {"save_prediction_files": True, "save_monthly_files": False, "names": ["Tat2m", "TS"]}
            out.append(C.write_config(f"co2-step-a{tok}-ic{i}-{arm}", c,
                                      f"{HEADER} {tok}: fixed-SST step {arm}, IC {ic}, {c['n_forward_steps']} steps,"
                                      f" seed {7000 + i}", cd, rd))
    return out


def pic_loader():
    """ACE alone on E3SM piControl SST/ice (O/scripts/idealized_co2/make_configs2.alone_base): eam.h0 0500-0529,
    MPAS 0500-0579 (the held source must cover every base time; the CFS run has 0401-0531)."""
    eam = C._eam(PIC_RUN, PIC_CASE)
    eam["file_pattern"] = f"{PIC_CASE}.eam.h0.05[0-2][0-9]-*.nc"
    mp = C._mpas(PIC_RUN, PIC_CASE, C.LANDFRAC5D)
    sst, ice = mp[1], mp[2]
    sst["file_pattern"] = f"{PIC_CASE}.mpaso.hist.am.fmeDerivedFields5D.05[0-7][0-9]-*.remapped.nc"
    ice["file_pattern"] = f"{PIC_CASE}.mpassi.hist.am.fmeSeaiceDerivedFields5D.05[0-7][0-9]-*.remapped.nc"
    return {"dataset": {"base": eam, "source": {"merge": [sst, ice]}, "names": ["sst", "ocean_sea_ice_fraction"],
                        "mode": "hold",
                        "surface_fractions": {"land_fraction_name": "LANDFRAC", "ocean_fraction_name": "OCNFRAC",
                                              "sea_ice_fraction_name": "ocean_sea_ice_fraction",
                                              "sea_ice_fraction_name_in_atmosphere": "ICEFRAC",
                                              "sea_surface_temperature_name": "sst"}},
            "start_indices": {"times": [PIC_START]}, "num_data_workers": 4}


def erf(tok, cd, rd, smoke):
    out = []
    years = 1.0 if smoke else 10.0
    for s, seed in ERF_SEEDS.items():
        if smoke and s != 1:
            continue
        for tag, k in ERF_K.items():
            if smoke and tag not in ("x1", "x1p25", "x4"):
                continue
            if ERF_ARMS and tag not in ERF_ARMS:
                continue
            c = {"n_forward_steps": int(round(years * 365 * C.ATM_STEPS_PER_DAY)), "forward_steps_in_memory": 20,
                 "checkpoint_path": C.atm_ckpt(tok), "logging": dict(C.LOGGING), "loader": pic_loader(),
                 "data_writer": {"save_prediction_files": False, "save_monthly_files": True, "names": list(ERF_NAMES)},
                 "seed": seed}
            c["loader"]["dataset"]["base"]["overwrite"]["multiply_scalar"]["global_mean_co2"] = float(k)
            out.append(C.write_config(f"co2-erf-a{tok}-{tag}-s{s}", c,
                                      f"{HEADER} {tok}: fixed-SST ERF arm, piControl SST/ice, CO2 x {k},"
                                      f" {c['n_forward_steps']} steps from 0500-01-06, seed {seed}", cd, rd))
    return out


PIC_CO2 = 284.317  # v3.LR.piControl.aigo eam.h0 0500-01 co2vmr (ppm)
# year -> ppm: v3.LR.historical_0101.aigo eam.h0 annual-mean co2vmr (read 12-15; SSP2-4.5 after 2014)
PICLIM_CO2 = {1850: PIC_CO2, 1960: 316.96, 1970: 325.09, 1980: 339.38, 1990: 354.71, 1995: 361.12, 2000: 369.90,
              2005: 379.95, 2010: 389.82, 2015: 401.52, 2020: 415.83, 2024: 427.54}


def piclim(tok, cd, rd, smoke):
    out = []
    years = 1.0 if smoke else 10.0
    for s, seed in ERF_SEEDS.items():
        if smoke and s != 1:
            continue
        for y, ppm in sorted(PICLIM_CO2.items()):
            k = ppm / PIC_CO2
            c = {"n_forward_steps": int(round(years * 365 * C.ATM_STEPS_PER_DAY)), "forward_steps_in_memory": 20,
                 "checkpoint_path": C.atm_ckpt(tok), "logging": dict(C.LOGGING), "loader": pic_loader(),
                 "data_writer": {"save_prediction_files": False, "save_monthly_files": True, "names": list(ERF_NAMES)},
                 "seed": seed}
            c["loader"]["dataset"]["base"]["overwrite"]["multiply_scalar"]["global_mean_co2"] = float(k)
            out.append(C.write_config(f"co2-piclim-a{tok}-y{y}-s{s}", c,
                                      f"{HEADER} {tok}: piClim-like arm, piControl SST/ice, CO2 of {y} ({ppm:.2f} ppm,"
                                      f" x {k:.4f}), {c['n_forward_steps']} steps from 0500-01-06, seed {seed}", cd, rd))
    return out


# start -> (CO2 file dir, run start, years, held-arm CO2 or None = the piControl value already in the base files)
PICHIST = {"1940": (f"{C.EVAL}/ref/co2/forcing/pichist-inputdata-start1940", "0440-01-06T00:00:00", 85.0, 311.357e-6),
           "1850": (f"{C.EVAL}/ref/co2/forcing/pichist-inputdata-start1850", "0401-01-06T00:00:00", 129.0, None)}
PICHIST_SEEDS = {1: 1101, 2: 1102}


def pichist(tok, cd, rd, smoke):
    out = []
    for start, (fdir, t0, years, held) in PICHIST.items():
        for s, seed in PICHIST_SEEDS.items():
            if smoke and s != 1:
                continue
            for arm in ("hist", "held"):
                ld = pic_loader()
                eam = ld["dataset"]["base"]
                eam["file_pattern"] = f"{PIC_CASE}.eam.h0.0[45][0-9][0-9]-*.nc"
                for m in ld["dataset"]["source"]["merge"]:
                    m["file_pattern"] = m["file_pattern"].replace(".05[0-7][0-9]-", ".0[45][0-9][0-9]-")
                if arm == "hist":
                    del eam["rename"]["co2vmr"]
                    ld["dataset"]["base"] = {"merge": [eam, {"data_path": fdir, "file_pattern": "global_mean_co2.nc"}]}
                elif held is not None:
                    eam["overwrite"]["constant"] = {"global_mean_co2": held}
                ld["start_indices"] = {"times": [t0]}
                n = int(round((1.0 if smoke else years) * 365 * C.ATM_STEPS_PER_DAY))
                c = {"n_forward_steps": n, "forward_steps_in_memory": 20, "checkpoint_path": C.atm_ckpt(tok),
                     "logging": dict(C.LOGGING), "loader": ld, "seed": seed,
                     "data_writer": {"save_prediction_files": False, "save_monthly_files": True, "names": list(ERF_NAMES)}}
                desc = (f"CO2 E3SM inputdata from {start}" if arm == "hist" else
                        f"CO2 held at {start} ({(held or PIC_CO2 * 1e-6) * 1e6:.3f} ppm)")
                out.append(C.write_config(f"co2-pichist{start}-a{tok}-{arm}-s{s}", c,
                                          f"{HEADER} {tok}: piClim-histall-like arm {arm} ({desc}), piControl SST/ice"
                                          f" (start {t0} = {start}-01-06), {n} steps, seed {seed}", cd, rd))
    return out


def p4k(tok, cd, rd, smoke):
    out = []
    years = 1.0 if smoke else 5.0
    for s, seed in P4K_SEEDS.items():
        if smoke and s != 1:
            continue
        for p, dk in ({k: P4K_ARMS[k] for k in P4K_USE} or P4K).items():
            c = atm_alone(C.atm_ckpt(tok), 5.0, GATE_START)
            c["n_forward_steps"] = int(round(years * 365 * C.ATM_STEPS_PER_DAY))
            c["seed"] = seed
            _sst_entry(c)["overwrite"]["add_scalar"]["sst"] = 273.15 + dk
            c["data_writer"] = {"save_prediction_files": False, "save_monthly_files": False, "names": list(ALONE_NAMES)}
            out.append(C.write_config(f"co2-p4k-a{tok}-{p}-s{s}", c,
                                      f"{HEADER} {tok}: {"+2K" if p == "p2" else "+4K"} probe arm {p} (SST {dk:+g} K, sea ice held),"
                                      f" {c['n_forward_steps']} steps from 1990-01-06, seed {seed}", cd, rd))
    return out


def p4kt(tok, cd, rd, smoke):
    out = []
    for s, seed in {1: 961, 2: 962, 3: 963, 4: 964}.items():
        for p, dk in P4K.items():
            c = atm_alone(C.atm_ckpt(tok), 5.0, GATE_START)
            c["loader"] = C.atm_alone_loader("0051", "2000-01-06T00:00:00", 5.0)
            c["seed"] = seed
            _sst_entry(c)["overwrite"]["add_scalar"]["sst"] = 273.15 + dk
            c["data_writer"] = {"save_prediction_files": False, "save_monthly_files": False, "names": list(ALONE_NAMES)}
            out.append(C.write_config(f"co2-p4kt-a{tok}-{p}-s{s}", c,
                                      f"{HEADER} {tok}: +4K TUNING arm {p} (SST {dk:+g} K, sea ice held), member 0051,"
                                      f" {c['n_forward_steps']} steps from 2000-01-06, seed {seed}", cd, rd))
    return out


def inrt(tok, cd, rd, smoke):
    import json

    with open(f"{C.EVAL}/results/posttrain-co2-reference.json") as f:
        ref = json.load(f)
    ppm = dict(zip(("lo", "hi"), (ref["co2_ppm"][f"{a}-{b}"] for a, b in ref["windows"])))
    out = []
    for s, seed in {1: 1003, 2: 1004, 3: 1005, 4: 1006}.items():
        for arm, x in ppm.items():
            c = {"n_forward_steps": int(round(10 * 365 * C.ATM_STEPS_PER_DAY)), "forward_steps_in_memory": 20,
                 "checkpoint_path": C.atm_ckpt(tok), "logging": dict(C.LOGGING), "loader": pic_loader(),
                 "data_writer": {"save_prediction_files": False, "save_monthly_files": True, "names": list(ERF_NAMES)},
                 "seed": seed}
            c["loader"]["start_indices"] = {"times": ["0510-01-06T00:00:00"]}
            c["loader"]["dataset"]["base"]["overwrite"]["multiply_scalar"]["global_mean_co2"] = float(x / PIC_CO2)
            out.append(C.write_config(f"co2-inrt-a{tok}-{arm}-s{s}", c,
                                      f"{HEADER} {tok}: CO2 TUNING arm {arm} ({x:.2f} ppm), piControl SST/ice,"
                                      f" {c['n_forward_steps']} steps from 0510-01-06, seed {seed}", cd, rd))
    return out


ERF_ARMS: tuple = ()  # --erf-arms: restrict the ERF multipliers (empty = all)
# Per-epoch core set (EVAL-PLAN amendment 2026-12-12): the cheap tests, ERF only at x1 and x1.25 (~7 GPU-h per atmosphere).
CORE = {"only": "erf,p4k,step", "erf_arms": "x1,x1p25"}

TESTS = {"aimip": aimip, "erf": erf, "p4k": p4k, "step": step, "piclim": piclim, "pichist": pichist,
         "p4kt": p4kt, "inrt": inrt}  # longest first: list order = pool order


def main(argv=None) -> list[str]:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tok", nargs="+")
    ap.add_argument("--only", default="aimip,erf,p4k,step")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--erf-arms", default="", help="comma list of ERF arms, e.g. x1,x1p25 (default all)")
    ap.add_argument("--p4k-arms", default="", help="comma list of warming arms, e.g. p2 (default p0,p4)")
    ap.add_argument("--core", action="store_true", help="the per-epoch core set: --only erf,p4k,step --erf-arms x1,x1p25")
    ap.add_argument("--configs-dir", default=C.CONFIGS)
    ap.add_argument("--runs-dir", default=C.RUNS)
    a = ap.parse_args(argv)
    global ERF_ARMS, P4K_USE
    if a.core:
        a.only, a.erf_arms = CORE["only"], CORE["erf_arms"]
    ERF_ARMS = tuple(x for x in a.erf_arms.split(",") if x)
    P4K_USE = tuple(x for x in a.p4k_arms.split(",") if x)
    only = a.only.split(",")
    out = []
    for name, fn in TESTS.items():
        if name in only:
            for t in a.tok:
                out += fn(t, a.configs_dir, a.runs_dir, a.smoke)
    for p in out:
        print(p)
    return out


if __name__ == "__main__":
    main()
