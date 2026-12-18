"""Shared paths, systems and config builders for the release-criteria evaluation of the retrain campaign.

A SYSTEM is (atmosphere checkpoint, ocean checkpoint, coupled inference settings). Names:
    rc3                      the shipped release (torchcmp/rc3/checkpoints/{atmosphere,ocean}.tar)
    a<s>e<E>-o<s>e<E>        runs/atm-s<s> EMA epoch E + runs/ocn-s<s> EMA epoch E, e.g. a1e10-o2e50
    a<s>e<E>-onr<s>e<E>      the same with the ramp-off control ocean runs/ocn-noramp-s<s>
    arc3 / orc3              may replace either half (e.g. a1e10-orc3 = new atmosphere with the release ocean)
    <system>-v<variant>      a non-default inference variant from VARIANTS (default: rc3 as shipped)
Inference settings default to the release's: torchcmp/rc3/configs/evaluator.yaml (ramp [2, 8] ON through the ocean
stepper override, no 277 K guard, noise_scale 1.0, OHC additive_profile e-fold 250 m, hfds offset 0).
"""
import copy
import os
import re

import yaml

EVAL = os.path.dirname(os.path.realpath(__file__))
EXP = os.path.dirname(EVAL)  # the campaign dir (N)
REPO = os.path.dirname(os.path.dirname(os.path.dirname(EXP)))
VENV = f"{REPO}/.venv"
RC3 = f"{EXP}/torchcmp/rc3"
OLD_EXP = "/pscratch/sd/m/mahf708/ace/configs/experiments/2026-10-30-e3sm-hist-v2026.10.0"  # read-only reference

CONFIGS = f"{EVAL}/configs"
RUNS = f"{EVAL}/runs"
RESULTS = f"{EVAL}/results"
TASKS = f"{EVAL}/pending-tasks"

MEMBER_ROOT = "/pscratch/sd/m/mahf708/e3sm-members"
INPUTS = "/pscratch/sd/m/mahf708/e3sm-hist-inputs"
LANDFRAC5D = f"{INPUTS}/landfrac5d"

# E3SM members (re-staged 12-11). "segments": (run dir, first ocean time, last ocean time, landfrac5d dir) of
# continuous data. fme's merge needs the same time axis in every ocean stream, and a `subset` on the landfrac member
# no longer changes its sample times (the old 0201 configs relied on that), so a member whose MPAS data end before
# landfrac5d's (2065-01) gets a landfrac copy cut to its span: 0201 MPAS ends 2056-03-27 here (2055-12 in the old
# copy) -> eval/ref/landfrac5d-0201 (eval/ref/make_landfrac_0201.py).
# 0301 is the CFS realization (0301c), with a gap between 2029-10 and 2029-11: a run must fit in one segment, and
# needs its own cut landfrac (not made yet; nothing in the release criteria uses 0301).
MEMBERS = {
    "0101": {"case": "v3.LR.historical_0101.aigo", "segments": [("run", None, None, LANDFRAC5D)]},
    "0201": {"case": "v3.LR.historical_0201.aigo_cpl",
             "segments": [("run", "1940-01-06T00:00:00", "2056-03-27T00:00:00", f"{EVAL}/ref/landfrac5d-0201")]},
    "0301": {"case": "v3.LR.historical_0301.aigo_cpl",
             "segments": [("run-seg1", "1940-01-06T00:00:00", "2029-10-28T00:00:00", None),
                          ("run-seg2", "2029-11-02T00:00:00", "2065-01-01T00:00:00", None)]},
    "0051": {"case": "v3.LR.historical_0051.aigo_cpl", "segments": [("run", None, None, LANDFRAC5D)]},
    "0151": {"case": "v3.LR.historical_0151.aigo_cpl", "segments": [("run", None, None, LANDFRAC5D)]},
    "0251": {"case": "v3.LR.historical_0251.aigo_cpl", "segments": [("run", None, None, LANDFRAC5D)]},
    # E3SM piControl (constant 1850 forcing, CO2 284.3 ppm): the Perlmutter re-run with the training remap
    # (map_..._trintbilin, "take 2"; the CFS copy e3smdata/simulations/v3.LR.piControl.aigo is a different run with a
    # different EAM remap: LANDFRAC differs in 17k cells, so it is not used). Restored 12-13 from HPSS
    # E3SMv3_aigo/v3.LR.piControl.aigo.pm-trintbilin (eval/restore/restore_pi.sbatch): eam.h0 and the three MPAS 5-day
    # streams 0500-01 .. 0571-01. landfrac5d broadcast onto its 5-day axis by eval/ref/make_landfrac_pi.py.
    # Used by eval/make_long.py --kind pi (notes/DIAG-PORT-PLAN.md, R4).
    "pi": {"case": "v3.LR.piControl.aigo", "dir": "v3.LR.piControl.aigo.pm-trintbilin",
           "segments": [("run", "0500-01-06T00:00:00", "0571-01-01T00:00:00", f"{EVAL}/ref/landfrac5d-pi")]},
}

STEPS_PER_YEAR = 73  # coupled steps of 5 days (365-day calendar)
ATM_STEPS_PER_DAY = 4

with open(f"{EVAL}/selection.yaml") as _f:
    SELECTION = yaml.safe_load(_f)


# ---------------------------------------------------------------------------------------------- checkpoints / systems
# Old-campaign atmosphere checkpoints kept on CFS, usable as references (token -> path).
OLD_ATM = {"E66S06e9": "/global/cfs/cdirs/m5451/mahf708/hist-v2026.10/runs/atm-S-prod-p2-3m-resA-s6/"
                       "training_checkpoints/ema_ckpt_0009.tar"}


# Coupled fine-tune (CFT) arm-B atmospheres (notes/review/2026-12-13-cft-plan/SYNTHESIS.md): token b<D|S><k>e<E> = the
# atmosphere extracted from runs/<CFT_ATM[b..]>/training_checkpoints/ema_ckpt_000E.tar into
# runs/<run>/atm-ema<E>.tar by cft/eval_epoch.sh (create_decoupled_checkpoint.py). D/S = trained against frozen
# De50 / Se50, k = training seed 100*k. Parent a3e6. Deploy (eval) ocean: orc3 (Se50), e.g. abD1e2-orc3.
# Arm C (X8, recipe C: the ocean trains too): token c<D|S><k>e<E>, for the atmosphere AND (ocean token, CFT_OCN) the
# trained ocean extracted to runs/<run>/ocn-ema<E>.tar, e.g. acS1e1-ocS1e1 (own ocean) and acS1e1-orc3 (control).
CFT_ATM = {"bD1": "cpl-cft-B-a3e6-De50-s100", "bS1": "cpl-cft-B-a3e6-Se50-s100",
           "bD2": "cpl-cft-B-a3e6-De50-s200", "bS2": "cpl-cft-B-a3e6-Se50-s200",
           "cS1": "cpl-cft-C-a3e6-Se50-s100", "cS2": "cpl-cft-C-a3e6-Se50-s200",
           # X13: N = trained against Se50 with its noise shared across the CFT ensemble (else = bS2)
           "bN2": "cpl-cft-B-a3e6-Se50sn-s200",
           # X14: seeds 300/400 of both arms
           "bD3": "cpl-cft-B-a3e6-De50-s300", "bS3": "cpl-cft-B-a3e6-Se50-s300",
           "bD4": "cpl-cft-B-a3e6-De50-s400", "bS4": "cpl-cft-B-a3e6-Se50-s400",
           "bD5": "cpl-cft-B-a3e6-De50-s500", "bS5": "cpl-cft-B-a3e6-Se50-s500",
           "bD6": "cpl-cft-B-a3e6-De50-s600", "bS6": "cpl-cft-B-a3e6-Se50-s600",
           # 12-17 fresh-seed replicate of the Se50 recipe (tests abS4e2 selection optimism): seeds 700/800/900, e1-e4
           "bS7": "cpl-cft-B-a3e6-Se50-s700", "bS8": "cpl-cft-B-a3e6-Se50-s800", "bS9": "cpl-cft-B-a3e6-Se50-s900",
           # X10 (12-15 06:30): CFT B of atm-2m-s3 e6 (parent a2m3e6; eval_epoch's parent row is still a3e6), k = seed 100*k
           "xS1": "cpl-cft-B-a2m3e6-Se50-s100", "xN1": "cpl-cft-B-a2m3e6-Se50sn-s100", "xD1": "cpl-cft-B-a2m3e6-De50-s100",
           "xS2": "cpl-cft-B-a2m3e6-Se50-s200", "xN2": "cpl-cft-B-a2m3e6-Se50sn-s200", "xD2": "cpl-cft-B-a2m3e6-De50-s200",
           # 12-17 fresh-seed replicate of the axS1e4 (zero-exception) recipe: seeds 300/400/500, e1-e4
           "xS3": "cpl-cft-B-a2m3e6-Se50-s300", "xS4": "cpl-cft-B-a2m3e6-Se50-s400", "xS5": "cpl-cft-B-a2m3e6-Se50-s500"}
CFT_OCN = {"cS1": "cpl-cft-C-a3e6-Se50-s100", "cS2": "cpl-cft-C-a3e6-Se50-s200"}


def cft_atm_path(arm: str, epoch: int) -> str:
    return f"{EXP}/runs/{CFT_ATM[arm]}/atm-ema{int(epoch)}.tar"


def cft_ocn_path(arm: str, epoch: int) -> str:
    return f"{EXP}/runs/{CFT_OCN[arm]}/ocn-ema{int(epoch)}.tar"


def atm_ckpt(tok: str) -> str:
    """'rc3', '<seed>e<epoch>', '2m<seed>e<epoch>' (atm-2m-s<seed>), a CFT token 'b<D|S><k>e<epoch>' (CFT_ATM), or an OLD_ATM token (e.g. 'E66S06e9')."""
    if tok == "rc3":
        return f"{RC3}/checkpoints/atmosphere.tar"
    if tok in OLD_ATM:
        return OLD_ATM[tok]
    m = re.fullmatch(r"([bcx][DSN]\d+)e(\d+)", tok)
    if m and m[1] in CFT_ATM:
        return cft_atm_path(m[1], int(m[2]))
    m = re.fullmatch(r"(2m)?(\d+)e(\d+)", tok)
    if not m:
        raise ValueError(f"atmosphere token {tok!r}: want rc3, <seed>e<epoch> or 2m<seed>e<epoch>")
    arm = f"atm-2m-s{m[2]}" if m[1] else f"atm-s{m[2]}"  # 2m: X6, atm on 0101+0201 (the ocean's members)
    return f"{EXP}/runs/{arm}/training_checkpoints/ema_ckpt_{int(m[3]):04d}.tar"


def ocn_ckpt(tok: str) -> str:
    """'rc3', '<seed>e<epoch>' (ocn-s<seed>), 'nr<seed>e<epoch>' (ocn-noramp-s<seed>) or '2m<seed>e<epoch>' (ocn-2m-s<seed>,
    X5: Se50's recipe on 0101+0201)."""
    if tok == "rc3":
        return f"{RC3}/checkpoints/ocean.tar"
    m = re.fullmatch(r"(c[DS]\d+)e(\d+)", tok)
    if m and m[1] in CFT_OCN:
        return cft_ocn_path(m[1], int(m[2]))
    m = re.fullmatch(r"(nr|2m)?(\d+)e(\d+)", tok)
    if not m:
        raise ValueError(f"ocean token {tok!r}: want rc3, <seed>e<epoch>, nr<seed>e<epoch> or 2m<seed>e<epoch>")
    arm = {"nr": f"ocn-noramp-s{m[2]}", "2m": f"ocn-2m-s{m[2]}"}.get(m[1], f"ocn-s{m[2]}")
    return f"{EXP}/runs/{arm}/training_checkpoints/ema_ckpt_{int(m[3]):04d}.tar"


SYSTEM_RE = re.compile(r"^(?:rc3|a(?P<a>rc3|2m\d+e\d+|\d+e\d+|[bcx][DSN]\d+e\d+)-o(?P<o>rc3|nr\d+e\d+|2m\d+e\d+|\d+e\d+|c[DS]\d+e\d+))(?:-v(?P<v>[a-z0-9]+))?$")


def parse_system(name: str) -> dict:
    m = SYSTEM_RE.match(name)
    if not m:
        raise ValueError(f"system {name!r}: want rc3, a<s>e<E>-o<s>e<E>, a<s>e<E>-onr<s>e<E> (optionally -v<variant>)")
    a, o, v = m["a"] or "rc3", m["o"] or "rc3", m["v"] or ""
    if v not in VARIANTS:
        raise ValueError(f"variant {v!r} not in {sorted(VARIANTS)}")
    return {"name": name, "atm": a, "ocn": o, "variant": v, "atm_ckpt": atm_ckpt(a), "ocn_ckpt": ocn_ckpt(o),
            "atm_tag": f"a{a}", "ocn_tag": f"o{o}"}


# ---------------------------------------------------------------------------------------------- inference settings
def rc3_evaluator() -> dict:
    with open(f"{RC3}/configs/evaluator.yaml") as f:
        return yaml.safe_load(f)


def _no_ramp(c):
    c["ocean_stepper_override"]["corrector"]["config"]["sea_ice_fraction_correction"]["freezing_excess_ramp"] = None


def _g277(c):
    c["ocean_stepper_override"]["corrector"]["config"]["sea_ice_fraction_correction"]["max_sst_for_sea_ice"] = 277.0


def _hfds_offset(v):
    def f(c):
        c["ocean_forcings_from_atmosphere_offsets"] = {"hfds": v}
    return f


# Flux-definition correction (notes/review/2026-12-13-ohu/audit/README.md): the coupled hfds formula exceeds E3SM's own
# dOHC/dt by an amount that shrinks with forcing; fit on E3SM training years only (members 0101, 0201) as
# offset per m2 of ocean = -0.2025 + 0.2356 ln(CO2/280). fx<start> = that form averaged over the run's 40 years (no-code
# stand-in for a CO2-dependent offset; use each only with its own start).
HFDS_FIX = {"fx1950": -0.166, "fx1990": -0.124, "fx2040": -0.063}

def _atm_noise(v):
    def f(c):
        c["atmosphere_stepper_override"] = {"noise_scale": v}
    return f


# Atmosphere noise-scale sweep (notes/review/2026-12-13-enso/README.md: the ENSO amplitude gap tracks weak residual
# equatorial wind-stress noise, r 0.88-0.92; Bjerknes is fine): an<NN> = atmosphere noise_scale NN/10 at inference.
ATM_NOISE = {"an12": 1.2, "an14": 1.4}

# Each variant edits a copy of the checkpoint_path block.
VARIANTS = {"": None, "noramp": _no_ramp, "g277": _g277, **{k: _hfds_offset(v) for k, v in HFDS_FIX.items()},
            **{k: _atm_noise(v) for k, v in ATM_NOISE.items()}}


def ocean_stepper_override(variant: str = "") -> dict:
    """The release's ocean stepper override (rc3 evaluator.yaml: corrector with ramp [2, 8], no 277 K guard, OHC
    additive_profile e-fold 250 m; noise_scale 1.0), with VARIANTS[variant] applied. Used as the coupled
    ocean_stepper_override and as the ocean-alone gates' stepper_override, so every ocean runs with the same settings."""
    cp = {"ocean_stepper_override": copy.deepcopy(rc3_evaluator()["checkpoint_path"]["ocean_stepper_override"])}
    if VARIANTS[variant]:
        VARIANTS[variant](cp)
    return cp["ocean_stepper_override"]


def coupled_checkpoint_block(system: dict) -> dict:
    cp = copy.deepcopy(rc3_evaluator()["checkpoint_path"])
    cp["atmosphere"]["path"] = system["atm_ckpt"]
    cp["ocean"]["path"] = system["ocn_ckpt"]
    fn = VARIANTS[system["variant"]]
    if fn:
        fn(cp)
    return cp


# ---------------------------------------------------------------------------------------------- data blocks
def member_segment(member: str, t0: str, years: float) -> tuple[str, str]:
    """The member's run dir holding [t0, t0 + years) and the landfrac5d dir on the same time axis."""
    segs = MEMBERS[member]["segments"]
    y0 = int(t0[:4])
    for d, a, b, lf in segs:
        lo = int(a[:4]) if a else 1940
        hi = int(b[:4]) + (int(b[5:7]) - 1) / 12 if b else 2065.0
        if lo <= y0 and y0 + years <= hi + 1e-6:
            if lf is None:
                raise ValueError(f"member {member} segment {d}: no landfrac5d copy on its time axis yet")
            m = MEMBERS[member]
            return f"{m.get('root', MEMBER_ROOT)}/{m.get('dir', m['case'])}/{d}", lf
    raise ValueError(f"member {member}: {t0} + {years} yr does not fit one continuous segment {segs}")


def _eam(run: str, case: str, co2: bool = True) -> dict:
    d = {"data_path": run, "file_pattern": f"{case}.eam.h0.*.nc", "engine": "cdf5",
         "rename": {"PRECT": "surface_precipitation_rate", "PRECST": "frozen_precipitation_rate"},
         "reference_pressure_name": "P0",
         "overwrite": {"multiply_scalar": {"surface_precipitation_rate": 1000.0, "frozen_precipitation_rate": 1000.0}}}
    if co2:
        d["rename"]["co2vmr"] = "global_mean_co2"
    else:
        del d["reference_pressure_name"]
    return d


def _mpas(run: str, case: str, landfrac: str, hfds: bool = False) -> list[dict]:
    dc = {"data_path": run, "file_pattern": f"{case}.mpaso.hist.am.fmeDepthCoarsening5D.*.remapped.nc",
          "mask_and_scale": True, "engine": "cdf5"}
    df = {"data_path": run, "file_pattern": f"{case}.mpaso.hist.am.fmeDerivedFields5D.*.remapped.nc",
          "mask_and_scale": True, "engine": "cdf5", "overwrite": {"add_scalar": {"sst": 273.15}}}
    if hfds:  # the ocean-alone gate's E3SM surface heat flux (as the old make_bundle_configs.ocean_gates)
        df["combine"] = {"hfds": {"shortWaveHeatFlux": 1.0, "longWaveHeatFluxDown": 1.0, "longWaveHeatFluxUp": 1.0,
                                  "latentHeatFlux": 1.0, "sensibleHeatFlux": 1.0, "seaIceHeatFlux": 1.0,
                                  "icebergHeatFlux": 1.0, "snowFluxLf": -1.0, "iceRunoffFluxLf": -1.0}}
    di = {"data_path": run, "file_pattern": f"{case}.mpassi.hist.am.fmeSeaiceDerivedFields5D.*.remapped.nc",
          "mask_and_scale": True, "engine": "cdf5", "rename": {"iceAreaTotal": "ocean_sea_ice_fraction"}}
    dl = {"data_path": landfrac, "file_pattern": "landfrac5d.*.nc"}
    return [dc, df, di, dl]


def coupled_loader(member: str, t0: str, years: float) -> dict:
    run, lf = member_segment(member, t0, years)
    case = MEMBERS[member]["case"]
    return {"num_data_workers": 4,
            "dataset": {"ocean": {"merge": _mpas(run, case, lf)}, "atmosphere": _eam(run, case)},
            "start_indices": {"times": [t0]}}


def atm_alone_loader(member: str, t0: str, years: float) -> dict:
    """ACE with E3SM's SST and sea ice held (as the old *-alone-10y gates and the atm training validation)."""
    run, lf = member_segment(member, t0, years)
    case = MEMBERS[member]["case"]
    mp = _mpas(run, case, lf)
    return {"dataset": {"base": _eam(run, case), "source": {"merge": [mp[1], mp[2]]},
                        "names": ["sst", "ocean_sea_ice_fraction"], "mode": "hold",
                        "surface_fractions": {"land_fraction_name": "LANDFRAC", "ocean_fraction_name": "OCNFRAC",
                                              "sea_ice_fraction_name": "ocean_sea_ice_fraction",
                                              "sea_ice_fraction_name_in_atmosphere": "ICEFRAC",
                                              "sea_surface_temperature_name": "sst"}},
            "start_indices": {"times": [t0]}, "num_data_workers": 4}


def ocn_alone_loader(member: str, t0: str, years: float) -> dict:
    """Samudra with E3SM's 5-day window-mean atmosphere fluxes (as the old ocean *-alone-10y gates)."""
    run, lf = member_segment(member, t0, years)
    case = MEMBERS[member]["case"]
    return {"dataset": {"base": {"merge": _mpas(run, case, lf, hfds=True)},
                        "source": _eam(run, case, co2=False),
                        "names": ["TAUX", "TAUY", "surface_precipitation_rate", "frozen_precipitation_rate", "FLDS",
                                  "FSDS", "LHFLX"], "mode": "window_mean"},
            "start_indices": {"times": [t0]}, "num_data_workers": 4}


LOGGING = {"log_to_screen": True, "log_to_wandb": False, "log_to_file": True}


def write_config(name: str, cfg: dict, header: str, configs_dir: str = CONFIGS, runs_dir: str = RUNS) -> str:
    cfg = {"experiment_dir": f"{runs_dir}/{name}", **cfg}
    os.makedirs(configs_dir, exist_ok=True)
    path = f"{configs_dir}/{name}.yaml"
    with open(path, "w") as f:
        f.write(f"# GENERATED by eval/{header} -- do not edit; re-run the generator.\n")
        yaml.safe_dump(cfg, f, sort_keys=False)
    return path
