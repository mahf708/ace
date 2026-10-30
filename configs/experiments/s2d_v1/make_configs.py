"""Generate the S2D-v1 recipe configs (stages and smokes).

    python make_configs.py [--out-dir DIR]

Writes one yaml per stage (atm-s1, atm-s2, ocn-s1, ocn-s2, cpl-c1) and one
per smoke (atm-smoke, ocn-smoke, cpl-smoke). Every decision is a constant
below; README.md says which audit problem (P-id) each one fixes. Do not edit
the generated yamls: change this file and regenerate. ``check_config.py``
must pass on every output (the generator runs it).
"""

import argparse
import copy
import os
import sys
from typing import Any

import cftime
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import check_config  # noqa: E402

# --------------------------------------------------------------------------
# Data (P46, §3.6). Training member 0101; held-out member 0201.
# --------------------------------------------------------------------------
M0101_RUN = "/pscratch/sd/m/mahf708/v3.LR.historical_0101.aigo/run"
M0101_CASE = "v3.LR.historical_0101.aigo"
M0201_RUN = "/global/cfs/cdirs/e3smdata/simulations/v3.LR.historical_0201.aigo_cpl/run"
M0201_CASE = "v3.LR.historical_0201.aigo_cpl"
INPUTS = "/pscratch/sd/m/mahf708/e3sm-hist-inputs"
LANDFRAC5D = f"{INPUTS}/landfrac5d"  # LANDFRAC, sea_surface_fraction, afx
MOMFRAC5D = f"{INPUTS}/momfrac5d"  # momentum_flux_fraction
# EAM 5-day window means of FSDS/FLDS/LHFLX/SHFLX/PRECT/PRECST, built by
# cft-diag/cpl_e4x/w7/build_ingredients.py. 0101 ONLY: no 0201 build exists
# yet, so the ocean cannot validate on 0201 until one is made (open item).
EAM5D = {
    "0101": "/pscratch/sd/m/mahf708/cft-diag/cpl_e4x/w7/ingredients",
    "0201": "/pscratch/sd/m/mahf708/s2d-revive/data/0201/eam5d",  # NOT BUILT
}
WET_GEOMETRY = "/pscratch/sd/m/mahf708/cft-diag/cpl_e4x/geometry/wet_geometry_v2.nc"
ATM_STATS = f"{INPUTS}/stats-2026-08-13/train-only/atmosphere"
# pilot-v2 "replacement" ocean stats (hfds, thetao_*) plus an approximate
# wfo entry from s2d-revive/runs/R/make_wfo_stats.py.
OCN_STATS = "/pscratch/sd/m/mahf708/s2d-revive/runs/R/stats/ocean"
RUNS = "/pscratch/sd/m/mahf708/s2d-revive/runs"

TRAIN = ("1940-01-06", "2050-01-01")  # 0101, all stages
VALID_0201 = ("1965-01-06", "1970-01-01")  # 0201 (loss + best_ckpt)
INLINE_0201 = ("1955-01-01", "1964-12-31")  # 0201 selection starts
# Smokes cannot validate on 0201 (no 0201 eam5d; the 0201 run dir is on CFS
# and unstaged), so they validate on 0101 years held out from their own
# (short) training window. Those years ARE production training years.
SMOKE_VALID_0101 = ("1944-01-06", "1944-07-05")
# Smokes glob only 1940-45 files (the run dir has 1,501 eam.h0 files).
SMOKE_YEARS = "194[0-5]"

# --------------------------------------------------------------------------
# Shared decisions
# --------------------------------------------------------------------------
ATM_S1_EPOCHS = 60
ATM_S2_EPOCHS = 20
OCN_S1_EPOCHS = 150
OCN_S2_EPOCHS = 40
SMOKE_EPOCHS = 2
SEED = 1  # explicit seed in every stage (P39); replicates use SEED + k
LV = 2.501e6  # J/kg, latent heat of vaporization for E = LHFLX / Lv
SIGMA = 5.67e-8
FSDS_ALBEDO_FACTOR = 0.9458  # SW into open water = 0.9458 * FSDS (P02)
ICE_FREE_SST = 275.15

ATM_STEP_HOURS = 6
OCN_STEP_HOURS = 120  # 5-day ocean step; also the coupled stepper's outer step

LEVELS_ATM = range(8)
LEVELS_OCN = range(19)


def _levels(prefix, levels):
    return [f"{prefix}_{i}" for i in levels]


ATM_PROG_3D = (
    _levels("T", LEVELS_ATM)
    + _levels("STW", LEVELS_ATM)
    + _levels("U", LEVELS_ATM)
    + _levels("V", LEVELS_ATM)
)
ATM_SURF_PROG = ["Qat2m", "Uat10m", "Vat10m", "Tat2m"]
# A0 (no aerindexall / colccn.3, P04); C1 (global_mean_co2 kept, D1).
ATM_FORCINGS = ["LANDFRAC", "OCNFRAC", "ICEFRAC", "PHIS", "SOLIN", "global_mean_co2"]
ATM_DIAG = [
    "LHFLX",
    "SHFLX",
    "surface_precipitation_rate",
    "frozen_precipitation_rate",
    "FLUS",
    "FLUT",
    "FLDS",
    "FSNS",
    "FSDS",  # new output (P07): the ocean SW term in coupled runs
    "FSUS",  # new output (P07)
    "FSUTOA",
    "DTENDTTW",
    "TAUX",
    "TAUY",
]
ATM_IN = ATM_FORCINGS + ["PS", "TS"] + ATM_PROG_3D + ATM_SURF_PROG
ATM_OUT = ["PS", "TS"] + ATM_PROG_3D + ATM_DIAG + ATM_SURF_PROG
ATM_POSITIVE = (
    _levels("STW", LEVELS_ATM)
    + ["surface_precipitation_rate", "frozen_precipitation_rate"]
    + ["FLUS", "FLUT", "FLDS", "FSNS", "FSDS", "FSUS", "FSUTOA"]
)

OCN_3D = (
    _levels("thetao", LEVELS_OCN)
    + _levels("salinityCoarsened", LEVELS_OCN)
    + _levels("velocityZonalCoarsened", LEVELS_OCN)
    + _levels("velocityMeridionalCoarsened", LEVELS_OCN)
)
OCN_PROG = ["sst", "ssh"] + OCN_3D + ["ocean_sea_ice_fraction", "iceVolumeTotal"]
# Network forcings: wind stress, and the two model-state fluxes. No FLUS,
# FSUS, FSNS, FLDS, LHFLX, SHFLX, MPAS *HeatFlux*, rain or snow channel
# (P01, P02, critique §0.2/§0.4).
OCN_FORCING = ["TAUX", "TAUY", "hfds", "wfo"]
OCN_IN = ["LANDFRAC", "sea_surface_fraction"] + OCN_FORCING + OCN_PROG
OCN_W1 = {"sst": 2.0, "ssh": 2.0, "ocean_sea_ice_fraction": 2.0, "iceVolumeTotal": 2.0}

# The two ocean fluxes, built in-model from the step's own SST and ice
# (model_state_fluxes, P01/P02/P14) with the same terms the coupler uses.
HFDS_TERMS = {
    "FSDS_atm": FSDS_ALBEDO_FACTOR,
    "FLDS_atm": 1.0,
    "LHFLX_atm": -1.0,
    "SHFLX_atm": -1.0,
}
# freshwater = o(t) * (PRECT - LHFLX/Lv): evaporation included (critique
# §0.4). Caveat: LHFLX is same-window, so the P03 bulk-SST partial leak
# enters the freshwater term too; the D-c gate must cover it.
WFO_TERMS = {"PRECT_atm": 1.0, "LHFLX_atm": -1.0 / LV}
COUPLED_TERM_NAMES = {
    "FSDS_atm": "FSDS",
    "FLDS_atm": "FLDS",
    "LHFLX_atm": "LHFLX",
    "SHFLX_atm": "SHFLX",
    "PRECT_atm": "surface_precipitation_rate",
}

ATM_RENAME = {
    "PRECT": "surface_precipitation_rate",
    "PRECST": "frozen_precipitation_rate",
    "co2vmr": "global_mean_co2",
}


# --------------------------------------------------------------------------
# Dataset builders
# --------------------------------------------------------------------------
def _run(member):
    return (M0101_RUN, M0101_CASE) if member == "0101" else (M0201_RUN, M0201_CASE)


def _subset(span):
    return {"start_time": span[0], "stop_time": span[1]}


def _stream(case, stream, years):
    """File glob for one MPAS stream, optionally limited to a year glob."""
    return f"{case}.{stream}.{years or ''}*.remapped.nc"


def atm_dataset(member, span, years=None):
    run, case = _run(member)
    return {
        "data_path": run,
        "file_pattern": f"{case}.eam.h0.{years or '*'}-*.nc",
        "rename": dict(ATM_RENAME),
        "reference_pressure_name": "P0",
        "overwrite": {
            "multiply_scalar": {
                "surface_precipitation_rate": 1000.0,
                "frozen_precipitation_rate": 1000.0,
            }
        },
        "subset": _subset(span),
    }


def _mpas_derived(member, span, years=None):
    run, case = _run(member)
    # Only TAUX/TAUY and sst are used from this stream. The MPAS heat and
    # freshwater fields are not renamed into any network name.
    return {
        "data_path": run,
        "file_pattern": _stream(case, "mpaso.hist.am.fmeDerivedFields5D", years),
        "mask_and_scale": True,
        "rename": {"windStressZonal": "TAUX", "windStressMeridional": "TAUY"},
        "overwrite": {
            "multiply_scalar": {"TAUX": -1.0, "TAUY": -1.0},
            "add_scalar": {"sst": 273.15},
        },
        "subset": _subset(span),
    }


def ocn_sources(member, span, with_eam5d=True, years=None):
    run, case = _run(member)
    sources = [
        {
            "data_path": run,
            "file_pattern": _stream(case, "mpaso.hist.am.fmeDepthCoarsening5D", years),
            "mask_and_scale": True,
            "rename": {f"temperatureCoarsened_{i}": f"thetao_{i}" for i in LEVELS_OCN},
            "subset": _subset(span),
        },
        _mpas_derived(member, span, years),
        {
            "data_path": run,
            "file_pattern": _stream(
                case, "mpassi.hist.am.fmeSeaiceDerivedFields5D", years
            ),
            "mask_and_scale": True,
            "rename": {"iceAreaTotal": "ocean_sea_ice_fraction"},
            "subset": _subset(span),
        },
        {
            "data_path": LANDFRAC5D,
            "file_pattern": f"landfrac5d.{years or '*'}.nc",
            "subset": _subset(span),
        },
    ]
    if with_eam5d:
        sources.append(
            {
                "data_path": EAM5D[member],
                "file_pattern": f"eam5d.{years or '*'}-*.remapped.nc",
                # m s-1 -> kg m-2 s-1, so the coefficient matches the coupled
                # atmosphere's surface_precipitation_rate.
                "overwrite": {"multiply_scalar": {"PRECT_atm": 1000.0}},
                "subset": _subset(span),
            }
        )
    return sources


def cpl_dataset(member, span, years=None):
    ocean = ocn_sources(member, span, with_eam5d=False, years=years)
    ocean.append(
        {
            "data_path": MOMFRAC5D,
            "file_pattern": f"momfrac5d.{years or '*'}.nc",
            "subset": _subset(span),
        }
    )
    return {"ocean": {"merge": ocean}, "atmosphere": atm_dataset(member, span, years)}


# --------------------------------------------------------------------------
# Stepper builders
# --------------------------------------------------------------------------
def atm_stepper(small=False):
    builder = {
        "embed_dim": 128 if small else 384,
        "checkpointing": 0 if small else 3,
        "noise_embed_dim": 64,  # Ai2 value (P23)
        "noise_type": "isotropic",
        "filter_type": "linear",
        "use_mlp": True,
        "num_layers": 2 if small else 8,
        "operator_type": "dhconv",
        "separable": False,
        "spectral_layers": 1 if small else 3,
        "spectral_transform": "sht",
        "affine_norms": True,
    }
    return {
        "step": {
            "type": "single_module",
            "config": {
                "residual_prediction": False,
                "builder": {"type": "NoiseConditionedSFNO", "config": builder},
                "normalization": {
                    "network": {
                        "global_means_path": f"{ATM_STATS}/centering.nc",
                        "global_stds_path": f"{ATM_STATS}/scaling-full-field.nc",
                    },
                    "residual": {
                        "global_means_path": f"{ATM_STATS}/centering.nc",
                        "global_stds_path": f"{ATM_STATS}/scaling-residual.nc",
                    },
                },
                "ocean": {
                    "surface_temperature_name": "TS",
                    "ocean_fraction_name": "OCNFRAC",
                    "interpolate": True,
                    "interpolate_weight_power": 8.0,  # same as coupled (P16, v1)
                },
                "corrector": {
                    "conserve_dry_air": True,
                    "moisture_budget_correction": "advection_and_precipitation",
                    "force_positive_names": list(ATM_POSITIVE),
                    # Energy closure in training (P07). The unaccounted
                    # heating is E40's value; recalibrate on 0101 training
                    # years before production (open).
                    "total_energy_budget_correction": {
                        "method": "constant_temperature",
                        "constant_unaccounted_heating": -0.14,
                    },
                    "corrector_disabled_epochs": 1,
                },
                "next_step_forcing_names": ["SOLIN"],
                "in_names": list(ATM_IN),
                "out_names": list(ATM_OUT),
            },
        }
    }


def ocn_stepper(small=False, with_model_state_fluxes=True):
    stepper: dict[str, Any] = {
        "input_masking": {
            "mask_value": 0,
            "fill_value": 0,
            "exclude_names_and_prefixes": ["LANDFRAC"],
        },
        "step": {
            "type": "single_module",
            "config": {
                "builder": {
                    "type": "Samudra",
                    "config": {
                        "ch_width": [64, 96, 128, 160]
                        if small
                        else [280, 380, 480, 520],
                        "dilation": [1, 2, 4, 8],
                        "n_layers": [1, 1, 1, 1],
                        "norm": "instance",
                        "upscale_factor": 2,
                        "checkpoint_strategy": None if small else "all",
                        "zonally_periodic_upsample": True,  # P23 seam
                    },
                },
                "normalization": {
                    "network": {
                        "global_means_path": f"{OCN_STATS}/centering.nc",
                        "global_stds_path": f"{OCN_STATS}/scaling-full-field.nc",
                    }
                },
                "corrector": {
                    "type": "ocean_corrector",
                    "config": {
                        "force_positive_names": ["iceVolumeTotal"]
                        + _levels("salinityCoarsened", LEVELS_OCN),
                        "sea_ice_fraction_correction": {
                            "sea_ice_fraction_name": "ocean_sea_ice_fraction",
                            "land_fraction_name": "LANDFRAC",
                            "remove_negative_ocean_fraction": False,
                            "zero_where_ice_free_names": ["iceVolumeTotal"],  # P40
                        },
                        # P08/P09: additive profile, near-surface e-fold,
                        # true wet volume, MPAS rho/cp. The constant is the
                        # pilot-v2 value; recalibrate on training years (open).
                        "ocean_heat_content_correction": {
                            "method": "additive_profile",
                            "constant_unaccounted_heating": -1.804,
                            "density": 1026.0,
                            "specific_heat": 3996.0,
                            "wet_volume": "file",
                            "profile": "exponential",
                            "e_folding_depth": 50.0,
                            "wet_thickness_path": WET_GEOMETRY,
                        },
                    },
                },
                "next_step_forcing_names": list(OCN_FORCING),
                "in_names": list(OCN_IN),
                "out_names": list(OCN_PROG),
            },
        },
    }
    if with_model_state_fluxes:
        stepper["model_state_fluxes"] = {
            "combined_fluxes": [
                {
                    "name": "hfds",
                    "terms": dict(HFDS_TERMS),
                    "sst_emission_coefficient": -SIGMA,
                },
                {"name": "wfo", "terms": dict(WFO_TERMS)},
            ],
            "ice_free_sst_threshold": ICE_FREE_SST,
            "sst_name": "sst",
            "sea_ice_fraction_name": "ocean_sea_ice_fraction",
            "land_fraction_name": "LANDFRAC",
            "atmosphere_flux_fraction_name": "atmosphere_flux_fraction",
            "coupled_term_names": dict(COUPLED_TERM_NAMES),
        }
    return stepper


def _coupler_combined_fluxes():
    def to_coupled(terms):
        return {COUPLED_TERM_NAMES[k]: v for k, v in terms.items()}

    return [
        {
            "name": "hfds",
            "terms": to_coupled(HFDS_TERMS),
            "sst_emission_coefficient": -SIGMA,
        },
        {"name": "wfo", "terms": to_coupled(WFO_TERMS)},
    ]


# --------------------------------------------------------------------------
# Optimization: AdamW, LinearLR warm-up then per-iteration cosine (P38)
# --------------------------------------------------------------------------
def _n_times(window, step_hours):
    """Samples in a [start, stop] subset window (noleap, stop day inclusive)."""
    start, stop = (cftime.DatetimeNoLeap(*map(int, d.split("-"))) for d in window)
    return ((stop - start).days + 1) * 24 // step_hours


def cosine_iters(window, step_hours, batch_size, epochs, warmup_iters):
    """Cosine length that reaches eta_min at the run's last iteration (P38).

    CosineAnnealingLR is periodic in 2 * T_max, so a T_max shorter than the
    run anneals to eta_min and then climbs back to the peak LR.
    """
    iters_per_epoch = _n_times(window, step_hours) // batch_size
    return max(epochs * iters_per_epoch - warmup_iters, 1)


def optimization(lr, warmup_iters, cosine_iters, coupled=False):
    return {
        "enable_automatic_mixed_precision": False,  # P31
        "lr": lr,
        "optimizer_type": "AdamW",
        "kwargs": {"fused": True, "weight_decay": 0.01},
        "use_gradient_accumulation": coupled,  # detached CFT, documented (P13/D3)
        "scheduler": {
            "schedulers": [
                {
                    "type": "LinearLR",
                    "kwargs": {
                        "start_factor": 0.01,
                        "end_factor": 1.0,
                        "total_iters": warmup_iters,
                    },
                    "step_each_iteration": True,
                },
                {
                    "type": "CosineAnnealingLR",
                    "kwargs": {"T_max": cosine_iters, "eta_min": 1e-6},
                    "step_each_iteration": True,
                },
            ],
            "milestones": [warmup_iters],
        },
    }


def _final_ema(parent, max_epochs):
    """Path of a parent stage's final per-epoch EMA checkpoint (§3.2/§3.4:
    children start from EMA weights, P38).
    """
    return f"{RUNS}/s2d_v1/{parent}/training_checkpoints/ema_ckpt_{max_epochs:04d}.tar"


def _common(name, max_epochs, ema_decay, save_checkpoint=True):
    exp = f"{RUNS}/s2d_v1/{name}"
    return {
        "experiment_dir": exp,
        "save_checkpoint": save_checkpoint,
        "save_per_epoch_diagnostics": True,
        "seed": SEED,
        "validate_using_ema": True,
        "evaluate_before_training": False,
        "ema": {"decay": ema_decay},
        "max_epochs": max_epochs,
        "checkpoint_save_epochs": {"step": 5},
        "ema_checkpoint_save_epochs": {"step": 1},  # per-epoch EMA (P39/P46)
        "inference": [],
        "logging": {
            "log_to_screen": True,
            "log_to_wandb": False,
            "log_to_file": True,
            "project": "SamudrACE-E3SMv3-S2D",
            "entity": "e3sm-aig",
            "metrics_log_dir": "metrics",
        },
    }


def _loader(dataset, batch_size, workers):
    return {
        "batch_size": batch_size,
        "num_data_workers": workers,
        "prefetch_factor": 2,
        "dataset": dataset,
    }


def _validation(dataset, batch_size, workers):
    return {
        "loader": _loader(dataset, batch_size, workers),
        "aggregator": {
            "snapshot": {"enabled": False},
            "mean_map": {"enabled": False},
            "ensemble_denorm": {"log_mean_maps": False},
        },
        "evaluate_all_steps": True,  # fixed-length validation (P46)
    }


# --------------------------------------------------------------------------
# Stages
# --------------------------------------------------------------------------
def atm_s1(smoke=False):
    name = "atm-smoke" if smoke else "atm-s1"
    train = ("1940-01-06", "1942-01-01") if smoke else TRAIN
    valid_member, valid = ("0101", SMOKE_VALID_0101) if smoke else ("0201", VALID_0201)
    yrs = SMOKE_YEARS if smoke else None
    cfg = _common(name, SMOKE_EPOCHS if smoke else ATM_S1_EPOCHS, 0.999)
    cfg["train_loader"] = _loader(
        atm_dataset("0101", train, yrs), 4 if smoke else 16, 2 if smoke else 8
    )
    cfg["validation"] = _validation(
        atm_dataset(valid_member, valid, yrs), 4 if smoke else 16, 2 if smoke else 8
    )
    warmup = 50 if smoke else 2000
    batch = cfg["train_loader"]["batch_size"]
    cfg["optimization"] = optimization(
        1e-4,
        warmup,
        cosine_iters(train, ATM_STEP_HOURS, batch, cfg["max_epochs"], warmup),
    )
    cfg["stepper_training"] = {
        "n_ensemble": 2,
        "n_forward_steps": 1,
        "optimize_last_step_only": True,
        "loss": {
            "type": "EnsembleLoss",
            "kwargs": {"crps_weight": 0.9, "energy_score_weight": 0.1},
        },
    }
    cfg["stepper"] = atm_stepper(small=smoke)
    return name, cfg


def atm_s2():
    name, cfg = atm_s1()
    name = "atm-s2"
    cfg = copy.deepcopy(cfg)
    cfg.update(_common(name, ATM_S2_EPOCHS, 0.999))
    cfg["train_loader"] = _loader(atm_dataset("0101", TRAIN), 4, 8)
    cfg["validation"] = _validation(atm_dataset("0201", VALID_0201), 4, 8)
    cfg["optimization"] = optimization(
        2e-5, 500, cosine_iters(TRAIN, ATM_STEP_HOURS, 4, ATM_S2_EPOCHS, 500)
    )
    cfg["stepper_training"]["n_forward_steps"] = {
        "start_value": 1,
        "milestones": [
            {"epoch": 2, "value": 2},
            {"epoch": 4, "value": 4},
            {"epoch": 7, "value": 12},
            {"epoch": 10, "value": 20},
        ],
    }
    cfg["stepper_training"]["parameter_init"] = {
        "weights_path": _final_ema("atm-s1", ATM_S1_EPOCHS)
    }
    return name, cfg


def ocn_s1(smoke=False):
    name = "ocn-smoke" if smoke else "ocn-s1"
    train = ("1940-01-06", "1944-01-01") if smoke else TRAIN
    valid_member, valid = ("0101", SMOKE_VALID_0101) if smoke else ("0201", VALID_0201)
    yrs = SMOKE_YEARS if smoke else None
    cfg = _common(name, SMOKE_EPOCHS if smoke else OCN_S1_EPOCHS, 0.999)
    merge_train = {"merge": ocn_sources("0101", train, years=yrs)}
    cfg["train_loader"] = _loader(merge_train, 4 if smoke else 16, 2 if smoke else 8)
    cfg["validation"] = _validation(
        {"merge": ocn_sources(valid_member, valid, years=yrs)},
        4 if smoke else 16,
        2 if smoke else 8,
    )
    warmup = 20 if smoke else 500
    batch = cfg["train_loader"]["batch_size"]
    cfg["optimization"] = optimization(
        1e-4,
        warmup,
        cosine_iters(train, OCN_STEP_HOURS, batch, cfg["max_epochs"], warmup),
    )
    cfg["stepper_training"] = {
        "n_forward_steps": 2 if smoke else 4,
        "loss": {"type": "MSE", "weights": dict(OCN_W1)},
    }
    cfg["stepper"] = ocn_stepper(small=smoke)
    return name, cfg


def ocn_s2():
    name, cfg = ocn_s1()
    name = "ocn-s2"
    cfg = copy.deepcopy(cfg)
    cfg.update(_common(name, OCN_S2_EPOCHS, 0.999))
    cfg["train_loader"]["batch_size"] = 4
    cfg["optimization"] = optimization(
        2e-5, 500, cosine_iters(TRAIN, OCN_STEP_HOURS, 4, OCN_S2_EPOCHS, 500)
    )
    cfg["stepper_training"]["n_forward_steps"] = {
        "start_value": 4,
        "milestones": [
            {"epoch": 5, "value": 8},
            {"epoch": 10, "value": 12},
            {"epoch": 15, "value": 20},
        ],
    }
    cfg["stepper_training"]["parameter_init"] = {
        "weights_path": _final_ema("ocn-s1", OCN_S1_EPOCHS)
    }
    return name, cfg


def cpl_c1(smoke=False):
    name = "cpl-smoke" if smoke else "cpl-c1"
    train = ("1940-01-06", "1941-01-01") if smoke else TRAIN
    valid_member, valid = ("0101", SMOKE_VALID_0101) if smoke else ("0201", VALID_0201)
    yrs = SMOKE_YEARS if smoke else None
    atm_parent = "atm-smoke" if smoke else "atm-s2"
    ocn_parent = "ocn-smoke" if smoke else "ocn-s2"
    atm_epochs = SMOKE_EPOCHS if smoke else ATM_S2_EPOCHS
    ocn_epochs = SMOKE_EPOCHS if smoke else OCN_S2_EPOCHS
    cfg = _common(name, 1 if smoke else 10, 0.9995)
    cfg["train_loader"] = _loader(cpl_dataset("0101", train, yrs), 2 if smoke else 4, 2)
    cfg["validation"] = _validation(cpl_dataset(valid_member, valid, yrs), 2, 2)
    warmup = 10 if smoke else 3000
    batch = cfg["train_loader"]["batch_size"]
    cfg["optimization"] = optimization(
        1e-5,
        warmup,
        cosine_iters(train, OCN_STEP_HOURS, batch, cfg["max_epochs"], warmup),
        coupled=True,
    )
    atm_loss = {
        "type": "EnsembleLoss",
        "kwargs": {"crps_weight": 0.9, "energy_score_weight": 0.1},
    }
    cfg["stepper_training"] = {
        "n_coupled_steps": 2 if smoke else 8,
        "n_ensemble": 2,
        "ocean": {
            "loss_weight": 1.0,
            "optimize_last_step_only": False,
            "n_steps": {
                "outcomes": [
                    {"steps": 1, "probability": 0.5},
                    {"steps": 2, "probability": 0.5},
                ]
                if smoke
                else [
                    {"steps": 2, "probability": 0.3},
                    {"steps": 4, "probability": 0.3},
                    {"steps": 8, "probability": 0.4},
                ]
            },
            "loss": {"type": "MSE", "weights": dict(OCN_W1)},  # keep MSE+W1 (P39)
            "parameter_init": {"weights_path": _final_ema(ocn_parent, ocn_epochs)},
        },
        "atmosphere": {
            "loss_weight": 1.0,
            "optimize_last_step_only": True,
            "loss": atm_loss,
            # Phase C1: atmosphere frozen.
            "parameter_init": {
                "weights_path": _final_ema(atm_parent, atm_epochs),
                "parameters": [{"frozen": {"include": ["*"]}}],
            },
        },
    }
    cfg["stepper"] = {
        "sst_name": "sst",
        "ocean_fraction_prediction": {
            "sea_ice_fraction_name": "ocean_sea_ice_fraction",
            "land_fraction_name": "LANDFRAC",
            "sea_ice_fraction_name_in_atmosphere": "ICEFRAC",
        },
        "combined_fluxes": _coupler_combined_fluxes(),
        "open_water_flux_scaling": {
            "names": ["hfds", "wfo"],
            "ice_free_sst_threshold": ICE_FREE_SST,
            "atmosphere_flux_fraction_name": "atmosphere_flux_fraction",
        },
        "static_flux_scaling": {
            "names": ["TAUX", "TAUY"],
            "fraction_name": "momentum_flux_fraction",
        },
        "ocean": {"timedelta": "5D", "stepper": ocn_stepper(small=smoke)},
        "atmosphere": {"timedelta": "6h", "stepper": atm_stepper(small=smoke)},
    }
    return name, cfg


STAGES = {
    "atm-s1": lambda: atm_s1(),
    "atm-s2": atm_s2,
    "ocn-s1": lambda: ocn_s1(),
    "ocn-s2": ocn_s2,
    "cpl-c1": lambda: cpl_c1(),
    "atm-smoke": lambda: atm_s1(smoke=True),
    "ocn-smoke": lambda: ocn_s1(smoke=True),
    "cpl-smoke": lambda: cpl_c1(smoke=True),
}


def generate(out_dir):
    paths = {}
    os.makedirs(out_dir, exist_ok=True)
    for key, build in STAGES.items():
        name, cfg = build()
        path = os.path.join(out_dir, f"{name}.yaml")
        with open(path, "w") as f:
            f.write(
                f"# generated by configs/experiments/s2d_v1/make_configs.py ({name}). "
                "DO NOT EDIT; regenerate.\n"
            )
            yaml.safe_dump(cfg, f, sort_keys=False)
        problems = check_config.check(cfg)
        if problems:
            raise RuntimeError(f"{name} fails the checker: {problems}")
        paths[name] = path
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=os.path.join(HERE, "generated"))
    args = parser.parse_args()
    for name, path in generate(args.out_dir).items():
        print(name, path)


if __name__ == "__main__":
    main()
