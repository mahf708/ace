#!/usr/bin/env python
"""Write the HR Samudra config from `segments.json` (see prepare_ocean.py).

The model, masking and corrector are the LR historical ocean baseline's (E11 of
e3sm_hist_v20260812) at 0.25 deg, with one sample per GPU. The ocean is forced with
the atmosphere's own 5-day-mean fluxes if prepare_fluxes.py was run, which is what
the coupler delivers, and else with the fluxes MPAS received. Splits: the last
complete year and the one before are
held out for testing, the year before them is validation, and the rest train.

    python make_ocean_config.py PREPARED_DIR STATS_DIR OUT.yaml [--epochs 150]
"""

import argparse
import copy
import json
import pathlib

import cftime
import yaml

L = range(19)
PROGNOSTIC = ["sst", "ssh", "ocean_sea_ice_fraction", "iceVolumeTotal"] + [
    f"{v}Coarsened_{k}"
    for v in ("temperature", "salinity", "velocityZonal", "velocityMeridional")
    for k in L
]
FORCING = (
    "TAUX TAUY surface_precipitation_rate frozen_precipitation_rate FLUS FLDS FSNS "
    "LHFLX SHFLX"
).split()


MPAS_FLUXES = {  # what MPAS receives, under the atmosphere's names and signs
    "rename": {
        "windStressZonal": "TAUX",
        "windStressMeridional": "TAUY",
        "shortWaveHeatFlux": "FSNS",
        "longWaveHeatFluxDown": "FLDS",
        "longWaveHeatFluxUp": "FLUS",
        "latentHeatFlux": "LHFLX",
        "sensibleHeatFlux": "SHFLX",
        "snowFlux": "frozen_precipitation_rate",
    },
    "overwrite": {
        "multiply_scalar": {
            k: -1.0 for k in ("TAUX", "TAUY", "FLUS", "LHFLX", "SHFLX")
        },
        "add_scalar": {"sst": 273.15},
    },
    "combine": {
        "surface_precipitation_rate": {
            "rainFlux": 1.0,
            "frozen_precipitation_rate": 1.0,
        }
    },
}


HFDS = {  # net heat flux into the ocean, as in the LR release ocean
    "shortWaveHeatFlux": 1.0,
    "longWaveHeatFluxDown": 1.0,
    "longWaveHeatFluxUp": 1.0,
    "latentHeatFlux": 1.0,
    "sensibleHeatFlux": 1.0,
    "seaIceHeatFlux": 1.0,
    "icebergHeatFlux": 1.0,
    "snowFluxLf": -1.0,
    "iceRunoffFluxLf": -1.0,
}
ROLLOUT = 4  # training rollout, in 5-day steps
INFERENCE_STEPS = 36  # 180 days, so validation-year forecasts stay in that year


def stream(directory: str, pattern: str, window: dict | None, **extra) -> dict:
    out = {"data_path": directory, "file_pattern": pattern, **extra}
    if window is not None:
        out["subset"] = dict(window)
    return out


def merged(
    segment: dict, case: str, window: dict | None, eam_fluxes: bool
) -> list[dict]:
    d = segment["dir"]
    # several fields at once: one at a time is limited by the filesystem's latency
    cdf5 = {"engine": "cdf5", "mask_and_scale": True, "read_threads": 8}
    if eam_fluxes:
        # hfds, the heat flux MPAS received, only drives the heat-content corrector
        fluxes = {
            "overwrite": {"add_scalar": {"sst": 273.15}},
            "combine": {"hfds": dict(HFDS)},
        }
    else:
        fluxes = MPAS_FLUXES
    streams = [
        stream(
            f"{d}/depth",
            f"{case}.mpaso.hist.am.fmeDepthCoarsening.*.nc",
            window,
            **cdf5,
        ),
        stream(
            f"{d}/derived",
            f"{case}.mpaso.hist.am.fmeDerivedFields.*.nc",
            window,
            **cdf5,
            **fluxes,
        ),
        stream(
            f"{d}/ice",
            f"{case}.mpassi.hist.am.fmeSeaiceDerivedFields.*.nc",
            window,
            **cdf5,
            rename={"iceAreaTotal": "ocean_sea_ice_fraction"},
        ),
        stream(f"{d}/aux", "landfrac5d.*.nc", window),
    ]
    if eam_fluxes:
        flux = {"engine": "cdf5", "read_threads": 8}
        streams.append(stream(f"{d}/flux", "flux5d.*.nc", window, **flux))
    return streams


def shift(time: str, days: float) -> str:
    units, cal = "days since 0001-01-01", "noleap"
    t = cftime.date2num(
        cftime.datetime.strptime(time, "%Y-%m-%dT%H:%M:%S", cal), units, cal
    )
    return cftime.num2date(t + days, units, cal).strftime("%Y-%m-%dT%H:%M:%S")


def rollout_starts(first: str, stop: str, n: int, steps: int) -> list[str]:
    """Evenly spaced starts (n of them) on the 5-day axis from ``first``, each
    with a rollout of ``steps`` ending by ``stop``. One start per GPU: two on a
    40 GB card run out of memory.
    """
    units, cal = "days since 0001-01-01", "noleap"
    t0, t1 = (
        cftime.date2num(
            cftime.datetime.strptime(x, "%Y-%m-%dT%H:%M:%S", cal), units, cal
        )
        for x in (first, stop)
    )
    last = int((t1 - t0) // 5) - steps
    if last < n:
        raise SystemExit(f"too short for {n} rollouts of {steps} steps")
    dates = cftime.num2date(
        [t0 + 5 * (i * last // (n - 1)) for i in range(n)], units, cal
    )
    return [d.strftime("%Y-%m-%dT%H:%M:%S") for d in dates]


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("prepared", type=pathlib.Path)
    p.add_argument("stats", type=pathlib.Path)
    p.add_argument("out", type=pathlib.Path)
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument(
        "--lr-recipe",
        action="store_true",
        help="train with the LR baseline's MSE loss, precision and optimizer instead "
        "of those of Samudra 2 (arXiv:2606.02610), for comparison only",
    )
    p.add_argument(
        "--stochastic",
        action="store_true",
        help="noise-conditioned Samudra trained on a 2-member CRPS ensemble with the "
        "channel loss weights of the LR release ocean (ocn-prod-stoch-2m), in place of "
        "the dynamic channel weights",
    )
    p.add_argument(
        "--widths",
        default="280,380,480,520",
        help="channel widths of the four levels (Samudra 2's by default); the "
        "stochastic ensemble needs narrower ones to fit 40 GB cards at 0.25 deg",
    )
    p.add_argument("--batch-size", type=int, default=4, help="one sample per GPU")
    args = p.parse_args()
    meta = json.loads((args.prepared / "segments.json").read_text())
    case, segments = meta["case"], meta["segments"]
    eam = meta.get("forcing") == "eam"
    last = segments[-1]
    # the year ending in the last segment is complete if it reaches 27 December
    year = int(last["stop"][:4]) - (last["stop"][5:10] < "12-27")
    val = year - 2
    # sample start times: a rollout may not reach into the next split
    val_start = f"{val:04d}-01-01T00:00:00"
    test_start = f"{val + 1:04d}-01-01T00:00:00"
    train_stop = shift(val_start, -5 * ROLLOUT - 1)
    val_window = {
        "start_time": val_start,
        "stop_time": shift(test_start, -5 * ROLLOUT - 1),
    }
    # the run's first month holds the cold start of the 5-day means
    y0, m0 = int(segments[0]["start"][:4]), int(segments[0]["start"][5:7])
    train_start = f"{y0 + m0 // 12:04d}-{m0 % 12 + 1:02d}-01T00:00:00"
    if last["start"] >= val_window["start_time"]:
        raise SystemExit("a gap falls inside the held-out years; adjust the splits")
    parts = []
    for s in segments:
        start = max(s["start"], train_start)
        if start < train_stop and start < s["stop"]:
            stop = min(s["stop"], train_stop)
            parts.append(merged(s, case, {"start_time": start, "stop_time": stop}, eam))
    train = [{"concat": [part[i] for part in parts]} for i in range(len(parts[0]))]
    # inline forecasts from the validation year, ending inside it
    starts = rollout_starts(
        shift(val_start, 5),
        test_start,
        n=max(args.batch_size, 2),
        steps=INFERENCE_STEPS,
    )
    config = {
        "experiment_dir": "OVERRIDE_ME",
        "save_checkpoint": True,
        "save_per_epoch_diagnostics": False,
        "seed": 1,
        "validate_using_ema": True,
        # ramped: at a fixed 0.999 a short run's average is still the random start
        "ema": {"decay": 0.999, "faster_decay_at_start": True},
        "max_epochs": args.epochs,
        # the default 1000 samples of end-of-epoch evaluation cost a large part
        # of an HR epoch
        "train_evaluation_samples": 64,
        "checkpoint_save_epochs": {"step": 10},
        "ema_checkpoint_save_epochs": {"step": 10},
        "inference": [
            {
                "name": "inference",
                "weight": 1.0,
                "epochs": {"start": 4, "step": 5},
                "n_forward_steps": INFERENCE_STEPS,
                "forward_steps_in_memory": 1,
                "loader": {
                    "start_indices": {"times": starts},
                    "dataset": {"merge": merged(last, case, None, eam)},
                    "num_data_workers": 1,
                },
            }
        ],
        "logging": {
            "log_to_screen": True,
            "log_to_wandb": False,
            "log_to_file": True,
            "project": "Samudra-E3SMv3-HR",
            "entity": "e3sm-aig",
        },
        # a 5-time, 91-field sample is ~2 GB: more workers exhaust /dev/shm
        "train_loader": {
            "batch_size": args.batch_size,
            "num_data_workers": 2,
            "prefetch_factor": 1,
            "dataset": {"merge": train},
        },
        "validation": {
            "loader": {
                "batch_size": args.batch_size,
                "num_data_workers": 2,
                "prefetch_factor": 1,
                "dataset": {"merge": merged(last, case, val_window, eam)},
            },
            "aggregator": {
                "snapshot": {"enabled": False},
                "mean_map": {"enabled": False},
                "ensemble_denorm": {"log_mean_maps": False},
            },
        },
        "optimization": {
            "enable_automatic_mixed_precision": False,
            "lr": 0.0001,
            "optimizer_type": "AdamW",
            "use_gradient_accumulation": True,
            "kwargs": {"weight_decay": 0.01, "fused": True},
        },
        "stepper_training": {"n_forward_steps": ROLLOUT, "loss": {"type": "MSE"}},
        "stepper": {
            "input_masking": {
                "mask_value": 0,
                "fill_value": 0.0,
                "exclude_names_and_prefixes": ["LANDFRAC"] + (["hfds"] if eam else []),
            },
            "step": {
                "type": "single_module",
                "config": {
                    "builder": {
                        "type": "Samudra",
                        "config": {
                            "ch_width": [int(w) for w in args.widths.split(",")],
                            "dilation": [1, 2, 4, 8],
                            "n_layers": [1, 1, 1, 1],
                            "norm": "instance",
                            "upscale_factor": 2,
                            "checkpoint_strategy": "all",
                        },
                    },
                    "normalization": {
                        "network": {
                            "global_means_path": str(args.stats / "centering.nc"),
                            "global_stds_path": str(
                                args.stats / "scaling-full-field.nc"
                            ),
                        }
                    },
                    "next_step_forcing_names": list(FORCING),
                    "in_names": ["LANDFRAC", "sea_surface_fraction"]
                    + FORCING
                    + PROGNOSTIC,
                    "out_names": list(PROGNOSTIC),
                    "corrector": {
                        "type": "ocean_corrector",
                        "config": {
                            "force_positive_names": [
                                f"salinityCoarsened_{k}" for k in L
                            ]
                            + ["iceVolumeTotal"],
                            "sea_ice_fraction_correction": {
                                "sea_ice_fraction_name": "ocean_sea_ice_fraction",
                                "land_fraction_name": "LANDFRAC",
                                "remove_negative_ocean_fraction": False,
                                "sea_ice_thickness_name": "iceVolumeTotal",
                                "zero_where_ice_free_names": ["iceVolumeTotal"],
                                "freezing_excess_ramp": [2.0, 8.0],
                            },
                        },
                    },
                },
            },
        },
    }
    if eam:
        # the LR release ocean's heat-content constraint: the column heat change
        # follows the heat flux MPAS received (hfds), corrected with a profile
        step = config["stepper"]["step"]["config"]
        step["corrector_forcing_names"] = ["hfds"]
        step["corrector"]["config"]["ocean_heat_content_correction"] = {
            "method": "additive_profile",
            "temperature_prefix": "temperatureCoarsened_",
            "profile": "exponential",
            "e_folding_depth": 250.0,
            "density": 1026.0,
            "specific_heat": 3996.0,
            "constant_unaccounted_heating": 0.0,
        }
    if not args.lr_recipe:
        builder = config["stepper"]["step"]["config"]["builder"]["config"]
        builder["zonally_periodic_upsample"] = True
        config["stepper_training"]["dynamic_channel_weights"] = {
            "window": 25,
            "max_ratio": 20.0,
        }
        config["optimization"].update(
            enable_automatic_mixed_precision=True,
            lr=0.0006,
            optimizer_type="Adam",
            kwargs={"fused": True},
            max_grad_norm=1.0,
            scheduler={
                "type": "CosineAnnealingLR",
                "kwargs": {"T_max": args.epochs},
            },
        )
    if args.stochastic:
        if args.lr_recipe:
            raise SystemExit("--stochastic builds on the Samudra 2 recipe")
        builder = config["stepper"]["step"]["config"]["builder"]["config"]
        builder.update(noise_embed_dim=32, conditioned_blocks="all_blocks")
        training = config["stepper_training"]
        # fixed weights replace the dynamic ones (they cannot be combined; in a
        # 10-epoch HR ablation the dynamic weights did not lower the mean error)
        training.pop("dynamic_channel_weights")
        training.update(
            n_ensemble=2,
            loss={
                "type": "EnsembleLoss",
                "kwargs": {"crps_weight": 0.9, "energy_score_weight": 0.1},
                "weights": {
                    "sst": 2.0,
                    "ssh": 2.0,
                    "ocean_sea_ice_fraction": 2.0,
                    "iceVolumeTotal": 2.0,
                },
            },
        )
    header = (
        f"# Generated by scripts/make_ocean_config.py from {args.prepared}.\n"
        f"# {case}: train {train_start[:10]} .. {train_stop[:10]} in "
        f"{len(parts)} gap-free segment(s), "
        f"{'EAM' if eam else 'MPAS'} fluxes, validation {val}, test {val + 1}-{year}"
        f"{', stochastic' if args.stochastic else ''}.\n"
    )
    args.out.write_text(header + yaml.safe_dump(copy.deepcopy(config), sort_keys=False))
    print(header, "inference starts:", starts)


if __name__ == "__main__":
    main()
