#!/usr/bin/env python
r"""Turn a make_hist_config.py config into the LR release's stochastic recipe at HR.

The recipe is that of the release atmosphere (2026-12-11-release-retrain, atm-s*;
from atm-S-prod-p2-3m-resA-s6): normalized residual prediction, random rollout
lengths of 1 to 40 steps with the gradient through the last step only, the CRPS +
energy-score ensemble loss, FSDS as an output, the energy budget
corrector, and the ocean's SST and sea ice held for 5 days as the coupler delivers
them (``TimeAugmentDatasetConfig`` mode ``hold``), with the SST also prescribed in
the loss target. The network, its sharding over 4 GPUs and the data reading stay
those of the HR config.

The held fields come from the gap-free ocean segments of prepare_ocean.py (the
hr-samudra experiment), as written by prepare_held.py: one time-augmented dataset
per segment, so no atmosphere sample needs an ocean record that does not exist.
An epoch is a fixed number of samples, drawn from shuffled passes over all training
times (no repeats until every time is used). Each split ends early enough that no
rollout reaches into the next one.

    python make_stochastic_config.py HIST.yaml OCEAN_PREPARED OUT.yaml \
        [--epochs 10] [--samples-per-epoch 2000] [--experiment-dir DIR]

CO2 is an input only if HIST.yaml was written with --co2. The release uses it; over
one ~20-year member it mostly encodes the date, so it is left out here by default.
"""

import argparse
import copy
import datetime
import json
import pathlib

import yaml

HELD = ["sst", "ocean_sea_ice_fraction"]
SURFACE_FRACTIONS = {
    "land_fraction_name": "LANDFRAC",
    "ocean_fraction_name": "OCNFRAC",
    "sea_ice_fraction_name": "ocean_sea_ice_fraction",
    "sea_ice_fraction_name_in_atmosphere": "ICEFRAC",
    "sea_surface_temperature_name": "sst",
}
ROLLOUT_LENGTHS = [  # the release's
    {"steps": 1, "probability": 0.55},
    {"steps": 2, "probability": 0.2},
    {"steps": 4, "probability": 0.1},
    {"steps": 12, "probability": 0.05},
    {"steps": 20, "probability": 0.05},
    {"steps": 40, "probability": 0.05},
]


def source(segment_dir: str, case: str) -> dict:
    """The held ocean fields of one gap-free segment (written by prepare_held.py)."""
    return {
        "data_path": f"{segment_dir}/held",
        "file_pattern": "held5d.*.nc",
        "mask_and_scale": True,
        "rename": {"iceAreaTotal": "ocean_sea_ice_fraction"},
        "overwrite": {"add_scalar": {"sst": 273.15}},
    }


def held(base: dict, segment_dir: str, case: str) -> dict:
    return {
        "base": base,
        "source": source(segment_dir, case),
        "names": list(HELD),
        "mode": "hold",
        "surface_fractions": dict(SURFACE_FRACTIONS),
    }


def iso(t: datetime.datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%S")


def parse(s: str) -> datetime.datetime:
    return datetime.datetime.fromisoformat(s[:19])


def segment_for(segments: list[dict], start: str, stop: str) -> dict:
    """The segment whose held fields cover [start, stop]."""
    for s in segments:
        end = parse(s["stop"]) + datetime.timedelta(days=5)
        if s["start"] <= start and parse(stop) < end:
            return s
    raise SystemExit(f"no gap-free ocean segment covers {start} .. {stop}")


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("hist", type=pathlib.Path)
    p.add_argument("ocean", type=pathlib.Path, help="prepare_ocean.py output")
    p.add_argument("out", type=pathlib.Path)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--samples-per-epoch", type=int, default=2000)
    p.add_argument("--experiment-dir", default="OVERRIDE_ME")
    p.add_argument(
        "--max-rollout",
        type=int,
        default=max(o["steps"] for o in ROLLOUT_LENGTHS),
        help="drop the release's longer rollout lengths and renormalize the rest; "
        "every sample is loaded at the longest length, and at HR the 41-time "
        "samples of the full recipe do not fit 40 GB cards",
    )
    p.add_argument(
        "--unaccounted-heating",
        type=float,
        default=0.09,
        help="W/m2 for the energy corrector; the default is the LR release's",
    )
    args = p.parse_args()
    c = yaml.safe_load(args.hist.read_text())
    meta = json.loads((args.ocean / "segments.json").read_text())
    case, segments = meta["case"], meta["segments"]
    step = c["stepper"]["step"]["config"]
    co2 = "global_mean_co2" in step["in_names"]

    lengths = [dict(o) for o in ROLLOUT_LENGTHS if o["steps"] <= args.max_rollout]
    if not lengths:
        raise SystemExit(f"no rollout length is at most {args.max_rollout}")
    total = sum(o["probability"] for o in lengths)
    for o in lengths:
        o["probability"] = round(o["probability"] / total, 6)
    lengths[-1]["probability"] = round(
        1 - sum(o["probability"] for o in lengths[:-1]), 6
    )
    longest = max(o["steps"] for o in lengths)

    # ---- data: atmosphere base, ocean fields held from the matching segment
    train_base = c["train_loader"]["dataset"]
    val_base = c["validation"]["loader"]["dataset"]
    v0 = val_base["subset"]["start_time"]
    # sample start times: a rollout may not reach into the next split
    t0 = train_base["subset"]["start_time"]
    t1 = iso(parse(v0) - datetime.timedelta(hours=6 * longest))
    test_start = iso(parse(v0[:4] + "-12-31T00:00:00") + datetime.timedelta(days=1))
    # validation steps once (2 times) per sample, starting every 7th time so that
    # all four times of day are used
    v1 = iso(parse(test_start) - datetime.timedelta(hours=12))
    val_base["subset"] = {"start_time": v0, "stop_time": v1, "step": 7}
    members = []
    for s in segments:
        start = max(t0, s["start"])
        # held fields exist up to 5 days after the segment's last ocean record,
        # and the stop is the last sample start: leave room for the longest rollout
        covered = parse(s["stop"]) + datetime.timedelta(days=5, hours=-6)
        stop = min(t1, iso(covered - datetime.timedelta(hours=6 * longest)))
        if start >= stop:
            continue
        base = copy.deepcopy(train_base)
        base["subset"] = {"start_time": start, "stop_time": stop}
        members.append(held(base, s["dir"], case))
    if not members:
        raise SystemExit("no ocean segment overlaps the training period")
    c["train_loader"] = {
        "batch_size": 1,  # one sample per 4-GPU spatial group
        "num_data_workers": 2,
        # a 41-time sample tile is ~2 GB and PBS gives 16 GB of /dev/shm
        "prefetch_factor": 1,
        "dataset": {"concat": members},
        "sample_with_replacement": args.samples_per_epoch,
        # every training time is used once before any repeats
        "sample_without_repeats": True,
    }
    val = c["validation"]["loader"]
    val["dataset"] = held(val["dataset"], segment_for(segments, v0, v1)["dir"], case)
    val.update(batch_size=1, num_data_workers=2, prefetch_factor=1)
    val.pop("time_buffer", None)
    # inline inference: 30 days from the start of the validation year
    inf = c["inference"][0]
    first = iso(parse(v0) + datetime.timedelta(days=5))
    inf["loader"]["start_indices"]["times"] = [first]
    inf_base = copy.deepcopy(inf["loader"]["dataset"])
    inf_base.pop("subset", None)
    s = segment_for(segments, first, iso(parse(first) + datetime.timedelta(days=31)))
    inf["loader"]["dataset"] = held(inf_base, s["dir"], case)
    inf.update(n_forward_steps=120, epochs={"start": 2, "step": 2})

    # ---- model and training: the release recipe
    step["residual_prediction"] = {"names": None, "normalized": True}
    step["ocean"]["sea_surface_temperature_name"] = "sst"
    if "FSDS" not in step["out_names"]:
        step["out_names"].append("FSDS")
    corrector = step["corrector"]
    for name in ("FSDS", "FLUT"):
        if name not in corrector["force_positive_names"]:
            corrector["force_positive_names"].append(name)
    corrector["total_energy_budget_correction"] = {
        "method": "constant_temperature",
        "surface_upward_sw_from_net": True,
        "constant_unaccounted_heating": args.unaccounted_heating,
    }
    c["stepper_training"] = {
        "n_ensemble": 2,
        "n_forward_steps": {"outcomes": lengths},
        "optimize_last_step_only": True,
        "loss": {
            "type": "EnsembleLoss",
            "kwargs": {"crps_weight": 0.9, "energy_score_weight": 0.1},
        },
        "prescribe_sst_in_loss_target": True,
    }
    c.update(
        experiment_dir=args.experiment_dir,
        max_epochs=args.epochs,
        # a full checkpoint is ~34 GB: keep the last one, and EMA weights (8 GB)
        # every other epoch
        checkpoint_save_epochs={"start": args.epochs, "step": 1},
        ema_checkpoint_save_epochs={"step": 2},
        checkpoint_every_n_batches=400,
        # the default 1000 one-sample rollouts after each 2000-sample epoch cost
        # half an epoch
        train_evaluation_samples=64,
    )
    header = (
        "# Generated by scripts/make_stochastic_config.py from "
        f"{args.hist} and {args.ocean / 'segments.json'}: edit those, not this.\n"
        f"# Release stochastic recipe at HR; train {t0[:10]} .. {t1[:10]} in "
        f"{len(members)} segment(s), {args.samples_per_epoch} samples/epoch, "
        f"validation {v0[:4]}, rollouts up to {longest} steps, "
        f"{'with' if co2 else 'without'} CO2.\n"
    )

    class Plain(yaml.SafeDumper):
        def ignore_aliases(self, data):
            return True

    args.out.write_text(header + yaml.dump(c, Dumper=Plain, sort_keys=False))
    print(header.strip())


if __name__ == "__main__":
    main()
