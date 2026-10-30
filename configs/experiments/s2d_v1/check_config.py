"""Check a training yaml (atmosphere, ocean or coupled) against the S2D-v1
recipe rules.

    python check_config.py CONFIG.yaml [CONFIG.yaml ...]

Exit status 1 if any config has problems; each problem is printed. Rules:

- no banned leak names among the network inputs (``in_names``) of any
  component: FLUS and FSUS for the ocean (target-SST and target-ice
  oracles), aerosol weather (aerindexall, colccn.3) everywhere, MPAS
  ``*HeatFlux*`` / rain / snow fields and EAM FSNS as ocean inputs;
- an explicit top-level ``seed``;
- an LR scheduler;
- per-epoch EMA checkpoints (``ema_checkpoint_save_epochs``);
- training and validation data disjoint in (member, time);
- coupled: the ocean's ``model_state_fluxes`` match the coupler's
  ``combined_fluxes`` (names, terms under their coupled names, emission).
"""

import datetime
import re
import sys
from collections.abc import Iterator
from typing import Any

import yaml

BANNED_EVERYWHERE = {"aerindexall", "colccn.3"}
BANNED_OCEAN = {
    "FLUS",
    "FSUS",
    "FSNS",
    "rainFlux",
    "snowFlux",
    "surface_precipitation_rate",
    "frozen_precipitation_rate",
}
# MPAS ocean-side heat fluxes carry the target window's (1 - ice) (P02).
BANNED_OCEAN_PATTERN = re.compile(r"HeatFlux", re.IGNORECASE)
# Data renames into network names: a banned *source* field renamed to an
# allowed name is still a leak.
BANNED_OCEAN_SOURCES = {
    "longWaveHeatFluxUp",
    "shortWaveHeatFlux",
    "rainFlux",
    "snowFlux",
    "FSUS",
    "FLUS",
    "FSNS",
}

_MEMBER = re.compile(r"historical_(\d{4})")
_YEAR_GLOB = re.compile(r"\.(\d{3,4})\[")


def _is_coupled(config: dict) -> bool:
    stepper = config.get("stepper", {})
    return "ocean" in stepper and "atmosphere" in stepper


def _components(config: dict) -> dict[str, dict]:
    """Map 'atmosphere'/'ocean' to the component's stepper dict."""
    stepper = config.get("stepper", {})
    if _is_coupled(config):
        return {
            "atmosphere": stepper["atmosphere"]["stepper"],
            "ocean": stepper["ocean"]["stepper"],
        }
    step_cfg = stepper.get("step", {}).get("config", {})
    builder = step_cfg.get("builder", {}).get("type", "")
    realm = "ocean" if builder in ("Samudra", "FloeNet") else "atmosphere"
    return {realm: stepper}


def _step_config(stepper: dict) -> dict:
    return stepper.get("step", {}).get("config", stepper)


def _dataset_entries(dataset: Any) -> Iterator[tuple[str | None, dict]]:
    """Yield (realm, leaf dataset dict) for every leaf in a dataset tree."""
    if isinstance(dataset, list):
        for d in dataset:
            yield from _dataset_entries(d)
        return
    if not isinstance(dataset, dict):
        return
    if "data_path" in dataset:
        yield None, dataset
        return
    for key in ("merge", "concat"):
        if key in dataset:
            yield from _dataset_entries(dataset[key])
    for realm in ("ocean", "atmosphere"):
        if realm in dataset:
            for _, leaf in _dataset_entries(dataset[realm]):
                yield realm, leaf


def _renamed_sources(config: dict, realm: str) -> dict[str, str]:
    """Map renamed-to name -> source name over every data leaf of a realm."""
    out: dict[str, str] = {}
    loaders = [config.get("train_loader", {}).get("dataset")]
    for leaf_realm, leaf in (
        e for d in loaders for e in _dataset_entries(d) if d is not None
    ):
        if leaf_realm not in (None, realm):
            continue
        for src, dst in (leaf.get("rename") or {}).items():
            out[dst] = src
    return out


def check_leaks(config: dict) -> list[str]:
    problems = []
    for realm, stepper in _components(config).items():
        in_names = set(_step_config(stepper).get("in_names", []))
        for name in sorted(in_names & BANNED_EVERYWHERE):
            problems.append(f"{realm} input {name!r} is A3 aerosol weather (P04)")
        if realm != "ocean":
            continue
        for name in sorted(in_names & BANNED_OCEAN):
            problems.append(f"ocean input {name!r} is banned (P01/P02 leak)")
        for name in sorted(in_names):
            if BANNED_OCEAN_PATTERN.search(name):
                problems.append(f"ocean input {name!r} is an MPAS heat flux (P02)")
        renamed = _renamed_sources(config, "ocean" if _is_coupled(config) else realm)
        for name in sorted(in_names):
            src = renamed.get(name)
            if src is not None and src in BANNED_OCEAN_SOURCES:
                problems.append(
                    f"ocean input {name!r} is renamed from banned field {src!r}"
                )
    return problems


def check_training_rules(config: dict) -> list[str]:
    problems = []
    if config.get("seed") is None:
        problems.append("no explicit seed (P39)")
    opt = config.get("optimization", {})
    sched = opt.get("scheduler") or {}
    if not (sched.get("type") or sched.get("schedulers")):
        problems.append("no LR scheduler (P38)")
    ema_epochs = config.get("ema_checkpoint_save_epochs")
    if not ema_epochs:
        problems.append("no ema_checkpoint_save_epochs (P39/P46)")
    for i, val in enumerate(_validation_entries(config)):
        if not val.get("evaluate_all_steps", True):
            problems.append(f"validation[{i}] has evaluate_all_steps false (P46)")
    return problems


def _validation_entries(config: dict) -> list[dict]:
    val = config.get("validation")
    if val is None:
        return []
    return val if isinstance(val, list) else [val]


def _parse_time(value: Any) -> datetime.datetime:
    if isinstance(value, datetime.datetime):
        return value
    if isinstance(value, datetime.date):
        return datetime.datetime(value.year, value.month, value.day)
    text = str(value).replace("T", " ")
    year, month, day = (int(x) for x in text.split(" ")[0].split("-"))
    return datetime.datetime(year, month, day)


_FAR_PAST = datetime.datetime(1, 1, 1)
_FAR_FUTURE = datetime.datetime(9999, 1, 1)


def _intervals(dataset: Any) -> list[tuple[str, datetime.datetime, datetime.datetime]]:
    """(member, start, stop) per leaf. A leaf without a subset spans all
    time (or the years its file pattern names, if it pins a decade).
    """
    out = []
    for _, leaf in _dataset_entries(dataset):
        match = _MEMBER.search(leaf.get("data_path", "") + leaf.get("file_pattern", ""))
        if match is None:
            continue  # static or derived inputs (landfrac5d, eam5d, ...)
        member = match.group(1)
        subset = leaf.get("subset") or {}
        start = subset.get("start_time")
        stop = subset.get("stop_time")
        out.append(
            (
                member,
                _parse_time(start) if start is not None else _FAR_PAST,
                _parse_time(stop) if stop is not None else _FAR_FUTURE,
            )
        )
    return out


def check_disjoint(config: dict) -> list[str]:
    train = _intervals(config.get("train_loader", {}).get("dataset"))
    problems = []
    for i, val in enumerate(_validation_entries(config)):
        for vm, vs, ve in _intervals(val.get("loader", {}).get("dataset")):
            for tm, ts, te in train:
                if vm == tm and vs < te and ts < ve:
                    problems.append(
                        f"validation[{i}] member {vm} {vs:%Y-%m-%d}..{ve:%Y-%m-%d} "
                        f"overlaps training {ts:%Y-%m-%d}..{te:%Y-%m-%d} (P46)"
                    )
    return sorted(set(problems))


def check_coupled_fluxes(config: dict) -> list[str]:
    if not _is_coupled(config):
        return []
    stepper = config["stepper"]
    msf = stepper["ocean"]["stepper"].get("model_state_fluxes")
    combined = {c["name"]: c for c in stepper.get("combined_fluxes", [])}
    if msf is None:
        return ["coupled ocean has no model_state_fluxes (P14)"]
    names = msf.get("coupled_term_names") or {}
    problems = []
    ocean = {c["name"]: c for c in msf["combined_fluxes"]}
    if set(ocean) != set(combined):
        problems.append(
            f"ocean model_state_fluxes {sorted(ocean)} != coupler combined_fluxes "
            f"{sorted(combined)} (P14)"
        )
    for name in sorted(set(ocean) & set(combined)):
        o_terms = {names.get(k, k): v for k, v in ocean[name]["terms"].items()}
        if o_terms != combined[name]["terms"]:
            problems.append(f"flux {name!r}: ocean terms {o_terms} != coupler terms")
        o_e = ocean[name].get("sst_emission_coefficient", 0.0)
        c_e = combined[name].get("sst_emission_coefficient", 0.0)
        if o_e != c_e:
            problems.append(f"flux {name!r}: emission {o_e} != coupler {c_e}")
    scaled = set((stepper.get("open_water_flux_scaling") or {}).get("names", []))
    unscaled = sorted(set(combined) - scaled)
    if unscaled:
        problems.append(f"coupler fluxes {unscaled} are not open-water scaled (P02)")
    return problems


def check(config: dict) -> list[str]:
    return (
        check_leaks(config)
        + check_training_rules(config)
        + check_disjoint(config)
        + check_coupled_fluxes(config)
    )


def main(paths: list[str]) -> int:
    status = 0
    for path in paths:
        with open(path) as f:
            config = yaml.safe_load(f)
        problems = check(config)
        print(f"{path}: {'OK' if not problems else 'FAIL'}")
        for p in problems:
            print(f"  - {p}")
        status |= bool(problems)
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
