#!/usr/bin/env python3
"""Generate the retrain training configs from the release's own configs.

Sources (read-only; the release's executed training configs, see
../2026-10-30-e3sm-hist-v2026.10.0/notes/provenance/B4e3+Se50.yaml):
  atm   configs/atm-S-prod-p2-3m-resA-s6.yaml  (E66S06, from scratch, 0101+0201+0301)
  ocn   configs/ocn-prod-stoch-2m-s1.yaml      (E72S01 = Se50, from scratch, 0101+0201)

Only these keys change; everything else (model, loss, windows, optimizer, corrector, stats, samples
per epoch, validation, inline inference) is copied unchanged:
  - experiment_dir -> runs/<name> under this campaign; seed; max_epochs
  - logging: W&B off; scalar metrics to <experiment_dir>/metrics (JSONL)
  - data paths -> staged members /pscratch/sd/m/mahf708/e3sm-members/<case>/run
    (0301 is now the CFS run, which is a different run from the one the release used)
  - ocean: + member 0301 (a copy of the 0201 block), so both components train on 0101+0201+0301
  - 0301 (both): two members on its contiguous segments, run-seg1 (<= 2029-10-28) and run-seg2 (>= 2029-11-07),
    because its MPAS 5-day output lacks the 2029-11-02 record and fme requires a uniform timestep per member
  - ocean: stats copied into this campaign (the old campaign folder is a deletion candidate)
  - ocean corrector: + freezing_excess_ramp [2.0, 8.0], the rc3 inference setting
    (the release trained without it and added it at inference time)

Usage: python make_configs.py [--check]   (--check prints a structural diff vs. the sources)
"""

import copy
import shutil
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
OLD = Path("/pscratch/sd/m/mahf708/ace/configs/experiments/2026-10-30-e3sm-hist-v2026.10.0")
MEMBERS = Path("/pscratch/sd/m/mahf708/e3sm-members")
OUT = HERE / "configs"
RUNS = HERE / "runs"
STATS_SRC = OLD / "stats/ocean-eam5d-oceanmask-v3"
STATS = HERE / "stats/ocean-eam5d-oceanmask-v3"

ATM_SEEDS = [1, 2, 3, 4, 5]
OCN_SEEDS = [1, 2, 3]
ATM_EPOCHS = 10
OCN_EPOCHS = 100  # 50 at launch; raised 12-12 (user). Constant lr, no scheduler: training on = resuming at 50
FREEZING_RAMP = [2.0, 8.0]

PATH_MAP = {
    "/pscratch/sd/m/mahf708/v3.LR.historical_0101.aigo/run": f"{MEMBERS}/v3.LR.historical_0101.aigo/run",
    "/pscratch/sd/m/mahf708/v3.LR.historical_0201.aigo_cpl/run-links": f"{MEMBERS}/v3.LR.historical_0201.aigo_cpl/run",
    "/pscratch/sd/m/mahf708/v3.LR.historical_0301.aigo_cpl/run": f"{MEMBERS}/v3.LR.historical_0301.aigo_cpl/run",
    str(STATS_SRC): str(STATS),
}


def remap(obj):
    """Return obj with every string value passed through PATH_MAP; fail on any unmapped old path."""
    if isinstance(obj, dict):
        return {k: remap(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [remap(v) for v in obj]
    if isinstance(obj, str):
        for old, new in PATH_MAP.items():
            if obj == old or obj.startswith(old + "/"):
                return new + obj[len(old):]
        if obj.startswith(("/pscratch/sd/m/mahf708/v3.LR.", "/pscratch/sd/m/mahf708/ace/")):
            raise ValueError(f"unmapped path left in config: {obj}")
    return obj


def common(cfg, name, seed, epochs):
    exp = RUNS / name
    cfg["experiment_dir"] = str(exp)
    cfg["seed"] = seed
    cfg["max_epochs"] = epochs
    log = cfg["logging"]
    log["log_to_wandb"] = False
    log.pop("project", None)
    log.pop("entity", None)
    log["metrics_log_dir"] = str(exp / "metrics")
    return cfg


def add_0301(concat):
    """Append a 0301 member: a copy of the 0201 entry with the case name swapped."""
    src = [m for m in concat if "0201" in yaml.safe_dump(m)]
    assert len(src) == 1 and not any("0301" in yaml.safe_dump(m) for m in concat)
    text = yaml.safe_dump(src[0]).replace("v3.LR.historical_0201.aigo_cpl", "v3.LR.historical_0301.aigo_cpl")
    concat.append(yaml.safe_load(text))


SEG_0301 = {  # CFS 0301 MPAS 5-day streams lack 2029-11-02 (records ...10-28, 11-07...); see e3sm-members/<0301>/SEGMENTS-README.txt
    "run-seg1": {"atm": {"stop_time": "2029-10-28T00:00:00"}, "ocn": {"stop_time": "2029-10-08"}},  # last 5-day record 10-28 minus the 4-step (20-day) window: landfrac5d extends past the gap, MPAS does not
    "run-seg2": {"atm": {"start_time": "2029-11-08T00:00:00"}, "ocn": {"start_time": "2029-11-07"}},
}


def split_0301(concat, kind):
    """Replace the 0301 member by two members on its contiguous segments (symlink dirs run-seg1 / run-seg2)."""
    idx = [i for i, m in enumerate(concat) if "historical_0301" in yaml.safe_dump(m)]
    assert len(idx) == 1
    text = yaml.safe_dump(concat.pop(idx[0]))
    assert "historical_0301.aigo_cpl/run\n" in text or "historical_0301.aigo_cpl/run\n" in text.replace("'", "")
    for seg, clip in SEG_0301.items():
        m = yaml.safe_load(text.replace("v3.LR.historical_0301.aigo_cpl/run\n", f"v3.LR.historical_0301.aigo_cpl/{seg}\n"))
        n = _clip_subsets(m, clip[kind])
        assert n > 0, "no subset to clip"
        concat.append(m)


def _clip_subsets(obj, clip):
    n = 0
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "subset" and isinstance(v, dict):
                v.update(clip); n += 1
            else:
                n += _clip_subsets(v, clip)
    elif isinstance(obj, list):
        n += sum(_clip_subsets(v, clip) for v in obj)
    return n


ATM_2M_SEEDS = (3, 5)  # the two seeds passing (iii) at e9
OCN_2M_WIDE_SEEDS = (101, 201, 301)  # 12-14 (codex+agy, user OK): seed+epoch sampler -> seeds 1/2/3 share 48-49 of 50 epoch orders


def drop_0301(concat):
    """Train on 0101+0201 only (the 2-member arms, 12-13 user request): remove the 0301 member."""
    idx = [i for i, m in enumerate(concat) if "historical_0301" in yaml.safe_dump(m)]
    assert len(idx) == 1
    concat.pop(idx[0])
    assert len(concat) == 2


def atm(seed, two_members=False):
    """two_members: arm atm-2m-s<seed>, trained on 0101+0201 only (the release atm also had the old scratch 0301,
    which is no longer staged; this arm tests whether CFS 0301c is behind the shifted trends, LOG 12-13)."""
    name = f"atm-2m-s{seed}" if two_members else f"atm-s{seed}"
    cfg = yaml.safe_load((OLD / "configs/atm-S-prod-p2-3m-resA-s6.yaml").read_text())
    cfg = remap(common(cfg, name, seed, ATM_EPOCHS))
    if two_members:
        drop_0301(cfg["train_loader"]["dataset"]["concat"])
    else:
        split_0301(cfg["train_loader"]["dataset"]["concat"], "atm")
    return cfg


def ocn(seed, ramp=True, name=None, epochs=None, two_members=False):
    """ramp=False: the control arm ocn-noramp-s<seed> (12-12, user OK): Se50's training recipe, i.e. no freezing ramp in
    training (rc3 applies the ramp only at inference, via the ocean stepper override). Everything else identical.
    name/epochs: the ocn-oldsamp-s<seed> arm (12-13): the noramp config for 50 epochs, trained with Se50's own code
    (02defb62b, before the 11-07 sampler fix e303746b3; its task pins that commit), see LOG 12-13 ~18:40.
    two_members: train on 0101+0201 only, as Se50 did (its config has no 0301). ocn-oldsamp-s<seed> uses it (exact
    Se50 recipe: code, data, no training ramp); ocn-2m-s<seed> is the same on the current (fixed-sampler) code."""
    name = name or (f"ocn-s{seed}" if ramp else f"ocn-noramp-s{seed}")
    cfg = yaml.safe_load((OLD / "configs/ocn-prod-stoch-2m-s1.yaml").read_text())
    cfg = remap(common(cfg, name, seed, epochs or OCN_EPOCHS))
    if not two_members:
        add_0301(cfg["train_loader"]["dataset"]["concat"])  # after remap: copies the staged 0201 path
        split_0301(cfg["train_loader"]["dataset"]["concat"], "ocn")
    sic = cfg["stepper"]["step"]["config"]["corrector"]["config"]["sea_ice_fraction_correction"]
    assert "freezing_excess_ramp" not in sic
    if ramp:
        sic["freezing_excess_ramp"] = list(FREEZING_RAMP)
    return cfg


def diff(a, b, path=""):
    """Yield human-readable structural differences between two parsed configs."""
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            p = f"{path}.{k}" if path else str(k)
            if k not in a:
                yield f"+ {p}: {short(b[k])}"
            elif k not in b:
                yield f"- {p}: {short(a[k])}"
            else:
                yield from diff(a[k], b[k], p)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            yield from diff(x, y, f"{path}[{i}]")
    elif a != b:
        yield f"~ {path}: {short(a)} -> {short(b)}"


def short(v):
    s = yaml.safe_dump(v, default_flow_style=True, width=10**9).strip()
    return s if len(s) < 160 else s[:150] + f"... ({len(s)} chars)"


def main():
    OUT.mkdir(exist_ok=True)
    if not STATS.exists():
        shutil.copytree(STATS_SRC, STATS)
    made = {}
    for s in ATM_SEEDS:
        made[f"atm-s{s}"] = (atm(s), "configs/atm-S-prod-p2-3m-resA-s6.yaml")
    for s in OCN_SEEDS:
        made[f"ocn-s{s}"] = (ocn(s), "configs/ocn-prod-stoch-2m-s1.yaml")
    for s in OCN_SEEDS:
        made[f"ocn-noramp-s{s}"] = (ocn(s, ramp=False), "configs/ocn-prod-stoch-2m-s1.yaml")
    for s in OCN_SEEDS:
        made[f"ocn-oldsamp-s{s}"] = (ocn(s, ramp=False, name=f"ocn-oldsamp-s{s}", epochs=50, two_members=True),
                                     "configs/ocn-prod-stoch-2m-s1.yaml")
    for s in OCN_SEEDS:  # 3-member cell with the sampler bug (user 12-13 19:20): noramp on 0101+0201+0301c, code 02defb62b
        made[f"ocn-oldsamp3m-s{s}"] = (ocn(s, ramp=False, name=f"ocn-oldsamp3m-s{s}", epochs=50),
                                       "configs/ocn-prod-stoch-2m-s1.yaml")
    for s in OCN_SEEDS:
        made[f"ocn-2m-s{s}"] = (ocn(s, ramp=False, name=f"ocn-2m-s{s}", epochs=50, two_members=True),
                                "configs/ocn-prod-stoch-2m-s1.yaml")
    for s in OCN_2M_WIDE_SEEDS:
        made[f"ocn-2m-s{s}"] = (ocn(s, ramp=False, name=f"ocn-2m-s{s}", epochs=50, two_members=True),
                                "configs/ocn-prod-stoch-2m-s1.yaml")
    # X12 (user 12-14 19:35): ocn-2m-s1 with independent noise per data-parallel rank (fme opt-in; set_seed is
    # rank-independent, so every other run draws one noise field per step for all GPUs). Same seed = same init and
    # sample order as ocn-2m-s1: the only difference is the noise draws.
    cfg = ocn(1, ramp=False, name="ocn-2m-rn-s1", epochs=50, two_members=True)
    cfg["decorrelate_noise_across_data_parallel_ranks"] = True
    made["ocn-2m-rn-s1"] = (cfg, "configs/ocn-prod-stoch-2m-s1.yaml")
    for s in ATM_2M_SEEDS:
        made[f"atm-2m-s{s}"] = (atm(s, two_members=True), "configs/atm-S-prod-p2-3m-resA-s6.yaml")
    for name, (cfg, src) in made.items():
        header = f"# GENERATED by make_configs.py from {OLD.name}/{src}; do not edit, re-run the generator.\n"
        (OUT / f"{name}.yaml").write_text(header + yaml.safe_dump(cfg, sort_keys=False, width=120))
        if "--check" in sys.argv:
            orig = yaml.safe_load((OLD / src).read_text())
            print(f"== {name} vs {src}")
            for line in diff(orig, cfg):
                print("  " + line)
    print("wrote", ", ".join(made))


if __name__ == "__main__":
    main()
