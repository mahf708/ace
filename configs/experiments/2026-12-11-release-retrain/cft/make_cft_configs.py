#!/usr/bin/env python3
"""Coupled fine-tuning (CFT) configs for the release retrain: a port of the old campaign's
scripts/cft/make_cft_configs.py (O = ../2026-10-30-e3sm-hist-v2026.10.0), arms B4 and C2, with the checkpoints given
on the command line and the coupler / ocean corrector taken from THIS campaign's coupled evaluation (eval/common.py:
torchcmp/rc3/configs/evaluator.yaml, i.e. ramp [2, 8], hfds formula, offset 0, OHC additive_profile 250 m), so a CFT
model trains under the settings it is scored with.

    python cft/make_cft_configs.py train <ARM> --recipe B|C --atm CKPT --ocn CKPT [options]
        e.g. --atm runs/atm-s3/training_checkpoints/ema_ckpt_0006.tar (a3e6) and --ocn De50 (B4's frozen ocean,
        the CFS path in DE50; "De50" is accepted as a shorthand), torchcmp/rc3/checkpoints/ocean.tar (Se50) or
        runs/ocn-*/training_checkpoints/ema_ckpt_0050.tar
        writes configs/cpl-cft-<ARM>.yaml (experiment_dir runs/cpl-cft-<ARM>; refuses to overwrite). Queue it with
        tools/make_task.sh <prio> cpl-cft-<ARM> 4  (node-train.sh runs fme.coupled.train for a coupled config).
    python cft/make_cft_configs.py train <ARM> ... --smoke
        writes runs/.cft-smoke/<ARM>.yaml (experiment_dir runs/.cft-smoke/<ARM>; 1 node, tiny subsets, 1 epoch of ~12
        batches, no pre-training evaluation; overwrites: it is scratch).
    python cft/make_cft_configs.py eval --atm CKPT --ocn CKPT --out YAML --exp-dir DIR [--days D] [--member M]
        [--start T] [--variant V] [--seed S]
        a coupled evaluator config (eval/make_ens.coupled_config: our coupled inference settings) for component
        checkpoints, e.g. ones extracted from a CFT checkpoint with
        python scripts/coupled/create_decoupled_checkpoint.py --component atmosphere \
            --input_path runs/cpl-cft-<ARM>/training_checkpoints/ema_ckpt_000E.tar --output_path <atm.tar>

Recipes (O LOG 11-25..11-28; fme.coupled.train, one optimizer over both components):
  B  = O's B4 (became the release atmosphere B4e3): the atmosphere trains (its parent's loss, last step only, windows
       1/4/21/41 atmosphere steps with p .25/.25/.3/.2), the ocean is FROZEN (every parameter requires_grad False,
       loss weight 0, no steps). 4 epochs, lr 1e-5 (AdamW, wd 0.01) with a 100-iteration LinearLR warm-up, EMA .999,
       batch 16 (4 nodes, local batch 1), gradient accumulation on.
  C  = O's C2 (joint, for variability): B's atmosphere settings, and the ocean trains too (its parent's loss, all
       steps, windows 0/1/2/4 ocean steps with p .1/.3/.3/.3). C2 raised OHU to 1.16-1.58 and failed the trends,
       so joint arms need guards. Options for C (reviews notes/review/2026-12-13-cft-plan/):
         --ocn-steps S        ocean window distribution, e.g. "0:.8,1:.1,2:.1" = sparse ocean updates (0 = the ocean
                              takes no gradient that batch): the one effective ocean-specific lever available now
         --ocn-trainable P    freeze the ocean except parameters matching the glob(s) P (FrozenParameterConfig)
         --max-grad-norm X    global gradient clipping (OptimizationConfig.max_grad_norm, both realms together)
         --ocn-lr-mult M      ocean learning rate = lr * M (ComponentTrainingConfig.lr_multiplier; fme 4cd918e6c+):
                              the ocean gets its own AdamW parameter group, the warm-up scales both groups
         --decorrelate-windows  independent atmosphere / ocean window samplers
                              (CoupledTrainStepperConfig.decorrelate_n_steps_samplers; fme 4cd918e6c+). Without it
                              both are np.random.RandomState(seed + 5 + 684) and draw once per batch, so their window
                              lengths are perfectly rank-correlated (cft/window_hist.py prints the joint table); with
                              it the ocean's seed is offset by 1000 and the atmosphere's sequence is unchanged.
         --ocn-loss-weight W / --single-component (optimize_single_component_per_batch): available but NOT guards:
                              under one AdamW a constant loss scale largely cancels in the update, and the
                              single-component switch only halves each realm's updates while still running both.
       NOT available: L2-SP (ParameterInitializationConfig.alpha) is ignored by the coupled stepper (it never adds
       the regularizer loss).
  Both: n_ensemble 2 (our atmospheres and the Se50-family oceans train with EnsembleLoss), 4 coupled steps (20 days)
  per window. Train data 0101 1940-01-06..1990-01-01 + 0201 1990-01-06..2040-01-01 (~7300 windows/epoch);
  validation 0101 2045-01-06..2045-07-01 (outside every parent's training span). Inline inference off.

The component stepper configs are the checkpoints' own (inline normalization, residual_prediction, ocean config);
the ocean's corrector is replaced by the evaluation's ocean_stepper_override corrector (as the evaluator does); the
atmosphere keeps its checkpoint corrector (the evaluation has no atmosphere override). Losses come from each parent's
training config (runs/<arm>/job/train.yaml, or the old-campaign configs for the rc3 checkpoints).
Run with the campaign venv: ACE_SRC=<repo> source tools/env.sh.
"""
import argparse
import copy
import os
import sys

import torch
import yaml

HERE = os.path.dirname(os.path.realpath(__file__))
EXP = os.path.dirname(HERE)
sys.path.insert(0, f"{EXP}/eval")
import common as C  # noqa: E402
from make_ens import coupled_config  # noqa: E402

RUNS = f"{EXP}/runs"
SMOKE_DIR = f"{RUNS}/.cft-smoke"
CFS_OLD = "/global/cfs/cdirs/m5451/mahf708/hist-v2026.10"
# Training configs of the rc3 components' parents (the shipped checkpoints have no job/train.yaml next to them):
# rc3 atmosphere = B4e3 (CFT of E66S06 e9, loss unchanged), rc3 ocean = Se50 (ocn-prod-stoch-2m-s1 e50).
PARENT_YAML = {
    os.path.realpath(f"{C.RC3}/checkpoints/atmosphere.tar"): f"{C.OLD_EXP}/configs/atm-S-prod-p2-3m-resA-s6.yaml",
    os.path.realpath(f"{C.RC3}/checkpoints/ocean.tar"): f"{C.OLD_EXP}/configs/ocn-prod-stoch-2m-s1.yaml",
    # De50, B4's original frozen deterministic ocean (CFS copy, md5 d115a2cb6e29c9fc4798e26d2629b057): MSE loss
    f"{CFS_OLD}/runs/ocn-prod-det-2m-s1/training_checkpoints/ema_ckpt_0050.tar":
        f"{CFS_OLD}/configs/ocn-prod-det-2m-s1.yaml",
}
DE50 = f"{CFS_OLD}/runs/ocn-prod-det-2m-s1/training_checkpoints/ema_ckpt_0050.tar"
FROZEN = [{"frozen": {"exclude": []}}]  # exclude=[] -> every parameter frozen (requires_grad False)
ATM_STEPS = [(1, 0.25), (4, 0.25), (21, 0.3), (41, 0.2)]  # O B2/B4/C2
OCN_STEPS = [(0, 0.1), (1, 0.3), (2, 0.3), (4, 0.3)]  # O C2
TRAIN = [("0101", "1940-01-06", "1990-01-01"), ("0201", "1990-01-06", "2040-01-01")]  # O B4's split (half the data)
# --full-span (12-14, agy, user OK): both members over the base models' own 1940-2040 training span, so the CFT sees
# the same data as the atm/ocean it fine-tunes (one epoch = 2x a half-span epoch).
TRAIN_FULL = [("0101", "1940-01-06", "2040-01-01"), ("0201", "1940-01-06", "2040-01-01")]
VAL = ("0101", "2045-01-06", "2045-07-01")
SMOKE_TRAIN = [("0101", "1940-01-06", "1940-07-01"), ("0201", "1990-01-06", "1990-04-01")]
SMOKE_VAL = ("0101", "2045-01-06", "2045-04-01")


def ckpt_stepper_config(path):
    c = torch.load(path, map_location="cpu", weights_only=False)
    return copy.deepcopy(c["stepper"]["config"])


def parent_train_yaml(ckpt, given=None):
    if given:
        p = given
    elif os.path.realpath(ckpt) in PARENT_YAML:
        p = PARENT_YAML[os.path.realpath(ckpt)]
    else:
        arm = os.path.dirname(os.path.dirname(os.path.realpath(ckpt)))
        p = next((q for q in (f"{arm}/job/train.yaml", f"{arm}/config.yaml") if os.path.exists(q)), None)
        if p is None:
            sys.exit(f"no training config found for {ckpt}; pass --atm-yaml/--ocn-yaml")
    with open(p) as f:
        return p, yaml.safe_load(f)


def window(o):
    return {"outcomes": [{"steps": s, "probability": p} for s, p in o]}


def parse_steps(s):
    out = [(int(a), float(b)) for a, b in (x.split(":") for x in s.split(","))]
    assert abs(sum(p for _, p in out) - 1) < 1e-6, f"probabilities of {s} do not sum to 1"
    return out


def member_dataset(member, start, stop):
    """The evaluation's coupled dataset for `member` (eval/common.coupled_loader: same files, renames and landfrac
    copy as the scored runs), cut to [start, stop) on every source."""
    years = int(stop[:4]) - int(start[:4]) + 1
    ds = C.coupled_loader(member, start + "T00:00:00", min(years, 2056 - int(start[:4])))["dataset"]
    for src in ds["ocean"]["merge"] + [ds["atmosphere"]]:
        src["subset"] = {"start_time": start, "stop_time": stop}
    return ds


def build(a):
    name = f"cpl-cft-{a.arm}"
    exp_dir = f"{SMOKE_DIR}/{a.arm}" if a.smoke else f"{RUNS}/{name}"
    atm_ckpt, ocn_ckpt = os.path.realpath(a.atm), os.path.realpath(DE50 if a.ocn == "De50" else a.ocn)
    for p in (atm_ckpt, ocn_ckpt):
        assert os.path.exists(p), p
    train_ocn = a.recipe == "C"
    ev = C.rc3_evaluator()["checkpoint_path"]
    cp = C.coupled_checkpoint_block({"atm_ckpt": atm_ckpt, "ocn_ckpt": ocn_ckpt, "variant": a.variant})
    ovr = cp["ocean_stepper_override"]
    assert set(ovr) <= {"corrector", "noise_scale"} and ovr.get("noise_scale", 1.0) == 1.0, ovr
    assert "atmosphere_stepper_override" not in cp

    atm_cfg = ckpt_stepper_config(atm_ckpt)
    ocn_cfg = ckpt_stepper_config(ocn_ckpt)
    ayp, ap = parent_train_yaml(atm_ckpt, a.atm_yaml)
    oyp, op = parent_train_yaml(ocn_ckpt, a.ocn_yaml)
    assert atm_cfg["step"]["config"].get("residual_prediction") == \
        ap["stepper"]["step"]["config"].get("residual_prediction"), f"residual_prediction mismatch vs {ayp}"
    ocn_cfg["step"]["config"]["corrector"] = copy.deepcopy(ovr["corrector"])

    stepper = {"ocean": {"timedelta": ev["ocean"]["timedelta"], "stepper": ocn_cfg},
               "atmosphere": {"timedelta": ev["atmosphere"]["timedelta"], "stepper": atm_cfg}}
    for k in ("sst_name", "ocean_fraction_prediction", "ocean_forcings_from_atmosphere",
              "ocean_forcings_from_atmosphere_offsets"):
        stepper[k] = copy.deepcopy(cp[k])

    atm_loss = copy.deepcopy(ap["stepper_training"]["loss"])
    ocn_loss = copy.deepcopy(op["stepper_training"]["loss"])
    atmos_t = {"loss": atm_loss, "optimize_last_step_only": True, "parameter_init": {"weights_path": atm_ckpt},
               "loss_weight": a.atm_loss_weight, "n_steps": window(ATM_STEPS)}
    ocean_t = {"loss": ocn_loss, "optimize_last_step_only": False, "parameter_init": {"weights_path": ocn_ckpt}}
    if train_ocn:
        ocean_t.update(loss_weight=a.ocn_loss_weight, n_steps=window(parse_steps(a.ocn_steps) if a.ocn_steps
                                                                      else OCN_STEPS))
        if a.ocn_trainable:
            ocean_t["parameter_init"]["parameters"] = [{"frozen": {"exclude": a.ocn_trainable.split(",")}}]
        if a.ocn_lr_mult != 1.0:
            ocean_t["lr_multiplier"] = a.ocn_lr_mult
    else:
        assert not (a.ocn_steps or a.ocn_trainable or a.single_component or a.ocn_loss_weight != 1.0
                    or a.ocn_lr_mult != 1.0 or a.decorrelate_windows), "ocean guards apply to recipe C only"
        ocean_t.update(loss_weight=0.0, n_steps=0)
        ocean_t["parameter_init"]["parameters"] = copy.deepcopy(FROZEN)
    n_ens = 2 if "EnsembleLoss" in (atm_loss["type"], ocn_loss["type"] if train_ocn else "") else 1

    if a.smoke:
        train = [member_dataset(*t) for t in SMOKE_TRAIN]
        val = member_dataset(*SMOKE_VAL)
        batch, nodes, warm, epochs = 4, 1, 5, 1
    else:
        train = [member_dataset(*t) for t in (TRAIN_FULL if a.full_span else TRAIN)]
        val = member_dataset(*VAL)
        batch, nodes, warm, epochs = 16, 4, a.warmup, a.max_epochs
    optim = {
        "use_gradient_accumulation": True, "enable_automatic_mixed_precision": False,
        "lr": a.lr, "optimizer_type": "AdamW", "kwargs": {"fused": True, "weight_decay": 0.01},
        "scheduler": {"schedulers": [
            {"type": "LinearLR", "step_each_iteration": True,
             "kwargs": {"start_factor": 0.01, "end_factor": 1.0, "total_iters": warm}},
            {"type": "ConstantLR", "step_each_iteration": True, "kwargs": {"factor": 1.0}}],
            "milestones": [warm]},
    }
    if a.max_grad_norm:
        optim["max_grad_norm"] = a.max_grad_norm
    st = {"n_coupled_steps": 4, "n_ensemble": n_ens, "ocean": ocean_t, "atmosphere": atmos_t}
    if a.single_component:
        st["optimize_single_component_per_batch"] = True
    if a.decorrelate_windows:
        st["decorrelate_n_steps_samplers"] = True
    if a.share_ocean_noise:  # X10 (12-14): common random numbers in the frozen stochastic ocean, fme 47ca9e7e5+
        st["share_ocean_noise_across_ensemble"] = True
    if a.rank_noise:  # fme daba7ee76+: data-parallel ranks otherwise draw identical noise (set_seed is rank-independent)
        st["decorrelate_noise_across_data_parallel_ranks"] = True
    cfg = {
        "experiment_dir": exp_dir,
        "max_epochs": epochs,
        "save_checkpoint": True,
        "seed": a.seed,
        "validate_using_ema": True,
        "ema": {"decay": 0.999},
        "checkpoint_save_epochs": {"step": 1},
        "ema_checkpoint_save_epochs": {"step": 1},
        "evaluate_before_training": not a.smoke,
        "save_per_epoch_diagnostics": False,
        # post-epoch train evaluation runs full 4-coupled-step windows without gradients (O: 1000 samples ~10 min)
        "train_evaluation_samples": 8 if a.smoke else 256,
        "logging": {**C.LOGGING, "metrics_log_dir": f"{exp_dir}/metrics"},
        # strict_ensemble False: 0101 and 0201 variable metadata differ (attributes only), as in O
        "train_loader": {"batch_size": batch, "num_data_workers": 4, "strict_ensemble": False,
                         "dataset": {"concat": train}},
        "validation": {"loader": {"batch_size": batch, "num_data_workers": 4, "dataset": val}},
        "optimization": optim,
        "stepper_training": st,
        "stepper": stepper,
    }
    if a.smoke:
        cfg["log_train_every_n_batches"] = 2
    guards = [f"{k}={getattr(a, k)}" for k in ("single_component", "ocn_loss_weight", "atm_loss_weight", "ocn_steps",
                                               "max_grad_norm", "ocn_trainable", "ocn_lr_mult") if getattr(a, k) not in
              (None, False, 1.0)]
    if a.decorrelate_windows:  # (True == 1.0, so not in the filter above)
        guards.append("decorrelate_windows=True")
    if a.share_ocean_noise:
        guards.append("share_ocean_noise=True")
    if a.full_span:
        guards.append("full_span=True")
    if a.rank_noise:
        guards.append("rank_noise=True")
    header = (f"# GENERATED by cft/make_cft_configs.py train {a.arm} --recipe {a.recipe}"
              f"{' --smoke' if a.smoke else ''}: atm {atm_ckpt} (trains), ocn {ocn_ckpt} "
              f"({'trains' if train_ocn else 'frozen'}), losses from {ayp} / {oyp}, variant '{a.variant}'"
              f"{', guards ' + ' '.join(guards) if guards else ''}, {nodes} node(s). Do not edit; regenerate.\n")
    return name, exp_dir, header + yaml.safe_dump(cfg, sort_keys=False)


def cmd_train(a):
    name, exp_dir, text = build(a)
    if a.smoke:
        os.makedirs(SMOKE_DIR, exist_ok=True)
        path = f"{SMOKE_DIR}/{a.arm}.yaml"
    else:
        path = f"{EXP}/configs/{name}.yaml"
        if os.path.exists(path) or os.path.exists(exp_dir):
            sys.exit(f"refusing to overwrite {path} / {exp_dir}")
    with open(path, "w") as f:
        f.write(text)
    print(path)


def cmd_eval(a):
    system = {"atm_ckpt": os.path.realpath(a.atm), "ocn_ckpt": os.path.realpath(a.ocn), "variant": a.variant}
    c = coupled_config(system, a.member, a.start, a.days / 365.0, a.seed, monthly=None)
    ovr = c["checkpoint_path"]["ocean_stepper_override"]
    if ovr.get("noise_scale") == 1.0:
        # a no-op for the stochastic oceans, but fme refuses any noise_scale for a deterministic ocean (De50)
        del ovr["noise_scale"]
    c = {"experiment_dir": a.exp_dir, **c}
    with open(a.out, "w") as f:
        f.write(f"# GENERATED by cft/make_cft_configs.py eval: atm {system['atm_ckpt']}, ocn {system['ocn_ckpt']}, "
                f"{a.days:g} days from {a.member} {a.start}, variant '{a.variant}'\n")
        yaml.safe_dump(c, f, sort_keys=False)
    print(a.out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("arm", help="arm name, e.g. Ba3e10-se50 (config cpl-cft-<arm>)")
    t.add_argument("--recipe", choices=("B", "C"), required=True)
    t.add_argument("--atm", required=True)
    t.add_argument("--ocn", required=True)
    t.add_argument("--atm-yaml", help="parent training config for the atmosphere loss (default: found from the path)")
    t.add_argument("--ocn-yaml", help="parent training config for the ocean loss (default: found from the path)")
    t.add_argument("--variant", default="", choices=sorted(C.VARIANTS), help="eval/common.py inference variant")
    t.add_argument("--seed", type=int, default=1,
                   help="training seed; the window/data samplers use seed+epoch, so use widely spaced seeds (100, 200)")
    t.add_argument("--max-epochs", type=int, default=4)
    t.add_argument("--warmup", type=int, default=100)
    t.add_argument("--lr", type=float, default=1.0e-5)
    t.add_argument("--atm-loss-weight", type=float, default=1.0)
    t.add_argument("--ocn-loss-weight", type=float, default=1.0, help="C only")
    t.add_argument("--ocn-steps", help='C only: ocean window, e.g. "1:.5,2:.5" (default C2: 0:.1,1:.3,2:.3,4:.3)')
    t.add_argument("--single-component", action="store_true", help="C only: optimize_single_component_per_batch")
    t.add_argument("--ocn-trainable", help="C only: comma globs of ocean parameters left trainable (rest frozen)")
    t.add_argument("--max-grad-norm", type=float)
    t.add_argument("--ocn-lr-mult", type=float, default=1.0, help="C only: ocean lr = lr * this (e.g. 0.2 -> 2e-6)")
    t.add_argument("--decorrelate-windows", action="store_true",
                   help="C only: independent atmosphere/ocean window samplers (decorrelate_n_steps_samplers)")
    t.add_argument("--share-ocean-noise", action="store_true",
                   help="share the frozen ocean's noise across the CFT ensemble members (share_ocean_noise_across_ensemble)")
    t.add_argument("--rank-noise", action="store_true",
                   help="independent noise per data-parallel rank (decorrelate_noise_across_data_parallel_ranks)")
    t.add_argument("--full-span", action="store_true", help="train on 0101+0201 1940-2040 (TRAIN_FULL), not O B4's split")
    t.add_argument("--smoke", action="store_true")
    e = sub.add_parser("eval")
    e.add_argument("--atm", required=True)
    e.add_argument("--ocn", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--exp-dir", required=True)
    e.add_argument("--days", type=float, default=30)
    e.add_argument("--member", default="0101")
    e.add_argument("--start", default="1990-01-06T00:00:00")
    e.add_argument("--variant", default="", choices=sorted(C.VARIANTS))
    e.add_argument("--seed", type=int, default=101)
    a = ap.parse_args(argv)
    (cmd_train if a.cmd == "train" else cmd_eval)(a)


if __name__ == "__main__":
    main()
