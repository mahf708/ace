"""fme.coupled.train with per-module gradient norms logged (CFT smoke diagnostics; fme itself is unchanged).

    TRAIN_MODULE=cft_gradnorm (node-train.sh) with this file copied to <run>/src/cft_gradnorm.py, or
    python -m cft_gradnorm <train.yaml> [--override ...]   (PYTHONPATH = the frozen src)

Before every optimizer step, rank 0 appends to $GRADNORM_LOG (default <experiment_dir>/gradnorms.jsonl) the L2 norm
of the accumulated (DDP-averaged) gradient of each module the optimizer was built over, in stepper.modules order:
CoupledStepper.modules = [*atmosphere.modules, *ocean.modules]; the parameter counts identify them. It also
records this batch's sampled training window (atmosphere / ocean n_steps).
"""
import json
import os

import torch

import fme.core.optimization as O
import fme.coupled.stepper as CS

_build = O.OptimizationConfig.build
_step = O.Optimization.step_weights
_n = [0]
_windows = {}
_sample = CS.CoupledStepperTrainLoss.sample_from_rng


def sample_from_rng(self):
    _sample(self)
    for realm, sch in self._schedules.items():
        if sch._is_training:
            _windows[realm] = sch._n_steps


def build(self, modules, max_epochs, *args, **kwargs):
    opt = _build(self, modules, max_epochs, *args, **kwargs)
    opt._gn_modules = list(modules)
    return opt


def step_weights(self):
    mods = getattr(self, "_gn_modules", None)
    if mods is not None and int(os.environ.get("RANK", "0")) == 0:
        rec = {"step": _n[0], "lr": self.optimizer.param_groups[0]["lr"], "modules": [], "windows": dict(_windows)}
        for m in mods:
            ps = list(m.parameters())
            g = [p.grad.detach().float().pow(2).sum() for p in ps if p.grad is not None]
            rec["modules"].append({"n_params": sum(p.numel() for p in ps),
                                   "n_trainable": sum(p.numel() for p in ps if p.requires_grad),
                                   "grad_norm": float(torch.stack(g).sum().sqrt()) if g else 0.0})
        path = os.environ.get("GRADNORM_LOG", "gradnorms.jsonl")
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")
    _n[0] += 1
    return _step(self)


O.OptimizationConfig.build = build
O.Optimization.step_weights = step_weights
CS.CoupledStepperTrainLoss.sample_from_rng = sample_from_rng

if __name__ == "__main__":
    from fme.core.cli import get_parser
    from fme.core.distributed.distributed import Distributed
    from fme.coupled.train.train import main

    args = get_parser().parse_args()
    with Distributed.context():
        main(yaml_config=args.yaml_config, override_dotlist=args.override)
