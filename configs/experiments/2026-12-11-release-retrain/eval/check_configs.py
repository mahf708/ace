"""Check generated eval configs without a GPU.

    python -I eval/check_configs.py CONFIG.yaml [...]            strict parse (fme's own config classes, dacite strict)
    python -I eval/check_configs.py --build CONFIG.yaml [...]    also build the stepper config, the data loader and the
                                                                 initial condition on CPU, and print the first window's
                                                                 time span and the initial-condition time (CPU node: the
                                                                 EAM files are 2.5 GB a month)
Run with PYTHONPATH=<repo> (the code under test). Exit code 1 if any config fails.
"""
import os
import sys
import traceback

import dacite
import yaml

os.environ.setdefault("FME_FORCE_CPU", "1")


def kind(cfg: dict) -> str:
    if "n_coupled_steps" in cfg:
        return "coupled-inference" if "forcing_loader" in cfg else "coupled"
    return "ace"


def parse(path: str):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if kind(cfg) == "coupled-inference":  # S2D hindcasts (eval/s2d/make_s2d.py)
        from fme.coupled.inference.inference import InferenceConfig

        return cfg, dacite.from_dict(InferenceConfig, cfg, config=dacite.Config(strict=True))
    if kind(cfg) == "coupled":
        from fme.coupled.inference.evaluator import InferenceEvaluatorConfig
    else:
        from fme.ace.inference.evaluator import InferenceEvaluatorConfig
    return cfg, dacite.from_dict(InferenceEvaluatorConfig, cfg, config=dacite.Config(strict=True))


def build(cfg: dict, c) -> str:
    if kind(cfg) == "coupled-inference":
        from fme.coupled.data_loading.getters import get_forcing_data

        sc = c.load_stepper_config()
        ic = c.initial_condition.get_initial_condition(
            ocean_prognostic_names=sc.ocean.stepper.prognostic_names,
            atmosphere_prognostic_names=sc.atmosphere.stepper.prognostic_names, n_ensemble_per_ic=c.n_ensemble_per_ic)
        stepper = c.load_stepper()
        data = get_forcing_data(config=c.forcing_loader, total_coupled_steps=c.n_coupled_steps,
                                window_requirements=sc.get_forcing_window_data_requirements(
                                    n_coupled_steps=c.coupled_steps_in_memory),
                                initial_condition=ic, dataset_info=stepper.training_dataset_info)
        b = next(iter(data.loader))
        o, a = b.ocean_data.time, b.atmosphere_data.time
        return (f"ocean forcing {o.values[0, 0]} .. {o.values[0, -1]} ({o.sizes['time']}), atm forcing "
                f"{a.values[0, 0]} .. {a.values[0, -1]} ({a.sizes['time']}), {o.sizes['sample']} samples; "
                f"{len(data.loader)} windows for {c.n_coupled_steps} coupled steps")
    if kind(cfg) == "coupled":
        from fme.coupled.data_loading.getters import get_inference_data

        sc = c.load_stepper_config()
        stepper = c.load_stepper()
        data = get_inference_data(config=c.loader, total_coupled_steps=c.n_coupled_steps,
                                  window_requirements=sc.get_evaluation_window_data_requirements(
                                      n_coupled_steps=c.coupled_steps_in_memory),
                                  initial_condition=sc.get_prognostic_state_data_requirements(),
                                  dataset_info=stepper.training_dataset_info)
        b = next(iter(data.loader))
        o, a = b.ocean_data.time, b.atmosphere_data.time
        ic = data.initial_condition
        ic_o = ic.ocean_data.as_batch_data() if hasattr(ic, "ocean_data") else None
        ict = ic_o.time.values[0] if ic_o is not None else "?"
        return (f"ocean window {o.values[0, 0]} .. {o.values[0, -1]} ({o.sizes['time']}), "
                f"atm window {a.values[0, 0]} .. {a.values[0, -1]} ({a.sizes['time']}), IC ocean time {ict}; "
                f"{len(data.loader)} windows for {c.n_coupled_steps} coupled steps")
    from fme.ace.data_loading.getters import get_inference_data
    from fme.ace.stepper import load_stepper

    sc = c.load_stepper_config()
    data = get_inference_data(config=c.loader, total_forward_steps=c.n_forward_steps,
                              window_requirements=sc.get_evaluation_window_data_requirements(
                                  n_forward_steps=c.forward_steps_in_memory),
                              initial_condition=sc.get_prognostic_state_data_requirements())
    stepper = c.load_stepper()
    stepper.training_dataset_info.assert_compatible_with(data.dataset_info)
    b = next(iter(data.loader))
    ict = data.initial_condition.as_batch_data().time.values[0]
    del load_stepper
    return (f"window {b.time.values[0, 0]} .. {b.time.values[0, -1]} ({b.time.sizes['time']}), IC time {ict}; "
            f"{len(data.loader)} windows for {c.n_forward_steps} steps; dataset compatible with the checkpoint")


def main() -> int:
    args = sys.argv[1:]
    do_build = "--build" in args
    paths = [a for a in args if a != "--build"]
    bad = 0
    from fme.core.distributed import Distributed

    with Distributed.context():
        for p in paths:
            name = os.path.basename(p)
            try:
                cfg, c = parse(p)
                for comp in (["atmosphere", "ocean"] if kind(cfg) != "ace" else [None]):
                    ck = cfg["checkpoint_path"][comp]["path"] if comp else cfg["checkpoint_path"]
                    if not os.path.exists(ck):
                        raise FileNotFoundError(ck)
                msg = "parse OK"
                if do_build:
                    msg += "; " + build(cfg, c)
                print(f"OK   {name}: {msg}", flush=True)
            except Exception as e:  # noqa: BLE001
                bad += 1
                print(f"FAIL {name}: {type(e).__name__}: {e}", flush=True)
                traceback.print_exc()
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
