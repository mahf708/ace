import copy
import os
import sys

import pytest
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import check_config  # noqa: E402
import make_configs  # noqa: E402

E38S03 = (
    "/pscratch/sd/m/mahf708/aug26-cft/"
    "E38-CFT.aug26.cpl.A3_B16_C1_L0_O5_V0_W1_X0.S03/config.yaml"
)


def _stage(name):
    return make_configs.STAGES[name]()[1]


def _ocean_step(cfg):
    if "ocean" in cfg["stepper"]:
        return cfg["stepper"]["ocean"]["stepper"]["step"]["config"]
    return cfg["stepper"]["step"]["config"]


@pytest.mark.parametrize("name", sorted(make_configs.STAGES))
def test_generated_configs_pass(name):
    assert check_config.check(_stage(name)) == []


def test_generate_writes_every_stage(tmp_path):
    paths = make_configs.generate(str(tmp_path))
    assert set(paths) == set(make_configs.STAGES)
    for path in paths.values():
        with open(path) as f:
            assert check_config.check(yaml.safe_load(f)) == []


@pytest.mark.parametrize("name", ["FLUS", "FSUS", "FSNS", "snowFlux", "rainFlux"])
def test_rejects_banned_ocean_input(name):
    cfg = _stage("ocn-s1")
    _ocean_step(cfg)["in_names"].append(name)
    problems = check_config.check(cfg)
    assert any(repr(name) in p and "ocean input" in p for p in problems)


@pytest.mark.parametrize("name", ["seaIceHeatFlux", "shortWaveHeatFlux"])
def test_rejects_mpas_heat_flux_ocean_input(name):
    cfg = _stage("ocn-s1")
    _ocean_step(cfg)["in_names"].append(name)
    assert any("MPAS heat flux" in p for p in check_config.check(cfg))


def test_rejects_banned_source_renamed_to_allowed_name():
    cfg = _stage("ocn-s1")
    leaf = cfg["train_loader"]["dataset"]["merge"][1]
    leaf["rename"]["longWaveHeatFluxUp"] = "hfds"
    problems = check_config.check(cfg)
    assert any("renamed from banned field 'longWaveHeatFluxUp'" in p for p in problems)


@pytest.mark.parametrize("name", ["aerindexall", "colccn.3"])
def test_rejects_aerosol_atmosphere_input(name):
    cfg = _stage("atm-s1")
    cfg["stepper"]["step"]["config"]["in_names"].append(name)
    assert any("A3 aerosol" in p for p in check_config.check(cfg))


def test_atmosphere_may_take_fsus_flus_as_outputs():
    # FSUS/FLUS are banned as OCEAN inputs only; they are atm outputs.
    cfg = _stage("atm-s1")
    out = cfg["stepper"]["step"]["config"]["out_names"]
    assert "FSUS" in out and "FLUS" in out
    assert check_config.check(cfg) == []


@pytest.mark.parametrize(
    "mutate, expected",
    [
        (lambda c: c.pop("seed"), "no explicit seed"),
        (lambda c: c["optimization"].pop("scheduler"), "no LR scheduler"),
        (lambda c: c.pop("ema_checkpoint_save_epochs"), "ema_checkpoint_save_epochs"),
        (
            lambda c: c["validation"].update(evaluate_all_steps=False),
            "evaluate_all_steps false",
        ),
    ],
)
def test_rejects_missing_training_rule(mutate, expected):
    cfg = _stage("ocn-smoke")
    mutate(cfg)
    assert any(expected in p for p in check_config.check(cfg))


def test_rejects_validation_overlapping_training():
    cfg = _stage("atm-smoke")
    # Validate on a training year of the training member.
    cfg["validation"]["loader"]["dataset"]["subset"] = {
        "start_time": "1941-01-01",
        "stop_time": "1941-06-01",
    }
    assert any("overlaps training" in p for p in check_config.check(cfg))


def test_other_member_same_years_is_disjoint():
    cfg = _stage("atm-s1")
    val = cfg["validation"]["loader"]["dataset"]
    assert "0201" in val["data_path"]
    val["subset"] = {"start_time": "1950-01-01", "stop_time": "1951-01-01"}
    assert check_config.check_disjoint(cfg) == []


def test_unbounded_validation_overlaps():
    cfg = _stage("atm-smoke")
    cfg["validation"]["loader"]["dataset"].pop("subset")
    assert any("overlaps training" in p for p in check_config.check(cfg))


def test_coupled_flux_mismatch_rejected():
    cfg = _stage("cpl-smoke")
    cfg["stepper"]["combined_fluxes"][1]["terms"]["LHFLX"] = -1.0
    assert any("flux 'wfo'" in p for p in check_config.check(cfg))


def test_coupled_flux_names_mismatch_rejected():
    cfg = _stage("cpl-c1")
    cfg["stepper"]["combined_fluxes"] = cfg["stepper"]["combined_fluxes"][:1]
    assert any("!= coupler combined_fluxes" in p for p in check_config.check(cfg))


def test_coupled_emission_mismatch_rejected():
    cfg = _stage("cpl-c1")
    cfg["stepper"]["combined_fluxes"][0]["sst_emission_coefficient"] = 0.0
    assert any("emission" in p for p in check_config.check(cfg))


def test_coupled_without_model_state_fluxes_rejected():
    cfg = copy.deepcopy(_stage("cpl-c1"))
    cfg["stepper"]["ocean"]["stepper"].pop("model_state_fluxes")
    assert any("no model_state_fluxes" in p for p in check_config.check(cfg))


def test_freshwater_includes_evaporation():
    cfg = _stage("ocn-s1")
    fluxes = {
        c["name"]: c for c in cfg["stepper"]["model_state_fluxes"]["combined_fluxes"]
    }
    assert fluxes["wfo"]["terms"]["PRECT_atm"] == 1.0
    assert fluxes["wfo"]["terms"]["LHFLX_atm"] == pytest.approx(-1 / 2.501e6)


@pytest.mark.skipif(not os.path.exists(E38S03), reason="E38S03 yaml not on this system")
def test_rejects_e38s03_for_the_right_reasons():
    with open(E38S03) as f:
        cfg = yaml.safe_load(f)
    problems = check_config.check(cfg)
    joined = "\n".join(problems)
    assert "no explicit seed" in joined
    assert "ocean input 'FLUS' is banned" in joined
    assert "'aerindexall' is A3 aerosol" in joined
    assert "'colccn.3' is A3 aerosol" in joined
    assert "no LR scheduler" in joined
    assert "no model_state_fluxes" in joined


def test_rejects_e38s03_like_config_offline():
    # The same reasons on a minimal in-memory stand-in, so the test does not
    # depend on the campaign directory.
    cfg = copy.deepcopy(_stage("cpl-c1"))
    cfg.pop("seed")
    _ocean_step(cfg)["in_names"].append("FLUS")
    cfg["stepper"]["atmosphere"]["stepper"]["step"]["config"]["in_names"] += [
        "aerindexall",
        "colccn.3",
    ]
    joined = "\n".join(check_config.check(cfg))
    for reason in (
        "no explicit seed",
        "'FLUS' is banned",
        "'aerindexall'",
        "'colccn.3'",
    ):
        assert reason in joined


@pytest.mark.parametrize("name", sorted(make_configs.STAGES))
def test_generated_config_builds_train_config(name):
    import dacite

    from fme.ace.train.train_config import TrainConfig
    from fme.coupled.train.train_config import TrainConfig as CoupledTrainConfig

    cfg = _stage(name)
    data_class = CoupledTrainConfig if name.startswith("cpl") else TrainConfig
    dacite.from_dict(data_class=data_class, data=cfg, config=dacite.Config(strict=True))


def test_atm_smoke_iterations_match_gpu_run():
    # The G6 GPU smoke (2 ranks, global batch 4) logged
    # "train data: 1452 samples, 726 batches" per rank for this window.
    window = ("1940-01-06", "1942-01-01")
    assert make_configs._n_times(window, make_configs.ATM_STEP_HOURS) // 4 == 726


@pytest.mark.parametrize("name", ["atm-smoke", "atm-s1", "atm-s2"])
def test_cosine_spans_the_whole_run(name):
    # CosineAnnealingLR is periodic in 2 * T_max; a shorter T_max anneals and
    # then climbs back to the peak LR mid-training (atm-s1 had 200k of ~602k).
    cfg = _stage(name)
    sched = cfg["optimization"]["scheduler"]
    sub = cfg["train_loader"]["dataset"]["subset"]
    n = make_configs._n_times((sub["start_time"], sub["stop_time"]), 6)
    total = cfg["max_epochs"] * (n // cfg["train_loader"]["batch_size"])
    assert sched["schedulers"][1]["kwargs"]["T_max"] + sched["milestones"][0] == total
