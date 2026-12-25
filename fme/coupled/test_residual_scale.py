"""Inference-only ocean residual scale (fme.core.step.residual_scale)."""

import dataclasses
import datetime

import cftime
import numpy as np
import pytest
import torch
import xarray as xr

from fme.ace.stepper import StepperConfig
from fme.core.registry.module import ModuleSelector
from fme.core.step.step import StepSelector
from fme.core.step.residual_scale import (
    ENV_FROM,
    ENV_SCALE,
    current_residual_scale,
    ocean_residual_scale_for_step,
    residual_scale,
)
from fme.core.step.single_module import step_with_adjustments
from fme.core.normalizer import StandardNormalizer

from .data_loading.batch_data import CoupledPrognosticState
from .stepper import ComponentConfig
from .test_stepper import CoupledDatasetInfoBuilder, get_coupled_data, get_stepper_config


def test_context_default_and_nesting():
    assert current_residual_scale() is None
    with residual_scale(0.5):
        assert current_residual_scale() == 0.5
        with residual_scale(None):
            assert current_residual_scale() is None
        assert current_residual_scale() == 0.5
    assert current_residual_scale() is None


def test_scale_for_step_from_env(monkeypatch):
    t = [cftime.DatetimeNoLeap(1972, 1, 6)]
    monkeypatch.delenv(ENV_SCALE, raising=False)
    monkeypatch.delenv(ENV_FROM, raising=False)
    assert ocean_residual_scale_for_step(t) is None
    monkeypatch.setenv(ENV_SCALE, "0")
    assert ocean_residual_scale_for_step(t) == 0.0
    monkeypatch.setenv(ENV_FROM, "1972-01-06T00:00:00")
    assert ocean_residual_scale_for_step(t) == 0.0  # start == threshold: scaled
    assert ocean_residual_scale_for_step([cftime.DatetimeNoLeap(1972, 1, 1)]) is None
    with pytest.raises(ValueError):
        ocean_residual_scale_for_step(
            [cftime.DatetimeNoLeap(1972, 1, 1), cftime.DatetimeNoLeap(1972, 1, 11)]
        )


def _step(scale):
    torch.manual_seed(0)
    names = ["a", "b"]
    x = {n: torch.randn(2, 4, 8) for n in names}
    norm = StandardNormalizer(
        means={"a": torch.tensor(0.3), "b": torch.tensor(-1.0)},
        stds={"a": torch.tensor(2.0), "b": torch.tensor(0.7)},
    )
    net = lambda d: {k: 0.1 * v + 0.05 for k, v in d.items()}  # noqa: E731
    with residual_scale(scale):
        return step_with_adjustments(
            input=x,
            next_step_input_data={},
            network_calls=net,
            normalizer=norm,
            corrector=None,
            ocean=None,
            residual_names=["a"],
        ).output, x, norm


def test_step_with_adjustments_scale():
    base, x, norm = _step(None)
    one, _, _ = _step(1.0)
    for k in base:
        assert torch.equal(one[k], base[k])  # bit for bit
    zero, _, _ = _step(0.0)
    torch.testing.assert_close(zero["a"], norm.denormalize(norm.normalize(x))["a"])
    assert torch.equal(zero["b"], base["b"])  # full-field name untouched
    half, _, _ = _step(0.5)
    torch.testing.assert_close(half["a"], 0.5 * (base["a"] + zero["a"]))


def test_scale_without_residual_prediction_raises():
    norm = StandardNormalizer(means={"a": torch.tensor(0.0)}, stds={"a": torch.tensor(1.0)})
    with residual_scale(0.0), pytest.raises(ValueError):
        step_with_adjustments(
            input={"a": torch.zeros(1, 2, 2)},
            next_step_input_data={},
            network_calls=lambda d: dict(d),
            normalizer=norm,
            corrector=None,
            ocean=None,
            residual_names=None,
        )


class _Ocean(torch.nn.Module):
    def forward(self, x):
        o_prog = 0.5 * x[:, :1] + 0.1
        return torch.concat([o_prog, x[:, :1] * 0.3, o_prog + x[:, -1:]], dim=1)


class _Atmos(torch.nn.Module):
    def forward(self, x):
        a_prog = x[:, :1] * 0.9
        return torch.concat([a_prog, x[:, 1:2], a_prog + x[:, -1:]], dim=1) + 0.2


def _coupler_and_data():
    ocean_in = ["o_prog", "o_sfc_temp", "o_mask", "a_diag"]
    ocean_out = ["o_prog", "o_sfc_temp", "o_diag"]
    atmos_in = ["a_prog", "a_sfc_temp", "ocean_frac", "o_prog"]
    atmos_out = ["a_prog", "a_sfc_temp", "a_diag"]
    config = get_stepper_config(
        ocean_in_names=ocean_in,
        ocean_out_names=ocean_out,
        atmosphere_in_names=atmos_in,
        atmosphere_out_names=atmos_out,
        sst_name_in_ocean_data="o_sfc_temp",
        sfc_temp_name_in_atmosphere_data="a_sfc_temp",
        ocean_fraction_name="ocean_frac",
        ocean_builder=ModuleSelector(type="prebuilt", config={"module": _Ocean()}),
        atmosphere_builder=ModuleSelector(type="prebuilt", config={"module": _Atmos()}),
    )
    step_config = dict(config.ocean.stepper.step.config, residual_prediction=True)
    config = dataclasses.replace(
        config,
        ocean=ComponentConfig(
            timedelta=config.ocean.timedelta,
            stepper=StepperConfig(step=StepSelector(type="single_module", config=step_config)),
        ),
    )
    ocean_names = list(set(ocean_in + ocean_out) - set(atmos_out))
    atmos_names = list(set(atmos_in + atmos_out) - set(ocean_out))
    # ocean timestep 2 atmosphere steps (OCEAN_TIMEDELTA / ATMOS_TIMEDELTA)
    coupled = get_coupled_data(ocean_names, atmos_names, 3, 6, n_samples=1)
    coupler = config.get_stepper(
        CoupledDatasetInfoBuilder(vcoord=coupled.vertical_coord).dataset_info
    )
    data = coupled.data
    day = datetime.timedelta(days=1)  # OCEAN_TIMEDELTA 2D, ATMOS_TIMEDELTA 1D
    t_ocean = [cftime.DatetimeNoLeap(1972, 1, 1) + 2 * i * day for i in range(4)]
    t_atmos = [cftime.DatetimeNoLeap(1972, 1, 1) + i * day for i in range(7)]
    ocean = dataclasses.replace(
        data.ocean_data,
        time=xr.DataArray(np.array([t_ocean], dtype=object), dims=["sample", "time"]),
    )
    atmos = dataclasses.replace(
        data.atmosphere_data,
        time=xr.DataArray(np.array([t_atmos], dtype=object), dims=["sample", "time"]),
    )
    data = dataclasses.replace(data, ocean_data=ocean, atmosphere_data=atmos)
    ic = CoupledPrognosticState(
        atmosphere_data=data.atmosphere_data.get_start(
            coupler.atmosphere.prognostic_names, n_ic_timesteps=1
        ),
        ocean_data=data.ocean_data.get_start(
            coupler.ocean.prognostic_names, n_ic_timesteps=1
        ),
    )
    return coupler, data, ic, t_ocean


def _predict(coupler, data, ic):
    with torch.no_grad():
        paired, _ = coupler.predict_paired(initial_condition=ic, forcing=data)
    return paired.ocean_data.prediction, paired.atmosphere_data.prediction


def test_coupled_never_reproduces_baseline_bit_for_bit(monkeypatch):
    coupler, data, ic, t = _coupler_and_data()
    monkeypatch.delenv(ENV_SCALE, raising=False)
    monkeypatch.delenv(ENV_FROM, raising=False)
    base_o, base_a = _predict(coupler, data, ic)
    monkeypatch.setenv(ENV_SCALE, "0")
    monkeypatch.setenv(ENV_FROM, "2100-01-01T00:00:00")  # never
    o, a = _predict(coupler, data, ic)
    for k in base_o:
        assert torch.equal(o[k], base_o[k]), k
    for k in base_a:
        assert torch.equal(a[k], base_a[k]), k
    monkeypatch.setenv(ENV_SCALE, "1")
    monkeypatch.delenv(ENV_FROM)
    o, _ = _predict(coupler, data, ic)
    for k in base_o:
        assert torch.equal(o[k], base_o[k]), k


def test_coupled_switch_off_after_first_step(monkeypatch):
    coupler, data, ic, t = _coupler_and_data()
    monkeypatch.delenv(ENV_SCALE, raising=False)
    monkeypatch.delenv(ENV_FROM, raising=False)
    base_o, _ = _predict(coupler, data, ic)
    monkeypatch.setenv(ENV_SCALE, "0")
    monkeypatch.setenv(ENV_FROM, t[1].strftime("%Y-%m-%dT%H:%M:%S"))
    o, _ = _predict(coupler, data, ic)
    # step 1 (starts at t0) unchanged; later steps persist the prognostic
    assert torch.equal(o["o_prog"][:, 0], base_o["o_prog"][:, 0])
    assert not torch.allclose(o["o_prog"][:, 1], base_o["o_prog"][:, 1])
    torch.testing.assert_close(o["o_prog"][:, 2], o["o_prog"][:, 0])
    torch.testing.assert_close(o["o_prog"][:, 1], o["o_prog"][:, 0])
