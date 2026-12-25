"""State the coupler carries from one coupled window to the next.

Coupled inference runs ``coupled_steps_in_memory`` ocean steps per call of
``CoupledStepper.predict`` and passes the returned prognostic state back in as
the next call's initial condition. Anything the coupler needs from earlier
steps (the previous window means of ``ocean_previous_window_names``, the
amplitudes of ``ocean_forcing_noise``) must therefore travel with that state:
a rollout split into windows, or resumed from restart files, must equal the
same rollout run in one piece, and a fresh initial condition must start clean.
"""

import dataclasses
import pathlib

import numpy as np
import pytest
import torch
import xarray as xr

from fme.ace.inference.inference import get_initial_condition
from fme.ace.registry.stochastic_sfno import (
    NoiseConditionedModel,
    set_noise_temporal_correlation,
)
from fme.ace.requirements import InitialConditionRequirements
from fme.core.registry.module import ModuleSelector
from fme.coupled.data_loading.batch_data import (
    CoupledBatchData,
    CoupledPrognosticState,
)
from fme.coupled.inference.test_segmented import _write_coupled_restart
from fme.coupled.stepper import CoupledStepper, OceanForcingNoiseConfig
from fme.coupled.test_stepper import get_stepper_and_batch

N_OCEAN_STEPS = 4


class _AtmosphereMix(torch.nn.Module):
    """surface_temperature + 1, and TAUX from the surface temperature (so the
    flux depends on the coupled state) plus the ocean fraction."""

    def forward(self, x):
        return torch.cat([x[:, :1] + 1, 0.1 * x[:, :1] + x[:, 1:2]], dim=1)


class _OceanMix(torch.nn.Module):
    """sst from all inputs, so the ocean output depends on TAUX_prev."""

    def forward(self, x):
        return 0.5 * x.sum(dim=1, keepdim=True)


class _AddNoise(torch.nn.Module):
    """A conditional model for NoiseConditionedModel: _AtmosphereMix plus
    the (single-channel) noise."""

    def forward(self, x, context):
        return _AtmosphereMix()(x) + context.noise


def _build(
    ocean_previous_window_names=("TAUX",),
    ocean_forcing_noise=(),
    atmosphere_module: torch.nn.Module | None = None,
) -> tuple[CoupledStepper, CoupledBatchData, object, object]:
    torch.manual_seed(0)
    _, coupled_data, config, dataset_info = get_stepper_and_batch(
        ocean_in_names=["sst", "TAUX", "TAUX_prev"],
        ocean_out_names=["sst"],
        atmosphere_in_names=["surface_temperature", "ocean_fraction"],
        atmosphere_out_names=["surface_temperature", "TAUX"],
        n_forward_times_ocean=N_OCEAN_STEPS,
        n_forward_times_atmosphere=2 * N_OCEAN_STEPS,
        n_samples=2,
        ocean_next_step_forcing_names=["TAUX", "TAUX_prev"],
        ocean_builder=ModuleSelector(type="prebuilt", config={"module": _OceanMix()}),
        atmosphere_builder=ModuleSelector(
            type="prebuilt",
            config={"module": atmosphere_module or _AtmosphereMix()},
        ),
    )
    config = dataclasses.replace(
        config,
        ocean_previous_window_names=list(ocean_previous_window_names),
        ocean_forcing_noise=list(ocean_forcing_noise),
    )

    def new_stepper() -> CoupledStepper:
        return config.get_stepper(dataset_info)

    return new_stepper(), coupled_data.data, new_stepper, config


def _record_ocean_forcings(stepper: CoupledStepper) -> list[torch.Tensor]:
    """Record the TAUX_prev the ocean reads (its next-step value) at each
    ocean step of ``stepper``."""
    seen: list[torch.Tensor] = []
    original = stepper.ocean.get_prediction_generator

    def recording(initial_condition, forcing, *args, **kwargs):
        seen.append(forcing.data["TAUX_prev"][:, -1].clone())
        return original(initial_condition, forcing, *args, **kwargs)

    stepper.ocean.get_prediction_generator = recording  # type: ignore[method-assign]
    return seen


def _initial_condition(
    stepper: CoupledStepper, data: CoupledBatchData, start: int
) -> CoupledPrognosticState:
    n_inner = stepper.n_inner_steps
    return CoupledPrognosticState(
        ocean_data=data.ocean_data.select_time_slice(slice(start, start + 1)).get_start(
            stepper.ocean.prognostic_names, 1
        ),
        atmosphere_data=data.atmosphere_data.select_time_slice(
            slice(start * n_inner, start * n_inner + 1)
        ).get_start(stepper.atmosphere.prognostic_names, 1),
    )


def _window(
    stepper: CoupledStepper, data: CoupledBatchData, start: int, n_steps: int
) -> CoupledBatchData:
    n_inner = stepper.n_inner_steps
    return CoupledBatchData(
        ocean_data=data.ocean_data.select_time_slice(slice(start, start + n_steps + 1)),
        atmosphere_data=data.atmosphere_data.select_time_slice(
            slice(start * n_inner, (start + n_steps) * n_inner + 1)
        ),
    )


def _rollout(
    stepper: CoupledStepper,
    data: CoupledBatchData,
    steps_in_memory: int,
    start: int = 0,
    stop: int = N_OCEAN_STEPS,
    initial_condition: CoupledPrognosticState | None = None,
) -> tuple[dict[str, torch.Tensor], CoupledPrognosticState]:
    """Run ocean steps ``start`` to ``stop`` in windows of ``steps_in_memory``
    steps, as coupled inference does, and return the outputs concatenated in
    time and the final state."""
    state = initial_condition
    if state is None:
        state = _initial_condition(stepper, data, start)
    outputs: list[CoupledBatchData] = []
    for i in range(start, stop, steps_in_memory):
        with torch.no_grad():
            out, state = stepper.predict(
                state, _window(stepper, data, i, steps_in_memory)
            )
        outputs.append(out)
    result = {
        f"ocean/{k}": torch.cat([o.ocean_data.data[k] for o in outputs], dim=1)
        for k in outputs[0].ocean_data.data
    }
    result.update(
        {
            f"atmosphere/{k}": torch.cat(
                [o.atmosphere_data.data[k] for o in outputs], dim=1
            )
            for k in outputs[0].atmosphere_data.data
        }
    )
    return result, state


def _assert_equal(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]):
    assert a.keys() == b.keys()
    for k in a:
        torch.testing.assert_close(a[k], b[k], rtol=0, atol=0, msg=k)


def _window_means(atmosphere_taux: torch.Tensor, n_inner: int) -> list[torch.Tensor]:
    return [
        atmosphere_taux[:, i * n_inner : (i + 1) * n_inner].mean(dim=1)
        for i in range(atmosphere_taux.shape[1] // n_inner)
    ]


@pytest.mark.parametrize("steps_in_memory", [1, 2])
def test_windowed_rollout_equals_rollout_in_memory(steps_in_memory: int):
    """(a) a rollout in windows of 1 or 2 ocean steps equals one with every
    step in memory, bit for bit: the outputs and the TAUX_prev the ocean reads.
    (b) TAUX_prev is the data value at the first ocean step and the coupled
    atmosphere's previous window mean of TAUX at every later step."""
    stepper, data, _, _ = _build()
    seen_full = _record_ocean_forcings(stepper)
    full, _ = _rollout(stepper, data, steps_in_memory=N_OCEAN_STEPS)

    windowed_stepper, _, _, _ = _build()
    seen_windowed = _record_ocean_forcings(windowed_stepper)
    windowed, _ = _rollout(windowed_stepper, data, steps_in_memory=steps_in_memory)

    _assert_equal(windowed, full)
    assert len(seen_full) == len(seen_windowed) == N_OCEAN_STEPS
    for i, (a, b) in enumerate(zip(seen_windowed, seen_full)):
        torch.testing.assert_close(a, b, rtol=0, atol=0, msg=f"ocean step {i}")

    # (b): the data value first, then the previous window's coupled mean
    data_prev = data.ocean_data.data["TAUX_prev"]
    torch.testing.assert_close(seen_full[0], data_prev[:, 1], rtol=0, atol=0)
    means = _window_means(full["atmosphere/TAUX"], stepper.n_inner_steps)
    for i in range(1, N_OCEAN_STEPS):
        torch.testing.assert_close(seen_full[i], means[i - 1])
        torch.testing.assert_close(seen_windowed[i], means[i - 1])
        # the test is only meaningful if the data value differs
        assert not torch.allclose(seen_windowed[i], data_prev[:, i + 1])


def test_new_initial_condition_starts_from_data():
    """(c) a rollout from a fresh initial condition after another rollout in
    the same stepper uses the data value at its first step again and
    reproduces the first rollout exactly."""
    stepper, data, _, _ = _build()
    seen = _record_ocean_forcings(stepper)
    first, _ = _rollout(stepper, data, steps_in_memory=1)
    n_first = len(seen)
    second, _ = _rollout(stepper, data, steps_in_memory=1)
    _assert_equal(second, first)
    torch.testing.assert_close(
        seen[n_first], data.ocean_data.data["TAUX_prev"][:, 1], rtol=0, atol=0
    )


@pytest.mark.parametrize("steps_in_memory", [1, 3])
def test_start_dates_in_one_process_do_not_interact(steps_in_memory: int):
    """(d) several start dates run one after another in one process: a
    rollout from a later start date gives the same answer after a rollout from
    another start date as in a fresh stepper."""
    stepper, data, new_stepper, _ = _build()
    seen = _record_ocean_forcings(stepper)
    _rollout(stepper, data, steps_in_memory=1)  # start date 0, four steps
    n_first = len(seen)
    after, _ = _rollout(stepper, data, steps_in_memory=steps_in_memory, start=1)
    alone, _ = _rollout(new_stepper(), data, steps_in_memory=steps_in_memory, start=1)
    _assert_equal(after, alone)
    # its first ocean step reads the data value at its own start date
    torch.testing.assert_close(
        seen[n_first], data.ocean_data.data["TAUX_prev"][:, 2], rtol=0, atol=0
    )


def _restart(
    tmp_path: pathlib.Path, stepper: CoupledStepper, state: CoupledPrognosticState
) -> CoupledPrognosticState:
    """Write ``state`` as coupled restart files and read them back as the
    initial condition, as segmented inference does."""
    ocean_path, atmosphere_path = _write_coupled_restart(tmp_path, state)

    def read(path, names):
        with xr.open_dataset(path, decode_timedelta=False) as ds:
            return get_initial_condition(
                ds.load(), InitialConditionRequirements(prognostic_names=names)
            )

    return CoupledPrognosticState(
        ocean_data=read(ocean_path, stepper.ocean.prognostic_names),
        atmosphere_data=read(atmosphere_path, stepper.atmosphere.prognostic_names),
    )


def test_restart_continues_the_rollout(tmp_path: pathlib.Path):
    """(e) a rollout resumed from restart files written at a window end, in a
    new stepper (as in a new segment), equals the uninterrupted rollout."""
    stepper, data, new_stepper, _ = _build()
    full, _ = _rollout(stepper, data, steps_in_memory=1)

    first_stepper = new_stepper()
    first, state = _rollout(first_stepper, data, steps_in_memory=1, stop=2)
    restarted = _restart(tmp_path, first_stepper, state)
    second_stepper = new_stepper()
    seen = _record_ocean_forcings(second_stepper)
    second, _ = _rollout(
        second_stepper, data, steps_in_memory=1, start=2, initial_condition=restarted
    )
    for k in full:
        torch.testing.assert_close(
            torch.cat([first[k], second[k]], dim=1), full[k], rtol=0, atol=0, msg=k
        )
    means = _window_means(full["atmosphere/TAUX"], stepper.n_inner_steps)
    torch.testing.assert_close(seen[0], means[1])


def _write_forcing_noise(tmp_path: pathlib.Path, shape: tuple[int, int]) -> str:
    patterns = np.stack([np.full(shape, 1.0), np.linspace(0, 1, shape[0] * shape[1]).reshape(shape)])
    path = tmp_path / "noise.nc"
    xr.Dataset(
        {
            "patterns": (("mode", "lat", "lon"), patterns.astype("float32")),
            "lag1": (("mode",), np.array([0.9, 0.5], dtype="float32")),
        }
    ).to_netcdf(path)
    return str(path)


def test_ocean_forcing_noise_state_is_carried(tmp_path: pathlib.Path):
    """The ocean forcing noise is part of the rollout state too: windows and
    a restart reproduce the rollout in memory, and a fresh initial condition
    in the same stepper reproduces the first rollout (no leaked amplitudes)."""
    _, data, _, _ = _build()
    shape = tuple(data.ocean_data.data["sst"].shape[-2:])
    noise = OceanForcingNoiseConfig(
        name="TAUX", path=_write_forcing_noise(tmp_path, shape), seed=3, scale=0.5
    )
    stepper, data, new_stepper, _ = _build(ocean_forcing_noise=[noise])
    full, _ = _rollout(stepper, data, steps_in_memory=N_OCEAN_STEPS)
    again, _ = _rollout(stepper, data, steps_in_memory=N_OCEAN_STEPS)
    _assert_equal(again, full)
    windowed, _ = _rollout(new_stepper(), data, steps_in_memory=1)
    _assert_equal(windowed, full)

    first_stepper = new_stepper()
    first, state = _rollout(first_stepper, data, steps_in_memory=1, stop=2)
    restarted = _restart(tmp_path / "restart", first_stepper, state)
    second, _ = _rollout(
        new_stepper(), data, steps_in_memory=1, start=2, initial_condition=restarted
    )
    for k in full:
        torch.testing.assert_close(
            torch.cat([first[k], second[k]], dim=1), full[k], rtol=0, atol=0, msg=k
        )
    # the noise has an effect
    plain, _ = _rollout(_build()[0], data, steps_in_memory=N_OCEAN_STEPS)
    assert not torch.equal(plain["ocean/sst"], full["ocean/sst"])


def test_atmosphere_noise_memory_follows_the_rollout():
    """The AR(1) noise memory of a noise-conditioned atmosphere (held in the
    module) continues across coupled windows but not into a rollout from a
    new initial condition in the same process."""
    _, data, _, _ = _build()
    shape = tuple(data.atmosphere_data.data["surface_temperature"].shape[-2:])

    def module():
        return NoiseConditionedModel(
            _AddNoise(), img_shape=shape, embed_dim_noise=1,
            noise_temporal_correlation=0.9,
        )

    stepper, data, _, _ = _build(atmosphere_module=module())
    torch.manual_seed(1)
    full, _ = _rollout(stepper, data, steps_in_memory=N_OCEAN_STEPS)
    torch.manual_seed(1)
    again, _ = _rollout(stepper, data, steps_in_memory=N_OCEAN_STEPS)
    _assert_equal(again, full)  # nothing leaked from the first rollout

    windowed_stepper, _, _, _ = _build(atmosphere_module=module())
    torch.manual_seed(1)
    windowed, _ = _rollout(windowed_stepper, data, steps_in_memory=1)
    _assert_equal(windowed, full)  # the memory continues across windows

    # the memory matters: rho = 0 gives a different answer
    assert set_noise_temporal_correlation(stepper.atmosphere.modules, 0.0) == 1
    torch.manual_seed(1)
    independent, _ = _rollout(stepper, data, steps_in_memory=N_OCEAN_STEPS)
    assert not torch.equal(independent["atmosphere/TAUX"], full["atmosphere/TAUX"])
