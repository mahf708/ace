import cftime
import torch
import xarray as xr

from fme.ace.data_loading.batch_data import BatchData
from fme.core.coupler_state import CouplerState
from fme.core.stepper_state import StepperState


def _coupler_state(n_samples: int, with_generator: bool = True) -> CouplerState:
    generator = torch.Generator().manual_seed(5)
    return CouplerState(
        previous_window_means={"FSNS": torch.randn(n_samples, 3, 4)},
        forcing_noise_amplitudes={"TAUX": torch.randn(n_samples, 2)},
        forcing_noise_generators=(
            {"TAUX": generator.get_state()} if with_generator else {}
        ),
    )


def _assert_same(a: CouplerState, b: CouplerState):
    for field in (
        "previous_window_means",
        "forcing_noise_amplitudes",
        "forcing_noise_generators",
    ):
        x, y = getattr(a, field), getattr(b, field)
        assert x.keys() == y.keys()
        for k in x:
            torch.testing.assert_close(x[k], y[k], rtol=0, atol=0)


def test_state_dict_round_trip_and_per_sample_keys():
    state = StepperState(coupler_state=_coupler_state(3))
    state_dict = state.to_state_dict()
    restored = StepperState.from_state_dict(state_dict)
    assert restored.coupler_state is not None
    assert state.coupler_state is not None
    _assert_same(restored.coupler_state, state.coupler_state)
    assert state.state_dict_per_sample_keys() >= {
        "coupler_state.previous_window_means.FSNS",
        "coupler_state.forcing_noise_amplitudes.TAUX",
    }
    assert (
        "coupler_state.forcing_noise_generators.TAUX"
        not in state.state_dict_per_sample_keys()
    )
    assert state.sample_dim_size() == 3


def test_empty_coupler_state_serializes_to_nothing():
    """An empty coupler state (a rollout with nothing to carry) leaves a
    restart file as it was and restores as None, which behaves the same."""
    assert StepperState(coupler_state=CouplerState()).to_state_dict() == {}
    assert StepperState.from_state_dict({}).coupler_state is None


def test_sample_operations():
    coupler = _coupler_state(3)
    selected = coupler.select_sample_slice(slice(1, 3))
    torch.testing.assert_close(
        selected.previous_window_means["FSNS"],
        coupler.previous_window_means["FSNS"][1:3],
    )
    # the generator serves the whole batch
    torch.testing.assert_close(
        selected.forcing_noise_generators["TAUX"],
        coupler.forcing_noise_generators["TAUX"],
    )
    broadcast = coupler.broadcast_ensemble(2)
    torch.testing.assert_close(
        broadcast.forcing_noise_amplitudes["TAUX"],
        torch.repeat_interleave(coupler.forcing_noise_amplitudes["TAUX"], 2, dim=0),
    )


def test_merge_samples_with_coupler_state():
    """Per-sample coupler states gather like the data; one holding a
    generator keeps the per-rank layout."""
    a, b = _coupler_state(1, with_generator=False), _coupler_state(2, False)
    merged = StepperState.merge_samples(
        [StepperState(coupler_state=a), StepperState(coupler_state=b)]
    )
    assert merged is not None and merged.coupler_state is not None
    torch.testing.assert_close(
        merged.coupler_state.previous_window_means["FSNS"],
        torch.cat([a.previous_window_means["FSNS"], b.previous_window_means["FSNS"]]),
    )
    assert (
        StepperState.merge_samples(
            [
                StepperState(coupler_state=_coupler_state(1)),
                StepperState(coupler_state=_coupler_state(2)),
            ]
        )
        is None
    )


def test_batch_data_restart_round_trip_subselects_samples():
    """In a restart dataset the per-sample coupler state shares the sample
    dimension with the data, so selecting initial conditions selects it too."""
    n = 3
    time = xr.DataArray(
        [[cftime.DatetimeNoLeap(2000, 1, 1 + i)] for i in range(n)],
        dims=["sample", "time"],
    )
    coupler = _coupler_state(n)
    batch = BatchData.new_on_cpu(
        data={"sst": torch.randn(n, 1, 3, 4)},
        time=time,
        stepper_state=StepperState(coupler_state=coupler),
    )
    ds = batch.to_xarray_dataset()
    restored = BatchData.from_xarray_dataset(ds.isel(sample=[0, 2]))
    assert restored.stepper_state is not None
    restored_coupler = restored.stepper_state.coupler_state
    assert restored_coupler is not None
    torch.testing.assert_close(
        restored_coupler.previous_window_means["FSNS"],
        coupler.previous_window_means["FSNS"][[0, 2]],
    )
    torch.testing.assert_close(
        restored_coupler.forcing_noise_generators["TAUX"],
        coupler.forcing_noise_generators["TAUX"],
    )
