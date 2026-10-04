import dataclasses
import unittest.mock

import numpy as np
import pytest
import torch
import xarray as xr

from fme.ace.data_loading.batch_data import BatchData, PrognosticState
from fme.ace.stepper.model_state_fluxes import ModelStateFluxConfig
from fme.ace.stepper.single_module import Stepper, StepperConfig, TrainStepperConfig
from fme.core.coordinates import DepthCoordinate
from fme.core.corrector.atmosphere import AtmosphereCorrectorConfig
from fme.core.device import get_device
from fme.core.normalizer import NetworkAndLossNormalizationConfig
from fme.core.ocean_surface_flux import CombinedFluxConfig
from fme.core.optimization import NullOptimization
from fme.core.registry.corrector import CorrectorSelector
from fme.core.registry.module import ModuleSelector
from fme.core.step import SingleModuleStepConfig, StepSelector
from fme.core.testing import get_dataset_info, trivial_network_and_loss_normalization

SIGMA = 5.67e-8
SW_ABS = 0.9458
THRESHOLD = 275.15
TERMS = {"FSDS_atm": SW_ABS, "FLDS_atm": 1.0, "LHFLX_atm": -1.0, "SHFLX_atm": -1.0}
IN_NAMES = ["LANDFRAC", "hfds", "sst", "ocean_sea_ice_fraction"]
OUT_NAMES = ["sst", "ocean_sea_ice_fraction"]
OCEAN_IN_NAMES = IN_NAMES + ["thetao_0"]
OCEAN_OUT_NAMES = OUT_NAMES + ["thetao_0"]
BUDGET_NAMES = (
    "hfds",
    "net_energy_flux_into_ocean_column",
    "implied_tendency_of_ocean_heat_content_due_to_advection",
    "ocean_heat_content",
)
N_SAMPLES, N_LAT, N_LON = 2, 4, 6


class _ShiftState(torch.nn.Module):
    """Predicts sst + dsst and ice + dice, and persists a thetao_0 output if
    there is one; records its (normalized) input."""

    def __init__(self, dsst: float, dice: float, with_thetao: bool = False):
        super().__init__()
        self.dsst = torch.nn.Parameter(torch.tensor(dsst))
        self.dice = torch.nn.Parameter(torch.tensor(dice))
        self.with_thetao = with_thetao
        self.inputs: list[torch.Tensor] = []

    def forward(self, x):
        self.inputs.append(x)
        sst = x[:, IN_NAMES.index("sst")] + self.dsst
        ice = x[:, IN_NAMES.index("ocean_sea_ice_fraction")] + self.dice
        outputs = [sst, ice]
        if self.with_thetao:
            outputs.append(x[:, OCEAN_IN_NAMES.index("thetao_0")])
        return torch.stack(outputs, dim=1)


def _model_state_flux_config(**kwargs) -> ModelStateFluxConfig:
    return ModelStateFluxConfig(
        combined_fluxes=[
            CombinedFluxConfig(
                name="hfds", terms=dict(TERMS), sst_emission_coefficient=-SIGMA
            )
        ],
        ice_free_sst_threshold=THRESHOLD,
        atmosphere_flux_fraction_name="afx",
        **kwargs,
    )


def _get_stepper_config(
    model_state_fluxes: ModelStateFluxConfig | None,
    dsst: float = 0.0,
    dice: float = 0.0,
    with_thetao: bool = False,
) -> StepperConfig:
    in_names = OCEAN_IN_NAMES if with_thetao else IN_NAMES
    out_names = OCEAN_OUT_NAMES if with_thetao else OUT_NAMES
    corrector: AtmosphereCorrectorConfig | CorrectorSelector = (
        CorrectorSelector(type="ocean_corrector", config={})
        if with_thetao
        else AtmosphereCorrectorConfig()
    )
    normalization: NetworkAndLossNormalizationConfig = (
        trivial_network_and_loss_normalization(in_names + out_names)
    )
    return StepperConfig(
        step=StepSelector(
            type="single_module",
            config=dataclasses.asdict(
                SingleModuleStepConfig(
                    builder=ModuleSelector(
                        type="prebuilt",
                        config={"module": _ShiftState(dsst, dice, with_thetao)},
                    ),
                    in_names=in_names,
                    out_names=out_names,
                    normalization=normalization,
                    next_step_forcing_names=["hfds"],
                    corrector=corrector,
                )
            ),
        ),
        model_state_fluxes=model_state_fluxes,
    )


def _get_stepper(
    model_state_fluxes: ModelStateFluxConfig | None,
    dsst: float = 0.0,
    dice: float = 0.0,
) -> Stepper:
    config = _get_stepper_config(model_state_fluxes, dsst, dice)
    return config.get_stepper(get_dataset_info(img_shape=(N_LAT, N_LON)))


def _ocean_dataset_info():
    """A one-layer ocean, so that the ocean budget diagnostics are derived."""
    depth = DepthCoordinate(
        idepth=torch.tensor([0.0, 10.0], device=get_device()),
        mask=torch.ones(N_LAT, N_LON, 1, device=get_device()),
    )
    return get_dataset_info(img_shape=(N_LAT, N_LON), vertical_coordinate=depth)


def _get_data(
    n_steps: int, hfds_fill: float | None = None
) -> tuple[PrognosticState, BatchData]:
    """Reference IC and forcing window with sea, sea ice and partial-ice cells."""
    torch.manual_seed(0)
    device = get_device()
    shape = (N_SAMPLES, n_steps + 1, N_LAT, N_LON)
    sst = 272.0 + 30.0 * torch.rand(shape, device=device)
    ice = torch.where(sst < THRESHOLD, torch.rand(shape, device=device), 0.0)
    forcing = {
        "FSDS_atm": 300.0 * torch.rand(shape, device=device),
        "FLDS_atm": 300.0 + 50.0 * torch.rand(shape, device=device),
        "LHFLX_atm": 100.0 * torch.rand(shape, device=device),
        "SHFLX_atm": 30.0 * torch.rand(shape, device=device),
        "LANDFRAC": 0.5 * torch.rand(shape, device=device),
        "afx": torch.where(
            torch.rand(shape[0], 1, N_LAT, N_LON, device=device) > 0.2, 1.0, 0.0
        ).expand(shape),
        "sst": sst,
        "ocean_sea_ice_fraction": ice,
        "thetao_0": sst - 273.15 - torch.rand(shape, device=device),
    }
    if hfds_fill is not None:  # a flux read from data
        forcing["hfds"] = torch.full_like(sst, hfds_fill) + torch.rand_like(sst)
    index = xr.date_range("2000", freq="6h", periods=n_steps + 1, use_cftime=True)
    time = xr.DataArray(np.stack(N_SAMPLES * [index]), dims=["sample", "time"])
    data = BatchData.new_on_device(data=forcing, time=time, labels=None)
    ic = data.get_start(OUT_NAMES, n_ic_timesteps=1)
    return ic, data


def _reference_hfds(
    data: BatchData, step: int, sst: torch.Tensor, ice: torch.Tensor
) -> torch.Tensor:
    """train_prep/build_hfds_ow.py's formula, from the state starting step."""
    d = {k: v[:, step + 1] for k, v in data.data.items()}
    o = d["afx"] * torch.where(
        sst > THRESHOLD, torch.ones_like(ice), torch.clip(1 - ice, 0, 1)
    )
    return o * (
        SW_ABS * d["FSDS_atm"]
        + d["FLDS_atm"]
        - d["LHFLX_atm"]
        - d["SHFLX_atm"]
        - SIGMA * sst**4
    )


def _network_hfds(stepper: Stepper, step: int) -> torch.Tensor:
    module = stepper.modules[0].module
    return module.inputs[step][:, IN_NAMES.index("hfds")]


def test_off_by_default_and_old_checkpoints_load_unchanged():
    stepper = _get_stepper(model_state_fluxes=None)
    assert stepper.config.model_state_fluxes is None
    state = stepper.get_state()
    state["config"].pop("model_state_fluxes")  # a checkpoint from before the option
    reloaded = Stepper.from_state(state)
    assert reloaded.config.model_state_fluxes is None
    requirements = reloaded.config.get_forcing_window_data_requirements(2)
    assert "hfds" in requirements.names
    assert "FSDS_atm" not in requirements.names
    # the flux is read from data, as before
    ic, data = _get_data(n_steps=2, hfds_fill=0.0)
    stepper.predict(ic, data)
    for step in range(2):
        torch.testing.assert_close(
            _network_hfds(stepper, step), data.data["hfds"][:, step + 1]
        )


def test_requirements_replace_the_flux_by_its_ingredients():
    config = _get_stepper(_model_state_flux_config()).config
    for requirements in (
        config.get_forcing_window_data_requirements(2),
        config.get_evaluation_window_data_requirements(2),
    ):
        assert "hfds" not in requirements.names
        assert set(TERMS).union({"afx", "LANDFRAC"}).issubset(requirements.names)


def test_checkpoint_round_trip_keeps_model_state_fluxes():
    stepper = _get_stepper(_model_state_flux_config())
    reloaded = Stepper.from_state(stepper.get_state())
    assert reloaded.config.model_state_fluxes == _model_state_flux_config()


def test_first_step_flux_equals_reference_formula_and_ignores_data_flux():
    stepper = _get_stepper(_model_state_flux_config())
    ic, data = _get_data(n_steps=1, hfds_fill=float("nan"))
    stepper.predict(ic, data)
    expected = _reference_hfds(
        data, 0, data.data["sst"][:, 0], data.data["ocean_sea_ice_fraction"][:, 0]
    )
    torch.testing.assert_close(_network_hfds(stepper, 0), expected)


def test_later_steps_use_the_predicted_state():
    dsst, dice = 1.5, 0.05
    stepper = _get_stepper(_model_state_flux_config(), dsst=dsst, dice=dice)
    ic, data = _get_data(n_steps=3)
    output, _ = stepper.predict(ic, data)
    sst = data.data["sst"][:, 0]
    ice = data.data["ocean_sea_ice_fraction"][:, 0]
    for step in range(3):
        expected = _reference_hfds(data, step, sst, ice)
        torch.testing.assert_close(_network_hfds(stepper, step), expected)
        if step > 0:  # differs from the reference-state flux
            reference = _reference_hfds(
                data,
                step,
                data.data["sst"][:, step],
                data.data["ocean_sea_ice_fraction"][:, step],
            )
            assert not torch.allclose(_network_hfds(stepper, step), reference)
        sst, ice = (
            output.data["sst"][:, step],
            output.data["ocean_sea_ice_fraction"][:, step],
        )
        torch.testing.assert_close(sst, data.data["sst"][:, 0] + dsst * (step + 1))


def test_step_two_flux_gradient_reaches_step_one_output():
    stepper = _get_stepper(_model_state_flux_config(), dsst=0.3, dice=0.02)
    ic, data = _get_data(n_steps=2)
    generator = stepper.predict_generator(
        ic.as_batch_data().data,
        data.data,
        n_forward_steps=2,
        optimizer=NullOptimization(),
        labels=None,
    )
    step_one = next(generator).output
    next(generator)
    hfds_2 = _network_hfds(stepper, 1)
    sst_1, ice_1 = step_one["sst"], step_one["ocean_sea_ice_fraction"]
    d_sst, d_ice = torch.autograd.grad(hfds_2.sum(), [sst_1, ice_1])
    d = {k: v[:, 2] for k, v in data.data.items()}
    ice_free = sst_1 > THRESHOLD
    o = d["afx"] * torch.where(
        ice_free, torch.ones_like(ice_1), torch.clip(1 - ice_1, 0, 1)
    )
    open_water_flux = (
        SW_ABS * d["FSDS_atm"]
        + d["FLDS_atm"]
        - d["LHFLX_atm"]
        - d["SHFLX_atm"]
        - SIGMA * sst_1**4
    )
    torch.testing.assert_close(d_sst, -4 * SIGMA * sst_1**3 * o)
    in_range = (ice_1 > 0) & (ice_1 < 1)
    expected_d_ice = torch.where(
        ~ice_free & in_range, -d["afx"] * open_water_flux, torch.zeros_like(ice_1)
    )
    torch.testing.assert_close(d_ice, expected_d_ice)
    assert torch.any(d_ice != 0) and torch.any(d_sst != 0)


def test_flux_gradients_are_finite_over_land_and_ice():
    config = _model_state_flux_config()
    device = get_device()
    shape = (1, N_LAT, N_LON)
    sst = 271.0 + 10.0 * torch.rand(shape, device=device)
    ice = torch.rand(shape, device=device)
    ice[..., 0, :] = 1.0  # full ice
    land = torch.zeros(shape, device=device)
    land[..., 1, :] = 1.0  # all-land cells: no sea surface
    sst = torch.where(land == 1, float("nan"), sst).requires_grad_()
    ice = torch.where(land == 1, float("nan"), ice).requires_grad_()
    forcing = {name: torch.rand(1, 2, N_LAT, N_LON, device=device) for name in TERMS}
    forcing["LANDFRAC"] = land[:, None].expand(1, 2, N_LAT, N_LON)
    forcing["afx"] = torch.ones(1, 2, N_LAT, N_LON, device=device)
    fluxes = config.compute(
        {"sst": sst, "ocean_sea_ice_fraction": ice},
        forcing,
        time_index=0,
        next_step_names=["hfds"],
    )
    assert torch.all(torch.isfinite(fluxes["hfds"]))
    assert torch.all(fluxes["hfds"][..., 1, :] == 0)
    d_sst, d_ice = torch.autograd.grad(fluxes["hfds"].sum(), [sst, ice])
    assert torch.all(torch.isfinite(d_sst)) and torch.all(torch.isfinite(d_ice))
    assert torch.all(d_sst[..., 1, :] == 0) and torch.all(d_ice[..., 1, :] == 0)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"sst_name": "missing"}, "prognostic"),
        ({"land_fraction_name": "missing"}, "not an input"),
        ({"atmosphere_flux_fraction_name": "LANDFRAC"}, "data-only"),
    ],
)
def test_step_name_validation(kwargs, match):
    config = dataclasses.replace(_model_state_flux_config(), **kwargs)
    with pytest.raises(ValueError, match=match):
        _get_stepper(config)


def test_flux_name_must_be_input_only():
    config = dataclasses.replace(
        _model_state_flux_config(),
        combined_fluxes=[CombinedFluxConfig(name="sst", terms={"FSDS_atm": 1.0})],
    )
    with pytest.raises(ValueError, match="input-only"):
        _get_stepper(config)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"open_water_flux_scaling_names": ["other"]}, "combined flux names"),
        (
            {"combined_fluxes": [CombinedFluxConfig(name="hfds", terms={"hfds": 1.0})]},
            "computed fluxes",
        ),
        ({"combined_fluxes": []}, "at least one"),
    ],
)
def test_model_state_flux_config_validation(kwargs, match):
    base = dict(
        combined_fluxes=[CombinedFluxConfig(name="hfds", terms=dict(TERMS))],
        ice_free_sst_threshold=THRESHOLD,
    )
    with pytest.raises(ValueError, match=match):
        ModelStateFluxConfig(**{**base, **kwargs})


def test_corrector_forcing_gets_the_same_flux_as_the_network():
    stepper = _get_stepper(_model_state_flux_config(), dsst=0.7)
    ic, data = _get_data(n_steps=2)
    step_obj = stepper._step_obj
    original_step = step_obj.step
    seen: list[tuple[torch.Tensor, torch.Tensor]] = []

    def recording_step(args, wrapper):
        seen.append((args.input["hfds"], args.next_step_input_data["hfds"]))
        return original_step(args=args, wrapper=wrapper)

    with unittest.mock.patch.object(step_obj, "step", side_effect=recording_step):
        stepper.predict(ic, data)
    assert len(seen) == 2
    for step, (network_flux, corrector_flux) in enumerate(seen):
        torch.testing.assert_close(corrector_flux, network_flux)
        torch.testing.assert_close(network_flux, _network_hfds(stepper, step))


def test_budget_diagnostics_use_the_flux_the_model_saw():
    dsst, dice = 1.5, 0.05
    config = _get_stepper_config(
        _model_state_flux_config(), dsst=dsst, dice=dice, with_thetao=True
    )
    stepper = config.get_stepper(_ocean_dataset_info())
    _, data = _get_data(n_steps=3)
    ic = data.get_start(OCEAN_OUT_NAMES, n_ic_timesteps=1)
    output, _ = stepper.predict(ic, data, compute_derived_variables=True)
    for name in BUDGET_NAMES:
        assert name in output.data, name
    for step in range(3):
        torch.testing.assert_close(
            output.data["hfds"][:, step], _network_hfds(stepper, step)
        )
    # net_energy_flux_into_ocean_column is hfds per unit total cell area
    torch.testing.assert_close(
        output.data["net_energy_flux_into_ocean_column"],
        output.data["hfds"] * (1 - data.data["LANDFRAC"][:, 1:]),
    )


def test_train_on_batch_budget_diagnostics_with_model_state_fluxes():
    dsst, dice = 1.5, 0.05
    config = _get_stepper_config(
        _model_state_flux_config(), dsst=dsst, dice=dice, with_thetao=True
    )
    train_stepper = TrainStepperConfig().get_train_stepper(
        config, _ocean_dataset_info()
    )
    _, data = _get_data(n_steps=3)
    stepped = train_stepper.train_on_batch(
        data, NullOptimization(), compute_derived_variables=True
    )
    stepper = train_stepper._stepper
    for name in BUDGET_NAMES:
        assert name in stepped.gen_data, name
        assert name in stepped.target_data, name
    gen_hfds = stepped.gen_data["hfds"][:, 0]  # [sample, time], IC first
    target_hfds = stepped.target_data["hfds"][:, 0]
    # no state precedes the initial condition, so no flux was built for it
    assert torch.all(torch.isnan(gen_hfds[:, 0]))
    assert torch.all(torch.isnan(target_hfds[:, 0]))
    for step in range(3):
        # the prediction carries the flux the network was given...
        torch.testing.assert_close(gen_hfds[:, step + 1], _network_hfds(stepper, step))
        # ...and the target the flux built from the reference state
        torch.testing.assert_close(
            target_hfds[:, step + 1],
            _reference_hfds(
                data,
                step,
                data.data["sst"][:, step],
                data.data["ocean_sea_ice_fraction"][:, step],
            ),
        )
