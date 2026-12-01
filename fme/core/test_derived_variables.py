import datetime

import pytest
import torch

from fme.core.atmosphere_data import AtmosphereData
from fme.core.coordinates import HybridSigmaPressureCoordinate
from fme.core.derived_variables import (
    _compute_derived_variable,
    compute_derived_quantities,
    get_derived_variable_metadata,
)
from fme.core.typing_ import TensorDict, TensorMapping

TIMESTEP = datetime.timedelta(hours=6)


def test_compute_derived_variable():
    fake_data = {"PRESsfc": torch.tensor([1.0]), "PRATEsfc": torch.tensor([2.0])}
    vertical_coordinate = HybridSigmaPressureCoordinate(
        ak=torch.tensor([0.0, 0.0]), bk=torch.tensor([0.0, 1.0])
    )

    def _derived_variable_func(data: AtmosphereData, *_) -> torch.Tensor:
        return data.surface_pressure + data.precipitation_rate

    output_data = _compute_derived_variable(
        fake_data, vertical_coordinate, TIMESTEP, "c", _derived_variable_func
    )
    torch.testing.assert_close(output_data["c"], torch.tensor([3.0]))


def test_compute_derived_variable_raises_value_error_when_overwriting():
    fake_data = {"PRESsfc": torch.tensor([1.0]), "PRATEsfc": torch.tensor([2.0])}
    vertical_coordinate = HybridSigmaPressureCoordinate(
        ak=torch.tensor([0.0, 0.0]), bk=torch.tensor([0.0, 1.0])
    )

    def add_surface_pressure_and_precipitation(
        data: AtmosphereData, *_
    ) -> torch.Tensor:
        return data.surface_pressure + data.precipitation_rate

    derived_variable_func = add_surface_pressure_and_precipitation
    with pytest.raises(ValueError):
        _compute_derived_variable(
            fake_data, vertical_coordinate, TIMESTEP, "PRATEsfc", derived_variable_func
        )


@pytest.mark.parametrize("dataset", ["fv3", "e3sm"])
def test_compute_derived_quantities(dataset: str):
    torch.manual_seed(0)

    if dataset == "fv3":
        fake_data = {
            "PRESsfc": 10.0 + torch.rand(2, 3, 4, 8),
            "specific_total_water_0": torch.rand(2, 3, 4, 8),
            "specific_total_water_1": torch.rand(2, 3, 4, 8),
            "PRATEsfc": torch.rand(2, 3, 4, 8),
            "LHTFLsfc": torch.rand(2, 3, 4, 8),
            "tendency_of_total_water_path_due_to_advection": torch.rand(2, 3, 4, 8),
            "DSWRFtoa": torch.rand(2, 3, 4, 8),
            "USWRFtoa": torch.rand(2, 3, 4, 8),
            "ULWRFtoa": torch.rand(2, 3, 4, 8),
        }
        gen_data = fake_data.copy()
        del gen_data["DSWRFtoa"]

    if dataset == "e3sm":
        fake_data = {
            "PS": 10.0 + torch.rand(2, 3, 4, 8),
            "specific_total_water_0": torch.rand(2, 3, 4, 8),
            "specific_total_water_1": torch.rand(2, 3, 4, 8),
            "surface_precipitation_rate": torch.rand(2, 3, 4, 8),
            "LHFLX": torch.rand(2, 3, 4, 8),
            "tendency_of_total_water_path_due_to_advection": torch.rand(2, 3, 4, 8),
            "SOLIN": torch.rand(2, 3, 4, 8),
            "top_of_atmos_upward_shortwave_flux": torch.rand(2, 3, 4, 8),
            "FLUT": torch.rand(2, 3, 4, 8),
        }
        gen_data = fake_data.copy()
        del gen_data["SOLIN"]

    vertical_coordinate = HybridSigmaPressureCoordinate(
        ak=torch.tensor([0.0, 0.5, 0.0]),
        bk=torch.tensor([0.0, 0.5, 1.0]),
    )

    def derive_func(data: TensorMapping, forcing_data: TensorMapping) -> TensorDict:
        updated = compute_derived_quantities(
            dict(data),
            vertical_coordinate=vertical_coordinate,
            timestep=TIMESTEP,
            forcing_data=dict(forcing_data),
        )
        return updated

    out_gen_data = derive_func(gen_data, fake_data)
    out_target_data = derive_func(fake_data, fake_data)
    for name in (
        "total_water_path_budget_residual",
        "total_water_path",
        "surface_pressure_due_to_dry_air",
        "surface_pressure_due_to_dry_air_absolute_tendency",
        "net_energy_flux_toa_into_atmosphere",
    ):
        assert name in out_gen_data
        assert name in out_target_data
        assert out_gen_data[name].shape == (2, 3, 4, 8)
        assert out_target_data[name].shape == (2, 3, 4, 8)


def test_metadata_registry():
    metadata = get_derived_variable_metadata()
    assert metadata["total_water_path"].units == "kg/m**2"
    assert metadata["total_water_path"].long_name == "Total water path"


def test_integrated_water_transport_matches_layer_sum():
    """IVT = sum_k q_k * u_k * dp_k / g, using only U_<k>/V_<k> layer names."""
    torch.manual_seed(0)
    shape = (2, 3, 4, 8)
    ps = 1e5 + 100.0 * torch.rand(shape)
    data = {
        "PS": ps,
        "STW_0": 1e-3 * torch.rand(shape),
        "STW_1": 1e-2 * torch.rand(shape),
        "U_0": torch.randn(shape),
        "U_1": torch.randn(shape),
        "V_0": torch.randn(shape),
        "V_1": torch.randn(shape),
        "Uat10m": torch.randn(shape),  # must not be taken as a layer
        "Vat10m": torch.randn(shape),
    }
    ak = torch.tensor([0.0, 3e4, 0.0])
    bk = torch.tensor([0.0, 0.2, 1.0])
    vertical_coordinate = HybridSigmaPressureCoordinate(ak=ak, bk=bk)
    out = compute_derived_quantities(
        dict(data), vertical_coordinate=vertical_coordinate, timestep=TIMESTEP
    )
    p_mid = ak[1] + bk[1] * ps
    dp0, dp1 = p_mid, ps - p_mid
    g = 9.80665
    expected_u = data["STW_0"] * data["U_0"] * dp0 + data["STW_1"] * data["U_1"] * dp1
    expected_v = data["STW_0"] * data["V_0"] * dp0 + data["STW_1"] * data["V_1"] * dp1
    torch.testing.assert_close(
        out["eastward_integrated_water_transport"], expected_u / g
    )
    torch.testing.assert_close(
        out["northward_integrated_water_transport"], expected_v / g
    )


def test_integrated_water_transport_skipped_without_winds():
    shape = (1, 1, 2, 2)
    data = {"PS": 1e5 + torch.zeros(shape), "STW_0": torch.zeros(shape)}
    vertical_coordinate = HybridSigmaPressureCoordinate(
        ak=torch.tensor([0.0, 0.0]), bk=torch.tensor([0.0, 1.0])
    )
    out = compute_derived_quantities(
        dict(data), vertical_coordinate=vertical_coordinate, timestep=TIMESTEP
    )
    assert "eastward_integrated_water_transport" not in out
    assert "northward_integrated_water_transport" not in out
    assert "total_water_path" in out
