import torch

from fme.core.ocean_surface_flux import (
    build_sea_surface_ocean_data,
    open_water_fraction,
    sst_emission,
)


def _land_ice_and_sst() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    land = torch.rand(4, 6)
    land[0] = 1.0  # all-land cells: no sea surface
    land[1] = 0.0
    ice = torch.rand(4, 6)
    ice[2] = 1.0
    sst = 270.0 + 10.0 * torch.rand(4, 6)
    return land, ice, sst


def test_open_water_fraction_forward_matches_the_previous_coupler_expression():
    land, ice, sst = _land_ice_and_sst()
    ocean_data = build_sea_surface_ocean_data(ice, "ocean_sea_ice_fraction", land)
    ssf = ocean_data.sea_surface_fraction
    previous = torch.clip(
        torch.where(ssf > 0, ocean_data.ocean_fraction / ssf, torch.zeros_like(ssf)),
        0,
        1,
    )
    previous = torch.where(sst > 275.0, torch.ones_like(previous), previous)
    result = open_water_fraction(ocean_data, sst, 275.0)
    assert torch.equal(result, previous)
    # no sea surface: zero unless the SST says ice-free, as before
    assert torch.all(result[0][sst[0] <= 275.0] == 0)
    torch.testing.assert_close(result[1], torch.where(sst[1] > 275.0, 1.0, 1 - ice[1]))


def test_open_water_fraction_gradient_is_finite_on_all_land_cells():
    land, ice, sst = _land_ice_and_sst()
    sst = torch.full_like(sst, 271.0)  # below the threshold everywhere
    ice.requires_grad_()
    ocean_data = build_sea_surface_ocean_data(ice, "ocean_sea_ice_fraction", land)
    (grad,) = torch.autograd.grad(
        open_water_fraction(ocean_data, sst, 275.0).sum(), ice
    )
    assert torch.all(torch.isfinite(grad))
    assert torch.all(grad[0] == 0)
    # the unguarded division this replaces gives NaN there
    ocean_data = build_sea_surface_ocean_data(ice, "ocean_sea_ice_fraction", land)
    ssf = ocean_data.sea_surface_fraction
    naive = torch.where(ssf > 0, ocean_data.ocean_fraction / ssf, 0.0)
    (naive_grad,) = torch.autograd.grad(naive.sum(), ice)
    assert torch.all(torch.isnan(naive_grad[0]))


def test_sst_emission_is_zero_with_zero_gradient_where_sst_is_nan():
    sst = torch.tensor([280.0, float("nan"), 300.0], requires_grad=True)
    emission = sst_emission(sst, -5.67e-8)
    torch.testing.assert_close(
        emission,
        torch.nan_to_num(-5.67e-8 * sst.detach() ** 4, nan=0.0),
    )
    (grad,) = torch.autograd.grad(emission.sum(), sst)
    assert torch.all(torch.isfinite(grad))
    assert grad[1] == 0
    torch.testing.assert_close(grad[[0, 2]], -4 * 5.67e-8 * sst.detach()[[0, 2]] ** 3)
