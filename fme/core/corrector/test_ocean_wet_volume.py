import pytest
import torch
import xarray as xr

from fme import get_device
from fme.core.coordinates import DepthCoordinate
from fme.core.corrector.ocean import (
    OceanCorrectorConfig,
    OceanHeatContentBudgetConfig,
    OceanHeatContentMethod,
)
from fme.core.corrector.ocean_wet_volume import load_wet_thickness
from fme.core.corrector.test_ocean import (
    _OHC_CP,
    _OHC_RHO,
    _OHC_TIMESTEP,
    _apply,
    _expected_flux,
    _global_mean_heat,
    _make_ohc_case,
)
from fme.core.distributed import Distributed
from fme.core.gridded_ops import LatLonOperations
from fme.core.spatial_mask_provider import SpatialMaskProvider


def _write_thickness(path, thickness: torch.Tensor, n_levels: int | None = None):
    """Write ``wet_thickness_<k>`` (lat, lon) for the first ``n_levels`` layers."""
    n = thickness.shape[-1] if n_levels is None else n_levels
    ds = xr.Dataset(
        {
            f"wet_thickness_{k}": (("lat", "lon"), thickness[..., k].cpu().numpy())
            for k in range(n)
        }
    )
    ds.to_netcdf(path)
    return str(path)


def _fractional_thickness(case, seed: int = 1) -> torch.Tensor:
    """Full-cell thickness times a random wet fraction per cell and layer, as
    in partly-land cells and cells averaging native columns of several depths:
    no deptho can represent it."""
    generator = torch.Generator().manual_seed(seed)
    full = DepthCoordinate(case.depth.idepth, case.mask).dz
    fraction = 0.2 + 0.8 * torch.rand(full.shape, generator=generator, dtype=full.dtype)
    return full * fraction


def _config(
    method: OceanHeatContentMethod,
    wet_volume="file",
    path: str | None = None,
    profile=None,
    e_folding_depth=None,
) -> OceanCorrectorConfig:
    return OceanCorrectorConfig(
        ocean_heat_content_correction=OceanHeatContentBudgetConfig(
            method=method,
            constant_unaccounted_heating=-1.62,
            density=_OHC_RHO,
            specific_heat=_OHC_CP,
            wet_volume=wet_volume,
            profile=profile,
            e_folding_depth=e_folding_depth,
            wet_thickness_path=path,
        )
    )


_METHODS = [
    pytest.param("additive_profile", "exponential", 150.0, id="additive_exp150"),
    pytest.param("additive_profile", "uniform", None, id="additive_uniform"),
    pytest.param("scaled_temperature", None, None, id="scaled"),
]


@pytest.mark.parametrize("method, profile, e_folding_depth", _METHODS)
@pytest.mark.parametrize("net_flux, gen_offset", [(40.0, -0.3), (-40.0, 0.3)])
def test_file_wet_volume_closes_heat_budget_on_the_prescribed_volume(
    tmp_path, method, profile, e_folding_depth, net_flux, gen_offset
):
    case = _make_ohc_case(net_flux, gen_offset)
    dz = _fractional_thickness(case)
    path = _write_thickness(tmp_path / "wet.nc", dz)
    corrected = _apply(_config(method, "file", path, profile, e_folding_depth), case)
    dt = _OHC_TIMESTEP.total_seconds()
    target = _global_mean_heat(case, case.input_data, dz, per_ocean_area=False) + dt * (
        _expected_flux(case, net_flux) - 1.62
    )
    corrected_heat = _global_mean_heat(
        case, {**case.gen_data, **corrected}, dz, per_ocean_area=False
    )
    torch.testing.assert_close(corrected_heat, target, rtol=1e-13, atol=0.0)
    # and it does not close on the full-cell volume the data alone implies
    full = DepthCoordinate(case.depth.idepth, case.mask).dz
    full_heat = _global_mean_heat(
        case, {**case.gen_data, **corrected}, full, per_ocean_area=False
    )
    full_target = _global_mean_heat(
        case, case.input_data, full, per_ocean_area=False
    ) + dt * (_expected_flux(case, net_flux) - 1.62)
    assert not torch.allclose(full_heat, full_target, rtol=1e-6, atol=0.0)


@pytest.mark.parametrize("method, profile, e_folding_depth", _METHODS)
def test_file_wet_volume_equal_to_the_coordinate_reproduces_it(
    tmp_path, method, profile, e_folding_depth
):
    """A file holding the coordinate's own thickness times the sea surface
    fraction gives the same correction as wet_volume 'coordinate': the file
    is a wet volume per unit total cell area, while the coordinate's
    thickness is per unit ocean area and is weighted by the fraction."""
    case = _make_ohc_case(net_flux=25.0, gen_offset=-0.2)
    sea_surface_fraction = case.forcing_data["sea_surface_fraction"][0, ..., None]
    path = _write_thickness(tmp_path / "wet.nc", case.depth.dz * sea_surface_fraction)
    from_file = _apply(_config(method, "file", path, profile, e_folding_depth), case)
    coordinate = _apply(
        _config(method, "coordinate", None, profile, e_folding_depth), case
    )
    assert from_file.keys() == coordinate.keys()
    for name in coordinate:
        torch.testing.assert_close(from_file[name], coordinate[name], equal_nan=True)


def test_file_wet_volume_profile_spans_the_full_layer(tmp_path):
    """The thickness is a volume per unit cell area, not a depth extent: a
    half-wet layer still receives the exponential averaged over the whole
    layer, so the increments match those of full cells, scaled by the ratio
    of the two heat capacities."""
    case = _make_ohc_case(net_flux=50.0)
    full = DepthCoordinate(case.depth.idepth, case.mask).dz
    half = _write_thickness(tmp_path / "half.nc", 0.5 * full)
    whole = _write_thickness(tmp_path / "whole.nc", full)
    from_half = _apply(
        _config("additive_profile", "file", half, "exponential", 150.0), case
    )
    from_whole = _apply(
        _config("additive_profile", "file", whole, "exponential", 150.0), case
    )
    dt = _OHC_TIMESTEP.total_seconds()

    def residual(dz):
        return (
            _global_mean_heat(case, case.input_data, dz, per_ocean_area=False)
            + dt * (_expected_flux(case, 50.0) - 1.62)
            - _global_mean_heat(case, case.gen_data, dz, per_ocean_area=False)
        )

    # delta = R * w / sum(C w); halving the volume halves R and sum(C w)
    ratio = (residual(0.5 * full) / residual(full)) / 0.5
    for k in range(case.mask.shape[-1]):
        name = f"thetao_{k}"
        torch.testing.assert_close(
            from_half[name] - case.gen_data[name],
            ratio * (from_whole[name] - case.gen_data[name]),
            equal_nan=True,
        )


def test_load_wet_thickness_zeroes_dry_layers(tmp_path):
    case = _make_ohc_case(net_flux=0.0)
    thickness = torch.full(case.mask.shape, 7.0, dtype=torch.float64)
    path = _write_thickness(tmp_path / "wet.nc", thickness)
    loaded = load_wet_thickness(path, case.mask)
    torch.testing.assert_close(loaded, 7.0 * case.mask)


@pytest.mark.parametrize(
    "n_levels, value, match",
    [
        pytest.param(-1, 1.0, "missing", id="missing_level"),
        pytest.param(+1, 1.0, "more than", id="extra_level"),
        pytest.param(0, -1.0, "nonnegative", id="negative"),
        pytest.param(0, float("nan"), "finite", id="nan"),
    ],
)
def test_load_wet_thickness_rejects_bad_files(tmp_path, n_levels, value, match):
    case = _make_ohc_case(net_flux=0.0)
    nz = case.mask.shape[-1]
    thickness = torch.full((*case.mask.shape[:-1], nz + 1), 5.0, dtype=torch.float64)
    thickness[0, 1, 0] = value
    path = _write_thickness(tmp_path / "wet.nc", thickness, nz + n_levels)
    with pytest.raises(ValueError, match=match):
        load_wet_thickness(path, case.mask)


@pytest.mark.parametrize("overshoot, raises", [(1.0 + 1e-9, False), (1.05, True)])
def test_load_wet_thickness_rejects_more_than_a_full_layer(tmp_path, overshoot, raises):
    case = _make_ohc_case(net_flux=0.0)
    spacing = case.depth.idepth.diff()
    thickness = (spacing * case.mask).to(torch.float64)
    thickness[0, 1, 2] = overshoot * spacing[2]  # a wet fraction above 1
    path = _write_thickness(tmp_path / "wet.nc", thickness)
    if raises:
        with pytest.raises(ValueError, match="interface spacing"):
            load_wet_thickness(path, case.mask, layer_spacing=spacing)
    else:  # round-off is tolerated
        load_wet_thickness(path, case.mask, layer_spacing=spacing)
    # without the spacing nothing is checked, as before
    load_wet_thickness(path, case.mask)


def test_file_wet_volume_rejects_more_than_a_full_layer(tmp_path):
    case = _make_ohc_case(net_flux=40.0)
    thickness = DepthCoordinate(case.depth.idepth, case.mask).dz.clone()
    thickness[..., 0] *= 1.1
    path = _write_thickness(tmp_path / "wet.nc", thickness)
    with pytest.raises(ValueError, match="interface spacing"):
        _apply(_config("scaled_temperature", path=path), case)


def test_load_wet_thickness_rejects_mismatched_grid(tmp_path):
    case = _make_ohc_case(net_flux=0.0)
    nlat, nlon, nz = case.mask.shape
    path = _write_thickness(
        tmp_path / "wet.nc", torch.ones(nlat + 1, nlon + 1, nz, dtype=torch.float64)
    )
    with pytest.raises(ValueError, match="does not match"):
        load_wet_thickness(path, case.mask)


@pytest.mark.parametrize(
    "wet_volume, path",
    [
        pytest.param("file", None, id="file_without_path"),
        pytest.param("coordinate", "wet.nc", id="path_without_file"),
        pytest.param("full_cells", "wet.nc", id="path_with_full_cells"),
    ],
)
def test_wet_thickness_path_validation(wet_volume, path):
    with pytest.raises(ValueError, match="wet_thickness_path"):
        OceanHeatContentBudgetConfig(
            method="scaled_temperature", wet_volume=wet_volume, wet_thickness_path=path
        )


def test_config_without_wet_thickness_path_loads_with_default():
    config = OceanCorrectorConfig.from_state(
        {
            "ocean_heat_content_correction": {
                "method": "additive_profile",
                "wet_volume": "full_cells",
                "profile": "exponential",
                "e_folding_depth": 300.0,
            }
        }
    )
    ohc = config.ocean_heat_content_correction
    assert ohc is not None
    assert ohc.wet_thickness_path is None


@pytest.mark.parallel
def test_file_wet_volume_matches_global_computation_under_spatial_parallelism(
    tmp_path,
):
    """Every rank reads the global file and keeps its own chunk; the
    increments equal those computed from the global arrays."""
    dist = Distributed.get_instance()
    nlat, nlon = 8, 12
    case = _make_ohc_case(net_flux=35.0, gen_offset=-0.2, nlat=nlat, nlon=nlon)
    dz = _fractional_thickness(case)
    path = _write_thickness(tmp_path / "wet.nc", dz)  # the global file, per rank
    config = _config("additive_profile", "file", path, "exponential", 150.0)
    # global reference, no distributed reductions
    dt = _OHC_TIMESTEP.total_seconds()
    residual = (
        _global_mean_heat(case, case.input_data, dz, per_ocean_area=False)
        + dt * (_expected_flux(case, 35.0) - 1.62)
        - _global_mean_heat(case, case.gen_data, dz, per_ocean_area=False)
    )
    idepth = case.depth.idepth
    w = (
        150.0
        * (torch.exp(-idepth[:-1] / 150.0) - torch.exp(-idepth[1:] / 150.0))
        / idepth.diff()
    ) * case.mask  # over the full layer: the file holds volumes, not extents
    # the file's volume is per unit total cell area: no sea surface fraction
    weights = case.area * case.mask[..., 0]
    capacity = ((w * dz).sum(-1) * _OHC_RHO * _OHC_CP * weights).sum() / weights.sum()
    expected_delta = residual[0] / capacity * w  # (lat, lon, nz)
    # local tile
    h, ww = dist.get_local_slices((nlat, nlon))
    local_mask = case.mask[h, ww]
    masks = {f"mask_{k}": local_mask[..., k] for k in range(local_mask.shape[-1])}
    masks["mask_2d"] = local_mask[..., 0]
    device = get_device()
    ops = LatLonOperations(case.area.clone(), SpatialMaskProvider(masks))
    depth = DepthCoordinate(case.depth.idepth, local_mask).to(device)

    def local(data):
        return {k: v[..., h, ww].to(device) for k, v in data.items()}

    corrector = config._build(ops, depth, _OHC_TIMESTEP)
    gen_local = local(case.gen_data)
    corrected = corrector(
        local(case.input_data), gen_local, local(case.forcing_data), None
    ).corrected
    for k in range(case.mask.shape[-1]):
        torch.testing.assert_close(
            (corrected[f"thetao_{k}"] - gen_local[f"thetao_{k}"]).cpu()[0],
            torch.where(local_mask[..., k] > 0, expected_delta[h, ww, k], torch.nan),
            equal_nan=True,
        )
