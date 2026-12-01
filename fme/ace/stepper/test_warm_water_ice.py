import pytest
import torch

from fme.ace.stepper.warm_water_ice import WarmWaterSeaIceConfig, freezing_excess
from fme.core.device import get_device

DEVICE = get_device()


def _state(n_sample=2, n_lat=8, n_lon=16, sst=285.0, ice=0.0):
    shape = (n_sample, 1, n_lat, n_lon)
    data = {
        "ocean_sea_ice_fraction": torch.full(shape, ice, device=DEVICE),
        "iceVolumeTotal": torch.zeros(shape, device=DEVICE),
        "sst": torch.full(shape, sst, device=DEVICE),
        "salinityCoarsened_0": torch.full(shape, 35.0, device=DEVICE),
        "other": torch.randn(shape, device=DEVICE),
    }
    return data


def test_freezing_excess():
    excess = freezing_excess(
        torch.tensor([271.26, 280.0]), torch.tensor([35.0, 0.0]), 0.054
    )
    torch.testing.assert_close(excess, torch.tensor([0.0, 6.85]), atol=1e-4, rtol=0)


def test_penalty_counts_only_ice_in_warm_water():
    config = WarmWaterSeaIceConfig(margin=4.0, ramp=2.0, penalty_weight=1.0)
    # S = 35 psu, T_f = 271.26 K; excess 0 (cold), 5 (half weight), 10 (full)
    sst = torch.tensor([271.26, 276.26, 281.26, float("nan")], device=DEVICE)
    ice = torch.tensor([0.8, 0.4, 0.2, 0.5], device=DEVICE, requires_grad=True)
    gen = {
        "ocean_sea_ice_fraction": ice,
        "sst": sst,
        "salinityCoarsened_0": torch.full((4,), 35.0, device=DEVICE),
    }
    penalty = config.penalty(gen)
    # (0 * 0.8 + 0.5 * 0.4 + 1.0 * 0.2) / 3 finite cells
    torch.testing.assert_close(
        penalty, torch.tensor(0.4 / 3, device=DEVICE), atol=1e-5, rtol=0
    )
    penalty.backward()
    assert ice.grad is not None
    torch.testing.assert_close(
        ice.grad, torch.tensor([0.0, 0.5 / 3, 1.0 / 3, 0.0], device=DEVICE)
    )


def test_penalty_has_no_gradient_through_sst_or_where_ice_free():
    config = WarmWaterSeaIceConfig(penalty_weight=1.0)
    sst = torch.tensor([290.0, 290.0], device=DEVICE, requires_grad=True)
    ice = torch.tensor([0.0, 0.3], device=DEVICE, requires_grad=True)
    gen = {
        "ocean_sea_ice_fraction": ice,
        "sst": sst,
        "salinityCoarsened_0": torch.full((2,), 35.0, device=DEVICE),
    }
    config.penalty(gen).backward()
    assert sst.grad is None
    assert ice.grad is not None
    assert ice.grad[0] == 0.0 and ice.grad[1] > 0.0


def test_perturb_adds_ice_only_in_eligible_cells_and_keeps_other_fields():
    config = WarmWaterSeaIceConfig(
        perturb_probability=1.0,
        perturb_block_fraction=1.0,
        perturb_block=2,
        perturb_min_excess=6.0,
    )
    data = _state()
    # cold column (excess < 6) and an icy column must stay unchanged
    data["sst"][:, :, :, 0] = 275.0
    data["ocean_sea_ice_fraction"][:, :, :, 1] = 0.5
    data["sst"][:, :, 0, 2] = float("nan")
    data["ocean_sea_ice_fraction"][:, :, 0, 2] = float("nan")
    out = config.perturb(data)
    ice = out["ocean_sea_ice_fraction"]
    torch.testing.assert_close(ice[..., 0], data["ocean_sea_ice_fraction"][..., 0])
    torch.testing.assert_close(ice[..., 1], data["ocean_sea_ice_fraction"][..., 1])
    assert torch.isnan(ice[:, :, 0, 2]).all()
    warm = ice[:, :, 1:, 2:]
    assert (warm >= 0).all() and (warm <= config.perturb_ice_max).all()
    assert (warm > 0).float().mean() > 0.9
    vol = out["iceVolumeTotal"][:, :, 1:, 2:]
    assert (vol >= warm * config.perturb_thickness_min - 1e-6).all()
    assert (vol <= warm * config.perturb_thickness_max + 1e-6).all()
    assert out["other"] is data["other"]
    assert out["sst"] is data["sst"]


def test_perturb_respects_max_excess_and_latitude():
    config = WarmWaterSeaIceConfig(
        perturb_probability=1.0,
        perturb_block_fraction=1.0,
        perturb_block=2,
        perturb_min_excess=8.0,
        perturb_max_excess=25.0,
        perturb_min_abs_lat=35.0,
    )
    data = _state(n_lat=8, n_lon=16, sst=290.0)  # excess 18.7 K
    data["sst"][:, :, :, :4] = 300.0  # excess 28.7 K: above the maximum
    lat = torch.linspace(-70.0, 70.0, 8)
    out = config.perturb(data, lat=lat)["ocean_sea_ice_fraction"]
    assert (out[..., :4] == 0).all()
    tropical = lat.abs() < 35.0
    assert (out[:, :, tropical, :] == 0).all()
    assert (out[:, :, ~tropical, 4:] > 0).float().mean() > 0.9
    with pytest.raises(ValueError, match="latitudes"):
        config.perturb(data)


def test_perturb_probability_zero_and_coverage_small():
    data = _state(n_sample=32, n_lat=64, n_lon=128)
    none = WarmWaterSeaIceConfig(perturb_probability=0.0).perturb(data)
    torch.testing.assert_close(
        none["ocean_sea_ice_fraction"], data["ocean_sea_ice_fraction"]
    )
    gen = torch.Generator(device=DEVICE).manual_seed(0)
    some = WarmWaterSeaIceConfig(
        perturb_probability=0.5, perturb_block_fraction=0.1, perturb_block=4
    ).perturb(data, generator=gen)
    icy = some["ocean_sea_ice_fraction"] > 0
    per_sample = icy.flatten(1).float().mean(1)
    frac_samples = (per_sample > 0).float().mean().item()
    assert 0.2 < frac_samples < 0.8
    covered = per_sample[per_sample > 0].mean().item()
    assert 0.003 < covered < 0.05


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ramp": 0.0},
        {"penalty_weight": -1.0},
        {"perturb_probability": 1.5},
        {"perturb_ice_min": 0.9, "perturb_ice_max": 0.5},
        {"perturb_block": 0},
        {"margin": float("nan")},
        {"perturb_min_excess": 8.0, "perturb_max_excess": 8.0},
        {"perturb_min_abs_lat": 90.0},
    ],
)
def test_config_rejects_invalid(kwargs):
    with pytest.raises(ValueError):
        WarmWaterSeaIceConfig(**kwargs)
