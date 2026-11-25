import types

import pytest
import torch

from fme.coupled.stepper import CoupledStepper, OceanForcingPerturbationConfig


def _stepper_like(perturbations):
    """A CoupledStepper without components: only the perturbation methods are used."""
    s = CoupledStepper.__new__(CoupledStepper)
    s._ocean_forcing_perturbations = {}
    s._ocean_forcing_perturbation_state = {}
    s._dataset_info = types.SimpleNamespace()  # no coordinates: cos(lat) fallback
    s.set_ocean_forcing_perturbations(perturbations)
    return s


def test_no_perturbation_returns_input_unchanged():
    s = _stepper_like({})
    gen = {"LHFLX": torch.ones(2, 3, 8, 16)}
    assert s._perturb_for_ocean(gen) is gen


def test_perturbation_std_mean_and_time_constancy():
    torch.manual_seed(0)
    p = OceanForcingPerturbationConfig(std=10.0, smooth_sigma=1.0)
    s = _stepper_like({"LHFLX": p})
    gen = {"LHFLX": torch.zeros(4, 20, 32, 64), "TAUX": torch.zeros(4, 20, 32, 64)}
    out = s._perturb_for_ocean(gen)
    d = out["LHFLX"]
    torch.testing.assert_close(d[:, 0], d[:, 7])  # same delta at every inner step
    assert torch.equal(out["TAUX"], gen["TAUX"])  # other fields untouched
    assert 7.0 < d[:, 0].std().item() < 13.0
    lat = torch.linspace(-90 + 90 / 32, 90 - 90 / 32, 32)
    wt = torch.cos(torch.deg2rad(lat)).view(1, 32, 1)
    gm = (d[:, 0] * wt).sum((-2, -1)) / (wt.sum() * 64)
    assert gm.abs().max().item() < 1e-4


def test_perturbation_ar1_correlation():
    torch.manual_seed(1)
    rho = 0.8
    s = _stepper_like({"LHFLX": OceanForcingPerturbationConfig(std=1.0, ar1_rho=rho)})
    gen = {"LHFLX": torch.zeros(2, 1, 16, 32)}
    seq = torch.stack([s._perturb_for_ocean(gen)["LHFLX"] for _ in range(300)])
    a, b = seq[:-1].flatten(), seq[1:].flatten()
    assert abs(torch.corrcoef(torch.stack([a, b]))[0, 1].item() - rho) < 0.03


def test_invalid_config():
    with pytest.raises(ValueError):
        OceanForcingPerturbationConfig(std=1.0, ar1_rho=1.0)


def test_ocean_weighted_mean_is_zero_and_land_ignored():
    torch.manual_seed(2)
    s = _stepper_like(
        {"LHFLX": OceanForcingPerturbationConfig(std=10.0, smooth_sigma=2.0)}
    )
    frac = torch.ones(3, 2, 32, 64)
    frac[..., :, :20] = 0.0  # "land" strip
    gen = {"LHFLX": torch.zeros(3, 5, 32, 64)}
    d = s._perturb_for_ocean(gen, {"sea_surface_fraction": frac})["LHFLX"][:, 0]
    lat = torch.linspace(-90 + 90 / 32, 90 - 90 / 32, 32)
    wt = torch.cos(torch.deg2rad(lat)).view(1, 32, 1) * frac[:, 0]
    ocean_mean = (d * wt).sum((-2, -1)) / wt.sum((-2, -1))
    assert ocean_mean.abs().max().item() < 1e-4


def test_seeded_perturbation_is_reproducible_and_independent_of_global_rng():
    cfg = OceanForcingPerturbationConfig(std=1.0, ar1_rho=0.5, seed=123)
    gen = {"LHFLX": torch.zeros(2, 1, 16, 32)}
    outs = []
    for global_seed in (0, 1):
        torch.manual_seed(global_seed)
        s = _stepper_like({"LHFLX": cfg})
        outs.append(torch.stack([s._perturb_for_ocean(gen)["LHFLX"] for _ in range(3)]))
    torch.testing.assert_close(outs[0], outs[1], rtol=0, atol=0)
