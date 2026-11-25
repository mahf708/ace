
import pytest
import torch

from fme.coupled.stepper import CoupledStepper, OceanForcingPerturbationConfig


def _stepper_like(perturbations):
    """A CoupledStepper without components: only the perturbation methods are used."""
    s = CoupledStepper.__new__(CoupledStepper)
    s._ocean_forcing_perturbations = {}
    s._ocean_forcing_perturbation_state = {}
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
