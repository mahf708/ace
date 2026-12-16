"""
Serial-vs-spatial check of ``StepLossConfig(global_mean_type="MSE")`` with
``EnsembleLoss`` (the global mean of the ensemble mean must be a true global
mean across the spatial ranks, with exact gradients).

Each test computes the loss once under ``Distributed.force_non_distributed()``
on the global field and once with the session's backend (``torchrun`` with
``FME_DISTRIBUTED_BACKEND=model``) on this rank's tile, and checks that every
rank's loss value equals the serial value and that the gradients (w.r.t. the
predictions, and w.r.t. the parameters of a tiny SFNO after the spatial
gradient sync of ``wrap_module``) match the serial gradients.
"""

import datetime

import numpy as np
import pytest
import torch

import fme
from fme.ace.registry.stochastic_sfno import NoiseConditionedSFNOBuilder
from fme.core.coordinates import LatLonCoordinates
from fme.core.dataset_info import DatasetInfo
from fme.core.distributed.distributed import Distributed
from fme.core.loss import GlobalMeanComponentLoss, StepLossConfig
from fme.core.normalizer import StandardNormalizer

IMG_SHAPE = (16, 32)
NAMES = ["a", "b", "c", "d"]  # 4 channels, so the distributed SHT runs at H=4
N_BATCH = 2
N_ENSEMBLE = 2
N_IN = 3
TIMESTEP = datetime.timedelta(hours=6)

LOSS_CASES = {
    "crps": {"crps_weight": 1.0, "energy_score_weight": 0.0},
    "combined": {"crps_weight": 0.9, "energy_score_weight": 0.1},
}
GLOBAL_MEAN_WEIGHT = 50.0  # large, so the global-mean term dominates the check


def _gaussian_coordinates() -> LatLonCoordinates:
    nlat, nlon = IMG_SHAPE
    x, _ = np.polynomial.legendre.leggauss(nlat)
    lat = torch.as_tensor(np.degrees(np.arcsin(x)), dtype=torch.float32)
    lon = torch.linspace(0.0, 360.0, nlon + 1)[:-1]
    device = fme.get_device()
    return LatLonCoordinates(lat=lat.to(device), lon=lon.to(device))


def _build_step_loss(kwargs: dict, coords: LatLonCoordinates):
    config = StepLossConfig(
        type="EnsembleLoss",
        kwargs=kwargs,
        global_mean_type="MSE",
        global_mean_weight=GLOBAL_MEAN_WEIGHT,
        weights={"b": 3.0},
    )
    normalizer = StandardNormalizer(
        means={n: torch.tensor(0.0) for n in NAMES},
        stds={n: torch.tensor(1.0) for n in NAMES},
    )
    return config.build(
        coords.get_gridded_operations(),
        out_names=NAMES,
        normalizer=normalizer,
        channel_dim=-3,
    )


def _local(data: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return Distributed.get_instance().scatter_spatial(data, IMG_SHAPE)


def _gather(t: torch.Tensor) -> torch.Tensor:
    return Distributed.get_instance().gather_spatial_tensor(t.detach(), IMG_SHAPE)


def _all_rank_values(value: torch.Tensor) -> list[float]:
    dist = Distributed.get_instance()
    buf = torch.zeros(dist.world_size, dtype=torch.float64, device=value.device)
    buf[dist.rank] = value.detach().to(torch.float64)
    if dist.world_size > 1:
        torch.distributed.all_reduce(buf)
    return buf.tolist()


def _max_rel_diff(serial: torch.Tensor, spatial: torch.Tensor) -> float:
    s = serial.detach().flatten().to(torch.float64)
    p = spatial.detach().flatten().to(torch.float64)
    return float((p - s).abs().max() / s.abs().max())


def _polar_heavy(shape, generator) -> torch.Tensor:
    """Random data whose amplitude grows towards the poles."""
    nlat = IMG_SHAPE[0]
    amp = 1.0 + 4.0 * torch.linspace(-1.0, 1.0, nlat).abs() ** 4
    return torch.randn(shape, generator=generator) * amp[:, None]


@pytest.mark.parallel
@pytest.mark.parametrize("case", list(LOSS_CASES))
def test_global_mean_mse_prediction_gradient(case: str):
    dist = Distributed.get_instance()
    device = fme.get_device()
    g = torch.Generator().manual_seed(0)
    gen = {
        n: _polar_heavy((N_BATCH, N_ENSEMBLE, *IMG_SHAPE), g).to(device) for n in NAMES
    }
    target = {n: _polar_heavy((N_BATCH, 1, *IMG_SHAPE), g).to(device) for n in NAMES}

    with Distributed.force_non_distributed():
        loss_fn = _build_step_loss(LOSS_CASES[case], _gaussian_coordinates())
        gen_s = {k: v.clone().requires_grad_() for k, v in gen.items()}
        out_s = loss_fn(gen_s, target, step=0)
        loss_s = out_s.total()
        gm_s = out_s.component_total(GlobalMeanComponentLoss)
        grad_s = torch.stack(torch.autograd.grad(loss_s, [gen_s[n] for n in NAMES]))

    loss_fn = _build_step_loss(LOSS_CASES[case], _gaussian_coordinates())
    gen_p = {k: v.clone().requires_grad_() for k, v in _local(gen).items()}
    out_p = loss_fn(gen_p, _local(target), step=0)
    loss_p = out_p.total()
    gm_p = out_p.component_total(GlobalMeanComponentLoss)
    grad_p = torch.autograd.grad(loss_p, [gen_p[n] for n in NAMES])
    grad_p = torch.stack([_gather(gr) for gr in grad_p])

    assert gm_s is not None and gm_p is not None
    rank_losses = _all_rank_values(loss_p)
    rank_gm = _all_rank_values(gm_p)
    grad_diff = _max_rel_diff(grad_s, grad_p)
    serial = float(loss_s.detach())
    if dist.is_root():
        print(case, serial, float(gm_s), rank_losses, rank_gm, grad_diff)
        # the global-mean term is a substantial part of the checked loss
        assert float(gm_s) > 0.1 * serial
        for value in rank_losses:
            assert value == pytest.approx(serial, rel=1e-5)
        for value in rank_gm:
            assert value == pytest.approx(float(gm_s), rel=1e-5)
        assert grad_diff < 1e-5


def _build_sfno(coords: LatLonCoordinates) -> torch.nn.Module:
    builder = NoiseConditionedSFNOBuilder(
        embed_dim=8,
        noise_embed_dim=4,
        noise_type="isotropic",
        filter_type="linear",
        use_mlp=True,
        num_layers=2,
        affine_norms=True,
    )
    dataset_info = DatasetInfo(horizontal_coordinates=coords, timestep=TIMESTEP)
    torch.manual_seed(0)
    module = builder.build(
        n_in_channels=N_IN, n_out_channels=len(NAMES), dataset_info=dataset_info
    ).to(fme.get_device())
    return Distributed.get_instance().wrap_module(module)


def _sfno_loss(module, loss_fn, x: torch.Tensor, target):
    torch.manual_seed(7)
    out = module(x.reshape(-1, *x.shape[-3:]))
    out = out.reshape(N_BATCH, N_ENSEMBLE, len(NAMES), *out.shape[-2:])
    gen = {n: out[:, :, i] for i, n in enumerate(NAMES)}
    return loss_fn(gen, target, step=0).total()


def _flat_grads(module: torch.nn.Module) -> torch.Tensor:
    return torch.cat(
        [
            (p.grad if p.grad is not None else torch.zeros_like(p)).flatten()
            for p in module.parameters()
        ]
    )


@pytest.mark.parallel
@pytest.mark.parametrize("case", list(LOSS_CASES))
def test_global_mean_mse_parameter_gradient(case: str):
    dist = Distributed.get_instance()
    device = fme.get_device()
    g = torch.Generator().manual_seed(1)
    x = torch.randn(N_BATCH, N_ENSEMBLE, N_IN, *IMG_SHAPE, generator=g).to(device)
    target = {n: _polar_heavy((N_BATCH, 1, *IMG_SHAPE), g).to(device) for n in NAMES}

    with Distributed.force_non_distributed():
        coords = _gaussian_coordinates()
        model_s = _build_sfno(coords)
        loss_s = _sfno_loss(
            model_s, _build_step_loss(LOSS_CASES[case], coords), x, target
        )
        loss_s.backward()
        grad_s = _flat_grads(model_s.module)

    coords = _gaussian_coordinates()
    model_p = _build_sfno(coords)
    with torch.no_grad():
        src = dict(model_s.module.named_parameters())
        for name, p in model_p.module.named_parameters():
            p.copy_(src[name])
    loss_p = _sfno_loss(
        model_p,
        _build_step_loss(LOSS_CASES[case], coords),
        _local({"x": x})["x"],
        _local(target),
    )
    loss_p.backward()
    grad_p = _flat_grads(model_p.module)

    rank_losses = _all_rank_values(loss_p)
    grad_diff = _max_rel_diff(grad_s, grad_p)
    cosine = float(
        torch.dot(grad_s.double(), grad_p.double())
        / (grad_s.double().norm() * grad_p.double().norm())
    )
    if dist.is_root():
        print(case, float(loss_s.detach()), rank_losses, grad_diff, cosine)
        for value in rank_losses:
            assert value == pytest.approx(float(loss_s.detach()), rel=1e-4)
        assert cosine == pytest.approx(1.0, abs=1e-5)
        assert grad_diff < 1e-3
