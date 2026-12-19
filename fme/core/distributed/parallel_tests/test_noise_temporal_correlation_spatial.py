"""
Serial-vs-spatial check of AR(1)-correlated isotropic noise
(``NoiseConditionedModel.noise_temporal_correlation``).

A small isotropic-noise SFNO is rolled out for several steps (its output fed
back as the next input) once under ``Distributed.force_non_distributed()`` on
the global field and once with the session's backend (``torchrun`` with
``FME_DISTRIBUTED_BACKEND=model``) on this rank's tile, from the same global
RNG state. The isotropic noise is drawn for the global spectrum on every rank,
so each rank's AR(1) state is its tile of the serial state: the gathered noise
and outputs must match the serial ones at every step.
"""

import pytest
import torch

import fme
from fme.ace.registry.stochastic_sfno import (
    NoiseConditionedModel,
    NoiseConditionedSFNOBuilder,
)
from fme.core.dataset_info import DatasetInfo
from fme.core.distributed.distributed import Distributed

IMG_SHAPE = (16, 32)
N_SAMPLES = 3  # e.g. batch x ensemble members
N_IN = 2
N_STEPS = 5


def _build() -> torch.nn.Module:
    builder = NoiseConditionedSFNOBuilder(
        embed_dim=8,
        noise_embed_dim=4,
        noise_type="isotropic",
        num_layers=2,
        affine_norms=True,
    )
    torch.manual_seed(0)
    module = builder.build(N_IN, N_IN, DatasetInfo(img_shape=IMG_SHAPE)).to(
        fme.get_device()
    )
    with torch.no_grad():  # make the (zero-initialized) noise conditioning active
        for name, param in module.named_parameters():
            if "W_scale_2d" in name or "W_bias_2d" in name:
                param.fill_(0.1)
    return module


def _noise_module(module: torch.nn.Module) -> NoiseConditionedModel:
    assert isinstance(module, NoiseConditionedModel)
    return module


def _rollout(module, x: torch.Tensor, rho: float, gather: bool):
    dist = Distributed.get_instance()
    model = _noise_module(module)
    model.noise_temporal_correlation = rho
    model.eval()
    torch.manual_seed(7)
    outputs, noises = [], []
    with torch.no_grad():
        for _ in range(N_STEPS):
            x = module(x)
            noise = model._previous_noise
            if gather:
                x_out = dist.gather_spatial_tensor(x, IMG_SHAPE)
                noise = dist.gather_spatial_tensor(noise, IMG_SHAPE)
            else:
                x_out = x
            outputs.append(x_out.cpu())
            noises.append(noise.cpu())
    return torch.stack(outputs), torch.stack(noises)


@pytest.mark.parallel
@pytest.mark.parametrize("rho", [0.5, 0.975])
def test_correlated_noise_spatial_matches_serial(rho: float):
    dist = Distributed.get_instance()
    g = torch.Generator().manual_seed(1)
    x = torch.randn(N_SAMPLES, N_IN, *IMG_SHAPE, generator=g).to(fme.get_device())

    with Distributed.force_non_distributed():
        serial = _build()
        out_s, noise_s = _rollout(serial, x, rho, gather=False)

    parallel = _build()
    parallel.load_state_dict(serial.state_dict())
    x_local = x[(..., *dist.get_local_slices(IMG_SHAPE))]
    out_p, noise_p = _rollout(parallel, x_local, rho, gather=True)

    # the AR(1) noise is the serial AR(1) noise, step by step
    torch.testing.assert_close(noise_p, noise_s, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(out_p, out_s, rtol=1e-4, atol=1e-4)
    # and it is correlated in time, with independent samples
    lag1 = torch.corrcoef(torch.stack([noise_s[:-1].flatten(), noise_s[1:].flatten()]))
    assert float(lag1[0, 1]) > rho - 0.2
    assert not torch.allclose(noise_s[:, 0], noise_s[:, 1])
