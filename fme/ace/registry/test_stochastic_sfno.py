import unittest.mock

import pytest
import torch
from torch_harmonics import InverseRealSHT

from fme.ace.registry.stochastic_sfno import (
    NoiseConditionedSFNO,
    NoiseConditionedSFNOBuilder,
    isotropic_noise,
    set_noise_scale,
)
from fme.core.device import get_device
from fme.core.models.conditional_sfno.layers import Context


@pytest.mark.parametrize("nlat, nlon", [(8, 16), (64, 128)])
def test_isotropic_noise(nlat: int, nlon: int):
    torch.manual_seed(0)
    n_batch = 1000
    embed_dim = 4
    leading_shape = (n_batch, embed_dim)
    isht = InverseRealSHT(nlat, nlon, grid="legendre-gauss")
    lmax = isht.lmax
    mmax = isht.mmax
    noise = isotropic_noise(leading_shape, lmax, mmax, isht, device=get_device())
    assert noise.shape == (n_batch, embed_dim, nlat, nlon)
    assert noise.dtype == torch.float32
    torch.testing.assert_close(
        noise.mean(), torch.tensor(0.0, device=noise.device), atol=2e-3, rtol=0.0
    )
    torch.testing.assert_close(
        noise.std(), torch.tensor(1.0, device=noise.device), atol=5e-3, rtol=0.0
    )


def test_noise_conditioned_sfno_conditioning():
    mock_sfno = unittest.mock.MagicMock()
    img_shape = (32, 64)
    n_noise = 16
    n_pos = 8
    n_labels = 4
    label_embed_dim = 3
    model = NoiseConditionedSFNO(
        conditional_model=mock_sfno,
        img_shape=img_shape,
        embed_dim_noise=n_noise,
        embed_dim_pos=n_pos,
        n_labels=n_labels,
        label_embed_dim=label_embed_dim,
    )
    batch_size = 2
    x = torch.randn(batch_size, 3, img_shape[0], img_shape[1])
    labels = torch.randn(batch_size, n_labels)
    _ = model(x, labels=labels)
    mock_sfno.assert_called()
    args, _ = mock_sfno.call_args
    conditioned_x = args[0]
    assert conditioned_x.shape == (batch_size, 3, img_shape[0], img_shape[1])
    context = args[1]
    assert isinstance(context, Context)
    assert context.embedding_scalar is None
    assert context.embedding_pos is not None
    assert context.labels is not None
    assert context.noise is not None
    assert context.embedding_pos.shape == (
        batch_size,
        n_pos,
        img_shape[0],
        img_shape[1],
    )
    assert context.labels.shape == (batch_size, label_embed_dim)
    assert context.noise.shape == (batch_size, n_noise, img_shape[0], img_shape[1])


def test_noise_conditioned_sfno_onehot_labels():
    """When label_embed_dim=0, one-hot labels pass through directly."""
    mock_sfno = unittest.mock.MagicMock()
    img_shape = (32, 64)
    n_labels = 4
    model = NoiseConditionedSFNO(
        conditional_model=mock_sfno,
        img_shape=img_shape,
        embed_dim_noise=8,
        embed_dim_pos=4,
        n_labels=n_labels,
        label_embed_dim=0,
    )
    batch_size = 2
    x = torch.randn(batch_size, 3, img_shape[0], img_shape[1])
    labels = torch.randn(batch_size, n_labels)
    _ = model(x, labels=labels)
    args, _ = mock_sfno.call_args
    context = args[1]
    assert context.labels.shape == (batch_size, n_labels)


def _noise_seen_by_wrapped_module(noise_scale: float | None, seed: int) -> torch.Tensor:
    mock_sfno = unittest.mock.MagicMock()
    img_shape = (8, 16)
    kwargs = {} if noise_scale is None else {"noise_scale": noise_scale}
    model = NoiseConditionedSFNO(
        conditional_model=mock_sfno, img_shape=img_shape, embed_dim_noise=4, **kwargs
    )
    torch.manual_seed(seed)
    model(torch.randn(2, 3, *img_shape))
    args, _ = mock_sfno.call_args
    return args[1].noise


@pytest.mark.parametrize("noise_scale", [0.0, 1.5, 2.0])
def test_noise_scale_multiplies_noise(noise_scale: float):
    default = _noise_seen_by_wrapped_module(None, seed=0)
    unit = _noise_seen_by_wrapped_module(1.0, seed=0)
    scaled = _noise_seen_by_wrapped_module(noise_scale, seed=0)
    torch.testing.assert_close(unit, default, rtol=0, atol=0)
    torch.testing.assert_close(scaled, noise_scale * default, rtol=0, atol=0)


def test_set_noise_scale_updates_nested_models():
    img_shape = (8, 16)
    inner = NoiseConditionedSFNO(
        conditional_model=unittest.mock.MagicMock(), img_shape=img_shape
    )
    container = torch.nn.ModuleList([torch.nn.Sequential(inner), torch.nn.Linear(1, 1)])
    assert set_noise_scale(container, 1.5) == 1
    assert inner.noise_scale == 1.5
    assert set_noise_scale(torch.nn.Linear(1, 1), 1.5) == 0


def test_builder_rejects_negative_noise_scale():
    with pytest.raises(ValueError, match="noise_scale"):
        NoiseConditionedSFNOBuilder(noise_scale=-1.0)


def _noise_sequence(n_calls: int, seed: int, **kwargs) -> list[torch.Tensor]:
    mock_sfno = unittest.mock.MagicMock()
    img_shape = (16, 32)
    model = NoiseConditionedSFNO(
        conditional_model=mock_sfno, img_shape=img_shape, embed_dim_noise=8, **kwargs
    )
    torch.manual_seed(seed)
    out = []
    for _ in range(n_calls):
        model(torch.randn(4, 3, *img_shape))
        args, _ = mock_sfno.call_args
        out.append(args[1].noise.clone())
    return out


def test_noise_options_off_by_default_are_bit_identical():
    default = _noise_sequence(3, seed=0)
    off = _noise_sequence(3, seed=0, noise_ar1_rho=0.0, noise_smooth_sigma=0.0)
    for a, b in zip(default, off):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_noise_ar1_keeps_unit_variance_and_correlates_in_time():
    rho = 0.8
    seq = torch.stack(_noise_sequence(400, seed=1, noise_ar1_rho=rho))
    assert abs(seq.var().item() - 1.0) < 0.05
    lag1 = torch.corrcoef(torch.stack([seq[:-1].flatten(), seq[1:].flatten()]))[0, 1]
    assert abs(lag1.item() - rho) < 0.02
    white = torch.stack(_noise_sequence(50, seed=1))
    lag1w = torch.corrcoef(torch.stack([white[:-1].flatten(), white[1:].flatten()]))[
        0, 1
    ]
    assert abs(lag1w.item()) < 0.02


def test_noise_smoothing_keeps_unit_std_and_adds_spatial_correlation():
    (smooth,) = _noise_sequence(1, seed=2, noise_smooth_sigma=2.0)
    std = smooth.std(dim=(-2, -1))
    torch.testing.assert_close(std, torch.ones_like(std), rtol=1e-4, atol=1e-4)
    neighbour = torch.corrcoef(
        torch.stack([smooth[..., :-1].flatten(), smooth[..., 1:].flatten()])
    )[0, 1]
    assert neighbour.item() > 0.7


def test_set_noise_options_sets_and_resets_state():
    from fme.ace.registry.stochastic_sfno import set_noise_options

    inner = NoiseConditionedSFNO(
        conditional_model=unittest.mock.MagicMock(), img_shape=(8, 16)
    )
    inner._noise_state = torch.zeros(1)
    container = torch.nn.Sequential(inner)
    assert set_noise_options(container, noise_ar1_rho=0.5, noise_smooth_sigma=1.0) == 1
    assert inner.noise_ar1_rho == 0.5 and inner.noise_smooth_sigma == 1.0
    assert inner._noise_state is None
    with pytest.raises(ValueError):
        set_noise_options(container, noise_bogus=1.0)
