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


@pytest.mark.parametrize("big_skip", [True, False])
def test_zero_extra_slices_warm_start_reproduces_noise_conditioned_sfno(
    big_skip: bool,
):
    """Input channels appended to a warm-started NoiseConditionedSFNO (as with
    new forcings appended to ``in_names``) get zero weights everywhere they
    enter (encoder and big skip), so the new model gives the loaded model's
    output for the same noise, whatever the new channels hold."""
    from fme.ace.stepper.parameter_init import ParameterInitializationConfig
    from fme.core.dataset_info import DatasetInfo
    from fme.core.training_history import TrainingHistory

    img_shape = (16, 32)
    n_in, n_extra, n_out = 5, 2, 3
    builder = NoiseConditionedSFNOBuilder(
        embed_dim=16,
        num_layers=2,
        noise_embed_dim=8,
        noise_type="isotropic",
        filter_type="linear",
        affine_norms=True,
        big_skip=big_skip,
    )
    info = DatasetInfo(img_shape=img_shape)
    device = get_device()
    torch.manual_seed(0)
    small = builder.build(n_in, n_out, info).to(device)
    torch.manual_seed(1)
    large = builder.build(n_in + n_extra, n_out, info).to(device)
    initializer = ParameterInitializationConfig(
        weights_path="unused", zero_extra_slices=True
    ).build(
        load_weights_and_history=lambda _: ([small.state_dict()], TrainingHistory())
    )
    initializer.apply_weights([large])
    x = torch.randn(2, n_in + n_extra, *img_shape, device=device)
    x[:, n_in:] = 100.0 * torch.randn_like(x[:, n_in:])
    torch.manual_seed(2)
    out_small = small(x[:, :n_in])
    torch.manual_seed(2)
    out_large = large(x)
    torch.testing.assert_close(out_large, out_small)


@pytest.mark.parametrize("big_skip", [True, False])
def test_zero_extra_slices_warm_start_new_prognostic_channels_output_zero(
    big_skip: bool,
):
    """Prognostic variables appended to a warm-started NoiseConditionedSFNO (new
    names at the end of both ``in_names`` and ``out_names``) get zero weights
    everywhere they enter and zero output rows, so the new model gives the
    loaded model's output on the old channels and exactly zero on the new
    output channels (a zero normalized residual, i.e. persistence) for the same
    noise, whatever the new input channels hold."""
    from fme.ace.stepper.parameter_init import ParameterInitializationConfig
    from fme.core.dataset_info import DatasetInfo
    from fme.core.training_history import TrainingHistory

    img_shape = (16, 32)
    n_in, n_out, n_extra = 5, 3, 2
    builder = NoiseConditionedSFNOBuilder(
        embed_dim=16,
        num_layers=2,
        noise_embed_dim=8,
        noise_type="isotropic",
        filter_type="linear",
        affine_norms=True,
        big_skip=big_skip,
    )
    info = DatasetInfo(img_shape=img_shape)
    device = get_device()
    torch.manual_seed(0)
    small = builder.build(n_in, n_out, info).to(device)
    torch.manual_seed(1)
    large = builder.build(n_in + n_extra, n_out + n_extra, info).to(device)
    initializer = ParameterInitializationConfig(
        weights_path="unused", zero_extra_slices=True
    ).build(
        load_weights_and_history=lambda _: ([small.state_dict()], TrainingHistory())
    )
    initializer.apply_weights([large])
    x = torch.randn(2, n_in + n_extra, *img_shape, device=device)
    x[:, n_in:] = 100.0 * torch.randn_like(x[:, n_in:])
    torch.manual_seed(2)
    out_small = small(x[:, :n_in])
    torch.manual_seed(2)
    out_large = large(x)
    torch.testing.assert_close(out_large[:, :n_out], out_small)
    torch.testing.assert_close(
        out_large[:, n_out:], torch.zeros_like(out_large[:, n_out:])
    )
