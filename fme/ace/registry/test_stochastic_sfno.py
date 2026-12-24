import unittest.mock

import pytest
import torch
from torch_harmonics import InverseRealSHT, RealSHT

from fme.ace.registry.stochastic_sfno import (
    NoiseConditionedModel,
    NoiseConditionedSFNO,
    NoiseConditionedSFNOBuilder,
    isotropic_noise,
    set_noise_group_size,
    set_noise_scale,
    set_noise_temporal_correlation,
)
from fme.core.dataset_info import DatasetInfo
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


def _group_noise(group_size: int | None, isotropic: bool, batch: int = 6):
    mock_sfno = unittest.mock.MagicMock()
    img_shape = (8, 16)
    kwargs = {}
    if isotropic:
        isht = InverseRealSHT(*img_shape, grid="legendre-gauss")
        kwargs = dict(inverse_sht=isht, lmax=isht.lmax, mmax=isht.mmax)
    model = NoiseConditionedSFNO(
        conditional_model=mock_sfno, img_shape=img_shape, embed_dim_noise=4, **kwargs
    )
    if group_size is not None:
        set_noise_group_size(model, group_size)
    torch.manual_seed(0)
    model(torch.randn(batch, 3, *img_shape))
    args, _ = mock_sfno.call_args
    return args[1].noise


@pytest.mark.parametrize("isotropic", [False, True])
def test_noise_group_size_shares_noise_within_groups(isotropic: bool):
    default = _group_noise(None, isotropic)
    torch.testing.assert_close(_group_noise(1, isotropic), default, rtol=0, atol=0)
    noise = _group_noise(2, isotropic)
    assert noise.shape == default.shape
    for i in range(0, 6, 2):  # interleaved layout: (s0, s0, s1, s1, s2, s2)
        torch.testing.assert_close(noise[i], noise[i + 1], rtol=0, atol=0)
    assert not torch.equal(noise[0], noise[2])
    assert not torch.equal(noise[2], noise[4])


def test_noise_group_size_requires_divisible_batch():
    with pytest.raises(ValueError, match="noise_group_size"):
        _group_noise(4, isotropic=False, batch=6)


@pytest.mark.parametrize("fraction", [1.0, 0.5])
def test_noise_conditioned_sfno_hard_thresholding_fraction(fraction: float):
    """The fraction truncates the spectral filters' modes, not the grid."""
    img_shape = (16, 32)
    builder = NoiseConditionedSFNOBuilder(
        embed_dim=8,
        noise_embed_dim=4,
        num_layers=1,
        noise_type="isotropic",
        hard_thresholding_fraction=fraction,
    )
    model = builder.build(3, 2, DatasetInfo(img_shape=img_shape))
    assert model.conditional_model.trans.lmax == int(img_shape[0] * fraction)
    out = model(torch.randn(2, 3, *img_shape))
    assert out.shape == (2, 2, *img_shape)


def test_noise_conditioned_sfno_hard_thresholding_fraction_validated():
    with pytest.raises(ValueError, match="hard_thresholding_fraction"):
        NoiseConditionedSFNOBuilder(hard_thresholding_fraction=0.0)


def test_noise_conditioned_sfno_tf32_channel_mixing_matches_fp32():
    img_shape = (16, 32)
    models = []
    for tf32 in (False, True):
        builder = NoiseConditionedSFNOBuilder(
            embed_dim=8, noise_embed_dim=4, num_layers=2, tf32_channel_mixing=tf32
        )
        models.append(builder.build(3, 2, DatasetInfo(img_shape=img_shape)))
    models[1].load_state_dict(models[0].state_dict())
    x = torch.randn(2, 3, *img_shape)
    outputs = []
    for model in models:
        torch.manual_seed(0)  # same noise draw
        outputs.append(model(x))
    torch.testing.assert_close(outputs[1], outputs[0])


def test_noise_conditioned_sfno_tf32_channel_mixing_requires_linear_filter():
    with pytest.raises(ValueError, match="tf32_channel_mixing"):
        NoiseConditionedSFNOBuilder(
            filter_type="makani-linear", tf32_channel_mixing=True
        )


def test_noise_conditioned_sfno_uncheckpointed_filter_blocks():
    builder = NoiseConditionedSFNOBuilder(
        embed_dim=8,
        noise_embed_dim=4,
        num_layers=2,
        checkpointing=3,
        uncheckpointed_filter_blocks=1,
    )
    model = builder.build(3, 2, DatasetInfo(img_shape=(16, 32)))
    assert model.conditional_model._uncheckpointed_filter_blocks == 1
    model(torch.randn(2, 3, 16, 32)).sum().backward()
    with pytest.raises(ValueError, match="uncheckpointed_filter_blocks"):
        NoiseConditionedSFNOBuilder(num_layers=2, uncheckpointed_filter_blocks=1)


def _noise_sequence(
    n_steps: int,
    rho: float | None,
    seed: int = 0,
    noise_type: str = "gaussian",
    n_batch: int = 2,
    img_shape: tuple[int, int] = (8, 16),
    noise_scale: float = 1.0,
) -> torch.Tensor:
    """The noise the wrapped module sees on each of n_steps successive calls,
    stacked on a leading time axis."""
    mock_sfno = unittest.mock.MagicMock()
    if noise_type == "isotropic":
        isht = InverseRealSHT(*img_shape, grid="legendre-gauss")
        iso = {"inverse_sht": isht, "lmax": isht.lmax, "mmax": isht.mmax}
    else:
        iso = {}
    kwargs = {} if rho is None else {"noise_temporal_correlation": rho}
    model = NoiseConditionedSFNO(
        conditional_model=mock_sfno,
        img_shape=img_shape,
        embed_dim_noise=4,
        noise_scale=noise_scale,
        **iso,
        **kwargs,
    )
    torch.manual_seed(seed)
    noises = []
    for _ in range(n_steps):
        model(torch.zeros(n_batch, 3, *img_shape))
        noises.append(mock_sfno.call_args[0][1].noise.clone())
    return torch.stack(noises)


@pytest.mark.parametrize("noise_type", ["gaussian", "isotropic"])
def test_zero_noise_temporal_correlation_is_bit_identical(noise_type: str):
    default = _noise_sequence(4, None, noise_type=noise_type)
    zero = _noise_sequence(4, 0.0, noise_type=noise_type)
    torch.testing.assert_close(zero, default, rtol=0, atol=0)
    # independent draws: consecutive steps differ
    assert not torch.allclose(default[0], default[1])


@pytest.mark.parametrize("noise_type", ["gaussian", "isotropic"])
@pytest.mark.parametrize("noise_scale", [1.0, 0.5])
def test_noise_temporal_correlation_is_ar1_of_default_draws(
    noise_type: str, noise_scale: float
):
    """With the same RNG, z_0 = eps_0 and z_t = rho z_{t-1} + sqrt(1-rho^2) eps_t,
    where eps_t are the noises drawn with rho = 0; noise_scale applies after."""
    rho = 0.9
    eps = _noise_sequence(5, 0.0, noise_type=noise_type) * noise_scale
    z = _noise_sequence(5, rho, noise_type=noise_type, noise_scale=noise_scale)
    expected = [eps[0]]
    for t in range(1, 5):
        expected.append(rho * expected[-1] + (1 - rho**2) ** 0.5 * eps[t])
    torch.testing.assert_close(z, torch.stack(expected), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("noise_type", ["gaussian", "isotropic"])
@pytest.mark.parametrize("rho", [0.5, 0.975])
def test_noise_temporal_correlation_statistics(noise_type: str, rho: float):
    """Lag-one correlation ~ rho, marginal std ~ 1 at every step."""
    n_steps = 40
    z = _noise_sequence(
        n_steps, rho, noise_type=noise_type, n_batch=64, img_shape=(16, 32)
    ).double()
    # [time, batch, channel, lat, lon]; each (batch, channel) is a path
    std = z.flatten(1).std(dim=1)
    torch.testing.assert_close(std, torch.ones_like(std), atol=0.03, rtol=0)
    a, b = z[:-1].flatten(), z[1:].flatten()
    lag1 = float(torch.corrcoef(torch.stack([a, b]))[0, 1])
    assert lag1 == pytest.approx(rho, abs=0.01)
    lag5 = float(torch.corrcoef(torch.stack([z[:-5].flatten(), z[5:].flatten()]))[0, 1])
    assert lag5 == pytest.approx(rho**5, abs=0.02)


def test_noise_temporal_correlation_ensemble_members_independent():
    """Members (batch entries) follow independent paths."""
    z = _noise_sequence(30, 0.975, n_batch=2, img_shape=(16, 32)).double()
    a, b = z[:, 0].flatten(), z[:, 1].flatten()
    assert abs(float(torch.corrcoef(torch.stack([a, b]))[0, 1])) < 0.05


def test_noise_temporal_correlation_restarts_on_new_batch_shape_and_reset():
    mock_sfno = unittest.mock.MagicMock()
    img_shape = (8, 16)
    model = NoiseConditionedSFNO(
        conditional_model=mock_sfno,
        img_shape=img_shape,
        embed_dim_noise=4,
        noise_temporal_correlation=1.0,  # frozen noise makes the state visible
    )
    model(torch.zeros(2, 3, *img_shape))
    first = mock_sfno.call_args[0][1].noise.clone()
    model(torch.zeros(2, 3, *img_shape))
    torch.testing.assert_close(mock_sfno.call_args[0][1].noise, first)
    model(torch.zeros(3, 3, *img_shape))
    assert mock_sfno.call_args[0][1].noise.shape[0] == 3
    model.reset_noise_state()
    model(torch.zeros(3, 3, *img_shape))
    second = mock_sfno.call_args[0][1].noise.clone()
    assert not torch.allclose(second[:2], first)
    # the state is not part of the state dict
    assert not any("previous" in k for k in model.state_dict())


def test_set_noise_temporal_correlation_updates_nested_models():
    img_shape = (8, 16)
    inner = NoiseConditionedSFNO(
        conditional_model=unittest.mock.MagicMock(), img_shape=img_shape
    )
    assert inner.noise_temporal_correlation == 0.0
    container = torch.nn.ModuleList([torch.nn.Sequential(inner), torch.nn.Linear(1, 1)])
    assert set_noise_temporal_correlation(container, 0.9) == 1
    assert inner.noise_temporal_correlation == 0.9
    assert set_noise_temporal_correlation(torch.nn.Linear(1, 1), 0.9) == 0
    for bad in (-0.1, 1.5):
        with pytest.raises(ValueError, match="noise_temporal_correlation"):
            set_noise_temporal_correlation(container, bad)


@pytest.mark.parametrize("chunk", [1, 2])
def test_inference_batch_chunk_matches_whole_batch(monkeypatch, chunk: int):
    img_shape = (16, 32)
    builder = NoiseConditionedSFNOBuilder(
        embed_dim=8, noise_embed_dim=4, num_layers=2, pos_embed=True
    )
    model = builder.build(3, 2, DatasetInfo(img_shape=img_shape)).to(get_device())
    x = torch.randn(3, 3, *img_shape, device=get_device())
    outputs = []
    for env in ("0", str(chunk)):
        monkeypatch.setenv("FME_INFERENCE_BATCH_CHUNK", env)
        torch.manual_seed(0)  # same noise draw
        with torch.no_grad():
            outputs.append(model(x))
    torch.testing.assert_close(outputs[1], outputs[0])


def test_inference_batch_chunk_ignored_with_grad(monkeypatch):
    img_shape = (16, 32)
    builder = NoiseConditionedSFNOBuilder(embed_dim=8, noise_embed_dim=4, num_layers=1)
    model = builder.build(3, 2, DatasetInfo(img_shape=img_shape))
    monkeypatch.setenv("FME_INFERENCE_BATCH_CHUNK", "1")
    wrapper = next(m for m in model.modules() if isinstance(m, NoiseConditionedModel))
    inner = wrapper.conditional_model
    with unittest.mock.patch.object(inner, "forward", wraps=inner.forward) as fwd:
        model(torch.randn(2, 3, *img_shape))
    assert fwd.call_count == 1


@pytest.mark.parametrize(
    "tiles, sht_chunk, batch_chunk", [("3", "0", "0"), ("0", "3", "0"), ("4", "3", "1")]
)
def test_low_memory_inference_matches_default(
    monkeypatch, tiles: str, sht_chunk: str, batch_chunk: str
):
    img_shape = (16, 32)
    builder = NoiseConditionedSFNOBuilder(
        embed_dim=8,
        noise_embed_dim=4,
        num_layers=2,
        pos_embed=True,
        filter_output=True,
        hard_thresholding_fraction=0.5,
    )
    model = builder.build(3, 2, DatasetInfo(img_shape=img_shape)).to(get_device())
    x = torch.randn(2, 3, *img_shape, device=get_device())
    outputs = []
    for env in (
        {"FME_INFERENCE_LAT_TILES": "0", "FME_INFERENCE_SHT_CHUNK": "0", "FME_INFERENCE_BATCH_CHUNK": "0"},
        {"FME_INFERENCE_LAT_TILES": tiles, "FME_INFERENCE_SHT_CHUNK": sht_chunk, "FME_INFERENCE_BATCH_CHUNK": batch_chunk},
    ):
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        torch.manual_seed(0)  # same noise draw
        with torch.no_grad():
            outputs.append(model(x.clone()))
    torch.testing.assert_close(outputs[1], outputs[0])


def test_low_memory_inference_uses_tiled_blocks(monkeypatch):
    from fme.core.models.conditional_sfno import sfnonet

    monkeypatch.setenv("FME_INFERENCE_LAT_TILES", "3")
    builder = NoiseConditionedSFNOBuilder(embed_dim=8, noise_embed_dim=4, num_layers=2)
    model = builder.build(3, 2, DatasetInfo(img_shape=(16, 32)))
    block_cls = sfnonet.FourierNeuralOperatorBlock
    with unittest.mock.patch.object(
        block_cls,
        "forward_inference_tiled",
        autospec=True,
        side_effect=block_cls.forward_inference_tiled,
    ) as tiled:
        with torch.no_grad():
            model(torch.randn(1, 3, 16, 32))
        assert tiled.call_count == 2
        model(torch.randn(1, 3, 16, 32))  # with grad: untiled path
        assert tiled.call_count == 2


@pytest.mark.parametrize("checkpointing", [0, 3])
@pytest.mark.parametrize("tiles, sht_chunk", [("3", "0"), ("0", "3"), ("4", "3")])
def test_low_memory_training_matches_default_gradients(
    monkeypatch, checkpointing: int, tiles: str, sht_chunk: str
):
    img_shape = (16, 32)
    builder = NoiseConditionedSFNOBuilder(
        embed_dim=8,
        noise_embed_dim=4,
        num_layers=2,
        pos_embed=True,
        filter_output=True,
        hard_thresholding_fraction=0.5,
        checkpointing=checkpointing,
    )
    model = builder.build(3, 2, DatasetInfo(img_shape=img_shape)).to(get_device())
    x = torch.randn(2, 3, *img_shape, device=get_device())
    results = []
    for env in (("0", "0"), (tiles, sht_chunk)):
        monkeypatch.setenv("FME_TRAIN_LAT_TILES", env[0])
        monkeypatch.setenv("FME_TRAIN_SHT_CHUNK", env[1])
        model.zero_grad()
        torch.manual_seed(0)  # same noise draw
        out = model(x)
        (out**2).mean().backward()
        grads = {
            n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None
        }
        results.append((out.detach(), grads))
    torch.testing.assert_close(results[1][0], results[0][0])
    assert results[1][1].keys() == results[0][1].keys()
    for n in results[0][1]:
        torch.testing.assert_close(results[1][1][n], results[0][1][n], msg=n)


def test_inference_filter_lmax_equals_zeroed_high_degree_weights(monkeypatch):
    img_shape = (16, 32)
    builder = NoiseConditionedSFNOBuilder(
        embed_dim=8, noise_embed_dim=4, num_layers=2, tf32_channel_mixing=True,
        hard_thresholding_fraction=0.5,
    )
    model = builder.build(3, 2, DatasetInfo(img_shape=img_shape)).to(get_device())
    x = torch.randn(2, 3, *img_shape, device=get_device())
    lmax = 5
    monkeypatch.setenv("FME_INFERENCE_FILTER_LMAX", str(lmax))
    torch.manual_seed(0)
    with torch.no_grad():
        truncated = model(x)
    monkeypatch.setenv("FME_INFERENCE_FILTER_LMAX", "0")
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("filter.filter.weight"):
                p[:, lmax:] = 0.0
        torch.manual_seed(0)
        zeroed = model(x)
    torch.testing.assert_close(truncated, zeroed)


def test_noise_correlation_lmax_covering_all_modes_equals_full_ar1(monkeypatch):
    """With every degree below the cut-off, spectral AR(1) equals grid AR(1)."""
    full = _noise_sequence(5, 0.9, noise_type="isotropic")
    monkeypatch.setenv("FME_NOISE_CORR_LMAX", "1000")
    spectral = _noise_sequence(5, 0.9, noise_type="isotropic")
    torch.testing.assert_close(spectral, full, rtol=1e-5, atol=1e-5)


def test_noise_correlation_lmax_ignored_without_correlation(monkeypatch):
    default = _noise_sequence(3, 0.0, noise_type="isotropic")
    monkeypatch.setenv("FME_NOISE_CORR_LMAX", "2")
    torch.testing.assert_close(
        _noise_sequence(3, 0.0, noise_type="isotropic"), default, rtol=0, atol=0
    )


def test_noise_correlation_lmax_correlates_only_large_scales(monkeypatch):
    """Low degrees keep memory rho, high degrees are independent; std stays ~1."""
    monkeypatch.setenv("FME_NOISE_CORR_LMAX", "3")
    rho, img_shape = 0.95, (16, 32)
    z = _noise_sequence(
        30, rho, noise_type="isotropic", n_batch=64, img_shape=img_shape
    ).double()
    std = z.flatten(1).std(dim=1)
    torch.testing.assert_close(std, torch.ones_like(std), atol=0.05, rtol=0)
    sht = RealSHT(*img_shape, grid="legendre-gauss").double()
    alm = sht(z)  # [time, batch, channel, l, m]
    low, high = alm[..., :3, :], alm[..., 3:, :]

    def lag1(a):
        a = torch.view_as_real(a)
        x, y = a[:-1].flatten(), a[1:].flatten()
        keep = (x != 0) | (y != 0)
        return float(torch.corrcoef(torch.stack([x[keep], y[keep]]))[0, 1])

    assert lag1(low) == pytest.approx(rho, abs=0.03)
    assert abs(lag1(high)) < 0.03
