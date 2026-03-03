"""
Tests for SFNO forward pass under spatial parallelism.

These tests build small SFNO models and verify that input slicing,
distributed SHT, and output gathering produce correct full-spatial outputs.

Run serially (NonDistributed) or in parallel (ModelTorchDistributed)::

    # Serial
    python -m pytest fme/core/distributed/parallel_tests/test_sfno_spatial_forward.py

    # 4 ranks, 2x2 spatial grid
    FME_FORCE_CPU=1 FME_DISTRIBUTED_BACKEND=model FME_DISTRIBUTED_H=2 \
      FME_DISTRIBUTED_W=2 torchrun --nproc-per-node 4 -m pytest -m parallel \
      fme/core/distributed/parallel_tests/test_sfno_spatial_forward.py
"""

import types

import pytest
import torch

from fme.core import get_device
from fme.core.distributed import Distributed
from fme.core.models.conditional_sfno.layers import Context, ContextConfig
from fme.core.models.conditional_sfno.sfnonet import get_lat_lon_sfnonet


def _make_params(**overrides):
    """Create a minimal params namespace for get_lat_lon_sfnonet."""
    defaults = dict(
        embed_dim=16,
        num_layers=2,
        num_blocks=4,
        use_mlp=False,
        mlp_ratio=2.0,
        activation_function="gelu",
        encoder_layers=1,
        pos_embed=True,
        big_skip=True,
        rank=1.0,
        factorization=None,
        separable=False,
        complex_network=True,
        complex_activation="real",
        spectral_layers=1,
        checkpointing=0,
        filter_type="linear",
        operator_type="dhconv",
        data_grid="equiangular",
        hard_thresholding_fraction=1.0,
        filter_residual=False,
        filter_output=False,
        normalize_big_skip=False,
        affine_norms=False,
        filter_num_groups=1,
        lora_rank=0,
        lora_alpha=None,
        spectral_lora_rank=0,
        spectral_lora_alpha=None,
        global_layer_norm=False,
    )
    defaults.update(overrides)
    return types.SimpleNamespace(**defaults)


IMG_SHAPE = (16, 32)
IN_CHANS = 2
OUT_CHANS = 2
BATCH = 2


def _build_sfno(device):
    """Build a small SFNO via get_lat_lon_sfnonet."""
    params = _make_params()
    model = get_lat_lon_sfnonet(
        params,
        in_chans=IN_CHANS,
        out_chans=OUT_CHANS,
        img_shape=IMG_SHAPE,
    )
    return model.to(device).eval()


def _null_context(batch_size: int, device):
    """Create a Context with no conditioning."""
    return Context(
        embedding_scalar=None,
        embedding_pos=None,
        labels=None,
        noise=None,
    )


# ─── Test 1: output shape ───────────────────────────────────────────────


@pytest.mark.parallel
def test_sfno_forward_output_shape():
    """Forward pass produces full-spatial output regardless of spatial splitting."""
    device = get_device()
    model = _build_sfno(device)
    x = torch.randn(BATCH, IN_CHANS, *IMG_SHAPE, device=device)
    ctx = _null_context(BATCH, device)

    with torch.no_grad():
        y = model(x, ctx)

    assert y.shape == (BATCH, OUT_CHANS, *IMG_SHAPE), (
        f"Expected output shape {(BATCH, OUT_CHANS, *IMG_SHAPE)}, got {y.shape}"
    )


# ─── Test 2: all ranks agree ────────────────────────────────────────────


@pytest.mark.parallel
def test_sfno_forward_all_ranks_agree():
    """All ranks produce the identical gathered output tensor."""
    dist = Distributed.get_instance()
    device = get_device()
    model = _build_sfno(device)
    x = torch.randn(BATCH, IN_CHANS, *IMG_SHAPE, device=device)

    # Broadcast input so all ranks start from the same tensor
    if dist.is_distributed():
        torch.distributed.broadcast(x, src=0)

    ctx = _null_context(BATCH, device)

    with torch.no_grad():
        y = model(x, ctx)

    if dist.is_distributed():
        # all_gather to compare across ranks
        world = dist.world_size
        gathered = [torch.empty_like(y) for _ in range(world)]
        torch.distributed.all_gather(gathered, y.contiguous())
        for i in range(1, world):
            torch.testing.assert_close(
                gathered[0],
                gathered[i],
                msg=f"Rank 0 vs rank {i} output mismatch",
            )


# ─── Test 3: NoiseConditionedSFNO forward shape ─────────────────────────


@pytest.mark.parallel
@pytest.mark.parametrize("noise_type", ["isotropic", "gaussian"])
def test_noise_conditioned_sfno_forward_shape(noise_type):
    """NoiseConditionedSFNO produces full-spatial output for both noise types."""
    from fme.ace.registry.stochastic_sfno import NoiseConditionedSFNOBuilder
    from fme.core.dataset_info import DatasetInfo

    device = get_device()
    builder = NoiseConditionedSFNOBuilder(
        embed_dim=16,
        noise_embed_dim=8,
        noise_type=noise_type,
        num_layers=2,
        spectral_layers=1,
        encoder_layers=1,
        pos_embed=True,
        data_grid="equiangular",
    )
    dataset_info = DatasetInfo(img_shape=IMG_SHAPE)
    model = builder.build(
        n_in_channels=IN_CHANS,
        n_out_channels=OUT_CHANS,
        dataset_info=dataset_info,
    )
    model = model.to(device).eval()

    x = torch.randn(BATCH, IN_CHANS, *IMG_SHAPE, device=device)

    with torch.no_grad():
        y = model(x)

    assert y.shape == (BATCH, OUT_CHANS, *IMG_SHAPE), (
        f"Expected output shape {(BATCH, OUT_CHANS, *IMG_SHAPE)}, got {y.shape}"
    )


# ─── Test 4: pos_embed checkpoint round-trip ─────────────────────────────


@pytest.mark.parallel
def test_pos_embed_checkpoint_roundtrip():
    """Full-size pos_embed can be loaded back after slicing for local shape."""
    dist = Distributed.get_instance()
    device = get_device()
    model = _build_sfno(device)

    # Get local pos_embed from the model
    assert hasattr(model, "pos_embed") and isinstance(model.pos_embed, torch.nn.Parameter)
    local_pe = model.pos_embed.data.clone()

    if dist.spatial_parallelism_active:
        # Gather local pos_embeds and reconstruct full
        h_size, w_size = dist.h_size, dist.w_size

        # Gather along w first (within each h row)
        w_chunks = [torch.empty_like(local_pe) for _ in range(w_size)]
        torch.distributed.all_gather(w_chunks, local_pe.contiguous(), group=dist.w_group)
        row = torch.cat(w_chunks, dim=-1)

        # Gather along h
        h_chunks = [torch.empty_like(row) for _ in range(h_size)]
        torch.distributed.all_gather(h_chunks, row.contiguous(), group=dist.h_group)
        full_pe = torch.cat(h_chunks, dim=-2)

        # Now load this full pos_embed back via load_state_dict
        state = model.state_dict()
        state["pos_embed"] = full_pe.to(state["pos_embed"].device)
        model.load_state_dict(state)

        # After loading, the local pos_embed should match the original
        torch.testing.assert_close(model.pos_embed.data, local_pe)
    else:
        # Non-distributed: load_state_dict with same pos_embed should be no-op
        state = model.state_dict()
        model.load_state_dict(state)
        torch.testing.assert_close(model.pos_embed.data, local_pe)


# ─── Test 5: serial-only sanity check ────────────────────────────────────


def test_sfno_forward_no_spatial_parallelism():
    """SFNO works in non-distributed mode (no @pytest.mark.parallel)."""
    dist = Distributed.get_instance()
    if dist.spatial_parallelism_active:
        pytest.skip("This test is only for non-distributed mode")

    device = get_device()
    model = _build_sfno(device)
    x = torch.randn(BATCH, IN_CHANS, *IMG_SHAPE, device=device)
    ctx = _null_context(BATCH, device)

    with torch.no_grad():
        y = model(x, ctx)

    assert y.shape == (BATCH, OUT_CHANS, *IMG_SHAPE)
    assert not torch.isnan(y).any(), "Output contains NaN"
    assert not torch.isinf(y).any(), "Output contains Inf"
