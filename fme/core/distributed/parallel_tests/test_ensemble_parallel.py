"""Ensemble parallelism: each rank of a group runs one ensemble member.

Run with e.g. ``FME_ENSEMBLE_PARALLEL=2 torchrun --nproc-per-node 4 -m pytest -m
parallel``; serially (or with FME_ENSEMBLE_PARALLEL unset) the tests check the
single-rank path.
"""

import pytest
import torch

from fme.core.distributed import Distributed
from fme.core.rand import set_seed


def _members(theta: torch.Tensor, n: int) -> torch.Tensor:
    """Member k of n, as a function of a shared parameter, shape [1, n, 3]."""
    scale = torch.arange(1, n + 1, dtype=theta.dtype)[:, None]
    return (theta[None, :] * scale + scale**2)[None]


def _crps_like(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # sum of member errors minus half the member spread: couples the members
    err = (x - y[:, None]).abs().mean(dim=(0, 2)).sum()
    spread = (x[:, :, None] - x[:, None, :]).abs().mean()
    return err - 0.5 * spread


@pytest.mark.parallel
def test_gathered_ensemble_gives_the_full_gradient():
    dist = Distributed.get_instance()
    n = dist.ensemble_parallel_size
    m = dist.ensemble_member_rank
    torch.manual_seed(0)
    theta = torch.tensor([0.3, -1.2, 2.0], requires_grad=True)
    y = torch.tensor([[1.0, 0.5, -0.25]])
    # this rank's member only, as the stepper produces it
    own = _members(theta, n)[:, m : m + 1]
    full = dist.gather_ensemble(own)
    assert full.shape == (1, n, 3)
    loss = _crps_like(full, y) * n  # the stepper's scaling for the gradient sync
    loss.backward()
    grad = theta.grad.clone()
    if torch.distributed.is_initialized():
        torch.distributed.all_reduce(grad)
        grad /= torch.distributed.get_world_size()
    reference_theta = theta.detach().clone().requires_grad_(True)
    _crps_like(_members(reference_theta, n), y).backward()
    torch.testing.assert_close(grad, reference_theta.grad)


@pytest.mark.parallel
def test_ensemble_group_ranks_share_training_samples():
    set_seed(0)
    dist = Distributed.get_instance()
    n = dist.ensemble_parallel_size
    sampler = dist.get_replacement_sampler(
        1000, 8 * dist.total_data_parallel_ranks, ensemble_paired=True
    )
    shuffled = dist.get_sampler(
        torch.utils.data.TensorDataset(torch.arange(64)), True, ensemble_paired=True
    )
    draws = (list(sampler), list(shuffled))
    if not torch.distributed.is_initialized():
        return
    entries: list = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(entries, (dist.rank // n, draws))
    by_group: dict[int, list] = {}
    for group, group_draws in entries:
        by_group.setdefault(group, []).append(group_draws)
    for members in by_group.values():
        assert all(d == members[0] for d in members)
    if len(by_group) > 1:
        assert by_group[0][0] != by_group[1][0]


@pytest.mark.parallel
def test_batch_broadcast_from_ensemble_leader():
    import xarray as xr

    from fme.ace.data_loading.batch_data import BatchData
    from fme.ace.data_loading.gridded_data import _broadcast_batch_from_ensemble_leader
    from fme.core.device import get_device

    dist = Distributed.get_instance()
    n = dist.ensemble_parallel_size
    leader = (dist.rank // n) * n
    batch = BatchData(
        data={
            "a": torch.full((2, 3, 4, 8), float(dist.rank), device=get_device()),
            "b": torch.full((2, 3, 4, 8), -float(dist.rank), device=get_device()),
        },
        time=xr.DataArray(
            [[dist.rank] * 3, [dist.rank] * 3], dims=["sample", "time"]
        ),
    )
    out = _broadcast_batch_from_ensemble_leader(batch)
    assert torch.all(out.data["a"] == float(leader))
    assert torch.all(out.data["b"] == -float(leader))
    assert int(out.time.values[0, 0]) == leader


def test_placeholder_dataset_reads_once():
    from fme.ace.data_loading.getters import _PlaceholderDataset

    class Counting(torch.utils.data.Dataset):
        n_reads = 0

        def __len__(self):
            return 5

        def __getitem__(self, idx):
            Counting.n_reads += 1
            return idx

        def set_epoch(self, epoch):
            self.epoch = epoch

    inner = Counting()
    wrapped = _PlaceholderDataset(inner)
    assert len(wrapped) == 5
    assert [wrapped[i] for i in range(5)] == [0] * 5
    assert Counting.n_reads == 1
    wrapped.set_epoch(3)
    assert inner.epoch == 3
