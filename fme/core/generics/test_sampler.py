import pytest
import torch

from fme.core.generics.sampler import DataParallelReplacementSampler


def _draws(rank: int, world: int, epoch: int = 0, seed: int = 0) -> list[int]:
    sampler = DataParallelReplacementSampler(
        dataset_size=1000,
        total_num_samples=40,
        num_replicas=world,
        rank=rank,
        seed=seed,
    )
    sampler.set_epoch(epoch)
    return list(sampler)


def test_ranks_draw_different_samples_from_one_global_draw():
    world = 4
    per_rank = [_draws(rank, world) for rank in range(world)]
    assert all(len(d) == 10 for d in per_rank)
    assert per_rank[0] != per_rank[1]
    g = torch.Generator()
    g.manual_seed(0)
    expected = torch.randint(0, 1000, (40,), generator=g).tolist()
    interleaved = [per_rank[i % world][i // world] for i in range(40)]
    assert interleaved == expected


def test_draws_change_with_epoch_and_repeat_with_seed():
    assert _draws(0, 2, epoch=0) != _draws(0, 2, epoch=1)
    assert _draws(1, 2, epoch=3, seed=7) == _draws(1, 2, epoch=3, seed=7)
    assert _draws(0, 2, seed=1) != _draws(0, 2, seed=2)


def test_len_is_per_rank_share():
    sampler = DataParallelReplacementSampler(
        dataset_size=5, total_num_samples=11, num_replicas=4, rank=3
    )
    assert len(sampler) == 2
    assert all(0 <= i < 5 for i in sampler)


def test_rejects_rank_outside_replicas():
    with pytest.raises(ValueError):
        DataParallelReplacementSampler(
            dataset_size=5, total_num_samples=8, num_replicas=2, rank=2
        )


def _no_repeat_draws(world: int, epochs: int, size: int, per_epoch: int):
    draws = []
    for epoch in range(epochs):
        ranks = []
        for rank in range(world):
            sampler = DataParallelReplacementSampler(
                dataset_size=size,
                total_num_samples=per_epoch,
                num_replicas=world,
                rank=rank,
                seed=3,
                without_repeats=True,
            )
            sampler.set_epoch(epoch)
            ranks.append(list(sampler))
        draws.append([ranks[i % world][i // world] for i in range(per_epoch)])
    return draws


@pytest.mark.parametrize("world", [1, 3])
def test_without_repeats_uses_every_sample_before_repeating(world):
    size, per_epoch = 100, 30
    flat = [i for epoch in _no_repeat_draws(world, 7, size, per_epoch) for i in epoch]
    # the first full pass covers the dataset exactly once, across epoch borders
    assert sorted(flat[:size]) == list(range(size))
    assert sorted(flat[size : 2 * size]) == list(range(size))
    # passes are shuffled differently
    assert flat[:size] != flat[size : 2 * size]


def test_without_repeats_is_reproducible_and_resumable():
    a = _no_repeat_draws(2, 5, 50, 20)
    b = _no_repeat_draws(2, 5, 50, 20)
    assert a == b
    # an epoch's draw does not depend on having iterated earlier epochs
    sampler = DataParallelReplacementSampler(
        dataset_size=50,
        total_num_samples=20,
        num_replicas=2,
        rank=1,
        seed=3,
        without_repeats=True,
    )
    sampler.set_epoch(4)
    assert list(sampler) == a[4][1::2]


@pytest.mark.parametrize("without_repeats", [True, False])
def test_epoch_offset_continues_the_parent_draws(without_repeats):
    """A warm start with epoch_offset = parent's epochs draws what the parent would
    have drawn next, instead of replaying the parent's first epochs."""

    def draw(epoch, offset):
        s = DataParallelReplacementSampler(
            dataset_size=100,
            total_num_samples=30,
            num_replicas=1,
            rank=0,
            seed=1,
            without_repeats=without_repeats,
            epoch_offset=offset,
        )
        s.set_epoch(epoch)
        return list(s)

    parent = [draw(e, 0) for e in range(1, 6)]  # trainer epochs 1..5
    child = [draw(e, 4) for e in range(1, 3)]  # warm start after 4 parent epochs
    assert child[0] == parent[4]
    assert child[0] != parent[0]  # no replay of the parent's first epoch
    # parent (4 epochs) then child (2 epochs) == one uninterrupted 6-epoch run
    single = [draw(e, 0) for e in range(1, 7)]
    assert parent[:4] + child == single


def test_epoch_offset_must_be_non_negative():
    with pytest.raises(ValueError):
        DataParallelReplacementSampler(
            dataset_size=10, total_num_samples=5, num_replicas=1, rank=0, epoch_offset=-1
        )
