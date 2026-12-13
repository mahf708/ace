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
