from unittest.mock import patch

import torch

from fme.ace.stepper.forcing_jitter import ForcingJitterConfig, draw_forcing_scale


class _Ranks:
    def __init__(self, rank: int, n_ranks: int):
        self.data_parallel_rank = rank
        self.total_data_parallel_ranks = n_ranks


def _draw(rank: int, n_ranks: int, n_samples: int) -> torch.Tensor:
    torch.manual_seed(0)
    with patch(
        "fme.ace.stepper.forcing_jitter.Distributed.get_instance",
        return_value=_Ranks(rank, n_ranks),
    ):
        return draw_forcing_scale(
            [ForcingJitterConfig(sigma=0.5, name="c")], n_samples, n_ensemble=1
        )["c"]


def test_draw_forcing_scale_differs_between_data_parallel_ranks():
    """Every rank seeds the global RNG identically; the ranks must still get
    different factors, each rank its slice of one draw for all ranks."""
    n_samples = 3
    single = _draw(rank=0, n_ranks=1, n_samples=2 * n_samples)
    rank0 = _draw(rank=0, n_ranks=2, n_samples=n_samples)
    rank1 = _draw(rank=1, n_ranks=2, n_samples=n_samples)
    torch.testing.assert_close(torch.cat([rank0, rank1]), single)
    assert not torch.allclose(rank0, rank1)


def test_draw_forcing_scale_mean_corrected_has_unit_mean():
    sigma = 0.4
    n = 200_000
    torch.manual_seed(0)
    plain = draw_forcing_scale([ForcingJitterConfig(sigma=sigma, name="c")], n, 1)
    torch.manual_seed(0)
    corrected = draw_forcing_scale(
        [ForcingJitterConfig(sigma=sigma, name="c", mean_corrected=True)], n, 1
    )
    # same draws, shifted in log space by -sigma**2 / 2
    torch.testing.assert_close(
        torch.log(corrected["c"]), torch.log(plain["c"]) - 0.5 * sigma**2
    )
    assert abs(float(corrected["c"].mean()) - 1.0) < 0.005
    assert float(plain["c"].mean()) > 1.07  # exp(0.08) = 1.083
