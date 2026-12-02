import dataclasses
import math

import torch

from fme.core.device import get_device
from fme.core.distributed import Distributed
from fme.core.typing_ import TensorDict


@dataclasses.dataclass
class ForcingJitterConfig:
    """Multiplicative jitter of a forcing's network-input value in training.

    Each training sample's network input of the forcing ``name`` is multiplied
    by ``exp(eps)`` with ``eps ~ N(0, sigma)``, drawn once per sample and held
    over the sample's whole rollout window (all ensemble members of a sample
    share it). Only the network input is jittered: the forcing data passed to
    the corrector (e.g. for a CO2 heating), the ocean and the loss keep the
    true value. Validation, inline inference and inference never jitter.

    A jitter of a global CO2 concentration decorrelates the CO2 input from the
    date during training, so the network cannot use CO2 as a calendar while
    a heating driven by the true CO2 still feels the forcing.

    Parameters:
        name: The forcing variable whose network input is jittered. It must
            be an input-only variable of the stepper.
        sigma: Standard deviation of ``eps``, the log of the multiplicative
            factor. Must be positive and finite.
        mean_corrected: If True, the factor is ``exp(eps - sigma**2 / 2)``,
            whose mean is exactly 1, so the jittered input is unbiased in
            the forcing's own units (``exp(eps)`` alone has mean
            ``exp(sigma**2 / 2)``, e.g. +3.2 % at sigma 0.25). Leave it False
            when the network sees a logarithm of the forcing, where ``eps``
            is already zero-mean.
    """

    sigma: float
    name: str = "global_mean_co2"
    mean_corrected: bool = False

    def __post_init__(self):
        if not (math.isfinite(self.sigma) and self.sigma > 0):
            raise ValueError(f"sigma must be positive and finite, got {self.sigma}")
        if self.name == "":
            raise ValueError("name must not be empty")


def validate_forcing_jitter(
    configs: list[ForcingJitterConfig], input_only_names: set[str]
) -> None:
    """Raise if a name is repeated or is not an input-only variable."""
    names = [c.name for c in configs]
    if len(set(names)) != len(names):
        raise ValueError(f"forcing jitter names must be unique, got {names}")
    for name in names:
        if name not in input_only_names:
            raise ValueError(
                f"forcing jitter name '{name}' is not an input-only variable of "
                f"the stepper: {sorted(input_only_names)}"
            )


def draw_forcing_scale(
    configs: list[ForcingJitterConfig], n_samples: int, n_ensemble: int
) -> TensorDict:
    """Draw one multiplicative factor per sample for each jittered forcing.

    The global RNG is seeded identically on every data-parallel rank, so the
    factors are drawn for the samples of all ranks and each rank takes its own
    slice: ranks get different factors while their RNG streams stay in step.
    With one rank this is a plain draw of ``n_samples`` factors.

    Returns:
        Factors of shape ``[n_samples * n_ensemble]``, repeated over the
        ensemble members of each sample in the order of
        ``BatchData.broadcast_ensemble`` (members of a sample are adjacent).
    """
    dist = Distributed.get_instance()
    n_ranks = dist.total_data_parallel_ranks
    start = dist.data_parallel_rank * n_samples
    result: TensorDict = {}
    for config in configs:
        eps = config.sigma * torch.randn(n_samples * n_ranks, device=get_device())
        eps = eps[start : start + n_samples]
        if config.mean_corrected:
            eps = eps - 0.5 * config.sigma**2
        result[config.name] = torch.repeat_interleave(torch.exp(eps), n_ensemble, dim=0)
    return result
