"""Per-channel loss weights that follow the model's own errors (Samudra 2)."""

import dataclasses
from typing import Any

import torch

from fme.core.device import get_device
from fme.core.distributed import Distributed


@dataclasses.dataclass
class DynamicChannelWeightsConfig:
    """Weight each output channel's loss by the inverse of its recent error.

    Without it, channels with large normalized errors (surface fields, velocities)
    dominate the loss, and slow ones such as the deep ocean hardly train. From
    Samudra 2 (https://arxiv.org/abs/2606.02610), equation 6: after every batch the
    weights move by ``1 / window`` towards the inverse of the channel's first-step
    loss, averaged over ranks and limited to ``max_ratio`` times the smallest one.

    They apply to the training loss only. The validation loss and the logged
    per-channel losses stay unweighted, so they compare between runs.

    Parameters:
        window: Averaging window of the weights, in batches.
        max_ratio: Largest allowed ratio between two channels' weights.
    """

    window: int = 25
    max_ratio: float = 20.0

    def __post_init__(self):
        if self.window < 1:
            raise ValueError(f"window must be at least 1, got {self.window}")
        if self.max_ratio < 1:
            raise ValueError(f"max_ratio must be at least 1, got {self.max_ratio}")

    def build(self, names: list[str]) -> "DynamicChannelWeights":
        Distributed.get_instance().require_no_spatial_parallelism(
            "dynamic_channel_weights is not supported with spatial parallelism: "
            "each rank would update its weights from its own tile's error."
        )
        return DynamicChannelWeights(self, names)


class DynamicChannelWeights:
    def __init__(self, config: DynamicChannelWeightsConfig, names: list[str]):
        self._config = config
        self._names = list(names)
        self._weights = torch.ones(len(names), device=get_device())

    @property
    def weights(self) -> dict[str, torch.Tensor]:
        return dict(zip(self._names, self._weights))

    def weighted_mean(self, losses: dict[str, torch.Tensor]) -> torch.Tensor:
        """Mean over channels of each loss times its weight."""
        stacked = torch.stack([losses[name] for name in self._names])
        return (stacked * self._weights).mean()

    @torch.no_grad()
    def update(self, losses: dict[str, torch.Tensor]) -> None:
        """Update from the unweighted losses of one batch's first step."""
        loss = torch.stack([losses[name].detach() for name in self._names]).float()
        target = 1.0 / torch.where(loss == 0, 1e-8, loss)
        target = Distributed.get_instance().reduce_mean(target)
        low = target.min()
        target = target.clamp(low, low * self._config.max_ratio)
        window = self._config.window
        self._weights = (self._weights * (window - 1) + target) / window

    def get_state(self) -> dict[str, Any]:
        return {"names": self._names, "weights": self._weights.cpu()}

    def load_state(self, state: dict[str, Any]) -> None:
        if state["names"] != self._names:
            raise ValueError(
                "The checkpoint's dynamic channel weights are for other channels: "
                f"{state['names']} instead of {self._names}."
            )
        self._weights = state["weights"].to(get_device())
