import dataclasses
import math
from collections.abc import Mapping
from typing import Literal

import torch

from fme.core.typing_ import TensorDict, TensorMapping


@dataclasses.dataclass
class NetworkInputTransformConfig:
    """A transform of one input variable as the network sees it.

    The transform is applied to the normalized network input only, at every
    step of training, validation and inference. The corrector, ocean and loss
    keep the untransformed value, so e.g. a corrector forcing driven by the
    same variable still sees its true value.

    ``log``: the network sees ``r * (1 + ln(x / r))`` in place of ``x``, with
    ``r = reference``. This has the value and the slope of ``x`` at ``x = r``,
    so the input statistics (normalization) and a warm-started network's
    response near ``r`` are unchanged, while the input becomes logarithmic in
    ``x`` away from ``r``.

    ``constant``: the network sees a constant, ``reference`` if given, else the
    variable's normalization mean (0 in normalized space). This removes the
    variable from the network input while keeping its channel, so the
    architecture and a warm start are unchanged.

    Parameters:
        name: The input variable; must be in the step's in_names and not
            predicted.
        transform: ``log`` or ``constant``.
        reference: ``log``: the value ``r`` (required, positive).
            ``constant``: the constant (optional).
    """

    name: str
    transform: Literal["log", "constant"]
    reference: float | None = None

    def __post_init__(self):
        if self.transform == "log":
            if self.reference is None or not (
                math.isfinite(self.reference) and self.reference > 0
            ):
                raise ValueError(
                    "the log network input transform requires a positive finite "
                    f"reference, got {self.reference}"
                )
        elif self.transform != "constant":
            raise ValueError(f"unknown network input transform {self.transform}")


def validate_network_input_transforms(
    configs: list[NetworkInputTransformConfig],
    in_names: list[str],
    out_names: list[str],
) -> None:
    names = [c.name for c in configs]
    if len(set(names)) != len(names):
        raise ValueError(f"network input transform names must be unique, got {names}")
    for name in names:
        if name not in in_names:
            raise ValueError(
                f"network input transform name '{name}' is not in in_names"
            )
        if name in out_names:
            raise ValueError(
                f"network input transform name '{name}' is predicted; only "
                "input-only variables can be transformed"
            )


def apply_network_input_transforms(
    configs: list[NetworkInputTransformConfig],
    input_norm: TensorMapping,
    means: Mapping[str, torch.Tensor],
    stds: Mapping[str, torch.Tensor],
) -> TensorDict:
    """Transform normalized network inputs (see NetworkInputTransformConfig).

    Args:
        configs: The transforms.
        input_norm: Normalized network inputs.
        means: Normalization means, by name.
        stds: Normalization standard deviations, by name.
    """
    result = dict(input_norm)
    for config in configs:
        mean, std = means[config.name], stds[config.name]
        value = result[config.name]
        if config.transform == "log":
            assert config.reference is not None  # validated in __post_init__
            ref = config.reference
            physical = (value * std + mean).clamp(min=ref * 1e-6)
            transformed = ref * (1.0 + torch.log(physical / ref))
            result[config.name] = (transformed - mean) / std
        else:
            if config.reference is None:
                result[config.name] = torch.zeros_like(value)
            else:
                constant = (config.reference - mean) / std
                result[config.name] = torch.zeros_like(value) + constant
    return result
