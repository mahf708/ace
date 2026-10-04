import dataclasses
from typing import Literal

import torch

from fme.core.typing_ import TensorMapping


@dataclasses.dataclass
class ConstraintResidualLossConfig:
    """Penalty on a corrector's pre-correction constraint residual.

    A correction that enforces a constraint exactly makes the corrected output
    invariant to changes of the network's raw output along the direction it
    removes: for the ocean heat-content correction, a global factor on the
    temperatures in degC (``scaled_temperature``) or a multiple of the profile
    (``additive_profile``). A loss on the corrected output therefore has zero
    gradient along that direction, and the raw output is free to drift along
    it during training. This penalty, computed from the residual of the raw
    output before the correction, has a nonzero gradient along that direction
    and leaves the corrected output unchanged. It applies identically to every
    correction method that reports the residual.

    The penalty ``weight * mean((residual / scale) ** 2)`` (mean over samples)
    is added to the loss of every optimized step while training. While a
    ``corrector_disabled_epochs`` schedule skips the corrector in train mode,
    the penalty is skipped too: the uncorrected output is then trained on
    directly. The stepper must have a corrector that reports the residual;
    this is checked when the training stepper is built. In eval mode
    (validation) it is logged but not added to the loss, so validation losses
    stay comparable with runs that do not use it. Each step logs
    ``loss_step_<n>_constraint_<name>`` (the weighted penalty) and
    ``loss_step_<n>_constraint_<name>_rms`` (the residual's root mean square,
    in the residual's units).

    Parameters:
        weight: Nonnegative weight of the penalty relative to the step loss.
            Zero logs the residual without changing training.
        scale: Positive residual scale, in the residual's units. It has no
            default because a safe value depends on the corrector, the loss
            and the parent: small enough that the penalty's stiffness along
            the corrected-away direction at least matches the raw-output
            loss's, large enough that the penalty stays commensurate with the
            step loss at the residual expected at the start of training. For
            the ocean heat budget with an MSE on normalized outputs and
            weight 1 that is of order 1e5 W/m**2; a scale of 100 W/m**2 would
            turn a start residual of ~1e4 W/m**2 into a penalty of ~1e4
            against an MSE of ~0.1.
        name: The residual to penalize. ``"ocean_heat_content"`` is the global
            heat budget residual of the raw prediction, in W/m**2 of the
            corrector's masked area, reported by the ocean corrector when its
            ``ocean_heat_content_correction`` is configured.
    """

    weight: float
    scale: float
    name: Literal["ocean_heat_content"] = "ocean_heat_content"

    def __post_init__(self):
        if self.weight < 0:
            raise ValueError(f"weight must be nonnegative, got {self.weight}")
        if self.scale <= 0:
            raise ValueError(f"scale must be positive, got {self.scale}")

    def build(self) -> "ConstraintResidualLoss":
        return ConstraintResidualLoss(self.name, self.weight, self.scale)


class ConstraintResidualLoss:
    def __init__(self, name: str, weight: float, scale: float):
        self.name = name
        self.weight = weight
        self.scale = scale

    def __call__(
        self, constraint_residuals: TensorMapping
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            constraint_residuals: The step's pre-correction residuals, each of
                shape [n_samples].

        Returns:
            The weighted penalty (a scalar on the autograd graph) and the
            residual's root mean square over samples (detached).
        """
        if self.name not in constraint_residuals:
            raise ValueError(
                f"The constraint residual {self.name!r} was not reported by the "
                "corrector (available: "
                f"{sorted(constraint_residuals)}). It needs a corrector that "
                "reports it, e.g. an ocean corrector with "
                "ocean_heat_content_correction."
            )
        residual = constraint_residuals[self.name]
        mean_square = torch.mean((residual / self.scale) ** 2)
        rms = self.scale * torch.sqrt(mean_square.detach())
        return self.weight * mean_square, rms
