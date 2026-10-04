import dataclasses

import dacite
import pytest
import torch

from fme.ace.data_loading.batch_data import BatchData
from fme.ace.stepper.single_module import (
    StepperConfig,
    TrainStepper,
    TrainStepperConfig,
)
from fme.ace.testing import get_batch_data
from fme.core.constraint_loss import ConstraintResidualLossConfig
from fme.core.corrector.ocean import OCEAN_HEAT_CONTENT_RESIDUAL
from fme.core.corrector.output import CorrectorOutput
from fme.core.corrector.registry import CorrectorABC
from fme.core.corrector.state import CorrectorState
from fme.core.loss import StepLossConfig
from fme.core.optimization import NullOptimization
from fme.core.registry.module import ModuleSelector
from fme.core.step import SingleModuleStepConfig, StepSelector
from fme.core.testing import get_dataset_info, trivial_network_and_loss_normalization
from fme.core.typing_ import TensorMapping


class _Shift(torch.nn.Module):
    """Adds a learnable constant: a raw-output change along the direction the
    mean-restoring corrector below removes."""

    def __init__(self):
        super().__init__()
        self.shift = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return x + 0.5 + self.shift


class _MeanRestoringCorrector(CorrectorABC):
    """Restores the input's spatial mean of "a" exactly, like a global budget
    correction, and reports the pre-correction residual (input mean minus raw
    mean) under the ocean heat content key."""

    def __call__(
        self,
        input_data: TensorMapping,
        gen_data: TensorMapping,
        forcing_data: TensorMapping,
        corrector_state: CorrectorState | None,
    ) -> CorrectorOutput:
        residual = input_data["a"].mean(dim=(-2, -1)) - gen_data["a"].mean(dim=(-2, -1))
        corrected = {**gen_data, "a": gen_data["a"] + residual[:, None, None]}
        return CorrectorOutput(
            corrected=corrected,
            constraint_residuals={OCEAN_HEAT_CONTENT_RESIDUAL: residual},
        )


class _RecordingOptimization(NullOptimization):
    """Keeps every accumulated loss on the graph, without stepping."""

    def __init__(self):
        super().__init__()
        self.losses: list[torch.Tensor] = []

    def accumulate_loss(self, loss: torch.Tensor):
        self.losses.append(loss)
        super().accumulate_loss(loss.detach())


def _get_train_stepper(
    constraint: ConstraintResidualLossConfig | None,
) -> tuple[TrainStepper, torch.nn.Parameter]:
    """Returns the train stepper and the shift parameter of its module."""
    config = StepperConfig(
        step=StepSelector(
            type="single_module",
            config=dataclasses.asdict(
                SingleModuleStepConfig(
                    builder=ModuleSelector(
                        type="prebuilt", config={"module": _Shift()}
                    ),
                    in_names=["a"],
                    out_names=["a"],
                    normalization=trivial_network_and_loss_normalization({"a"}),
                )
            ),
        ),
    )
    train_config = TrainStepperConfig(
        loss=StepLossConfig(type="MSE"), constraint_residual_loss=constraint
    )
    stepper = train_config.get_train_stepper(config, get_dataset_info())
    # private: inject a corrector without a config
    stepper._stepper._step_obj._corrector = _MeanRestoringCorrector()  # type: ignore[attr-defined]
    (shift,) = stepper.modules.parameters()
    return stepper, shift


def _get_data(n_steps: int) -> BatchData:
    torch.manual_seed(0)
    return get_batch_data(["a"], n_samples=3, n_time=n_steps + 1)


def _expected_penalties(weight: float, scale: float, n_steps: int) -> list[float]:
    """Hand computation: raw = input + 0.5 everywhere, so the residual is -0.5
    at every step of every sample (the corrector restores the mean)."""
    return [weight * (0.5 / scale) ** 2] * n_steps


def test_constraint_penalty_equals_hand_computation_and_is_optimized_in_train_mode():
    n_steps, weight, scale = 2, 0.3, 0.2
    data = _get_data(n_steps)
    stepper, _ = _get_train_stepper(ConstraintResidualLossConfig(weight, scale))
    expected = _expected_penalties(weight, scale, n_steps)
    key = f"constraint_{OCEAN_HEAT_CONTENT_RESIDUAL}"
    stepper.set_train()
    trained = stepper.train_on_batch(data, NullOptimization())
    for step in range(n_steps):
        penalty = trained.metrics[f"loss_step_{step}_{key}"].item()
        assert penalty == pytest.approx(expected[step], rel=1e-5)
        rms = trained.metrics[f"loss_step_{step}_{key}_rms"].item()
        assert rms == pytest.approx(0.5, rel=1e-5)
    unconstrained, _ = _get_train_stepper(None)
    unconstrained.set_train()
    baseline = unconstrained.train_on_batch(data, NullOptimization())
    assert not any("constraint" in k for k in baseline.metrics)
    assert trained.metrics["loss"].item() == pytest.approx(
        baseline.metrics["loss"].item() + sum(expected), rel=1e-5
    )
    # eval mode (validation): logged, not added to the loss
    stepper.set_eval()
    evaluated = stepper.train_on_batch(data, NullOptimization())
    torch.testing.assert_close(evaluated.metrics["loss"], baseline.metrics["loss"])
    penalty = evaluated.metrics[f"loss_step_0_{key}"].item()
    assert penalty == pytest.approx(expected[0], rel=1e-5)


def test_constraint_does_not_change_the_prediction():
    data = _get_data(2)
    constrained, _ = _get_train_stepper(ConstraintResidualLossConfig(1.0, 1.0))
    unconstrained, _ = _get_train_stepper(None)
    a = constrained.train_on_batch(data, NullOptimization()).gen_data["a"]
    b = unconstrained.train_on_batch(data, NullOptimization()).gen_data["a"]
    assert torch.equal(a, b)


@pytest.mark.parametrize("weight", [0.0, 0.5])
def test_constraint_gradient_along_the_corrected_away_direction(weight):
    """The corrector removes the learnable shift exactly, so the MSE alone has
    zero gradient along it; the constraint penalty does not."""
    stepper, shift = _get_train_stepper(ConstraintResidualLossConfig(weight, 0.1))
    stepper.set_train()
    optimization = _RecordingOptimization()
    stepper.train_on_batch(_get_data(2), optimization)
    (grad,) = torch.autograd.grad(sum(optimization.losses), shift)
    if weight == 0.0:
        assert grad.abs().item() < 1e-6
    else:
        # d/ds sum_steps weight * ((-0.5 - s) / 0.1)**2 at s = 0
        assert grad.item() == pytest.approx(2 * weight * 0.5 / 0.1**2 * 2, rel=1e-5)


def test_missing_residual_raises():
    stepper, _ = _get_train_stepper(ConstraintResidualLossConfig(1.0, 1.0))
    stepper._stepper._step_obj._corrector = None  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="was not reported by the corrector"):
        stepper.train_on_batch(_get_data(1), NullOptimization())


@pytest.mark.parametrize(
    "kwargs", [dict(weight=-1.0, scale=1.0), dict(weight=1.0, scale=0.0)]
)
def test_constraint_config_validation(kwargs):
    with pytest.raises(ValueError):
        ConstraintResidualLossConfig(**kwargs)


def test_old_train_stepper_config_loads_without_constraint():
    config = dacite.from_dict(
        TrainStepperConfig,
        {"loss": {"type": "MSE"}, "n_forward_steps": 4},
        config=dacite.Config(strict=True),
    )
    assert config.constraint_residual_loss is None
    new = dacite.from_dict(
        TrainStepperConfig,
        {"constraint_residual_loss": {"weight": 0.01, "scale": 5.0}},
        config=dacite.Config(strict=True),
    )
    assert new.constraint_residual_loss == ConstraintResidualLossConfig(
        weight=0.01, scale=5.0, name="ocean_heat_content"
    )
