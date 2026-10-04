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
from fme.core.corrector.atmosphere import AtmosphereCorrectorConfig
from fme.core.corrector.ocean import OCEAN_HEAT_CONTENT_RESIDUAL
from fme.core.corrector.output import CorrectorOutput
from fme.core.corrector.registry import CorrectorABC, CorrectorConfigABC
from fme.core.corrector.state import CorrectorState
from fme.core.dataset_info import DatasetInfo
from fme.core.loss import StepLossConfig
from fme.core.optimization import NullOptimization
from fme.core.registry.corrector import CorrectorSelector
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


@CorrectorSelector.register("test_mean_restoring")
@dataclasses.dataclass
class _MeanRestoringCorrectorConfig(CorrectorConfigABC):
    @property
    def constraint_residual_names(self) -> list[str]:
        return [OCEAN_HEAT_CONTENT_RESIDUAL]

    def _get_corrector(self, dataset_info: DatasetInfo) -> CorrectorABC:
        return _MeanRestoringCorrector()


class _RecordingOptimization(NullOptimization):
    """Keeps every accumulated loss on the graph, without stepping."""

    def __init__(self):
        super().__init__()
        self.losses: list[torch.Tensor] = []

    def accumulate_loss(self, loss: torch.Tensor):
        self.losses.append(loss)
        super().accumulate_loss(loss.detach())


def _get_stepper_config(
    corrector: AtmosphereCorrectorConfig | CorrectorSelector,
) -> StepperConfig:
    return StepperConfig(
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
                    corrector=corrector,
                )
            ),
        ),
    )


def _mean_restoring(corrector_disabled_epochs: int = 0) -> CorrectorSelector:
    return CorrectorSelector(
        type="test_mean_restoring",
        config={"corrector_disabled_epochs": corrector_disabled_epochs},
    )


def _get_train_stepper(
    constraint: ConstraintResidualLossConfig | None,
    corrector: AtmosphereCorrectorConfig | CorrectorSelector | None = None,
) -> tuple[TrainStepper, torch.nn.Parameter]:
    """Returns the train stepper and the shift parameter of its module."""
    if corrector is None:
        corrector = _mean_restoring()
    train_config = TrainStepperConfig(
        loss=StepLossConfig(type="MSE"), constraint_residual_loss=constraint
    )
    stepper = train_config.get_train_stepper(
        _get_stepper_config(corrector), get_dataset_info()
    )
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


@pytest.mark.parametrize(
    "corrector",
    [
        pytest.param(AtmosphereCorrectorConfig(), id="atmosphere"),
        pytest.param(
            CorrectorSelector(type="ocean_corrector", config={}),
            id="ocean_without_heat_content_correction",
        ),
    ],
)
def test_constraint_needs_a_corrector_that_reports_it(corrector):
    train_config = TrainStepperConfig(
        constraint_residual_loss=ConstraintResidualLossConfig(1.0, 1.0)
    )
    stepper_config = _get_stepper_config(corrector)
    with pytest.raises(ValueError, match="does not report it"):
        train_config.validate_stepper_config(stepper_config)
    with pytest.raises(ValueError, match="does not report it"):
        train_config.get_train_stepper(stepper_config, get_dataset_info())
    # without the constraint the same stepper is fine
    TrainStepperConfig().validate_stepper_config(stepper_config)


def test_ocean_corrector_reports_the_heat_content_residual_when_configured():
    without = CorrectorSelector(type="ocean_corrector", config={})
    assert without.constraint_residual_names == []
    with_correction = CorrectorSelector(
        type="ocean_corrector",
        config={
            "ocean_heat_content_correction": {"method": "scaled_temperature"},
            "corrector_disabled_epochs": 2,
        },
    )
    assert with_correction.constraint_residual_names == [OCEAN_HEAT_CONTENT_RESIDUAL]
    assert with_correction.disabled_epochs == 2


def test_constraint_is_skipped_while_the_corrector_is_disabled():
    data = _get_data(2)
    constraint = ConstraintResidualLossConfig(0.3, 0.2)
    key = f"loss_step_0_constraint_{OCEAN_HEAT_CONTENT_RESIDUAL}"
    stepper, _ = _get_train_stepper(constraint, _mean_restoring(1))
    baseline, _ = _get_train_stepper(None, _mean_restoring(1))
    for s in (stepper, baseline):
        s.set_epoch(1)
        s.set_train()
    # epoch 1, train mode: the corrector is skipped, and so is the penalty
    trained = stepper.train_on_batch(data, NullOptimization())
    assert not any("constraint" in k for k in trained.metrics)
    expected_loss = baseline.train_on_batch(data, NullOptimization()).metrics["loss"]
    torch.testing.assert_close(trained.metrics["loss"], expected_loss)
    # validation applies the corrector, so the residual is logged
    stepper.set_eval()
    assert key in stepper.train_on_batch(data, NullOptimization()).metrics
    # from epoch 2 on the penalty is applied in train mode
    stepper.set_epoch(2)
    stepper.set_train()
    penalty = stepper.train_on_batch(data, NullOptimization()).metrics[key]
    assert penalty.item() == pytest.approx(0.3 * (0.5 / 0.2) ** 2, rel=1e-5)
