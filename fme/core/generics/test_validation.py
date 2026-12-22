import pytest
import torch

from fme.core.ema import EMATracker
from fme.core.generics.test_trainer import TrainData, TrainStepper, ValidationAggregator
from fme.core.generics.validation import run_validation_loop


def test_run_validation_loop():
    stepper = TrainStepper()
    valid_data = TrainData(n_batches=3, shuffle=False)
    aggregator = ValidationAggregator(validation_loss=0.5)
    ema = EMATracker(stepper.modules, decay=0.9999)

    run_validation_loop(
        stepper=stepper,
        valid_data=valid_data,
        aggregator=aggregator,
        ema=ema,
        validate_using_ema=False,
    )

    assert stepper.validation_batches_seen == [0, 1, 2]
    logs = aggregator.get_logs(label="val")
    assert "val/mean/loss" in logs
    assert logs["val/mean/loss"] == 0.5


def test_run_validation_loop_with_ema():
    """When validate_using_ema=True, EMA params are applied during validation."""
    stepper = TrainStepper()
    valid_data = TrainData(n_batches=2, shuffle=False)
    aggregator = ValidationAggregator(validation_loss=0.3)

    # Set a non-zero weight so EMA differs from the initial zero weight
    stepper.modules[0].weight.data.fill_(1.0)
    ema = EMATracker(stepper.modules, decay=0.5)
    # Update EMA with current params, then change model weight
    ema(stepper.modules)
    stepper.modules[0].weight.data.fill_(2.0)

    weight_before = stepper.modules[0].weight.data.clone()

    run_validation_loop(
        stepper=stepper,
        valid_data=valid_data,
        aggregator=aggregator,
        ema=ema,
        validate_using_ema=True,
    )

    # After run_validation_loop, the original weights should be restored
    assert torch.allclose(stepper.modules[0].weight.data, weight_before)
    logs = aggregator.get_logs(label="val")
    assert "val/mean/loss" in logs


def test_run_validation_loop_without_ema():
    """When ema is None and validate_using_ema=False, validation still works."""
    stepper = TrainStepper()
    valid_data = TrainData(n_batches=2, shuffle=False)
    aggregator = ValidationAggregator(validation_loss=0.7)

    run_validation_loop(
        stepper=stepper,
        valid_data=valid_data,
        aggregator=aggregator,
        ema=None,
        validate_using_ema=False,
    )

    logs = aggregator.get_logs(label="val")
    assert logs["val/mean/loss"] == 0.7


@pytest.mark.parametrize("evaluate_all_steps", [False, True, None])
def test_run_validation_loop_evaluate_all_steps_passthrough(evaluate_all_steps):
    """The flag reaches stepper.train_on_batch; unset defaults to True."""
    stepper = TrainStepper()
    valid_data = TrainData(n_batches=2, shuffle=False)
    aggregator = ValidationAggregator(validation_loss=0.5)

    kwargs = (
        {} if evaluate_all_steps is None else {"evaluate_all_steps": evaluate_all_steps}
    )
    run_validation_loop(
        stepper=stepper,
        valid_data=valid_data,
        aggregator=aggregator,
        **kwargs,
    )

    expected = True if evaluate_all_steps is None else evaluate_all_steps
    assert stepper.validation_evaluate_all_steps_seen == [expected, expected]


def test_run_validation_loop_fixed_seed(monkeypatch):
    """FME_VALIDATION_SEED gives the same random draws in every validation,
    whatever the RNG history, and leaves the outer RNG state unchanged."""
    draws = []

    class DrawingStepper(TrainStepper):
        def train_on_batch(self, *args, **kwargs):
            draws.append(torch.rand(1).item())
            return super().train_on_batch(*args, **kwargs)

    def run():
        run_validation_loop(
            stepper=DrawingStepper(),
            valid_data=TrainData(n_batches=2, shuffle=False),
            aggregator=ValidationAggregator(validation_loss=0.5),
        )
        return draws[-2:]

    monkeypatch.setenv("FME_VALIDATION_SEED", "17")
    torch.manual_seed(1)
    first = run()
    after_first = torch.rand(1).item()
    torch.manual_seed(2)
    torch.rand(5)
    second = run()
    assert first == second
    torch.manual_seed(1)
    run()
    assert torch.rand(1).item() == after_first  # outer RNG restored
    monkeypatch.delenv("FME_VALIDATION_SEED")
    torch.manual_seed(2)
    assert run() != first
