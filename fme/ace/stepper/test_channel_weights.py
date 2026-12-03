import pytest
import torch

import fme
from fme.ace.stepper.channel_weights import (
    DynamicChannelWeights,
    DynamicChannelWeightsConfig,
)
from fme.ace.stepper.single_module import TrainStepperConfig
from fme.core.loss import StepLossConfig

NAMES = ["a", "b", "c"]
DEVICE = fme.get_device()


def as_losses(*values: float) -> dict[str, torch.Tensor]:
    return {n: torch.tensor(v, device=DEVICE) for n, v in zip(NAMES, values)}


def test_update_follows_the_inverse_error():
    weights = DynamicChannelWeights(DynamicChannelWeightsConfig(window=4), NAMES)
    weights.update(as_losses(1.0, 0.5, 0.25))
    # (3 * 1 + 1 / loss) / 4
    for name, expected in zip(NAMES, (1.0, 1.25, 1.75)):
        assert weights.weights[name].item() == pytest.approx(expected)


def test_max_ratio_limits_the_weights():
    config = DynamicChannelWeightsConfig(window=1, max_ratio=20.0)
    weights = DynamicChannelWeights(config, NAMES)
    weights.update(as_losses(1.0, 1e-6, 0.0))
    for name, expected in zip(NAMES, (1.0, 20.0, 20.0)):
        assert weights.weights[name].item() == pytest.approx(expected)


def test_equal_errors_give_equal_weights_and_a_weighted_mean():
    weights = DynamicChannelWeights(DynamicChannelWeightsConfig(window=1), NAMES)
    losses = as_losses(0.5, 0.5, 0.25)
    weights.update(losses)
    # each channel then contributes a loss of one
    assert weights.weighted_mean(losses).item() == pytest.approx(1.0)


def test_state_round_trip_and_other_channels_rejected():
    config = DynamicChannelWeightsConfig()
    weights = DynamicChannelWeights(config, NAMES)
    weights.update(as_losses(1.0, 0.5, 0.1))
    other = DynamicChannelWeights(config, NAMES)
    other.load_state(weights.get_state())
    assert other.weights == weights.weights
    with pytest.raises(ValueError, match="other channels"):
        DynamicChannelWeights(config, ["x"]).load_state(weights.get_state())


@pytest.mark.parametrize("kwargs", [{"window": 0}, {"max_ratio": 0.5}])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        DynamicChannelWeightsConfig(**kwargs)


def test_rejected_with_fixed_weights():
    with pytest.raises(ValueError, match="loss.weights"):
        TrainStepperConfig(
            loss=StepLossConfig(weights={"a": 2.0}),
            dynamic_channel_weights=DynamicChannelWeightsConfig(),
        )
