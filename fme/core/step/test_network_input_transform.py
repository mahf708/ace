import math

import pytest
import torch

from fme.core.step.network_input_transform import (
    NetworkInputTransformConfig,
    apply_network_input_transforms,
    validate_network_input_transforms,
)

MEAN, STD = 4.0e-4, 5.0e-5


def _transformed(config: NetworkInputTransformConfig, physical: torch.Tensor):
    """Physical value the network sees for the given physical inputs."""
    norm = {"c": (physical - MEAN) / STD, "other": physical}
    out = apply_network_input_transforms(
        [config],
        norm,
        {"c": torch.tensor(MEAN, dtype=torch.float64)},
        {"c": torch.tensor(STD, dtype=torch.float64)},
    )
    assert out["other"] is norm["other"]  # other inputs untouched
    return out["c"] * STD + MEAN


def test_log_transform_matches_value_and_slope_at_reference_and_is_logarithmic():
    ref = 3.6e-4
    config = NetworkInputTransformConfig("c", "log", reference=ref)
    c = torch.tensor([ref, ref * (1 + 1e-6), 2 * ref, 4 * ref], dtype=torch.float64)
    seen = _transformed(config, c)
    torch.testing.assert_close(seen[0], c[0])
    slope = (seen[1] - seen[0]) / (c[1] - c[0])
    torch.testing.assert_close(slope, torch.ones_like(slope), atol=1e-5, rtol=0)
    # equal increments per doubling
    torch.testing.assert_close(seen[3] - seen[2], seen[2] - seen[0])
    torch.testing.assert_close(
        seen[2] - seen[0], torch.tensor(ref * math.log(2.0), dtype=torch.float64)
    )


def test_constant_transform_removes_the_input():
    c = torch.tensor([2e-4, 4e-4, 8e-4], dtype=torch.float64)
    seen = _transformed(NetworkInputTransformConfig("c", "constant"), c)
    torch.testing.assert_close(seen, torch.full_like(c, MEAN))
    seen = _transformed(NetworkInputTransformConfig("c", "constant", 3e-4), c)
    torch.testing.assert_close(seen, torch.full_like(c, 3e-4))


@pytest.mark.parametrize("reference", [None, 0.0, -1.0, float("inf")])
def test_log_transform_requires_positive_reference(reference):
    with pytest.raises(ValueError, match="positive finite reference"):
        NetworkInputTransformConfig("c", "log", reference=reference)


def test_validate_network_input_transforms():
    c = NetworkInputTransformConfig("c", "constant")
    validate_network_input_transforms([c], ["a", "c"], ["a"])
    with pytest.raises(ValueError, match="unique"):
        validate_network_input_transforms([c, c], ["a", "c"], ["a"])
    with pytest.raises(ValueError, match="not in in_names"):
        validate_network_input_transforms([c], ["a"], ["a"])
    with pytest.raises(ValueError, match="predicted"):
        validate_network_input_transforms([c], ["a", "c"], ["c"])
