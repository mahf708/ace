"""Training-time additive noise on forcings' network inputs (arm E of the ocean
SST-leak study, 2026-12-22).

An emulator can learn to read its own target from a forcing that depends on it
(e.g. an ocean reading SST from the latent heat flux). Adding noise to the
network input of such forcings during training makes that decoding unreliable
for all inputs at once, while the corrector, the loss and validation keep the
true values. Options mirror the inference-time ocean forcing perturbations of
hist-v2026.10.0-var (std, AR(1), spatial blur, zero global mean), here applied
in training.
"""

import dataclasses
import math

import torch
import torch.nn.functional as F

from fme.core.distributed import Distributed


@dataclasses.dataclass
class ForcingNoiseConfig:
    """Additive noise on one forcing's network input during training.

    At each rollout step the network input of ``name`` gets ``std * x`` added,
    where ``x`` is unit-variance noise per grid point: white, optionally
    blurred in space (Gaussian of ``smooth_sigma`` grid points, circular in
    longitude and reflected at the poles, rescaled to unit variance), AR(1)
    correlated across the steps of a rollout with ``ar1_rho``, and with its
    cos(latitude)-weighted global mean removed if ``zero_global_mean``. The
    ensemble members of a sample share the noise. Validation, inline inference
    and inference never add it.

    Parameters:
        name: An input-only forcing of the stepper.
        std: Standard deviation, in the forcing's units (e.g. W m-2).
        ar1_rho: AR(1) coefficient across rollout steps, in [0, 1).
        smooth_sigma: Spatial blur in grid points; 0 is none.
        zero_global_mean: Remove the global mean of the noise.
    """

    name: str
    std: float
    ar1_rho: float = 0.0
    smooth_sigma: float = 0.0
    zero_global_mean: bool = True

    def __post_init__(self):
        if not (math.isfinite(self.std) and self.std >= 0):
            raise ValueError(f"std must be finite and non-negative, got {self.std}")
        if not 0 <= self.ar1_rho < 1:
            raise ValueError(f"ar1_rho must be in [0, 1), got {self.ar1_rho}")
        if self.smooth_sigma < 0:
            raise ValueError(f"smooth_sigma must be >= 0, got {self.smooth_sigma}")


def validate_forcing_noise(configs: list[ForcingNoiseConfig], input_only_names) -> None:
    if not configs:
        return
    input_only_names = set(input_only_names)
    names = [c.name for c in configs]
    if len(set(names)) != len(names):
        raise ValueError(f"forcing_noise names must be unique, got {names}")
    for c in configs:
        if c.name not in input_only_names:
            raise ValueError(
                f"forcing_noise name {c.name!r} is not an input-only variable: "
                f"{sorted(input_only_names)}"
            )
    if configs:
        Distributed.get_instance().require_no_spatial_parallelism(
            "forcing_noise is not supported with spatial parallelism."
        )


def _blur_unit_variance(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Gaussian blur of [n, h, w] noise (circular in w, reflected in h), rescaled
    to unit variance per sample."""
    radius = max(1, int(math.ceil(3 * sigma)))
    k = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    kern = torch.exp(-0.5 * (k / sigma) ** 2)
    kern = kern / kern.sum()
    y = x.unsqueeze(1)
    y = F.pad(y, (radius, radius, 0, 0), mode="circular")
    y = F.conv2d(y, kern.view(1, 1, 1, -1))
    y = F.pad(y, (0, 0, radius, radius), mode="reflect")
    y = F.conv2d(y, kern.view(1, 1, -1, 1))
    y = y.squeeze(1)
    return y / y.std(dim=(-2, -1), keepdim=True).clamp_min(1e-12)


class ForcingNoise:
    """Draws the per-step noise of one rollout (state: the AR(1) memory)."""

    def __init__(self, configs: list[ForcingNoiseConfig], n_samples: int, n_ensemble: int):
        self._configs = configs
        self._n_samples = n_samples
        self._n_ensemble = n_ensemble
        self._prev: dict[str, torch.Tensor] = {}

    def add(self, input_forcing: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        result = dict(input_forcing)
        for c in self._configs:
            value = result[c.name]
            h, w = value.shape[-2], value.shape[-1]
            x = torch.randn(self._n_samples, h, w, device=value.device, dtype=value.dtype)
            if c.smooth_sigma > 0:
                x = _blur_unit_variance(x, c.smooth_sigma)
            prev = self._prev.get(c.name)
            if c.ar1_rho > 0 and prev is not None:
                x = c.ar1_rho * prev + math.sqrt(1.0 - c.ar1_rho**2) * x
            self._prev[c.name] = x
            delta = c.std * x
            if c.zero_global_mean:
                lat = torch.linspace(-90 + 90 / h, 90 - 90 / h, h, device=x.device, dtype=x.dtype)
                wt = torch.cos(torch.deg2rad(lat)).view(1, h, 1).expand_as(delta)
                delta = delta - (delta * wt).sum((-2, -1), keepdim=True) / wt.sum((-2, -1), keepdim=True)
            delta = torch.repeat_interleave(delta, self._n_ensemble, dim=0)
            # NaN (masked) points stay NaN; noise only where the input is finite
            result[c.name] = value + delta.view(value.shape[0], *([1] * (value.ndim - 3)), h, w)
        return result
