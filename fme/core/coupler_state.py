"""State the coupled stepper carries from one coupled step to the next.

Coupled inference runs a rollout in windows of ``coupled_steps_in_memory``
ocean steps, one ``CoupledStepper.predict`` call per window, and may resume it
from restart files in a new process. What the coupler remembers between ocean
steps therefore travels with the ocean's prognostic state
(``StepperState.coupler_state``), like the corrector state: it is returned
with each window's final state, passed back in with the next window's initial
condition and written to the restart files. An initial condition read from
data carries none, which starts a new rollout.
"""

from __future__ import annotations

import dataclasses

import torch

from fme.core.device import get_device

_PREVIOUS_WINDOW_MEANS = "previous_window_means"
_NOISE_AMPLITUDES = "forcing_noise_amplitudes"
_NOISE_GENERATORS = "forcing_noise_generators"
_PER_SAMPLE_FIELDS = (_PREVIOUS_WINDOW_MEANS, _NOISE_AMPLITUDES)


@dataclasses.dataclass
class CouplerState:
    """Per-rollout state of the coupler.

    Parameters:
        previous_window_means: For each name in
            ``CoupledStepperConfig.ocean_previous_window_names``, the window
            mean the coupler passed the ocean at the previous coupled step,
            shape ``(n_samples, <horizontal dims>)`` on the ocean grid. The
            ocean receives it as ``<name>_prev`` at the next step.
        forcing_noise_amplitudes: For each ``ocean_forcing_noise`` name, the
            AR(1) amplitudes of the last step, shape ``(n_samples, n_modes)``.
        forcing_noise_generators: For each ``ocean_forcing_noise`` name, the
            state of the CPU generator that draws its innovations
            (``torch.Generator.get_state``). One generator serves the whole
            batch, so it has no sample dimension.
    """

    previous_window_means: dict[str, torch.Tensor] = dataclasses.field(
        default_factory=dict
    )
    forcing_noise_amplitudes: dict[str, torch.Tensor] = dataclasses.field(
        default_factory=dict
    )
    forcing_noise_generators: dict[str, torch.Tensor] = dataclasses.field(
        default_factory=dict
    )

    def is_empty(self) -> bool:
        return not (
            self.previous_window_means
            or self.forcing_noise_amplitudes
            or self.forcing_noise_generators
        )

    def _map_per_sample(self, func) -> CouplerState:
        return CouplerState(
            previous_window_means={
                k: func(v) for k, v in self.previous_window_means.items()
            },
            forcing_noise_amplitudes={
                k: func(v) for k, v in self.forcing_noise_amplitudes.items()
            },
            # generator states stay on the CPU and are shared by the samples
            forcing_noise_generators=dict(self.forcing_noise_generators),
        )

    def to_device(self) -> CouplerState:
        device = get_device()
        return self._map_per_sample(lambda v: v.to(device))

    def to_cpu(self) -> CouplerState:
        return self._map_per_sample(lambda v: v.cpu())

    def pin_memory(self) -> CouplerState:
        return self._map_per_sample(lambda v: v.pin_memory())

    def select_sample_slice(self, sample_slice: slice) -> CouplerState:
        return self._map_per_sample(lambda v: v[sample_slice])

    def broadcast_ensemble(self, n_ensemble: int) -> CouplerState:
        return self._map_per_sample(
            lambda v: torch.repeat_interleave(v, n_ensemble, dim=0)
        )

    def sample_dim_size(self) -> int | None:
        for field in _PER_SAMPLE_FIELDS:
            for value in getattr(self, field).values():
                return value.shape[0]
        return None

    def has_shared_state(self) -> bool:
        """Whether it holds state without a sample dimension (a generator)."""
        return bool(self.forcing_noise_generators)

    @classmethod
    def concat_samples(cls, states: list[CouplerState]) -> CouplerState:
        """Concatenate per-sample states (no generators) along the samples."""
        if any(s.has_shared_state() for s in states):
            raise ValueError("Cannot concatenate states holding generators.")
        return cls(
            **{
                field: {
                    k: torch.cat([getattr(s, field)[k].cpu() for s in states])
                    for k in getattr(states[0], field)
                }
                for field in _PER_SAMPLE_FIELDS
            }
        )

    def to_state_dict(self) -> dict[str, torch.Tensor]:
        """Flat ``<field>.<name>`` keys, e.g. ``previous_window_means.FSNS``."""
        result: dict[str, torch.Tensor] = {}
        for field in (*_PER_SAMPLE_FIELDS, _NOISE_GENERATORS):
            for name, value in getattr(self, field).items():
                result[f"{field}.{name}"] = value
        return result

    @classmethod
    def from_state_dict(cls, state: dict[str, torch.Tensor]) -> CouplerState:
        fields: dict[str, dict[str, torch.Tensor]] = {
            field: {} for field in (*_PER_SAMPLE_FIELDS, _NOISE_GENERATORS)
        }
        for key, value in state.items():
            field, _, name = key.partition(".")
            if field not in fields or not name:
                raise ValueError(f"Unknown coupler state key {key!r}.")
            fields[field][name] = value
        return cls(**fields)

    def per_sample_state_keys(self) -> set[str]:
        """``to_state_dict`` keys with a leading per-sample dimension."""
        return {
            f"{field}.{name}"
            for field in _PER_SAMPLE_FIELDS
            for name in getattr(self, field)
        }
