"""Inference-only scaling of a network's residual (tendency) output.

Diagnostic switch (2026-12-24, coupled-diag2): inside ``residual_scale(s)`` every
``step_with_adjustments`` call multiplies the network's residual output of each
residual-stepped prognostic by ``s`` (in normalized space, after the residual
transform and before it is added to the input), so the step becomes
``input + s * network_residual`` and is then passed to the corrector as usual.
For a hybrid ocean whose corrector adds the physical slab heating, ``s = 0``
gives the pure slab step from the current state. Outside the context (the
default) nothing changes.

The coupled stepper enables it for the ocean from the environment
(``ocean_residual_scale_for_step``), only when ``FME_OCEAN_RESIDUAL_SCALE`` is
set:

- ``FME_OCEAN_RESIDUAL_SCALE``: the factor ``s`` (float).
- ``FME_OCEAN_RESIDUAL_SCALE_FROM``: optional ISO date-time; only ocean steps
  whose START time is at or after it are scaled (e.g. init + 5 days to switch
  the residual off after day 5). Unset: every step.
"""

import contextlib
import contextvars
import datetime
import os
from collections.abc import Iterator

_SCALE: contextvars.ContextVar[float | None] = contextvars.ContextVar(
    "fme_residual_scale", default=None
)

ENV_SCALE = "FME_OCEAN_RESIDUAL_SCALE"
ENV_FROM = "FME_OCEAN_RESIDUAL_SCALE_FROM"


def current_residual_scale() -> float | None:
    """The active residual scale, or None (no scaling)."""
    return _SCALE.get()


@contextlib.contextmanager
def residual_scale(scale: float | None) -> Iterator[None]:
    """Scale network residual outputs by ``scale`` inside the context
    (None: no scaling)."""
    token = _SCALE.set(None if scale is None else float(scale))
    try:
        yield
    finally:
        _SCALE.reset(token)


def _as_tuple(t) -> tuple[int, ...]:
    return (t.year, t.month, t.day, t.hour, t.minute, t.second)


def ocean_residual_scale_for_step(start_times) -> float | None:
    """The residual scale for an ocean step starting at ``start_times`` (one
    date-time per sample, cftime or datetime), from the environment; None when
    ``FME_OCEAN_RESIDUAL_SCALE`` is unset or the step starts before
    ``FME_OCEAN_RESIDUAL_SCALE_FROM``. All samples must agree."""
    raw = os.environ.get(ENV_SCALE)
    if raw is None or raw.strip() == "":
        return None
    scale = float(raw)
    start = os.environ.get(ENV_FROM)
    if start is None or start.strip() == "":
        return scale
    threshold = _as_tuple(datetime.datetime.fromisoformat(start.strip()))
    flags = {_as_tuple(t) >= threshold for t in list(start_times)}
    if len(flags) != 1:
        raise ValueError(
            f"{ENV_FROM}: samples of one ocean step fall on both sides of {start}"
        )
    return scale if flags.pop() else None
