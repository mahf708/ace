"""Physical slab heating for a hybrid ocean (arm S, 2026-12-23).

Each 5-day ocean step k-1 -> k (window-mean states), the slab adds the heating
implied by the surface heat flux ANOMALY to the network's (residual) output::

    Q'_j    = (FSNS_j - FSNS_clim_j) and (FLDS - FLUS - LHFLX - SHFLX)_j - Qns_clim_j
    Qbar    = (1 - ice_{k-1}) * 0.5 * (Q'_{k-1} + Q'_k)          (half-window rule)
    mixed layer (0..h):  dT_ml = [Qns_bar + Qsw_bar * (1 - R(h))] * dt / (rho cp h)
    below h:             layer [a, b] gets Qsw_bar * [R(max(a, h)) - R(b)] * dt / (rho cp (b - a))
    SST:                 + dC_k (climatological SST tendency, from data) + dT_ml

with R(z) = 0.58 exp(-z / 0.35) + 0.42 exp(-z / 23) the shortwave transmitted
below depth z (Jerlov type I two-band), h the mixed-layer depth diagnosed from
the START state's temperature profile (first depth, between layer centres, where
the temperature drops ``mld_threshold`` below layer 0; ``h_min``..``h_max``,
capped at the deepest wet interface), and ice the START sea-ice fraction. Layers
fully inside the mixed layer get dT_ml, a straddling layer the overlap fraction.

Every input is either the start state or a forcing (window k and window k-1
fluxes, climatologies): nothing depends on the target state. Window k-1 fluxes
are the ``<name>_prev`` forcings (shifted copies of the flux files in training;
in coupled runs the coupler's ``ocean_previous_window_names`` supplies the
previous coupled window). The climatologies (training years only) are
time-only fields read from data in both paths.
"""

import dataclasses

import torch

from fme.core.corrector.state import CorrectorState
from fme.core.typing_ import TensorDict, TensorMapping


@dataclasses.dataclass
class SlabHeatingConfig:
    """Configuration of the slab heating correction (see module docstring).

    Parameters:
        interfaces: Depths (m) of the layer interfaces of the temperature
            levels, top first (len = number of levels + 1).
        temperature_prefix: Prefix of the layer temperatures (``<prefix><i>``).
        n_levels: Number of temperature levels the slab may heat.
        sst_name: Name of the sea surface temperature.
        sea_ice_fraction_name: Name of the start-state sea-ice fraction.
        sw_name, lw_down_name, lw_up_name, latent_name, sensible_name: Surface
            flux names (W/m2; FSNS/FLDS down-positive, FLUS/LHFLX/SHFLX
            up-positive).
        prev_suffix: Suffix of the previous-window copies of the flux and
            climatology names.
        sw_clim_name, nonsw_clim_name: Climatologies of FSNS and of
            FLDS - FLUS - LHFLX - SHFLX for the window (W/m2).
        sst_tendency_clim_name: Climatological SST change over the step (K).
        mld_threshold: Temperature drop (K) defining the mixed-layer base.
        h_min, h_max: Bounds of the mixed-layer depth (m).
        rho_cp: Volumetric heat capacity of sea water (J/m3/K).
        half_window: Use 0.5 (Q'_{k-1} + Q'_k); if False use Q'_k only.
        apply_climatological_sst_tendency: Add dC_k to the SST.
    """

    interfaces: list[float]
    temperature_prefix: str = "temperatureCoarsened_"
    n_levels: int = 19
    sst_name: str = "sst"
    sea_ice_fraction_name: str = "ocean_sea_ice_fraction"
    sw_name: str = "FSNS"
    lw_down_name: str = "FLDS"
    lw_up_name: str = "FLUS"
    latent_name: str = "LHFLX"
    sensible_name: str = "SHFLX"
    prev_suffix: str = "_prev"
    sw_clim_name: str = "slab_fsns_clim"
    nonsw_clim_name: str = "slab_qnonsw_clim"
    sst_tendency_clim_name: str = "slab_dsst_clim"
    mld_threshold: float = 0.2
    h_min: float = 10.0
    h_max: float = 300.0
    rho_cp: float = 1025.0 * 3990.0
    half_window: bool = True
    apply_climatological_sst_tendency: bool = True

    def __post_init__(self):
        if len(self.interfaces) < self.n_levels + 1:
            raise ValueError(
                f"interfaces needs n_levels + 1 = {self.n_levels + 1} depths, "
                f"got {len(self.interfaces)}"
            )
        if any(b <= a for a, b in zip(self.interfaces, self.interfaces[1:])):
            raise ValueError("interfaces must increase strictly")

    @property
    def forcing_names(self) -> list[str]:
        """Every forcing the slab reads (window k and window k-1)."""
        base = [
            self.sw_name,
            self.lw_down_name,
            self.lw_up_name,
            self.latent_name,
            self.sensible_name,
            self.sw_clim_name,
            self.nonsw_clim_name,
        ]
        names = base + [self.sst_tendency_clim_name]
        if self.half_window:
            names += [n + self.prev_suffix for n in base]
        return names


def shortwave_transmission(z: torch.Tensor) -> torch.Tensor:
    """Fraction of net surface shortwave reaching depth z (Jerlov I, two-band)."""
    return 0.58 * torch.exp(-z / 0.35) + 0.42 * torch.exp(-z / 23.0)


def mixed_layer_depth(
    temperatures: torch.Tensor, interfaces: torch.Tensor, config: SlabHeatingConfig
) -> torch.Tensor:
    """temperatures: (n_levels, ...) start-state layer temperatures (NaN where dry).
    Returns h (...): the first depth, interpolated between layer centres, where
    the temperature has dropped ``mld_threshold`` below layer 0; h_min..h_max and
    at most the deepest wet interface. Where no level crosses, h = the deepest
    wet interface (capped at h_max)."""
    n = temperatures.shape[0]
    centres = 0.5 * (interfaces[:n] + interfaces[1 : n + 1])
    wet = torch.isfinite(temperatures)
    t = torch.nan_to_num(temperatures, nan=0.0)
    drop = t[0:1] - t  # (n, ...)
    # deepest wet interface
    bottom = torch.zeros_like(t[0])
    for i in range(n):
        bottom = torch.where(wet[i], interfaces[i + 1].to(t.dtype), bottom)
    h = torch.minimum(bottom, torch.full_like(bottom, config.h_max))
    found = torch.zeros_like(t[0], dtype=torch.bool)
    for i in range(1, n):
        cross = (~found) & wet[i] & wet[i - 1] & (drop[i] >= config.mld_threshold)
        a, b = drop[i - 1], drop[i]
        frac = (config.mld_threshold - a) / torch.clamp(b - a, min=1e-6)
        frac = torch.clamp(frac, 0.0, 1.0)
        h_cross = centres[i - 1] + frac * (centres[i] - centres[i - 1])
        h = torch.where(cross, h_cross.to(t.dtype), h)
        found = found | cross
    h = torch.clamp(h, min=config.h_min, max=config.h_max)
    h = torch.minimum(h, torch.clamp(bottom, min=config.h_min))
    return h


def slab_increments(
    input_data: TensorMapping,
    forcing_data: TensorMapping,
    config: SlabHeatingConfig,
    timestep_seconds: float,
    wet: list[torch.Tensor | None] | None = None,
) -> TensorDict:
    """Increments the slab adds (keys: the layer temperatures and the SST).
    Depends only on the start state (input_data) and the forcings. ``wet`` (one
    mask per level, nonzero = ocean) marks dry cells explicitly: the stepper's
    input masking fills dry cells with a finite value before the corrector sees
    them, so finiteness alone cannot tell a filled dry cell from water."""
    levels = []
    for i in range(config.n_levels):
        t = input_data[f"{config.temperature_prefix}{i}"]
        if wet is not None and wet[i] is not None:
            t = torch.where(wet[i].to(t.device) > 0, t, torch.full_like(t, float("nan")))
        levels.append(t)
    temps = torch.stack(levels)
    dtype = temps.dtype
    interfaces = torch.tensor(config.interfaces, dtype=dtype, device=temps.device)
    h = mixed_layer_depth(temps, interfaces, config)
    f = forcing_data

    def anomalies(suffix: str) -> tuple[torch.Tensor, torch.Tensor]:
        sw = f[config.sw_name + suffix] - f[config.sw_clim_name + suffix]
        ns = (
            f[config.lw_down_name + suffix]
            - f[config.lw_up_name + suffix]
            - f[config.latent_name + suffix]
            - f[config.sensible_name + suffix]
            - f[config.nonsw_clim_name + suffix]
        )
        return sw, ns

    sw_k, ns_k = anomalies("")
    if config.half_window:
        sw_p, ns_p = anomalies(config.prev_suffix)
        sw, ns = 0.5 * (sw_p + sw_k), 0.5 * (ns_p + ns_k)
    else:
        sw, ns = sw_k, ns_k
    ice = torch.clamp(torch.nan_to_num(input_data[config.sea_ice_fraction_name], nan=0.0), 0.0, 1.0)
    open_water = 1.0 - ice
    sw = torch.nan_to_num(sw, nan=0.0) * open_water
    ns = torch.nan_to_num(ns, nan=0.0) * open_water
    dt = timestep_seconds
    dT_ml = (ns + sw * (1.0 - shortwave_transmission(h))) * dt / (config.rho_cp * h)
    out: TensorDict = {}
    for i in range(config.n_levels):
        a, b = interfaces[i], interfaces[i + 1]
        overlap = torch.clamp(torch.minimum(h, b) - a, min=0.0) / (b - a)
        below_top = torch.maximum(h, a.expand_as(h))
        below = torch.clamp(
            shortwave_transmission(below_top) - shortwave_transmission(b.expand_as(h)),
            min=0.0,
        ) * (h < b)
        inc = overlap * dT_ml + sw * below * dt / (config.rho_cp * (b - a))
        name = f"{config.temperature_prefix}{i}"
        out[name] = torch.where(torch.isfinite(levels[i]), inc, torch.zeros_like(inc))
    sst_inc = dT_ml
    if config.apply_climatological_sst_tendency:
        sst_inc = sst_inc + torch.nan_to_num(f[config.sst_tendency_clim_name], nan=0.0)
    out[config.sst_name] = sst_inc
    return out


@dataclasses.dataclass
class SlabHeatingCorrection:
    """Adds the slab increments to the generated (residual) output."""

    config: SlabHeatingConfig
    timestep_seconds: float
    wet: list[torch.Tensor | None] | None = None

    def __call__(
        self,
        input_data: TensorMapping,
        gen_data: TensorMapping,
        forcing_data: TensorMapping,
        corrector_state: CorrectorState | None,
    ) -> tuple[TensorDict, CorrectorState | None]:
        inc = slab_increments(input_data, forcing_data, self.config, self.timestep_seconds, self.wet)
        return {k: gen_data[k] + v for k, v in inc.items() if k in gen_data}, corrector_state
