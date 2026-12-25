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

Optional physics (all OFF by default; redesign/ceiling "stab2", 2026-12-24). With
``transport``, ``entrainment`` or ``damping`` set, an SST increment ``c`` is added
to the SST and, by mixed-layer overlap, to the layers inside h::

    c = [A(SST; a u0, kappa) - A_clim]                    stable transport anomaly
      + c_e [E(T, h, tau_k) - E_clim]                     entrainment anomaly
      - lambda(lat) (SST - SST_clim(start))               damping (ramped by latitude)

A is the change over the step of sub-stepped first-order upwind advection by
``a`` times the START-state 0-20 m velocity plus explicit diffusion ``kappa``
(CFL <= max_cfl, diffusion number <= max_diffusion_number; dry neighbours take the
cell's own value; periodic in longitude; no zonal advection or diffusion poleward
of ``polar_cutoff_lat``). E = -(|tau|/rho)^1.5 / (g alpha h^2) dt where the base of
the mixed layer is stratified (Kraus-Turner without buoyancy forcing), tau the
window-k stress on the ocean (``stress_sign`` * (TAUX, TAUY); CAM's TAUX is the
stress on the atmosphere). A_clim, E_clim and SST_clim(start) are time-only data
inputs (training climatologies, for the bin of the START label, stored at the
forcing time like slab_dsst_clim). lambda = extratropical_rate poleward of
extratropical_lat, tropical_rate equatorward of tropical_lat, linear in between.
Transport needs whole-domain halos: it refuses to run with spatial parallelism
(the ocean runs unsplit, or inside ``Distributed.spatially_replicated``).

With ``flus_from_start_sst`` the window-k FLUS (which E3SM computes with the
evolving SST, so it carries the target SST) is replaced over open water (start
sea-ice fraction < ``flus_open_water_max_ice``) by eps sigma (SST + offset)^4 +
(1 - eps) FLDS_k with the START SST; FLUS_prev is left as given.
"""

import dataclasses
import math

import torch

from fme.core.distributed import Distributed

from fme.core.corrector.state import CorrectorState
from fme.core.typing_ import TensorDict, TensorMapping


@dataclasses.dataclass
class SlabTransportConfig:
    """Stable anomaly transport of SST (see module docstring).

    Parameters:
        advection_coefficient: a, multiplying the start-state velocity.
        diffusivity: kappa (m2/s).
        zonal_velocity_name, meridional_velocity_name: start-state velocities (m/s).
        climatology_name: time-only forcing holding A_clim (K per step).
        max_cfl, max_diffusion_number, max_substeps: sub-stepping limits.
        polar_cutoff_lat: no zonal advection or diffusion poleward of this latitude.
    """

    advection_coefficient: float
    diffusivity: float
    zonal_velocity_name: str = "velocityZonalCoarsened_0"
    meridional_velocity_name: str = "velocityMeridionalCoarsened_0"
    climatology_name: str = "slab_transport_clim"
    max_cfl: float = 0.8
    max_diffusion_number: float = 0.2
    max_substeps: int = 200
    polar_cutoff_lat: float = 80.0


@dataclasses.dataclass
class SlabEntrainmentConfig:
    """Entrainment anomaly (see module docstring).

    Parameters:
        coefficient: c_e (2m of Kraus-Turner).
        zonal_stress_name, meridional_stress_name: window-k surface stress forcings.
        stress_sign: multiplies the stress forcings to give the stress on the ocean
            (-1 for CAM's TAUX/TAUY, which are the stress on the atmosphere).
        climatology_name: time-only forcing holding E_clim (K per step).
        g_alpha: g times the thermal expansion coefficient (m/s2/K).
        rho: sea-water density (kg/m3).
        zonal_stress_prev_name, meridional_stress_prev_name: optional
            previous-window (k-1) stress forcings. When both are set, the
            entrainment is driven by the smoothed stress
            ``(1 - prev_weight) * tau_k + prev_weight * tau_{k-1}`` (a 10-day
            mean for prev_weight 0.5), which damps the response to stress noise.
        prev_weight: weight of the previous window in the smoothed stress.
    """

    coefficient: float
    zonal_stress_name: str = "TAUX"
    meridional_stress_name: str = "TAUY"
    stress_sign: float = -1.0
    climatology_name: str = "slab_entr_clim"
    g_alpha: float = 9.81 * 2e-4
    rho: float = 1025.0
    zonal_stress_prev_name: str | None = None
    meridional_stress_prev_name: str | None = None
    prev_weight: float = 0.5

    def __post_init__(self):
        if (self.zonal_stress_prev_name is None) != (
            self.meridional_stress_prev_name is None
        ):
            raise ValueError(
                "Set both zonal_stress_prev_name and meridional_stress_prev_name, "
                "or neither."
            )
        if not 0.0 <= self.prev_weight <= 1.0:
            raise ValueError("prev_weight must be in [0, 1].")

    @property
    def smoothed(self) -> bool:
        return self.zonal_stress_prev_name is not None


@dataclasses.dataclass
class SlabDampingConfig:
    """Damping of the SST anomaly about a climatology at the start time.

    Parameters:
        extratropical_rate: fraction of the anomaly removed per step poleward of
            ``extratropical_lat``.
        tropical_rate: the same equatorward of ``tropical_lat``.
        tropical_lat, extratropical_lat: latitudes (deg) of the linear ramp.
        sst_climatology_name: time-only forcing holding SST_clim at the START
            time, in the units of the model's SST.
    """

    extratropical_rate: float
    tropical_rate: float = 0.0
    tropical_lat: float = 15.0
    extratropical_lat: float = 25.0
    sst_climatology_name: str = "slab_sst_clim_start"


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
        transport, entrainment, damping: optional physics (module docstring);
            None (default) = off.
        flus_from_start_sst: replace the window-k FLUS by the start-SST value over
            open water (module docstring).
        flus_emissivity: eps of the start-SST FLUS.
        flus_open_water_max_ice: start sea-ice fraction below which a cell is open
            water for the FLUS replacement.
        sst_kelvin_offset: added to the SST before sigma T^4 (0 when the SST is in K).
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
    transport: SlabTransportConfig | None = None
    entrainment: SlabEntrainmentConfig | None = None
    damping: SlabDampingConfig | None = None
    flus_from_start_sst: bool = False
    flus_emissivity: float = 0.9995
    flus_open_water_max_ice: float = 0.01
    sst_kelvin_offset: float = 0.0

    @property
    def has_physics(self) -> bool:
        return any(x is not None for x in (self.transport, self.entrainment, self.damping))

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
        if self.transport is not None:
            names.append(self.transport.climatology_name)
        if self.entrainment is not None:
            e = self.entrainment
            names += [e.zonal_stress_name, e.meridional_stress_name, e.climatology_name]
            if e.smoothed:
                names += [e.zonal_stress_prev_name, e.meridional_stress_prev_name]
        if self.damping is not None:
            names.append(self.damping.sst_climatology_name)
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


EARTH_RADIUS = 6.371e6
STEFAN_BOLTZMANN = 5.670374e-8


def _gradient_1d(x: torch.Tensor) -> torch.Tensor:
    """numpy.gradient of a 1-D tensor with unit spacing (central inside, one-sided at the ends)."""
    g = torch.empty_like(x)
    g[1:-1] = 0.5 * (x[2:] - x[:-2])
    g[0] = x[1] - x[0]
    g[-1] = x[-1] - x[-2]
    return g


def _neighbour_rows(a: torch.Tensor, wet: torch.Tensor, shift: int) -> torch.Tensor:
    """Value of the row neighbour (shift=+1: the row below index, i.e. j-1; -1: j+1);
    the cell's own value where the neighbour is dry or outside the domain."""
    r = torch.empty_like(a)
    ok = torch.zeros_like(wet)
    if shift == 1:
        r[..., 1:, :] = a[..., :-1, :]
        ok[..., 1:, :] = wet[..., :-1, :]
        r[..., 0, :] = a[..., 0, :]
    else:
        r[..., :-1, :] = a[..., 1:, :]
        ok[..., :-1, :] = wet[..., 1:, :]
        r[..., -1, :] = a[..., -1, :]
    return torch.where(ok, r, a)


def stable_transport(
    sst: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    wet: torch.Tensor,
    lat_deg: torch.Tensor,
    config: SlabTransportConfig,
    timestep_seconds: float,
) -> torch.Tensor:
    """Change of ``sst`` (..., lat, lon) over one step of sub-stepped first-order upwind
    advection by (a u, a v) plus explicit diffusion (module docstring). Computed in
    float64; returns 0 on dry cells. The number of sub-steps is chosen per sample."""
    dt = float(timestep_seconds)
    out_dtype = sst.dtype
    f64 = torch.float64
    wet = wet.to(torch.bool)
    nx = sst.shape[-1]
    latr = torch.deg2rad(lat_deg.to(device=sst.device, dtype=f64))
    cosl = torch.cos(latr)[:, None]
    dx = EARTH_RADIUS * cosl * (2 * math.pi / nx) * torch.ones(1, nx, dtype=f64, device=sst.device)
    dy = (EARTH_RADIUS * _gradient_1d(latr))[:, None] * torch.ones(1, nx, dtype=f64, device=sst.device)
    polar = (torch.abs(lat_deg.to(device=sst.device, dtype=f64)) <= config.polar_cutoff_lat)[:, None].expand(-1, nx)
    a = config.advection_coefficient
    U = torch.where(wet, torch.nan_to_num(a * u.to(f64)), torch.zeros((), dtype=f64, device=sst.device))
    V = torch.where(wet, torch.nan_to_num(a * v.to(f64)), torch.zeros((), dtype=f64, device=sst.device))
    sel = wet & polar
    batch = sst.shape[:-2]
    flat = lambda x: x.reshape(*batch, -1)  # noqa: E731
    neg = torch.full((), -1.0, dtype=f64, device=sst.device)
    cfl = flat(torch.where(sel, (U.abs() / dx + V.abs() / dy) * dt, neg)).amax(-1)
    dif = flat(torch.where(sel, config.diffusivity * dt * (1 / dx**2 + 1 / dy**2), neg)).amax(-1)
    n = torch.maximum(torch.ceil(cfl / config.max_cfl), torch.ceil(dif / config.max_diffusion_number))
    n = torch.clamp(torch.clamp(n, min=1.0), max=float(config.max_substeps))
    U = torch.where(polar, U, torch.zeros((), dtype=f64, device=sst.device))
    kap = torch.where(polar, torch.full((), config.diffusivity, dtype=f64, device=sst.device),
                      torch.zeros((), dtype=f64, device=sst.device))
    h = (dt / n)[..., None, None]
    T0 = torch.where(wet, sst.to(f64), torch.full((), float("nan"), dtype=f64, device=sst.device))
    T = T0.clone()
    for i in range(int(n.max().item())):
        active = (n > i)[..., None, None]
        Tf = torch.where(wet, T, torch.zeros((), dtype=f64, device=sst.device))
        Tw = torch.where(torch.roll(wet, 1, -1), torch.roll(Tf, 1, -1), Tf)
        Te = torch.where(torch.roll(wet, -1, -1), torch.roll(Tf, -1, -1), Tf)
        Ts = _neighbour_rows(Tf, wet, 1)
        Tn = _neighbour_rows(Tf, wet, -1)
        gx = torch.where(U > 0, Tf - Tw, Te - Tf) / dx
        gy = torch.where(V > 0, Tf - Ts, Tn - Tf) / dy
        lp = (Te + Tw - 2 * Tf) / dx**2 + (Tn + Ts - 2 * Tf) / dy**2
        Tnew = torch.where(wet, Tf + h * (-U * gx - V * gy + kap * lp), T0)
        T = torch.where(active, Tnew, T)
    return torch.nan_to_num(T - T0, nan=0.0).to(out_dtype)


def entrainment_term(
    temperatures: torch.Tensor,
    h: torch.Tensor,
    tau_x: torch.Tensor,
    tau_y: torch.Tensor,
    interfaces: torch.Tensor,
    config: SlabEntrainmentConfig,
    timestep_seconds: float,
) -> torch.Tensor:
    """Kraus-Turner entrainment SST change over the step (K), 0 where the base of the
    mixed layer is not stratified. temperatures: (n_levels, ...) with NaN where dry;
    tau_*: stress on the ocean."""
    n = temperatures.shape[0]
    centres = 0.5 * (interfaces[:n] + interfaces[1 : n + 1])
    wet = torch.isfinite(temperatures)
    nwet = wet.sum(0)
    shape = (n,) + (1,) * h.dim()
    deeper = (centres.reshape(shape).to(h.dtype) > h.unsqueeze(0)).to(torch.int8)
    istar = deeper.argmax(0) + 1
    istar = torch.minimum(istar, torch.clamp(nwet - 1, min=0))
    Tb = torch.gather(torch.nan_to_num(temperatures, nan=0.0), 0, istar.unsqueeze(0))[0]
    dTb = torch.where(nwet > 1, torch.clamp(temperatures[0] - Tb, min=0.0), torch.zeros_like(Tb))
    tmag = torch.hypot(tau_x, tau_y)
    e = -((tmag / config.rho) ** 1.5) / (config.g_alpha * h**2) * timestep_seconds * (dTb > 0)
    return torch.nan_to_num(e, nan=0.0, posinf=0.0, neginf=0.0)


def damping_weight(lat_deg: torch.Tensor, config: SlabDampingConfig) -> torch.Tensor:
    """Damping rate per latitude (lat,) with a linear ramp between the two latitudes."""
    span = config.extratropical_lat - config.tropical_lat
    w_trop = torch.clamp((config.extratropical_lat - torch.abs(lat_deg)) / span, 0.0, 1.0)
    return config.extratropical_rate * (1 - w_trop) + config.tropical_rate * w_trop


def physics_sst_increment(
    input_data: TensorMapping,
    forcing_data: TensorMapping,
    config: SlabHeatingConfig,
    timestep_seconds: float,
    temperatures: torch.Tensor,
    h: torch.Tensor,
    interfaces: torch.Tensor,
    sst_wet: torch.Tensor,
    lat_deg: torch.Tensor | None,
) -> torch.Tensor:
    """The optional-physics SST increment c (module docstring); 0 on dry cells."""
    sst = input_data[config.sst_name]
    f = forcing_data
    c = torch.zeros_like(sst)
    if (config.transport is not None or config.damping is not None) and lat_deg is None:
        raise ValueError("slab transport/damping need the grid latitudes (lat_deg)")
    if lat_deg is not None and lat_deg.shape[-1] != sst.shape[-2]:
        raise ValueError(
            f"slab physics: {lat_deg.shape[-1]} latitudes for a field with "
            f"{sst.shape[-2]} rows (spatially split fields are not supported)"
        )
    if config.transport is not None:
        Distributed.get_instance().require_no_spatial_parallelism(
            "slab transport needs whole-domain neighbours (no halo exchange); "
            "run the ocean unsplit or inside Distributed.spatially_replicated"
        )
        t = config.transport
        A = stable_transport(
            torch.where(sst_wet, sst, torch.full_like(sst, float("nan"))),
            input_data[t.zonal_velocity_name],
            input_data[t.meridional_velocity_name],
            sst_wet,
            lat_deg,
            t,
            timestep_seconds,
        )
        c = c + A - torch.nan_to_num(f[t.climatology_name], nan=0.0)
    if config.entrainment is not None:
        e = config.entrainment
        tx, ty = f[e.zonal_stress_name], f[e.meridional_stress_name]
        if e.smoothed:
            w = e.prev_weight
            tx = (1.0 - w) * tx + w * f[e.zonal_stress_prev_name]
            ty = (1.0 - w) * ty + w * f[e.meridional_stress_prev_name]
        tx = e.stress_sign * tx
        ty = e.stress_sign * ty
        E = entrainment_term(temperatures, h, tx, ty, interfaces, e, timestep_seconds)
        c = c + e.coefficient * (E - torch.nan_to_num(f[e.climatology_name], nan=0.0))
    if config.damping is not None:
        d = config.damping
        ssta = torch.nan_to_num(sst - f[d.sst_climatology_name], nan=0.0, posinf=0.0, neginf=0.0)
        lam = damping_weight(lat_deg.to(device=sst.device, dtype=sst.dtype), d)[:, None]
        c = c - lam * ssta
    return torch.where(sst_wet, c, torch.zeros_like(c))


def slab_increments(
    input_data: TensorMapping,
    forcing_data: TensorMapping,
    config: SlabHeatingConfig,
    timestep_seconds: float,
    wet: list[torch.Tensor | None] | None = None,
    lat_deg: torch.Tensor | None = None,
) -> TensorDict:
    """Increments the slab adds (keys: the layer temperatures and the SST).
    Depends only on the start state (input_data) and the forcings. ``wet`` (one
    mask per level, nonzero = ocean) marks dry cells explicitly: the stepper's
    input masking fills dry cells with a finite value before the corrector sees
    them, so finiteness alone cannot tell a filled dry cell from water.
    ``lat_deg`` (the grid's latitudes) is needed by the optional transport and
    damping only."""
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

    if config.flus_from_start_sst:
        ice0 = torch.nan_to_num(input_data[config.sea_ice_fraction_name], nan=0.0)
        t_start = input_data[config.sst_name] + config.sst_kelvin_offset
        eps = config.flus_emissivity
        flus_start = eps * STEFAN_BOLTZMANN * t_start**4 + (1 - eps) * f[config.lw_down_name]
        f = dict(f)
        f[config.lw_up_name] = torch.where(
            ice0 < config.flus_open_water_max_ice, flus_start, f[config.lw_up_name]
        )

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
    if config.has_physics:
        sst = input_data[config.sst_name]
        sst_wet = torch.isfinite(sst)
        if wet is not None and wet[0] is not None:
            sst_wet = sst_wet & (wet[0].to(sst.device) > 0)
        c = physics_sst_increment(
            input_data, f, config, dt, temps, h, interfaces, sst_wet, lat_deg
        )
        out[config.sst_name] = out[config.sst_name] + c
        for i in range(config.n_levels):
            a, b = interfaces[i], interfaces[i + 1]
            overlap = torch.clamp(torch.minimum(h, b) - a, min=0.0) / (b - a)
            name = f"{config.temperature_prefix}{i}"
            out[name] = out[name] + torch.where(
                torch.isfinite(levels[i]), overlap * c, torch.zeros_like(c)
            )
    return out


@dataclasses.dataclass
class SlabHeatingCorrection:
    """Adds the slab increments to the generated (residual) output."""

    config: SlabHeatingConfig
    timestep_seconds: float
    wet: list[torch.Tensor | None] | None = None
    lat_deg: torch.Tensor | None = None

    def __call__(
        self,
        input_data: TensorMapping,
        gen_data: TensorMapping,
        forcing_data: TensorMapping,
        corrector_state: CorrectorState | None,
    ) -> tuple[TensorDict, CorrectorState | None]:
        inc = slab_increments(
            input_data, forcing_data, self.config, self.timestep_seconds, self.wet, self.lat_deg
        )
        return {k: gen_data[k] + v for k, v in inc.items() if k in gen_data}, corrector_state
