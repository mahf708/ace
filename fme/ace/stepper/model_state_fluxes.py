import dataclasses
from collections.abc import Collection, Iterable

import torch

from fme.ace.requirements import DataRequirements
from fme.core.ocean_surface_flux import (
    CombinedFluxConfig,
    build_sea_surface_ocean_data,
    canonical_sea_ice_fraction_name,
    open_water_fraction,
)
from fme.core.typing_ import TensorDict, TensorMapping


@dataclasses.dataclass
class ModelStateFluxConfig:
    """
    Configuration for ocean forcings built at every step from atmosphere
    fields read as data and the ocean's own current state, the way the
    coupler builds them in a coupled run.

    A precomputed forcing (e.g. a net heat flux with an emission term) holds
    the reference state's emission and open-water fraction, so in a
    multi-step training window every step after the first sees the reference
    SST and sea ice rather than the model's own. With this configured, each
    named forcing is instead computed at every step from the step's input
    state: the data at the first step, the model's own prediction afterwards.
    For each entry of ``combined_fluxes``::

        flux = o * (sum_k c_k * term_k + sst_emission_coefficient * SST**4)
        o = flux_fraction * (1 if SST > ice_free_sst_threshold
                             else clip(ocean_fraction / sea_surface_fraction, 0, 1))

    where the terms are data-only forcings taken at the flux's own time
    index (the next step for a next-step forcing), SST and the sea ice
    fraction come from the input state, and ``o`` is the coupler's
    open-water fraction (``OpenWaterFluxScalingConfig``), using the same
    shared functions as the coupler. ``o`` is applied only to the names in
    ``open_water_flux_scaling_names``.

    The named forcings are not read from data. Their terms, and the
    flux-fraction field, are loaded as data but are not network inputs.

    In a coupled run the coupler builds these forcings from the atmosphere
    (its ``combined_fluxes`` and ``open_water_flux_scaling``), so the coupled
    stepper switches this off for its ocean.

    Parameters:
        combined_fluxes: The forcings to build. Each ``name`` must be an
            input-only name of the ocean step; ``terms`` name data-only
            forcings (e.g. atmosphere window means) and their coefficients.
        ice_free_sst_threshold: SST above which the sea surface is treated
            as ice-free, in the units of the SST field.
        open_water_flux_scaling_names: Names among ``combined_fluxes`` that are
            multiplied by the open-water fraction. None (the default) scales
            all of them.
        sst_name: Name of the ocean's prognostic sea surface temperature.
        sea_ice_fraction_name: Name of the ocean's prognostic sea ice
            fraction, registered in OCEAN_FIELD_NAME_PREFIXES as
            ``sea_ice_fraction`` or ``ocean_sea_ice_fraction``.
        land_fraction_name: Name of the land fraction forcing, used for the
            sea surface fraction as in the coupler.
        atmosphere_flux_fraction_name: Optional data-only static field
            multiplied into the open-water fraction (0 under ice-shelf
            cavities); NaN is treated as 1, as in the coupler.
        coupled_term_names: Optional mapping from a term name to the
            atmosphere output it stands for in a coupled run (e.g.
            ``{"FSDS_atm": "FSDS"}``), used only to check that the coupler
            builds the same flux. Terms not listed keep their name.
    """

    combined_fluxes: list[CombinedFluxConfig]
    ice_free_sst_threshold: float
    open_water_flux_scaling_names: list[str] | None = None
    sst_name: str = "sst"
    sea_ice_fraction_name: str = "ocean_sea_ice_fraction"
    land_fraction_name: str = "LANDFRAC"
    atmosphere_flux_fraction_name: str | None = None
    coupled_term_names: dict[str, str] | None = None

    def __post_init__(self):
        if len(self.combined_fluxes) == 0:
            raise ValueError("ModelStateFluxConfig requires at least one flux.")
        names = [c.name for c in self.combined_fluxes]
        if len(set(names)) != len(names):
            raise ValueError(f"ModelStateFluxConfig flux names repeat: {names}")
        if self.open_water_flux_scaling_names is not None:
            unknown = set(self.open_water_flux_scaling_names).difference(names)
            if unknown:
                raise ValueError(
                    "open_water_flux_scaling_names must be combined flux names, "
                    f"but {sorted(unknown)} are not."
                )
        circular = set(self.term_names).intersection(names)
        if circular:
            raise ValueError(
                f"ModelStateFluxConfig terms {sorted(circular)} are themselves "
                "computed fluxes."
            )
        canonical_sea_ice_fraction_name(self.sea_ice_fraction_name)
        if self.coupled_term_names is not None:
            unknown = set(self.coupled_term_names).difference(self.term_names)
            if unknown:
                raise ValueError(
                    "coupled_term_names must map term names, but "
                    f"{sorted(unknown)} are not terms."
                )

    def coupled_terms(self, flux: CombinedFluxConfig) -> dict[str, float]:
        """The flux's terms under the atmosphere output names they stand for
        in a coupled run (see ``coupled_term_names``).
        """
        names = self.coupled_term_names or {}
        return {names.get(term, term): c for term, c in flux.terms.items()}

    @property
    def names(self) -> list[str]:
        """Names of the forcings computed from the model state."""
        return [c.name for c in self.combined_fluxes]

    @property
    def term_names(self) -> list[str]:
        names: list[str] = []
        for c in self.combined_fluxes:
            names.extend(t for t in c.terms if t not in names)
        return names

    @property
    def data_only_names(self) -> list[str]:
        """Names that must be loaded as data only for building the fluxes."""
        names = list(self.term_names)
        if self.atmosphere_flux_fraction_name is not None:
            names.append(self.atmosphere_flux_fraction_name)
        return names

    @property
    def _scaled_names(self) -> list[str]:
        if self.open_water_flux_scaling_names is None:
            return self.names
        return self.open_water_flux_scaling_names

    def validate_step_names(
        self,
        input_only_names: Collection[str],
        prognostic_names: Collection[str],
        input_names: Collection[str],
    ):
        not_inputs = set(self.names).difference(input_only_names)
        if not_inputs:
            raise ValueError(
                "ModelStateFluxConfig names must be input-only names of the step, "
                f"but {sorted(not_inputs)} are not."
            )
        for name in (self.sst_name, self.sea_ice_fraction_name):
            if name not in prognostic_names:
                raise ValueError(
                    f"ModelStateFluxConfig expected {name!r} to be a prognostic "
                    "variable of the step, but it is not."
                )
        if self.land_fraction_name not in input_names:
            raise ValueError(
                f"ModelStateFluxConfig land_fraction_name {self.land_fraction_name!r} "
                "is not an input of the step."
            )
        if (
            self.atmosphere_flux_fraction_name is not None
            and self.atmosphere_flux_fraction_name in input_names
        ):
            raise ValueError(
                "ModelStateFluxConfig atmosphere_flux_fraction_name "
                f"{self.atmosphere_flux_fraction_name!r} is an input of the step; "
                "it must be a data-only static field."
            )

    def update_data_names(self, names: Iterable[str]) -> list[str]:
        """Replace the computed names by the names they are built from."""
        computed = set(self.names)
        result = [n for n in names if n not in computed]
        result.extend(n for n in self.data_only_names if n not in result)
        return result

    def update_requirements(self, requirements: DataRequirements) -> DataRequirements:
        return dataclasses.replace(
            requirements, names=self.update_data_names(requirements.names)
        )

    def compute(
        self,
        state: TensorMapping,
        forcing: TensorMapping,
        time_index: int,
        next_step_names: Collection[str],
        time_dim: int = 1,
        names: Collection[str] | None = None,
    ) -> TensorDict:
        """Build the fluxes for the step starting from ``state``.

        Args:
            state: The step's input state, tensors without a time dimension.
            forcing: Forcing window data, tensors with a time dimension.
            time_index: Index into ``forcing`` of the step's input time; a
                next-step flux and its terms are taken at ``time_index + 1``.
            next_step_names: Names of next-step forcings.
            time_dim: Time dimension of ``forcing``.
            names: The fluxes to build; None (the default) builds all of them.

        Returns:
            The fluxes, without a time dimension.
        """
        sst = state[self.sst_name]
        sea_ice_fraction = state[self.sea_ice_fraction_name]
        flux_fraction = None
        if self.atmosphere_flux_fraction_name is not None:
            flux_fraction = torch.nan_to_num(
                forcing[self.atmosphere_flux_fraction_name].select(time_dim, 0),
                nan=1.0,
            )
        scaled_names = set(self._scaled_names)
        result: TensorDict = {}
        open_water: dict[int, torch.Tensor] = {}
        for c in self.combined_fluxes:
            if names is not None and c.name not in names:
                continue
            index = time_index + 1 if c.name in next_step_names else time_index
            terms = {t: forcing[t].select(time_dim, index) for t in c.terms}
            flux = c.combine(terms, sst)
            if c.name in scaled_names:
                if index not in open_water:
                    ocean_data = build_sea_surface_ocean_data(
                        sea_ice_fraction,
                        self.sea_ice_fraction_name,
                        forcing[self.land_fraction_name].select(time_dim, index),
                    )
                    fraction = open_water_fraction(
                        ocean_data, sst, self.ice_free_sst_threshold
                    )
                    if flux_fraction is not None:
                        fraction = fraction * flux_fraction
                    open_water[index] = fraction
                flux = flux * open_water[index]
            result[c.name] = flux
        return result

    def compute_series(
        self,
        data: TensorMapping,
        forcing: TensorMapping,
        next_step_names: Collection[str],
        time_dim: int = 1,
    ) -> TensorDict:
        """Build the fluxes over a time series of states, as the stepper does.

        The flux of the step starting at time index ``t`` is built from the
        state at ``t`` and is placed where the stepper reads that forcing:
        at ``t + 1`` for a next-step forcing and at ``t`` otherwise. So for a
        prediction with its initial condition prepended this reproduces the
        flux the network was given at every step, and for reference data the
        flux built from the reference states. Time indices that no state in
        ``data`` builds (the first one for a next-step forcing) are NaN.

        Args:
            data: States with a time dimension, holding the SST and sea ice
                fraction.
            forcing: Forcing data with the same time dimension, holding the
                terms, the land fraction and the flux-fraction field.
            next_step_names: Names of next-step forcings.
            time_dim: Time dimension of ``data`` and ``forcing``.

        Returns:
            The fluxes, with the time dimension of ``data``.
        """
        sst = data[self.sst_name]
        sea_ice_fraction = data[self.sea_ice_fraction_name]
        n_times = sst.shape[time_dim]
        lags = {name: 1 if name in next_step_names else 0 for name in self.names}
        missing = torch.full_like(sst.select(time_dim, 0), float("nan"))
        series: dict[str, list[torch.Tensor]] = {
            name: [missing] * lags[name] for name in self.names
        }
        for t in range(n_times):
            names = [name for name in self.names if t + lags[name] < n_times]
            if len(names) == 0:
                continue
            state = {
                self.sst_name: sst.select(time_dim, t),
                self.sea_ice_fraction_name: sea_ice_fraction.select(time_dim, t),
            }
            fluxes = self.compute(
                state,
                forcing,
                time_index=t,
                next_step_names=next_step_names,
                time_dim=time_dim,
                names=names,
            )
            for name, flux in fluxes.items():
                series[name].append(flux)
        return {
            name: torch.stack(values, dim=time_dim) for name, values in series.items()
        }
