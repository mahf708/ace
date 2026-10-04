"""Surface flux construction shared by the coupler and the ocean stepper.

The coupled stepper builds the ocean's surface forcing from atmosphere
outputs and the ocean's own state (``fme.coupled.stepper``), and an
ocean-only stepper can build the same forcing from atmosphere fields read as
data and its own rolled-out state (``fme.ace.stepper.model_state_fluxes``).
Both use the functions here, so the two paths compute the flux identically.
"""

import dataclasses

import torch

from fme.core.ocean_data import OCEAN_FIELD_NAME_PREFIXES, OceanData
from fme.core.typing_ import TensorMapping


@dataclasses.dataclass
class CombinedFluxConfig:
    """
    Configuration for an ocean forcing computed as a weighted sum of
    atmosphere fields, e.g. a net surface heat flux for an ocean trained on
    one net flux instead of its separate terms.

    In a coupled run the terms are atmosphere outputs averaged over the ocean
    step. Without this, an ocean input that is not an atmosphere output falls
    through to the ocean's exogenous forcings and is read from the forcing
    dataset, so a coupled run would be driven by the reference flux rather
    than by the atmosphere. The combined forcing is built before any flux
    scaling; list ``name`` in ``open_water_flux_scaling.names`` to scale it
    like the other heat fluxes.

    ``name`` may also be an atmosphere output that the ocean takes as input;
    the combined value then replaces that output for the ocean only (the
    atmosphere and the other combined forcings still see the original). A
    zero coefficient supplies a zero field, e.g. for an ocean trained with a
    flux channel zeroed.

    An emission term can be added from the ocean's own state: the ocean's sea
    surface temperature at the start of the step, to the fourth power,
    times ``sst_emission_coefficient``. With ``name="FLUS"``,
    ``terms={"FLUS": 0.0}`` and a coefficient of 5.67e-8 the ocean's upward
    longwave becomes its own emission rather than the atmosphere's FLUS, which
    in E3SMv3 data is the coupler's emission from the target window's SST.
    Where the SST is NaN (land) the emission term is zero, and so is its
    gradient.

    Parameters:
        name: Ocean input-only name to supply, e.g. "hfds".
        terms: Mapping from atmosphere field names to coefficients, e.g.
            {"FSNS": 1, "FLDS": 1, "FLUS": -1, "LHFLX": -1, "SHFLX": -1} for
            the net heat flux into the ocean from EAM-signed fluxes.
        sst_emission_coefficient: Coefficient of the ocean's start-of-step
            SST to the fourth power, in flux units per SST unit**4 (e.g.
            -5.67e-8 W m-2 K-4 for a net flux into the ocean with SST in
            kelvin). Zero (the default) adds no emission term.
    """

    name: str
    terms: dict[str, float]
    sst_emission_coefficient: float = 0.0

    def __post_init__(self):
        if len(self.terms) == 0:
            raise ValueError("CombinedFluxConfig requires at least one term.")

    def combine(
        self,
        forcings_from_atmosphere: TensorMapping,
        sst: torch.Tensor | None = None,
    ) -> torch.Tensor:
        items = iter(self.terms.items())
        term, coefficient = next(items)
        total = coefficient * forcings_from_atmosphere[term]
        for term, coefficient in items:
            total = total + coefficient * forcings_from_atmosphere[term]
        if self.sst_emission_coefficient != 0.0:
            if sst is None:
                raise ValueError(
                    f"combined flux {self.name!r} has an emission term but no "
                    "sea surface temperature was given."
                )
            total = total + sst_emission(sst, self.sst_emission_coefficient)
        return total


def sst_emission(sst: torch.Tensor, coefficient: float) -> torch.Tensor:
    """``coefficient * sst**4``, zero where ``sst`` is NaN.

    The NaN cells are replaced before the power so that their gradient is
    zero rather than NaN (``nan_to_num`` of the product alone zeroes the
    value but backpropagates ``4 * NaN**3 * 0 = NaN``).
    """
    is_nan = torch.isnan(sst)
    safe_sst = torch.where(is_nan, torch.zeros_like(sst), sst)
    return torch.nan_to_num(coefficient * safe_sst**4, nan=0.0)


def canonical_sea_ice_fraction_name(name: str) -> str:
    """The OceanData field a sea ice fraction name is registered as: either
    ``sea_ice_fraction`` (per unit cell area) or ``ocean_sea_ice_fraction``
    (per unit sea surface area).
    """
    if name in OCEAN_FIELD_NAME_PREFIXES["sea_ice_fraction"]:
        return "sea_ice_fraction"
    elif name in OCEAN_FIELD_NAME_PREFIXES["ocean_sea_ice_fraction"]:
        return "ocean_sea_ice_fraction"
    raise ValueError(
        f"Expected {name} to be registered in OCEAN_FIELD_NAME_PREFIXES as a "
        "sea ice fraction."
    )


def build_sea_surface_ocean_data(
    sea_ice_fraction: torch.Tensor,
    sea_ice_fraction_name: str,
    land_fraction: torch.Tensor,
) -> OceanData:
    """OceanData holding the land fraction and the sea ice fraction (NaN
    filled with 0) under their canonical names.
    """
    return OceanData(
        {
            "land_fraction": land_fraction,
            canonical_sea_ice_fraction_name(sea_ice_fraction_name): torch.nan_to_num(
                sea_ice_fraction
            ),
        }
    )


def open_water_fraction(
    ocean_data: OceanData,
    sst: torch.Tensor,
    ice_free_sst_threshold: float,
) -> torch.Tensor:
    """Ice-free fraction of the sea surface, clipped to [0, 1].

    It is ``ocean_fraction / sea_surface_fraction`` where the cell has sea
    surface and 0 where it has none (all land), and 1 wherever ``sst``
    exceeds ``ice_free_sst_threshold`` (see ``OpenWaterFluxScalingConfig``).
    The denominator is replaced by 1 on all-land cells before dividing, so
    those cells pass a zero gradient instead of NaN (0/0) to the sea ice
    and land fractions.
    """
    sea_surface_fraction = ocean_data.sea_surface_fraction
    has_sea_surface = sea_surface_fraction > 0
    safe_denominator = torch.where(
        has_sea_surface,
        sea_surface_fraction,
        torch.ones_like(sea_surface_fraction),
    )
    fraction = torch.where(
        has_sea_surface,
        ocean_data.ocean_fraction / safe_denominator,
        torch.zeros_like(sea_surface_fraction),
    )
    fraction = torch.clip(fraction, min=0, max=1)
    return torch.where(
        sst > ice_free_sst_threshold,
        torch.ones_like(fraction),
        fraction,
    )
