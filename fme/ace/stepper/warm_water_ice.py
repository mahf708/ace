import dataclasses
import math

import torch

from fme.core.typing_ import TensorDict, TensorMapping


def freezing_excess(
    sst: torch.Tensor, salinity: torch.Tensor, freezing_point_slope: float
) -> torch.Tensor:
    """SST minus the salinity-dependent freezing point ``273.15 - slope * S``.

    Args:
        sst: Sea surface temperature in K.
        salinity: Surface salinity in psu.
        freezing_point_slope: Freezing point depression per psu, in K/psu.
    """
    return sst - (273.15 - freezing_point_slope * salinity)


@dataclasses.dataclass
class WarmWaterSeaIceConfig:
    """Training-only constraints against sea ice in water too warm to hold it.

    Two independent mechanisms, both off by default:

    - A penalty added to every step's loss: ``penalty_weight`` times the mean
      over finite (ocean) grid cells and samples of ``w * ice``, where ``ice``
      is the generated (corrected) sea-ice fraction and
      ``w = clamp((excess - margin) / ramp, 0, 1)`` with ``excess`` the
      generated SST minus the freezing point of the generated surface
      salinity (``273.15 - freezing_point_slope * S``). ``w`` is computed from
      detached fields, so the penalty can only be lowered by removing the ice,
      not by cooling or salting the water; only cells with positive ice
      fraction contribute gradient, so the raw output under the [0, 1] clamp
      in ice-free water is not pushed further.
    - Spurious-ice augmentation of the training initial condition: with
      probability ``perturb_probability`` per sample, patches of sea ice are
      added to the initial condition in cells that are ice-free in the data
      and whose excess over freezing exceeds ``perturb_min_excess``. The
      targets are unchanged (the data's ice-free state), so the network learns
      to remove ice it was handed in warm water instead of keeping it, which
      is the out-of-distribution state a free-running coupled model can reach.
      Patches are smooth blobs: a uniform random field on a coarse grid
      (spacing ``perturb_block`` cells) is bilinearly interpolated to the
      grid, and a cell receives ice with shape ``s = clamp(3 (1 - u / t), 0, 1)``
      where ``u`` is that field and ``t = perturb_block_fraction`` (so the
      covered fraction is well below ``t``; s is 1 in the blob interior and
      tapers to 0 at its edge). The ice is ``s * a`` with ``a`` a smooth field in
      U(perturb_ice_min, perturb_ice_max), and, if ``thickness_name`` is
      set, the per-unit-area volume is ``ice * h`` with ``h`` a smooth field
      in U(perturb_thickness_min, perturb_thickness_max) (m). Eligible cells
      are ice-free in the data, have an excess in
      (perturb_min_excess, perturb_max_excess] and lie poleward of
      ``perturb_min_abs_lat``. All ensemble members of a sample share the
      perturbation.

    Neither mechanism applies in validation, inline inference or inference.

    Parameters:
        sea_ice_fraction_name: Name of the sea-ice fraction variable.
        sst_name: Name of the sea surface temperature variable (K).
        salinity_name: Name of the surface salinity variable (psu).
        freezing_point_slope: Freezing point depression per psu (K/psu).
        margin: Excess over freezing (K) at which the penalty weight starts.
        ramp: Width (K) over which the penalty weight rises from 0 to 1.
        penalty_weight: Weight of the penalty in each step's loss. 0 disables.
        perturb_probability: Probability per training sample of the
            augmentation. 0 disables it.
        perturb_min_excess: Minimum data excess over freezing (K) of a cell
            that may receive spurious ice.
        perturb_max_excess: Maximum data excess over freezing (K) of a cell
            that may receive spurious ice, or None for no maximum.
        perturb_min_abs_lat: Minimum absolute latitude (degrees) of a cell
            that may receive spurious ice; 0 allows all latitudes.
        perturb_block: Spacing in grid cells of the coarse random fields.
        perturb_block_fraction: Threshold ``t`` of the blob shape (see
            above), in [0, 1].
        perturb_ice_min: Minimum spurious ice fraction.
        perturb_ice_max: Maximum spurious ice fraction.
        thickness_name: Name of the per-unit-area sea-ice volume variable
            given to the spurious ice, or None to leave it unchanged.
        perturb_thickness_min: Minimum spurious ice thickness (m).
        perturb_thickness_max: Maximum spurious ice thickness (m).
    """

    sea_ice_fraction_name: str = "ocean_sea_ice_fraction"
    sst_name: str = "sst"
    salinity_name: str = "salinityCoarsened_0"
    freezing_point_slope: float = 0.054
    margin: float = 4.0
    ramp: float = 2.0
    penalty_weight: float = 0.0
    perturb_probability: float = 0.0
    perturb_min_excess: float = 6.0
    perturb_max_excess: float | None = None
    perturb_min_abs_lat: float = 0.0
    perturb_block: int = 4
    perturb_block_fraction: float = 0.02
    perturb_ice_min: float = 0.1
    perturb_ice_max: float = 0.8
    thickness_name: str | None = "iceVolumeTotal"
    perturb_thickness_min: float = 0.3
    perturb_thickness_max: float = 1.5

    def __post_init__(self):
        for name in (
            "freezing_point_slope",
            "margin",
            "ramp",
            "penalty_weight",
            "perturb_min_excess",
        ):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if self.ramp <= 0:
            raise ValueError(f"ramp must be positive, got {self.ramp}")
        if self.penalty_weight < 0:
            raise ValueError(
                f"penalty_weight must be nonnegative, got {self.penalty_weight}"
            )
        for name in ("perturb_probability", "perturb_block_fraction"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value}")
        if not 0.0 < self.perturb_ice_min <= self.perturb_ice_max <= 1.0:
            raise ValueError(
                "need 0 < perturb_ice_min <= perturb_ice_max <= 1, got "
                f"{self.perturb_ice_min}, {self.perturb_ice_max}"
            )
        if not 0.0 <= self.perturb_thickness_min <= self.perturb_thickness_max:
            raise ValueError(
                "need 0 <= perturb_thickness_min <= perturb_thickness_max, got "
                f"{self.perturb_thickness_min}, {self.perturb_thickness_max}"
            )
        if (
            self.perturb_max_excess is not None
            and not self.perturb_max_excess > self.perturb_min_excess
        ):
            raise ValueError(
                "perturb_max_excess must exceed perturb_min_excess, got "
                f"{self.perturb_max_excess} <= {self.perturb_min_excess}"
            )
        if not 0.0 <= self.perturb_min_abs_lat < 90.0:
            raise ValueError(
                "perturb_min_abs_lat must be in [0, 90), got "
                f"{self.perturb_min_abs_lat}"
            )
        if self.perturb_block < 1:
            raise ValueError(f"perturb_block must be >= 1, got {self.perturb_block}")

    @property
    def penalty_enabled(self) -> bool:
        return self.penalty_weight > 0

    @property
    def perturb_enabled(self) -> bool:
        return self.perturb_probability > 0 and self.perturb_block_fraction > 0

    def required_names(self) -> list[str]:
        names = [self.sea_ice_fraction_name, self.sst_name, self.salinity_name]
        if self.perturb_enabled and self.thickness_name is not None:
            names.append(self.thickness_name)
        return names

    def penalty_weight_field(self, data: TensorMapping) -> torch.Tensor:
        """The penalty weight ``w`` in [0, 1], 0 where the excess is not finite."""
        excess = freezing_excess(
            data[self.sst_name].detach(),
            data[self.salinity_name].detach(),
            self.freezing_point_slope,
        )
        w = torch.clamp((excess - self.margin) / self.ramp, 0.0, 1.0)
        return torch.nan_to_num(w, nan=0.0)

    def penalty(self, gen: TensorMapping) -> torch.Tensor:
        """Unweighted penalty: mean over finite cells of ``w * ice`` (ice > 0)."""
        ice = gen[self.sea_ice_fraction_name]
        w = self.penalty_weight_field(gen)
        valid = torch.isfinite(ice) & torch.isfinite(gen[self.sst_name])
        positive = (ice.detach() > 0) & valid
        contribution = torch.where(positive, w * ice, torch.zeros_like(ice))
        n_valid = valid.sum().clamp(min=1)
        return contribution.sum() / n_valid

    def perturb(
        self,
        data: TensorMapping,
        lat: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> TensorDict:
        """Add spurious ice blobs to an initial condition.

        Args:
            data: Initial condition tensors of shape ``[sample, time, lat, lon]``.
            lat: Latitudes (degrees) of the grid rows, required when
                ``perturb_min_abs_lat`` > 0.
            generator: Optional random generator (on the data's device).

        Returns:
            A new mapping with the sea-ice fraction (and thickness) replaced;
            other entries are passed through unchanged.
        """
        out: TensorDict = dict(data)
        ice = data[self.sea_ice_fraction_name]
        n_sample, n_time, n_lat, n_lon = ice.shape
        device = ice.device
        excess = freezing_excess(
            data[self.sst_name], data[self.salinity_name], self.freezing_point_slope
        )
        excess_filled = torch.nan_to_num(excess, nan=-1.0e9)
        eligible = (
            torch.isfinite(ice)
            & torch.isfinite(excess)
            & (torch.nan_to_num(ice, nan=1.0) <= 0.0)
            & (excess_filled > self.perturb_min_excess)
        )
        if self.perturb_max_excess is not None:
            eligible = eligible & (excess_filled <= self.perturb_max_excess)
        if self.perturb_min_abs_lat > 0:
            if lat is None:
                raise ValueError("perturb_min_abs_lat > 0 requires the latitudes")
            poleward = lat.to(device).abs() >= self.perturb_min_abs_lat
            eligible = eligible & poleward[:, None]
        b = self.perturb_block
        n_clat, n_clon = n_lat // b + 2, n_lon // b + 2

        def smooth_uniform() -> torch.Tensor:
            u = torch.rand(
                (n_sample, 1, n_clat, n_clon), device=device, generator=generator
            )
            fine = torch.nn.functional.interpolate(
                u,
                size=((n_clat - 1) * b + 1, (n_clon - 1) * b + 1),
                mode="bilinear",
                align_corners=True,
            )
            return fine[..., :n_lat, :n_lon]

        t = self.perturb_block_fraction
        shape = torch.clamp(3.0 * (1.0 - smooth_uniform() / t), 0.0, 1.0)
        apply = (
            torch.rand((n_sample, 1, 1, 1), device=device, generator=generator)
            < self.perturb_probability
        )
        amplitude = (
            self.perturb_ice_min
            + (self.perturb_ice_max - self.perturb_ice_min) * smooth_uniform()
        )
        frac = shape * amplitude
        mask = eligible & apply & (shape > 0)
        out[self.sea_ice_fraction_name] = torch.where(mask, frac.to(ice.dtype), ice)
        if self.thickness_name is not None:
            vol = data[self.thickness_name]
            h = (
                self.perturb_thickness_min
                + (self.perturb_thickness_max - self.perturb_thickness_min)
                * smooth_uniform()
            )
            out[self.thickness_name] = torch.where(mask, (frac * h).to(vol.dtype), vol)
        return out
