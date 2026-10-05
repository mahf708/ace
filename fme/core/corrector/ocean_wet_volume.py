"""Prescribed per-level wet thickness for the ocean heat-content correction.

A depth coordinate built from ``idepth``, the layer mask and (optionally) a sea
floor depth ``deptho`` can only describe columns whose layers are full above
one partial bottom layer. A coarse grid cell that averages many native columns
of different depths, or that is partly land, has fractional wet volume on
several layers, which only a per-level thickness can represent. The thickness
here is the wet volume of each layer per unit total cell area [m], so it
includes the wet area fraction of the cell, consistent with surface fluxes that
are multiplied by the sea surface fraction.
"""

import dataclasses

import numpy as np
import torch
import xarray as xr

from fme.core.distributed import Distributed

WET_THICKNESS_PREFIX = "wet_thickness_"
# relative round-off allowed above a full layer
_LAYER_SPACING_RTOL = 1e-6


def load_wet_thickness(
    path: str, mask: torch.Tensor, layer_spacing: torch.Tensor | None = None
) -> torch.Tensor:
    """Read the per-level wet thickness [m] from a netCDF file.

    The file holds one time-independent ``(lat, lon)`` variable
    ``wet_thickness_<k>`` per layer ``k``, for exactly as many layers as the
    mask has. The result has the mask's shape, dtype and device, and is zero
    wherever the mask is zero. When the mask covers only this rank's spatial
    chunk, the global thickness is sliced to the same chunk.

    Args:
        path: Path of the netCDF file.
        mask: Layer mask, 1 on wet layers and 0 elsewhere, vertical last, with
            at least two spatial dimensions before the vertical.
        layer_spacing: Optional interface spacing of each layer [m], shape
            (n_levels,). A layer cannot hold more than its full volume, so a
            thickness above it (beyond round-off) is rejected, e.g. the wet
            fraction above 1 that a remap can produce.
    """
    n_levels = mask.shape[-1]
    with xr.open_dataset(path) as ds:
        names = [f"{WET_THICKNESS_PREFIX}{k}" for k in range(n_levels)]
        missing = [name for name in names if name not in ds.data_vars]
        if missing:
            raise ValueError(f"{path} is missing wet thickness variables {missing}")
        if f"{WET_THICKNESS_PREFIX}{n_levels}" in ds.data_vars:
            raise ValueError(
                f"{path} has more than the {n_levels} wet thickness levels of "
                "the depth coordinate"
            )
        for name in names:
            if "time" in ds[name].dims:
                raise ValueError(f"{name} in {path} must be time-independent")
        thickness = np.stack([ds[name].values for name in names], axis=-1)
    if not np.isfinite(thickness).all() or (thickness < 0).any():
        raise ValueError(f"wet thickness in {path} must be finite and nonnegative")
    if layer_spacing is not None:
        # checked on the global field, so every rank agrees
        spacing = layer_spacing.detach().cpu().numpy().astype(np.float64)
        ratio = thickness / spacing
        over = ratio > 1 + _LAYER_SPACING_RTOL
        if over.any():
            raise ValueError(
                f"wet thickness in {path} exceeds the layer's interface spacing "
                f"in {int(over.sum())} cell-layers (up to {ratio.max():.4f} times "
                "the spacing); a layer cannot hold more than its full volume"
            )
    if mask.dim() < 3:
        raise ValueError(
            "a prescribed wet thickness needs a layer mask with spatial "
            f"dimensions, got mask shape {tuple(mask.shape)}"
        )
    if thickness.shape[:-1] != tuple(mask.shape[-3:-1]):
        lat_slice, lon_slice = Distributed.get_instance().get_local_slices(
            thickness.shape[:-1]
        )
        thickness = thickness[lat_slice, lon_slice]
    if thickness.shape != tuple(mask.shape[-3:]):
        raise ValueError(
            f"wet thickness in {path} has shape {thickness.shape}, which does not "
            f"match the layer mask {tuple(mask.shape)}"
        )
    return torch.as_tensor(thickness, dtype=mask.dtype, device=mask.device) * mask


@dataclasses.dataclass
class PrescribedThicknessIntegral:
    """Depth integral over a prescribed per-level wet thickness.

    Same conventions as ``DepthCoordinate.depth_integral``: NaNs in the
    integrand count as zero, and the integral is NaN where the top layer is
    dry.

    Parameters:
        dz: Wet thickness of each layer [m], vertical last.
        mask: Layer mask, 1 on wet layers and 0 elsewhere, vertical last.
    """

    dz: torch.Tensor
    mask: torch.Tensor

    def depth_integral(self, integrand: torch.Tensor) -> torch.Tensor:
        if integrand.shape[-1] != self.dz.shape[-1]:
            raise ValueError(
                "The last dimension of integrand must match the number of "
                f"layers of the wet thickness. Got integrand.shape: "
                f"{integrand.shape} and dz.shape: {self.dz.shape}."
            )
        integral = (integrand * self.dz).nansum(dim=-1)
        mask_0 = self.mask.select(dim=-1, index=0).expand(integral.shape)
        return integral.where(mask_0 > 0, float("nan"))
