import dataclasses
import math
import os
from collections.abc import Callable, Mapping
from typing import Any, Literal

import torch

from fme.ace.registry.registry import ModuleConfig, ModuleSelector
from fme.core.dataset_info import DatasetInfo
from fme.core.distributed.distributed import Distributed
from fme.core.distributed.parameter_sharding import shard_parameter, spatial_shard
from fme.core.models.conditional_sfno.s2convolutions import validate_spectral_ratio
from fme.core.models.conditional_sfno.sfnonet import (
    Context,
    ContextConfig,
    SFNONetConfig,
    get_lat_lon_sfnonet,
    validate_uncheckpointed_filter_blocks,
)
from fme.core.rand import randn


def isotropic_noise(
    leading_shape: tuple[int, ...],
    lmax: int,  # length of the ℓ axis expected by isht (global)
    mmax: int,  # length of the m axis expected by isht (global)
    isht: Callable[[torch.Tensor], torch.Tensor],
    device: torch.device,
    return_alm: bool = False,
) -> torch.Tensor:
    # --- draw independent N(0,1) parts --------------------------------------
    coeff_shape = (*leading_shape, lmax, mmax)
    real = randn(coeff_shape, dtype=torch.float32, device=device)
    imag = randn(coeff_shape, dtype=torch.float32, device=device)
    imag[..., :, 0] = 0.0  # m = 0 ⇒ purely real

    # m > 0: make Re and Im each N(0,½)  → |a_{ℓ m}|² has variance 1
    sqrt2 = math.sqrt(2.0)
    real[..., :, 1:] /= sqrt2
    imag[..., :, 1:] /= sqrt2

    # --- global scale that makes Var[T(θ,φ)] = 1 ---------------------------
    scale = math.sqrt(4.0 * math.pi) / lmax  # (Unsöld theorem ⇒ L = lmax)
    alm = (real + 1j * imag) * scale

    # --- for distributed iSHT, slice to local spectral extent --------------
    l_slice, m_slice = Distributed.get_instance().get_local_slices((lmax, mmax))
    alm = alm[..., l_slice, m_slice]

    if return_alm:
        return alm
    return isht(alm)


def _noise_correlation_lmax() -> int:
    """Scale-selective noise memory (inference experiment, off by default).

    If the environment variable FME_NOISE_CORR_LMAX is set to L > 0 and the
    noise is isotropic, the AR(1) noise_temporal_correlation is applied only to
    the spherical-harmonic coefficients with degree l < L; coefficients with
    l >= L are drawn independently every step. Each coefficient keeps unit
    stationary variance, so the one-step noise distribution is unchanged.
    """
    return int(os.environ.get("FME_NOISE_CORR_LMAX", "0"))


def _inference_batch_chunk() -> int:
    """Samples per network call at inference (no grad); 0 = whole batch.

    Set with the environment variable FME_INFERENCE_BATCH_CHUNK (e.g. 1 to run
    ensemble members one at a time on a single GPU).
    """
    return int(os.environ.get("FME_INFERENCE_BATCH_CHUNK", "0"))


class NoiseConditionedModel(torch.nn.Module):
    """Wraps a context-based module with noise and optional label conditioning.

    Generates noise (gaussian by default, or isotropic via an inverse SHT)
    and optional positional embeddings (with label-position interaction),
    then calls the wrapped module with a fully populated Context.

    Args:
        conditional_model: An nn.Module with forward signature
            (x, context: Context).
        img_shape: Global spatial dimensions (lat, lon) of the input data.
        embed_dim_noise: Dimension of noise channels.
        embed_dim_pos: Dimension of learned positional embedding. 0 disables.
        n_labels: Number of distinct labels (input dimension for one-hot
            encoded labels). 0 disables label conditioning.
        label_embed_dim: Dimension of the learned label embedding space.
            When > 0, a Linear(n_labels, label_embed_dim) layer maps one-hot
            labels to a shared embedding before downstream conditioning.
            When 0, one-hot labels are used directly (legacy behavior).
        inverse_sht: Optional inverse spherical harmonic transform callable.
            If provided, isotropic noise is generated via SHT; otherwise
            gaussian noise is used.
        noise_scale: Factor multiplying the generated noise before the
            wrapped module sees it. 1.0 (default) leaves the noise unchanged.
            Values other than 1.0 put the noise outside the distribution the
            conditioning layers were trained on; intended for inference-time
            sensitivity tests.
        shard_spatial_parameters: Under spatial parallelism, store only this
            rank's tile of the positional embeddings.
        noise_temporal_correlation: Lag-one correlation rho of the noise
            between successive calls (forward steps). 0 (default) draws
            independent noise on every call. For 0 < rho <= 1 the noise is an
            AR(1) process, z_t = rho * z_{t-1} + sqrt(1 - rho**2) * eps_t,
            where eps_t is the noise drawn exactly as with rho = 0, so each
            z_t keeps its unit marginal variance; the first call (or any call
            whose batch shape or device differs from the previous one) starts
            from z_0 = eps_0. The previous noise is held in memory only (not
            in the state dict), so a new process, e.g. a restarted run, starts
            the process afresh; the coupled stepper also resets it when a
            rollout starts from a new initial condition (see
            ``reset_noise_temporal_state``), and keeps it from one coupled
            window to the next. Every call advances the process, so a
            multi-call step advances it once per call. Out of distribution for
            the trained noise conditioning; for inference-time tests, set via
            ``StepperOverrideConfig.noise_temporal_correlation``.

    The ``noise_group_size`` attribute (default 1, not a constructor argument
    and not saved in the state dict) makes consecutive groups of that many
    samples along the batch dimension share one noise draw (the first
    member's; the full tensor is still drawn, so random number consumption is
    unchanged). It matches the interleaved layout of
    ``repeat_interleave_batch_dim`` and is set temporarily by coupled
    training (see ``set_noise_group_size``).
    """

    def __init__(
        self,
        conditional_model: torch.nn.Module,
        img_shape: tuple[int, int],
        embed_dim_noise: int = 256,
        embed_dim_pos: int = 0,
        n_labels: int = 0,
        label_embed_dim: int = 0,
        inverse_sht: Callable[[torch.Tensor], torch.Tensor] | None = None,
        lmax: int = 0,
        mmax: int = 0,
        noise_scale: float = 1.0,
        shard_spatial_parameters: bool = False,
        noise_temporal_correlation: float = 0.0,
    ):
        super().__init__()
        self.conditional_model = conditional_model
        self.noise_scale = noise_scale
        self.noise_group_size = 1
        self.noise_temporal_correlation = noise_temporal_correlation
        # previous step's (unscaled) noise, carried for the AR(1) recursion
        self._previous_noise: torch.Tensor | None = None
        self.embed_dim = embed_dim_noise
        self.img_shape = img_shape
        self._inverse_sht = inverse_sht
        self._lmax = lmax
        self._mmax = mmax

        if label_embed_dim > 0 and n_labels == 0:
            raise ValueError("label_embed_dim > 0 requires n_labels > 0")

        if label_embed_dim > 0:
            self.label_embedding: torch.nn.Linear | None = torch.nn.Linear(
                n_labels, label_embed_dim
            )
            effective_label_dim = label_embed_dim
        else:
            self.label_embedding = None
            effective_label_dim = n_labels

        self.label_pos_embed: torch.nn.Parameter | None = None
        if embed_dim_pos != 0:
            self.pos_embed = torch.nn.Parameter(
                torch.zeros(
                    1, embed_dim_pos, img_shape[0], img_shape[1], requires_grad=True
                )
            )
            torch.nn.init.trunc_normal_(self.pos_embed, std=0.02)
            if effective_label_dim > 0:
                self.label_pos_embed = torch.nn.Parameter(
                    torch.zeros(
                        effective_label_dim,
                        embed_dim_pos,
                        img_shape[0],
                        img_shape[1],
                        requires_grad=True,
                    )
                )
                torch.nn.init.trunc_normal_(self.label_pos_embed, std=0.02)
        else:
            self.pos_embed = None

        # whether pos_embed/label_pos_embed hold only this rank's tile
        self._pos_embed_is_local = False
        if shard_spatial_parameters:
            for name in ("pos_embed", "label_pos_embed"):
                param = getattr(self, name)
                if param is None:
                    continue
                shard = spatial_shard(param.shape, split_shape=img_shape, dims=(-2, -1))
                shard_parameter(self, name, shard)
                self._pos_embed_is_local = shard is not None

    def forward(
        self, x: torch.Tensor, labels: torch.Tensor | None = None
    ) -> torch.Tensor:
        x = x.reshape(-1, *x.shape[-3:])
        group_size = self.noise_group_size
        if x.shape[0] % group_size != 0:
            raise ValueError(
                f"Batch size {x.shape[0]} is not divisible by "
                f"noise_group_size {group_size}."
            )
        corr_lmax = _noise_correlation_lmax()
        if (
            self._inverse_sht is not None
            and corr_lmax > 0
            and self._noise_temporal_correlation > 0.0
        ):
            alm = isotropic_noise(
                (x.shape[0], self.embed_dim),
                self._lmax,
                self._mmax,
                self._inverse_sht,
                device=x.device,
                return_alm=True,
            )
            if group_size != 1:
                alm = alm[::group_size].repeat_interleave(group_size, dim=0)
            alm = self._correlate_low_modes(alm, corr_lmax)
            noise = self._inverse_sht(alm)
            group_size = 1  # already applied
        elif self._inverse_sht is not None:
            noise = isotropic_noise(
                (x.shape[0], self.embed_dim),
                self._lmax,
                self._mmax,
                self._inverse_sht,
                device=x.device,
            )
        else:
            noise = randn(
                torch.Size([x.shape[0], self.embed_dim, *x.shape[-2:]]),
                device=x.device,
                dtype=x.dtype,
            )
        if group_size != 1:
            # The full tensor is drawn regardless, so random number consumption
            # does not depend on group_size; each group of consecutive samples
            # (interleaved ensemble layout) then reuses its first member's draw.
            noise = noise[::group_size].repeat_interleave(group_size, dim=0)
        if not (self._inverse_sht is not None and corr_lmax > 0
                and self._noise_temporal_correlation > 0.0):
            noise = self._correlate_in_time(noise)
        if self.noise_scale != 1.0:
            noise = noise * self.noise_scale

        if labels is not None and self.label_embedding is not None:
            labels = self.label_embedding(labels)

        if self._pos_embed_is_local:
            h_slice, w_slice = slice(None), slice(None)
        else:
            h_slice, w_slice = Distributed.get_instance().get_local_slices(
                self.img_shape
            )

        if self.pos_embed is not None:
            pos_local = self.pos_embed[..., h_slice, w_slice]
            if torch.is_grad_enabled():
                embedding_pos = pos_local.repeat(noise.shape[0], 1, 1, 1)
            else:
                # no copy at inference: every consumer reads it (1x1 convs, adds)
                embedding_pos = pos_local.expand(noise.shape[0], -1, -1, -1)
            if self.label_pos_embed is not None and labels is not None:
                label_local = self.label_pos_embed[..., h_slice, w_slice]
                label_embedding_pos = torch.einsum(
                    "bl, lpxy -> bpxy", labels, label_local
                )
                embedding_pos = embedding_pos + label_embedding_pos
        else:
            embedding_pos = None

        chunk = _inference_batch_chunk()
        if chunk > 0 and not torch.is_grad_enabled() and x.shape[0] > chunk:
            # Inference only: run the network on `chunk` samples at a time. The
            # noise (and its AR(1) state) was drawn above for the whole batch, so
            # random number consumption and each sample's noise are unchanged;
            # peak activation memory scales with `chunk` instead of the batch.
            outputs = []
            for i in range(0, x.shape[0], chunk):
                sl = slice(i, i + chunk)
                outputs.append(
                    self.conditional_model(
                        x[sl],
                        Context(
                            embedding_scalar=None,
                            embedding_pos=(
                                None if embedding_pos is None else embedding_pos[sl]
                            ),
                            labels=None if labels is None else labels[sl],
                            noise=noise[sl],
                        ),
                    )
                )
            return torch.cat(outputs, dim=0)
        return self.conditional_model(
            x,
            Context(
                embedding_scalar=None,
                embedding_pos=embedding_pos,
                labels=labels,
                noise=noise,
            ),
        )

    @property
    def noise_temporal_correlation(self) -> float:
        return self._noise_temporal_correlation

    @noise_temporal_correlation.setter
    def noise_temporal_correlation(self, rho: float) -> None:
        validate_noise_temporal_correlation(rho)
        self._noise_temporal_correlation = float(rho)
        self._previous_noise = None

    def reset_noise_state(self) -> None:
        """Forget the previous noise: the next call starts a new AR(1) path."""
        self._previous_noise = None

    def _correlate_low_modes(self, alm: torch.Tensor, corr_lmax: int) -> torch.Tensor:
        """AR(1) in time on the coefficients with degree l < corr_lmax only."""
        rho = self._noise_temporal_correlation
        previous = self._previous_noise
        l_slice, _ = Distributed.get_instance().get_local_slices(
            (self._lmax, self._mmax)
        )
        l_index = torch.arange(self._lmax, device=alm.device)[l_slice]
        low = (l_index < corr_lmax).view(-1, 1)  # (l, 1), broadcasts over m
        if (
            previous is None
            or previous.shape != alm.shape
            or previous.device != alm.device
        ):
            out = alm
        else:
            ar = rho * previous + math.sqrt(1.0 - rho * rho) * alm
            out = torch.where(low, ar, alm)
        self._previous_noise = out.detach()
        return out

    def _correlate_in_time(self, eps: torch.Tensor) -> torch.Tensor:
        rho = self._noise_temporal_correlation
        if rho == 0.0:
            return eps
        previous = self._previous_noise
        if (
            previous is None
            or previous.shape != eps.shape
            or previous.device != eps.device
        ):
            noise = eps
        else:
            noise = rho * previous + math.sqrt(1.0 - rho * rho) * eps
        self._previous_noise = noise.detach()
        return noise


def validate_noise_temporal_correlation(rho: float) -> None:
    if not 0.0 <= rho <= 1.0:
        raise ValueError(f"noise_temporal_correlation must be in [0, 1], got {rho}")


# Backward-compatible alias
NoiseConditionedSFNO = NoiseConditionedModel


def set_noise_scale(module: torch.nn.Module, noise_scale: float) -> int:
    """Set the noise scale of every NoiseConditionedModel within ``module``.

    The isinstance check is needed because the noise-conditioned wrapper can
    sit anywhere in a loaded stepper's module tree (e.g. under DDP or
    multi-call wrappers), and only it has a noise scale.

    Args:
        module: Module tree to search, e.g. a loaded stepper's modules.
        noise_scale: Factor multiplying the generated noise.

    Returns:
        The number of NoiseConditionedModel instances updated.
    """
    n_updated = 0
    for submodule in module.modules():
        if isinstance(submodule, NoiseConditionedModel):
            submodule.noise_scale = noise_scale
            n_updated += 1
    return n_updated


def set_noise_group_size(module: torch.nn.Module, group_size: int) -> int:
    """Set ``noise_group_size`` on every NoiseConditionedModel within
    ``module``, so each group of ``group_size`` consecutive batch samples
    shares a single noise draw.

    Returns:
        The number of NoiseConditionedModel instances updated.
    """
    if group_size < 1:
        raise ValueError(f"group_size must be positive, got {group_size}.")
    n_updated = 0
    for submodule in module.modules():
        if isinstance(submodule, NoiseConditionedModel):
            submodule.noise_group_size = group_size
            n_updated += 1
    return n_updated


def reset_noise_temporal_state(module: torch.nn.Module) -> int:
    """Forget the previous noise of every NoiseConditionedModel within
    ``module``, so the next call starts a new AR(1) path (see
    ``noise_temporal_correlation``). Called when a rollout starts from a new
    initial condition, so that one rollout's noise does not carry into the
    next one run by the same model in the same process.

    Returns:
        The number of NoiseConditionedModel instances reset.
    """
    n_reset = 0
    for submodule in module.modules():
        if isinstance(submodule, NoiseConditionedModel):
            submodule.reset_noise_state()
            n_reset += 1
    return n_reset


def set_noise_temporal_correlation(module: torch.nn.Module, rho: float) -> int:
    """Set the noise's lag-one temporal correlation of every
    NoiseConditionedModel within ``module``, and reset its AR(1) state.

    Args:
        module: Module tree to search, e.g. a loaded stepper's modules.
        rho: Lag-one correlation of the noise between successive calls.

    Returns:
        The number of NoiseConditionedModel instances updated.
    """
    validate_noise_temporal_correlation(rho)
    n_updated = 0
    for submodule in module.modules():
        if isinstance(submodule, NoiseConditionedModel):
            submodule.noise_temporal_correlation = rho
            n_updated += 1
    return n_updated


# this is based on the call signature of SphericalFourierNeuralOperatorNet at
# https://github.com/NVIDIA/modulus/blob/b8e27c5c4ebc409e53adaba9832138743ede2785/modulus/models/sfno/sfnonet.py#L292  # noqa: E501
@ModuleSelector.register("NoiseConditionedSFNO")
@dataclasses.dataclass
class NoiseConditionedSFNOBuilder(ModuleConfig):
    """
    Configuration for a noise-conditioned SFNO model.

    Noise is provided as conditioning input to conditional layer normalization.

    Attributes:
        filter_type: Type of filter to use.
        residual_filter_factor: Factor by which to downsample the residual.
        embed_dim: Dimension of the embedding.
        noise_embed_dim: Dimension of the noise embedding.
        noise_type: Type of noise to use for conditioning.
        context_pos_embed_dim: Dimension of the position embedding to use
            for conditioning.
        label_embed_dim: Dimension of the learned label embedding space.
            When > 0, a shared linear layer maps one-hot labels to this
            embedding dimension before downstream conditioning layers.
            When 0 (default), one-hot labels are used directly.
        global_layer_norm: Whether to reduce along the spatial domain when applying
            layer normalization.
        num_layers: Number of blocks (SFNO and MLP) in the model.
        use_mlp: Whether to use an MLP in the model.
        mlp_ratio: Ratio of the MLP hidden dimension
            to the embedding dimension.
        activation_function: Activation function to use.
        encoder_layers: Number of encoder layers in the model.
        pos_embed: Whether to use a position embedding.
        big_skip: Whether to use a big skip connection in the model.
        checkpointing: Whether to use checkpointing.
        data_grid: Grid type for spherical harmonic transforms.
        filter_residual: Whether to filter residual connections through a
            SHT round-trip. These will always be filtered if residual_filter_factor
            is not 1.
        filter_output: Whether to filter the output of the model through a
            SHT round-trip.
        local_blocks: List of block indices to use discrete-conditional
            convolution (DISCO) blocks, which apply local filters. See
            Ocampo et al. (2022)
            https://arxiv.org/abs/2209.13603 for more details.
        normalize_big_skip: Whether to normalize the big_skip connection.
        affine_norms: Whether to use element-wise affine parameters in the
            normalization layers.
        filter_num_groups: Number of groups to use in grouped convolutions
            for the spectral filter.
        lora_rank: Rank of the LoRA adaptations outside of spectral convolutions.
            0 (default) disables LoRA.
        lora_alpha: Strength of the LoRA adaptations outside of spectral convolutions.
            Defaults to lora_rank.
        spectral_lora_rank: Rank of the LoRA adaptations for spectral convolutions.
            0 (default) disables LoRA.
        spectral_lora_alpha: Strength of the LoRA adaptations for spectral convolutions.
            Defaults to spectral_lora_rank.
        filter_preserves_global_mean: If True, the spectral filter preserves
            the l=0 (global mean) spherical harmonic coefficient, so that
            global mean changes can only result from local operations
            (norms, MLPs, skip connections).
        spectral_ratio: Fraction of embed_dim that participates in the
            spectral filter's SHT and per-mode complex weight. When < 1, a
            Conv1x1 down-projection is applied before forward_transform and
            an up-projection after inverse_transform, reducing both the SHT
            cost and the size of the per-mode complex weight tensor. When
            filter_residual is enabled, the round-trip residual also passes
            through the projections. Only supported for filter_type='linear'
            and incompatible with local_blocks.
        clip_latent_global_means: If True, the per-channel spatial mean of
            the post-encoder latent representation is tracked during
            training and, in eval, the latent is shifted so that mean falls
            within the observed envelope (no-op when it already does).
            Bounds the global-mean of the latent the transformer blocks see
            at inference to the range observed in training.
        noise_scale: Factor multiplying the generated noise before the
            network uses it. 1.0 (default) leaves the noise unchanged. For an
            existing checkpoint, set it at inference through
            ``StepperOverrideConfig.noise_scale``.
        hard_thresholding_fraction: Fraction of the grid's spherical-harmonic
            modes the spectral filters keep (lmax = nlat * fraction). The
            per-mode weights scale with lmax, so at 0.25 deg (lmax 720) 0.5
            halves the spectral parameters; the grid itself, and every
            pointwise layer, stay at full resolution. It also band-limits
            isotropic noise (noise_type='isotropic'), which is drawn through
            the same inverse transform: the noise has no degrees l >= lmax.
        shard_spatial_parameters: Under spatial parallelism
            (``FME_DISTRIBUTED_BACKEND=model``), store on each rank only the
            parameter slices it uses, instead of a full replica: its range of
            spherical-harmonic degrees l of every spectral filter weight
            (polar split only; an azimuth split leaves l whole) and its tile
            of the positional embeddings. Those gradients are then complete
            on their rank, so they skip the sum over tiles. Initialization,
            training and checkpoints (always full tensors) are those of the
            unsharded model. No effect without spatial parallelism. Not
            supported with ``enable_automatic_mixed_precision`` or
            ``lr_tuning``.
        tf32_channel_mixing: Run the spectral filters' per-mode channel
            mixing (a complex matmul over channels at each (l, m)) on TF32
            tensor cores instead of fp32. Its rounding is relative to each
            mode, like the TF32 1x1 convolutions. The spherical harmonic
            transforms stay in fp32, where TF32 rounding would bury the weak
            small scales. Only for filter_type='linear'; no effect on CPU.
        uncheckpointed_filter_blocks: With checkpointing >= 3, the number of
            blocks, counting from the first, whose spectral filter is not
            recomputed in backward. Each such filter runs its transforms and
            their all-to-alls once, and keeps about three activations (its
            input, spectral coefficients and output; fewer below full
            harmonics) until backward. Use it where memory is spare, e.g.
            more tiles per sample. 0 (default) recomputes every filter.
    """

    filter_type: Literal["linear", "makani-linear"] = "linear"
    residual_filter_factor: int = 1
    embed_dim: int = 256
    noise_embed_dim: int = 256
    context_pos_embed_dim: int = 0
    label_embed_dim: int = 0
    noise_type: Literal["isotropic", "gaussian"] = "gaussian"
    global_layer_norm: bool = False
    num_layers: int = 12
    use_mlp: bool = True
    mlp_ratio: float = 2.0
    activation_function: str = "gelu"
    encoder_layers: int = 1
    pos_embed: bool = True
    big_skip: bool = True
    checkpointing: int = 0
    # healpix not supported due to assumptions about number of spatial dims
    data_grid: Literal["legendre-gauss", "equiangular"] = "legendre-gauss"
    filter_residual: bool = False
    filter_output: bool = False
    local_blocks: list[int] | None = None
    normalize_big_skip: bool = False
    affine_norms: bool = False
    filter_num_groups: int = 1
    lora_rank: int = 0
    lora_alpha: float | None = None
    spectral_lora_rank: int = 0
    spectral_lora_alpha: float | None = None
    filter_preserves_global_mean: bool = False
    spectral_ratio: float = 1.0
    clip_latent_global_means: bool = False
    noise_scale: float = 1.0
    hard_thresholding_fraction: float = 1.0
    shard_spatial_parameters: bool = False
    tf32_channel_mixing: bool = False
    uncheckpointed_filter_blocks: int = 0

    @classmethod
    def remove_deprecated_keys(cls, state: Mapping[str, Any]) -> dict[str, Any]:
        result = dict(state)
        # These three raised ValueError on non-default values; preserve that.
        if result.pop("factorization", None) is not None:
            raise ValueError("The 'factorization' parameter is no longer supported.")
        if result.pop("separable", False):
            raise ValueError("The 'separable' parameter is no longer supported.")
        operator_type = result.pop("operator_type", "dhconv")
        if operator_type != "dhconv":
            raise ValueError(
                "Only 'dhconv' operator_type is supported for "
                "NoiseConditionedSFNO models."
            )
        # Silently drop the remaining deprecated keys.
        for key in (
            "spectral_transform",
            "rank",
            "complex_network",
            "complex_activation",
            "spectral_layers",
        ):
            result.pop(key, None)
        return result

    def __post_init__(self):
        if not 0.0 < self.hard_thresholding_fraction <= 1.0:
            raise ValueError(
                "hard_thresholding_fraction must be in (0, 1], got "
                f"{self.hard_thresholding_fraction}"
            )
        if self.tf32_channel_mixing and self.filter_type != "linear":
            raise ValueError("tf32_channel_mixing requires filter_type='linear'")
        validate_uncheckpointed_filter_blocks(
            self.uncheckpointed_filter_blocks, self.num_layers, self.checkpointing
        )
        if self.context_pos_embed_dim > 0 and self.pos_embed:
            raise ValueError(
                "context_pos_embed_dim and pos_embed should not both be set"
            )
        validate_spectral_ratio(
            self.spectral_ratio,
            self.embed_dim,
            self.filter_num_groups,
            filter_type=self.filter_type,
            local_blocks=bool(self.local_blocks),
        )
        if self.noise_scale < 0:
            raise ValueError(f"noise_scale must be >= 0, got {self.noise_scale}")

    def build(
        self,
        n_in_channels: int,
        n_out_channels: int,
        dataset_info: DatasetInfo,
    ):
        dist = Distributed.get_instance()
        if self.shard_spatial_parameters and dist.has_spatial_parallelism:
            # Sharded parameters are not broadcast from rank 0 when the model
            # is wrapped for data parallelism, as replicated ones are, so
            # every rank must draw the same full initialization to keep its
            # slice of it: start all ranks from the root's random state.
            torch.set_rng_state(
                dist.scatter_object(torch.get_rng_state() if dist.is_root() else None)
            )
        n_labels = len(dataset_info.all_labels)
        if self.label_embed_dim > 0:
            effective_label_dim = self.label_embed_dim
        else:
            effective_label_dim = n_labels

        sfno_config = SFNONetConfig(
            embed_dim=self.embed_dim,
            filter_type=self.filter_type,
            global_layer_norm=self.global_layer_norm,
            num_layers=self.num_layers,
            use_mlp=self.use_mlp,
            mlp_ratio=self.mlp_ratio,
            activation_function=self.activation_function,
            encoder_layers=self.encoder_layers,
            pos_embed=self.pos_embed,
            big_skip=self.big_skip,
            checkpointing=self.checkpointing,
            filter_residual=self.filter_residual,
            filter_output=self.filter_output,
            local_blocks=self.local_blocks,
            normalize_big_skip=self.normalize_big_skip,
            affine_norms=self.affine_norms,
            filter_num_groups=self.filter_num_groups,
            lora_rank=self.lora_rank,
            lora_alpha=self.lora_alpha,
            spectral_lora_rank=self.spectral_lora_rank,
            spectral_lora_alpha=self.spectral_lora_alpha,
            filter_preserves_global_mean=self.filter_preserves_global_mean,
            spectral_ratio=self.spectral_ratio,
            clip_latent_global_means=self.clip_latent_global_means,
            hard_thresholding_fraction=self.hard_thresholding_fraction,
            shard_spatial_parameters=self.shard_spatial_parameters,
            tf32_channel_mixing=self.tf32_channel_mixing,
            uncheckpointed_filter_blocks=self.uncheckpointed_filter_blocks,
        )
        sfno_net = get_lat_lon_sfnonet(
            params=sfno_config,
            in_chans=n_in_channels,
            out_chans=n_out_channels,
            img_shape=dataset_info.img_shape,
            data_grid=self.data_grid,
            context_config=ContextConfig(
                embed_dim_scalar=0,
                embed_dim_pos=self.context_pos_embed_dim,
                embed_dim_noise=self.noise_embed_dim,
                embed_dim_labels=effective_label_dim,
            ),
        )
        if self.noise_type == "isotropic":
            inverse_sht = sfno_net.itrans_up
            lmax = inverse_sht.lmax
            mmax = inverse_sht.mmax
        else:
            inverse_sht = None
            lmax = 0
            mmax = 0
        return NoiseConditionedModel(
            sfno_net,
            embed_dim_noise=self.noise_embed_dim,
            embed_dim_pos=self.context_pos_embed_dim,
            n_labels=n_labels,
            label_embed_dim=self.label_embed_dim,
            img_shape=dataset_info.img_shape,
            inverse_sht=inverse_sht,
            lmax=lmax,
            mmax=mmax,
            noise_scale=self.noise_scale,
            shard_spatial_parameters=self.shard_spatial_parameters,
        )
