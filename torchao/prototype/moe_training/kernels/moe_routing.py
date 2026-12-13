# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Fused MoE token routing, tile-aligned permutation, MXFP8 quantization, and
top-k combine powered by ``cuda.coop.cutlass``, with graceful PyTorch fallbacks
and ``torch.compile(fullgraph=True)`` / ``FakeTensor`` custom-op support.
"""

from typing import NamedTuple, Optional

import torch

from torchao.prototype.moe_training.kernels import coop_cutlass_utils
from torchao.prototype.moe_training.nvfp4_training.hadamard_utils import (
    DEFAULT_SIGN_VECTOR,
    _device_key,
    get_hadamard_matrix,
    get_rht_matrix,
)
from torchao.prototype.mx_formats.config import ScaleCalculationMode
from torchao.prototype.mx_formats.mx_tensor import MXTensor, to_mx
from torchao.prototype.mx_formats.utils import to_blocked
from torchao.quantization.quantize_.common import KernelPreference
from torchao.utils import ceil_div

_MAX_COOP_EXPERTS = 256


def get_default_rht_matrix(
    device: torch.device | str,
    sign_vector: tuple[int, ...] = DEFAULT_SIGN_VECTOR,
) -> torch.Tensor:
    """Return the ``(16, 16)`` ``bfloat16`` Random Hadamard Transform matrix on ``device``."""
    if torch.compiler.is_compiling():
        signs = torch.tensor(sign_vector, dtype=torch.bfloat16, device=device)
        return signs.unsqueeze(1) * get_hadamard_matrix(
            16, device=device, dtype=torch.bfloat16
        )
    return get_rht_matrix(
        tuple(int(v) for v in sign_vector),
        _device_key(device),
        torch.bfloat16,
        16,
    )


class MoERoutingMetadata(NamedTuple):
    """Device-resident routing indices and aligned group offsets for grouped GEMMs."""

    gather_indices: torch.Tensor
    scatter_indices: torch.Tensor
    num_tokens_per_expert: torch.Tensor
    padded_group_start_offsets: torch.Tensor
    padded_group_end_offsets: torch.Tensor
    top_k: int


def _normalize_scaling_mode(
    scaling_mode: str | ScaleCalculationMode,
) -> tuple[str, ScaleCalculationMode]:
    if isinstance(scaling_mode, ScaleCalculationMode):
        mode_enum = scaling_mode
        mode_str = scaling_mode.value.lower()
    else:
        mode_str = scaling_mode.lower()
        mode_enum = ScaleCalculationMode(mode_str)
    if mode_str not in ("rceil", "floor"):
        raise ValueError(
            f"Unsupported MXFP8 scaling_mode={scaling_mode!r}; expected 'rceil' or 'floor'"
        )
    return mode_str, mode_enum


def _should_use_coop(
    device: torch.device,
    kernel_preference: KernelPreference,
    *,
    num_experts: Optional[int] = None,
    require_coop: bool = False,
) -> bool:
    if require_coop:
        if device.type != "cuda":
            raise NotImplementedError(
                f"cuda.coop.cutlass kernels require a CUDA tensor, got {device}"
            )
        coop_cutlass_utils.raise_if_coop_cutlass_unavailable("coop_moe")
        if num_experts is not None and not (1 <= num_experts <= _MAX_COOP_EXPERTS):
            raise ValueError(
                f"coop_moe_route_indices supports 1 <= num_experts <= {_MAX_COOP_EXPERTS}, "
                f"got {num_experts}"
            )
        return True

    if kernel_preference == KernelPreference.EMULATED:
        return False
    if device.type != "cuda":
        return False
    if num_experts is not None and not (1 <= num_experts <= _MAX_COOP_EXPERTS):
        return False
    return coop_cutlass_utils.coop_cutlass_kernels_available()


# =============================================================================
# Pure-PyTorch Reference & Graceful Fallback Implementations (fullgraph-clean)
# =============================================================================


def torch_moe_route_indices(
    expert_ids: torch.Tensor,
    num_experts: int,
    alignment: int = 128,
    min_expert_size: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized, sync-free PyTorch fallback for ``moe_route_indices``."""
    if num_experts <= 0:
        raise ValueError(f"num_experts must be >= 1, got {num_experts}")
    if alignment <= 0:
        raise ValueError(f"alignment must be >= 1, got {alignment}")
    if min_expert_size < 0:
        raise ValueError(f"min_expert_size must be >= 0, got {min_expert_size}")
    if expert_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"expert_ids must be int32 or int64, got {expert_ids.dtype}")

    flat = expert_ids.reshape(-1)
    R = flat.shape[0]
    eff_extra = max(alignment, ceil_div(min_expert_size, alignment) * alignment)
    max_len = ((R + num_experts * eff_extra + alignment - 1) // alignment) * alignment

    flat_i64 = flat.to(torch.int64)
    valid = (flat_i64 >= 0) & (flat_i64 < num_experts)
    safe_keys = torch.where(valid, flat_i64, num_experts)
    counts_ext = torch.zeros((num_experts + 1,), dtype=torch.int32, device=flat.device)
    ones = torch.ones((R,), dtype=torch.int32, device=flat.device)
    counts_ext.scatter_add_(0, safe_keys, ones)
    counts = counts_ext[:num_experts]

    sorted_pos = torch.argsort(safe_keys, stable=True).to(torch.int32)
    unpadded_ends = torch.cumsum(counts_ext, dim=0, dtype=torch.int32)
    unpadded_starts = unpadded_ends - counts_ext

    eff = torch.clamp_min(counts, min_expert_size)
    padded_sizes = ((eff + alignment - 1) // alignment) * alignment
    padded_ends = torch.cumsum(padded_sizes, dim=0, dtype=torch.int32)
    padded_starts = padded_ends - padded_sizes

    sorted_pos_i64 = sorted_pos.to(torch.int64)
    sorted_keys = safe_keys[sorted_pos_i64]
    valid_sorted = sorted_keys < num_experts
    clamped_experts = torch.clamp(sorted_keys, max=num_experts - 1)
    intra_rank = (
        torch.arange(R, dtype=torch.int32, device=flat.device)
        - unpadded_starts[sorted_keys]
    )
    dst_for_sorted = torch.where(
        valid_sorted,
        padded_starts[clamped_experts] + intra_rank,
        max_len,
    )

    gather_ext = torch.full((max_len + 1,), -1, dtype=torch.int32, device=flat.device)
    gather_ext[dst_for_sorted.to(torch.int64)] = sorted_pos
    gather_indices = gather_ext[:max_len]
    scatter_indices = torch.empty((R,), dtype=torch.int32, device=flat.device)
    scatter_indices[sorted_pos_i64] = torch.where(valid_sorted, dst_for_sorted, -1)

    return gather_indices, scatter_indices, counts, padded_starts, padded_ends


def torch_moe_permute_pad(
    x: torch.Tensor,
    gather_indices: torch.Tensor,
    top_scores: Optional[torch.Tensor] = None,
    padded_group_end_offsets: Optional[torch.Tensor] = None,
    top_k: int = 1,
    zero_slack_tail: bool = False,
) -> torch.Tensor:
    """Vectorized, sync-free PyTorch fallback for ``moe_permute_pad``."""
    del padded_group_end_offsets, zero_slack_tail
    if x.ndim != 2:
        raise ValueError(f"x must be 2D (num_tokens, K), got {x.shape}")
    if x.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(f"x must be bfloat16 or float32, got {x.dtype}")

    num_tokens, K = x.shape
    M_padded = gather_indices.shape[0]
    if M_padded == 0 or num_tokens == 0:
        return x.new_zeros((M_padded, K))

    total_routed = num_tokens * top_k
    valid = (gather_indices >= 0) & (gather_indices < total_routed)
    safe_r = torch.where(valid, gather_indices, 0).to(torch.int64)
    safe_src = torch.div(safe_r, top_k, rounding_mode="floor")
    gathered = x[safe_src]

    if top_scores is not None:
        scores_flat = top_scores.reshape(-1)
        s = scores_flat[safe_r].to(torch.float32).unsqueeze(-1)
        gathered = (gathered.to(torch.float32) * s).to(x.dtype)

    return torch.where(valid.unsqueeze(-1), gathered, torch.zeros_like(gathered))


def torch_moe_permute_quantize_mxfp8(
    x: torch.Tensor,
    gather_indices: torch.Tensor,
    top_scores: Optional[torch.Tensor] = None,
    padded_group_end_offsets: Optional[torch.Tensor] = None,
    top_k: int = 1,
    scaling_mode: str = "rceil",
    blocked_scale_output: bool = True,
    round_scaled_to_bf16: bool = True,
    zero_slack_tail: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """PyTorch fallback for ``moe_permute_quantize_mxfp8`` using ``to_mx``."""
    del padded_group_end_offsets, zero_slack_tail
    _, mode_enum = _normalize_scaling_mode(scaling_mode)
    num_tokens, K = x.shape
    if K % 32 != 0:
        raise ValueError(f"K must be divisible by 32, got {K}")

    M_padded = gather_indices.shape[0]
    k_blocks = K // 32
    padded_scale_rows = ((M_padded + 127) // 128) * 128
    padded_scale_cols = ((k_blocks + 3) // 4) * 4

    if M_padded == 0:
        q_empty = x.new_empty((0, K), dtype=torch.float8_e4m3fn)
        s_shape = (
            (padded_scale_rows, padded_scale_cols)
            if blocked_scale_output
            else (0, k_blocks)
        )
        s_empty = x.new_zeros(s_shape, dtype=torch.float8_e8m0fnu)
        return q_empty, s_empty

    if (
        top_scores is not None
        and not round_scaled_to_bf16
        and x.dtype == torch.bfloat16
    ):
        padded_hp = torch_moe_permute_pad(
            x.to(torch.float32),
            gather_indices,
            top_scores=top_scores,
            top_k=top_k,
        )
    else:
        padded_hp = torch_moe_permute_pad(
            x,
            gather_indices,
            top_scores=top_scores,
            top_k=top_k,
        )

    scales, q_data = to_mx(
        padded_hp,
        elem_dtype=torch.float8_e4m3fn,
        block_size=32,
        scaling_mode=mode_enum,
    )
    if blocked_scale_output:
        scales = to_blocked(scales).view(padded_scale_rows, padded_scale_cols)
    return q_data, scales


def torch_moe_unpermute_combine(
    padded_out: torch.Tensor,
    scatter_indices: torch.Tensor,
    top_k: int = 1,
    top_scores: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Vectorized, sync-free PyTorch fallback for ``moe_unpermute_combine``."""
    M_padded, K = padded_out.shape
    R = scatter_indices.shape[0]
    num_tokens = R // top_k
    if num_tokens == 0 or M_padded == 0:
        return padded_out.new_zeros((num_tokens, K))

    valid = (scatter_indices >= 0) & (scatter_indices < M_padded)
    safe_dst = torch.where(valid, scatter_indices, 0).to(torch.int64)
    gathered = padded_out[safe_dst].to(torch.float32)
    if top_scores is not None:
        w = top_scores.reshape(-1).to(torch.float32).unsqueeze(-1)
        gathered = gathered * w
    gathered = torch.where(valid.unsqueeze(-1), gathered, torch.zeros_like(gathered))
    combined = gathered.view(num_tokens, top_k, K).sum(dim=1)
    return combined.to(padded_out.dtype)


def torch_moe_unpermute_combine_scores_bwd(
    grad_padded: torch.Tensor,
    probe_x: torch.Tensor,
    scatter_indices: torch.Tensor,
    top_scores: torch.Tensor,
    top_k: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized PyTorch fallback for ``moe_unpermute_combine_scores_bwd``."""
    num_tokens, K = probe_x.shape
    M_padded = grad_padded.shape[0]
    if num_tokens == 0 or M_padded == 0:
        return torch.zeros_like(probe_x), torch.zeros_like(top_scores)

    valid = (scatter_indices >= 0) & (scatter_indices < M_padded)
    safe_dst = torch.where(valid, scatter_indices, 0).to(torch.int64)
    g = grad_padded[safe_dst].to(torch.float32)
    g = torch.where(valid.unsqueeze(-1), g, torch.zeros_like(g))

    s_flat = top_scores.reshape(-1).to(torch.float32)
    grad_x = (
        (g * s_flat.unsqueeze(-1))
        .view(num_tokens, top_k, K)
        .sum(dim=1)
        .to(probe_x.dtype)
    )
    grad_scores = (
        (g.view(num_tokens, top_k, K) * probe_x.to(torch.float32).unsqueeze(1))
        .sum(dim=-1)
        .to(top_scores.dtype)
        .view_as(top_scores)
    )
    return grad_x, grad_scores


def torch_moe_permute_rht_quantize_mxfp8(
    x: torch.Tensor,
    gather_indices: torch.Tensor,
    rht_matrix: Optional[torch.Tensor] = None,
    top_scores: Optional[torch.Tensor] = None,
    padded_group_end_offsets: Optional[torch.Tensor] = None,
    top_k: int = 1,
    scaling_mode: str = "rceil",
    blocked_scale_output: bool = True,
    round_rht_to_bf16: bool = False,
    zero_slack_tail: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """PyTorch fallback for ``moe_permute_rht_quantize_mxfp8`` (gather + score + 16x16 RHT + MXFP8)."""
    del padded_group_end_offsets, zero_slack_tail
    _, mode_enum = _normalize_scaling_mode(scaling_mode)
    if x.ndim != 2:
        raise ValueError(f"x must be 2D (num_tokens, K), got {x.shape}")
    if x.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(f"x must be bfloat16 or float32, got {x.dtype}")
    _, K = x.shape
    if K % 32 != 0:
        raise ValueError(f"K must be divisible by 32, got {K}")

    rht = get_default_rht_matrix(x.device) if rht_matrix is None else rht_matrix
    if rht.shape != (16, 16) or rht.dtype != torch.bfloat16:
        raise ValueError(
            f"rht_matrix must be (16, 16) bfloat16, got {rht.shape} {rht.dtype}"
        )

    M_padded = gather_indices.shape[0]
    k_blocks = K // 32
    padded_scale_rows = ((M_padded + 127) // 128) * 128
    padded_scale_cols = ((k_blocks + 3) // 4) * 4

    if M_padded == 0:
        q_empty = x.new_empty((0, K), dtype=torch.float8_e4m3fn)
        s_shape = (
            (padded_scale_rows, padded_scale_cols)
            if blocked_scale_output
            else (0, k_blocks)
        )
        s_empty = x.new_zeros(s_shape, dtype=torch.float8_e8m0fnu)
        return q_empty, s_empty

    padded_bf16 = torch_moe_permute_pad(
        x,
        gather_indices,
        top_scores=top_scores,
        top_k=top_k,
    ).to(torch.bfloat16)

    # Apply 16x16 Random Hadamard Transform in FP32 accumulation (matching Tensor Core MMA)
    rotated = (
        padded_bf16.reshape(-1, 16).to(torch.float32) @ rht.to(torch.float32)
    ).reshape(M_padded, K)
    if round_rht_to_bf16:
        rotated = rotated.to(torch.bfloat16)

    scales, q_data = to_mx(
        rotated,
        elem_dtype=torch.float8_e4m3fn,
        block_size=32,
        scaling_mode=mode_enum,
    )
    if blocked_scale_output:
        scales = to_blocked(scales).view(padded_scale_rows, padded_scale_cols)
    return q_data, scales


def torch_rht_outlier_quantize_mxfp8(
    x: torch.Tensor,
    rht_matrix: Optional[torch.Tensor] = None,
    outliers_per_tile: int = 8,
    scaling_mode: str = "rceil",
    blocked_scale_output: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """PyTorch fallback for ``tcgen05_rht_outlier_quantize_mxfp8``.

    Applies 16x16 Hadamard RHT, extracts the top-``outliers_per_tile`` entries by
    magnitude from each ``(128, 32)`` tile, zeros them in the residual, and
    quantizes the outlier-free residual to ``1x32`` MXFP8.
    """
    _, mode_enum = _normalize_scaling_mode(scaling_mode)
    if x.ndim != 2 or x.dtype != torch.bfloat16:
        raise ValueError(f"x must be 2D bfloat16, got {x.shape} {x.dtype}")
    M, K = x.shape
    if M % 128 != 0 or K % 32 != 0:
        raise ValueError(
            f"tcgen05_rht_outlier_quantize_mxfp8 requires M % 128 == 0 and K % 32 == 0, got ({M}, {K})"
        )
    if isinstance(M, int) and isinstance(K, int) and M * K > 2**31 - 1:
        raise ValueError(
            f"tcgen05_rht_outlier_quantize_mxfp8 stores int32 flat outlier indices "
            f"and requires M * K <= 2**31 - 1, got M={M}, K={K} ({M * K} elements)"
        )
    if not (1 <= outliers_per_tile <= 128):
        raise ValueError(
            f"outliers_per_tile must be in [1, 128], got {outliers_per_tile}"
        )

    rht = get_default_rht_matrix(x.device) if rht_matrix is None else rht_matrix
    if rht.shape != (16, 16) or rht.dtype != torch.bfloat16:
        raise ValueError(
            f"rht_matrix must be (16, 16) bfloat16, got {rht.shape} {rht.dtype}"
        )
    if rht.device != x.device:
        raise ValueError(
            f"rht_matrix device ({rht.device}) must match x device ({x.device})"
        )

    m_tiles = M // 128
    k_blocks = K // 32
    num_tiles = m_tiles * k_blocks
    padded_scale_cols = ((k_blocks + 3) // 4) * 4

    if num_tiles == 0:
        q_empty = x.new_empty((M, K), dtype=torch.float8_e4m3fn)
        s_shape = (M, padded_scale_cols) if blocked_scale_output else (M, k_blocks)
        s_empty = x.new_zeros(s_shape, dtype=torch.float8_e8m0fnu)
        ov_empty = x.new_empty((0, outliers_per_tile), dtype=torch.float32)
        oi_empty = x.new_empty((0, outliers_per_tile), dtype=torch.int32)
        return q_empty, s_empty, ov_empty, oi_empty

    rotated = (x.reshape(-1, 16).to(torch.float32) @ rht.to(torch.float32)).reshape(
        M, K
    )

    # Tile into (m_tiles, 128, k_blocks, 32) -> (num_tiles, 4096)
    tiled = rotated.view(m_tiles, 128, k_blocks, 32).permute(0, 2, 1, 3).contiguous()
    flat_tiles = tiled.view(num_tiles, 4096)
    _, local_top_idx = torch.topk(
        flat_tiles.abs(), k=outliers_per_tile, dim=-1, largest=True, sorted=True
    )
    outlier_vals = torch.gather(flat_tiles, 1, local_top_idx)

    residual_tiles = flat_tiles.clone()
    residual_tiles.scatter_(1, local_top_idx, 0.0)
    residual = (
        residual_tiles.view(m_tiles, k_blocks, 128, 32)
        .permute(0, 2, 1, 3)
        .contiguous()
        .view(M, K)
    )

    tile_ids = torch.arange(num_tiles, device=x.device, dtype=torch.int32).unsqueeze(1)
    tile_m = torch.div(tile_ids, k_blocks, rounding_mode="floor")
    tile_kb = tile_ids % k_blocks
    local_r = torch.div(local_top_idx.to(torch.int32), 32, rounding_mode="floor")
    local_c = local_top_idx.to(torch.int32) & 31
    outlier_idxs = (tile_m * 128 + local_r) * K + (tile_kb * 32 + local_c)

    scales, q_data = to_mx(
        residual,
        elem_dtype=torch.float8_e4m3fn,
        block_size=32,
        scaling_mode=mode_enum,
    )
    if blocked_scale_output:
        scales = to_blocked(scales).view(M, padded_scale_cols)
    return q_data, scales, outlier_vals, outlier_idxs


# =============================================================================
# Custom Operators + FakeTensor Registrations for torch.compile(fullgraph=True)
# =============================================================================


@torch.library.custom_op("torchao::coop_moe_route_indices", mutates_args=())
def _coop_moe_route_indices_op(
    expert_ids: torch.Tensor,
    num_experts: int,
    alignment: int = 128,
    min_expert_size: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    coop_cutlass_utils.raise_if_coop_cutlass_unavailable("coop_moe_route_indices")
    from torchao.prototype.moe_training.kernels._coop_moe_kernels_impl import (
        _coop_moe_route_indices_impl,
    )

    return _coop_moe_route_indices_impl(
        expert_ids,
        num_experts=num_experts,
        alignment=alignment,
        min_expert_size=min_expert_size,
    )


@_coop_moe_route_indices_op.register_fake
def _fake_coop_moe_route_indices_op(
    expert_ids: torch.Tensor,
    num_experts: int,
    alignment: int = 128,
    min_expert_size: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if not (1 <= num_experts <= _MAX_COOP_EXPERTS):
        raise ValueError(
            f"coop_moe_route_indices supports 1 <= num_experts <= {_MAX_COOP_EXPERTS}, "
            f"got {num_experts}"
        )
    if expert_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"expert_ids must be int32 or int64, got {expert_ids.dtype}")
    R = expert_ids.numel()
    eff_extra = max(alignment, ceil_div(min_expert_size, alignment) * alignment)
    max_len = ((R + num_experts * eff_extra + alignment - 1) // alignment) * alignment
    dev = expert_ids.device
    gather_indices = torch.empty((max_len,), dtype=torch.int32, device=dev)
    scatter_indices = torch.empty((R,), dtype=torch.int32, device=dev)
    counts = torch.empty((num_experts,), dtype=torch.int32, device=dev)
    padded_starts = torch.empty((num_experts,), dtype=torch.int32, device=dev)
    padded_ends = torch.empty((num_experts,), dtype=torch.int32, device=dev)
    return gather_indices, scatter_indices, counts, padded_starts, padded_ends


@torch.library.custom_op("torchao::coop_moe_permute_quantize_mxfp8", mutates_args=())
def _coop_moe_permute_quantize_mxfp8_op(
    x: torch.Tensor,
    gather_indices: torch.Tensor,
    top_scores: Optional[torch.Tensor] = None,
    padded_group_end_offsets: Optional[torch.Tensor] = None,
    top_k: int = 1,
    scaling_mode: str = "rceil",
    blocked_scale_output: bool = True,
    round_scaled_to_bf16: bool = True,
    zero_slack_tail: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    coop_cutlass_utils.raise_if_coop_cutlass_unavailable(
        "coop_moe_permute_quantize_mxfp8"
    )
    from torchao.prototype.moe_training.kernels._coop_moe_kernels_impl import (
        _coop_moe_permute_quantize_mxfp8_impl,
    )

    return _coop_moe_permute_quantize_mxfp8_impl(
        x,
        gather_indices,
        top_scores=top_scores,
        padded_group_end_offsets=padded_group_end_offsets,
        top_k=top_k,
        scaling_mode=scaling_mode,
        blocked_scale_output=blocked_scale_output,
        round_scaled_to_bf16=round_scaled_to_bf16,
        zero_slack_tail=zero_slack_tail,
    )


@_coop_moe_permute_quantize_mxfp8_op.register_fake
def _fake_coop_moe_permute_quantize_mxfp8_op(
    x: torch.Tensor,
    gather_indices: torch.Tensor,
    top_scores: Optional[torch.Tensor] = None,
    padded_group_end_offsets: Optional[torch.Tensor] = None,
    top_k: int = 1,
    scaling_mode: str = "rceil",
    blocked_scale_output: bool = True,
    round_scaled_to_bf16: bool = True,
    zero_slack_tail: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    del (
        top_scores,
        padded_group_end_offsets,
        top_k,
        round_scaled_to_bf16,
        zero_slack_tail,
    )
    if x.ndim != 2:
        raise ValueError(f"x must be 2D, got {x.shape}")
    if x.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(f"x must be bfloat16 or float32, got {x.dtype}")
    _normalize_scaling_mode(scaling_mode)
    M_padded = gather_indices.shape[0]
    K = x.shape[1]
    k_blocks = K // 32
    padded_scale_rows = ((M_padded + 127) // 128) * 128
    padded_scale_cols = ((k_blocks + 3) // 4) * 4
    q_data = x.new_empty((M_padded, K), dtype=torch.float8_e4m3fn)
    scale_shape = (
        (padded_scale_rows, padded_scale_cols)
        if blocked_scale_output
        else (M_padded, k_blocks)
    )
    scales = x.new_empty(scale_shape, dtype=torch.float8_e8m0fnu)
    return q_data, scales


@torch.library.custom_op("torchao::coop_moe_permute_pad", mutates_args=())
def _coop_moe_permute_pad_op(
    x: torch.Tensor,
    gather_indices: torch.Tensor,
    top_scores: Optional[torch.Tensor] = None,
    padded_group_end_offsets: Optional[torch.Tensor] = None,
    top_k: int = 1,
    zero_slack_tail: bool = False,
) -> torch.Tensor:
    coop_cutlass_utils.raise_if_coop_cutlass_unavailable("coop_moe_permute_pad")
    from torchao.prototype.moe_training.kernels._coop_moe_kernels_impl import (
        _coop_moe_permute_pad_impl,
    )

    return _coop_moe_permute_pad_impl(
        x,
        gather_indices,
        top_scores=top_scores,
        padded_group_end_offsets=padded_group_end_offsets,
        top_k=top_k,
        zero_slack_tail=zero_slack_tail,
    )


@_coop_moe_permute_pad_op.register_fake
def _fake_coop_moe_permute_pad_op(
    x: torch.Tensor,
    gather_indices: torch.Tensor,
    top_scores: Optional[torch.Tensor] = None,
    padded_group_end_offsets: Optional[torch.Tensor] = None,
    top_k: int = 1,
    zero_slack_tail: bool = False,
) -> torch.Tensor:
    del top_scores, padded_group_end_offsets, top_k, zero_slack_tail
    if x.ndim != 2:
        raise ValueError(f"x must be 2D, got {x.shape}")
    return x.new_empty((gather_indices.shape[0], x.shape[1]))


@torch.library.custom_op("torchao::coop_moe_unpermute_combine", mutates_args=())
def _coop_moe_unpermute_combine_op(
    padded_out: torch.Tensor,
    scatter_indices: torch.Tensor,
    top_k: int = 1,
    top_scores: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    coop_cutlass_utils.raise_if_coop_cutlass_unavailable("coop_moe_unpermute_combine")
    from torchao.prototype.moe_training.kernels._coop_moe_kernels_impl import (
        _coop_moe_unpermute_combine_impl,
    )

    num_tokens = scatter_indices.shape[0] // top_k
    return _coop_moe_unpermute_combine_impl(
        padded_out,
        scatter_indices,
        num_tokens=int(num_tokens),
        top_k=top_k,
        top_scores=top_scores,
    )


@_coop_moe_unpermute_combine_op.register_fake
def _fake_coop_moe_unpermute_combine_op(
    padded_out: torch.Tensor,
    scatter_indices: torch.Tensor,
    top_k: int = 1,
    top_scores: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    del top_scores
    num_tokens = scatter_indices.shape[0] // top_k
    return padded_out.new_empty((num_tokens, padded_out.shape[1]))


@torch.library.custom_op(
    "torchao::coop_moe_unpermute_combine_scores_bwd", mutates_args=()
)
def _coop_moe_unpermute_combine_scores_bwd_op(
    grad_padded: torch.Tensor,
    probe_x: torch.Tensor,
    scatter_indices: torch.Tensor,
    top_scores: torch.Tensor,
    top_k: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    coop_cutlass_utils.raise_if_coop_cutlass_unavailable(
        "coop_moe_unpermute_combine_scores_bwd"
    )
    from torchao.prototype.moe_training.kernels._coop_moe_kernels_impl import (
        _coop_moe_unpermute_combine_scores_bwd_impl,
    )

    return _coop_moe_unpermute_combine_scores_bwd_impl(
        grad_padded,
        probe_x,
        scatter_indices,
        top_scores,
        top_k=top_k,
    )


@_coop_moe_unpermute_combine_scores_bwd_op.register_fake
def _fake_coop_moe_unpermute_combine_scores_bwd_op(
    grad_padded: torch.Tensor,
    probe_x: torch.Tensor,
    scatter_indices: torch.Tensor,
    top_scores: torch.Tensor,
    top_k: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    del grad_padded, scatter_indices, top_k
    return torch.empty_like(probe_x), torch.empty_like(top_scores)


@torch.library.custom_op(
    "torchao::coop_moe_permute_rht_quantize_mxfp8", mutates_args=()
)
def _coop_moe_permute_rht_quantize_mxfp8_op(
    x: torch.Tensor,
    gather_indices: torch.Tensor,
    rht_matrix: torch.Tensor,
    top_scores: Optional[torch.Tensor] = None,
    padded_group_end_offsets: Optional[torch.Tensor] = None,
    top_k: int = 1,
    scaling_mode: str = "rceil",
    blocked_scale_output: bool = True,
    round_rht_to_bf16: bool = False,
    zero_slack_tail: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    coop_cutlass_utils.raise_if_coop_cutlass_unavailable(
        "coop_moe_permute_rht_quantize_mxfp8"
    )
    from torchao.prototype.moe_training.kernels._coop_moe_kernels_impl import (
        _coop_moe_permute_rht_quantize_mxfp8_impl,
    )

    return _coop_moe_permute_rht_quantize_mxfp8_impl(
        x,
        gather_indices,
        rht_matrix,
        top_scores=top_scores,
        padded_group_end_offsets=padded_group_end_offsets,
        top_k=top_k,
        scaling_mode=scaling_mode,
        blocked_scale_output=blocked_scale_output,
        round_rht_to_bf16=round_rht_to_bf16,
        zero_slack_tail=zero_slack_tail,
    )


@_coop_moe_permute_rht_quantize_mxfp8_op.register_fake
def _fake_coop_moe_permute_rht_quantize_mxfp8_op(
    x: torch.Tensor,
    gather_indices: torch.Tensor,
    rht_matrix: torch.Tensor,
    top_scores: Optional[torch.Tensor] = None,
    padded_group_end_offsets: Optional[torch.Tensor] = None,
    top_k: int = 1,
    scaling_mode: str = "rceil",
    blocked_scale_output: bool = True,
    round_rht_to_bf16: bool = False,
    zero_slack_tail: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    del (
        top_scores,
        padded_group_end_offsets,
        top_k,
        round_rht_to_bf16,
        zero_slack_tail,
    )
    if x.ndim != 2:
        raise ValueError(f"x must be 2D, got {x.shape}")
    if x.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(f"x must be bfloat16 or float32, got {x.dtype}")
    if rht_matrix.shape != (16, 16) or rht_matrix.dtype != torch.bfloat16:
        raise ValueError(
            f"rht_matrix must be (16, 16) bfloat16, got {rht_matrix.shape} {rht_matrix.dtype}"
        )
    _normalize_scaling_mode(scaling_mode)
    M_padded = gather_indices.shape[0]
    K = x.shape[1]
    k_blocks = K // 32
    padded_scale_rows = ((M_padded + 127) // 128) * 128
    padded_scale_cols = ((k_blocks + 3) // 4) * 4
    q_data = x.new_empty((M_padded, K), dtype=torch.float8_e4m3fn)
    scale_shape = (
        (padded_scale_rows, padded_scale_cols)
        if blocked_scale_output
        else (M_padded, k_blocks)
    )
    scales = x.new_empty(scale_shape, dtype=torch.float8_e8m0fnu)
    return q_data, scales


@torch.library.custom_op(
    "torchao::coop_tcgen05_rht_outlier_quantize_mxfp8", mutates_args=()
)
def _coop_tcgen05_rht_outlier_quantize_mxfp8_op(
    x: torch.Tensor,
    rht_matrix: torch.Tensor,
    outliers_per_tile: int = 8,
    scaling_mode: str = "rceil",
    blocked_scale_output: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dev_idx = (
        x.device.index if x.device.index is not None else torch.cuda.current_device()
    )
    coop_cutlass_utils.raise_if_coop_tcgen05_tmem_unavailable(
        "coop_tcgen05_rht_outlier_quantize_mxfp8", dev_idx
    )
    from torchao.prototype.moe_training.kernels._coop_moe_kernels_impl import (
        _coop_tcgen05_rht_outlier_quantize_mxfp8_impl,
    )

    return _coop_tcgen05_rht_outlier_quantize_mxfp8_impl(
        x,
        rht_matrix,
        outliers_per_tile=outliers_per_tile,
        scaling_mode=scaling_mode,
        blocked_scale_output=blocked_scale_output,
    )


@_coop_tcgen05_rht_outlier_quantize_mxfp8_op.register_fake
def _fake_coop_tcgen05_rht_outlier_quantize_mxfp8_op(
    x: torch.Tensor,
    rht_matrix: torch.Tensor,
    outliers_per_tile: int = 8,
    scaling_mode: str = "rceil",
    blocked_scale_output: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if x.ndim != 2 or x.dtype != torch.bfloat16:
        raise ValueError(f"x must be 2D bfloat16, got {x.shape} {x.dtype}")
    if rht_matrix.shape != (16, 16) or rht_matrix.dtype != torch.bfloat16:
        raise ValueError(
            f"rht_matrix must be (16, 16) bfloat16, got {rht_matrix.shape} {rht_matrix.dtype}"
        )
    if rht_matrix.device != x.device:
        raise ValueError(
            f"rht_matrix device ({rht_matrix.device}) must match x device ({x.device})"
        )
    if not (1 <= outliers_per_tile <= 128):
        raise ValueError(
            f"outliers_per_tile must be in [1, 128], got {outliers_per_tile}"
        )
    _normalize_scaling_mode(scaling_mode)
    M, K = x.shape
    if isinstance(M, int) and isinstance(K, int):
        if M % 128 != 0 or K % 32 != 0:
            raise ValueError(
                f"tcgen05_rht_outlier_quantize_mxfp8 requires M % 128 == 0 and K % 32 == 0, got ({M}, {K})"
            )
        if M * K > 2**31 - 1:
            raise ValueError(
                f"tcgen05_rht_outlier_quantize_mxfp8 stores int32 flat outlier indices "
                f"and requires M * K <= 2**31 - 1, got M={M}, K={K} ({M * K} elements)"
            )
    m_tiles = M // 128
    k_blocks = K // 32
    num_tiles = m_tiles * k_blocks
    padded_scale_cols = ((k_blocks + 3) // 4) * 4
    q_data = x.new_empty((M, K), dtype=torch.float8_e4m3fn)
    scale_shape = (M, padded_scale_cols) if blocked_scale_output else (M, k_blocks)
    scales = x.new_empty(scale_shape, dtype=torch.float8_e8m0fnu)
    outlier_vals = x.new_empty((num_tiles, outliers_per_tile), dtype=torch.float32)
    outlier_idxs = x.new_empty((num_tiles, outliers_per_tile), dtype=torch.int32)
    return q_data, scales, outlier_vals, outlier_idxs


# =============================================================================
# Public Guarded Dispatch Entrypoints
# =============================================================================


def moe_route_indices(
    expert_ids: torch.Tensor,
    num_experts: int,
    *,
    alignment: int = 128,
    min_expert_size: int = 0,
    kernel_preference: KernelPreference = KernelPreference.AUTO,
    require_coop_cutlass: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute stable expert routing indices and tile-aligned group offsets.

    Uses the ``cuda.coop.cutlass`` kernel (``coop.load`` + ``coop.histogram_init`` /
    ``coop.histogram_composite`` / ``coop.histogram`` + ``coop.exclusive_sum`` +
    bit-sliced ``coop.radix_rank_keys``) when
    available, and gracefully falls back to a vectorized, sync-free PyTorch
    implementation otherwise.

    Args:
        expert_ids: Selected expert IDs of shape ``(num_tokens, top_k)`` or
            ``(num_tokens * top_k,)`` with dtype ``int32`` or ``int64`` and
            values in ``[0, num_experts)``.
        num_experts: Number of experts routed on this device.
        alignment: Group M-alignment required by grouped GEMM (default ``128``
            for MXFP8/NVFP4 ``tcgen05`` scale tiles; ``16`` or ``32`` also
            supported).
        min_expert_size: Minimum logical rows reserved per expert before
            rounding up to ``alignment`` (default ``0``).
        kernel_preference: ``KernelPreference.AUTO`` selects ``cuda.coop.cutlass``
            when available; ``KernelPreference.EMULATED`` forces PyTorch.
        require_coop_cutlass: If ``True``, raise ``NotImplementedError`` instead
            of falling back when ``cuda.coop.cutlass`` is unavailable.

    Returns:
        ``(gather_indices, scatter_indices, num_tokens_per_expert,
        padded_group_start_offsets, padded_group_end_offsets)``.
    """
    if _should_use_coop(
        expert_ids.device,
        kernel_preference,
        num_experts=num_experts,
        require_coop=require_coop_cutlass,
    ):
        return _coop_moe_route_indices_op(
            expert_ids,
            num_experts=num_experts,
            alignment=alignment,
            min_expert_size=min_expert_size,
        )
    return torch_moe_route_indices(
        expert_ids,
        num_experts=num_experts,
        alignment=alignment,
        min_expert_size=min_expert_size,
    )


def moe_permute_quantize_mxfp8(
    x: torch.Tensor,
    gather_indices: torch.Tensor,
    *,
    top_scores: Optional[torch.Tensor] = None,
    padded_group_end_offsets: Optional[torch.Tensor] = None,
    top_k: int = 1,
    scaling_mode: str | ScaleCalculationMode = "rceil",
    blocked_scale_output: bool = True,
    round_scaled_to_bf16: bool = True,
    zero_slack_tail: bool = False,
    kernel_preference: KernelPreference = KernelPreference.AUTO,
    require_coop_cutlass: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused MoE token gather, optional score scaling, alignment zero-padding,
    and ``1x32`` MXFP8 quantization + ``tcgen05`` blocked E8M0 scale packing.
    """
    mode_str, _ = _normalize_scaling_mode(scaling_mode)
    if _should_use_coop(
        x.device,
        kernel_preference,
        require_coop=require_coop_cutlass,
    ):
        return _coop_moe_permute_quantize_mxfp8_op(
            x,
            gather_indices,
            top_scores=top_scores,
            padded_group_end_offsets=padded_group_end_offsets,
            top_k=top_k,
            scaling_mode=mode_str,
            blocked_scale_output=blocked_scale_output,
            round_scaled_to_bf16=round_scaled_to_bf16,
            zero_slack_tail=zero_slack_tail,
        )
    return torch_moe_permute_quantize_mxfp8(
        x,
        gather_indices,
        top_scores=top_scores,
        padded_group_end_offsets=padded_group_end_offsets,
        top_k=top_k,
        scaling_mode=mode_str,
        blocked_scale_output=blocked_scale_output,
        round_scaled_to_bf16=round_scaled_to_bf16,
        zero_slack_tail=zero_slack_tail,
    )


def moe_permute_pad(
    x: torch.Tensor,
    gather_indices: torch.Tensor,
    *,
    top_scores: Optional[torch.Tensor] = None,
    padded_group_end_offsets: Optional[torch.Tensor] = None,
    top_k: int = 1,
    zero_slack_tail: bool = False,
    kernel_preference: KernelPreference = KernelPreference.AUTO,
    require_coop_cutlass: bool = False,
) -> torch.Tensor:
    """Fused MoE token gather, optional score scaling, and alignment padding."""
    if _should_use_coop(
        x.device,
        kernel_preference,
        require_coop=require_coop_cutlass,
    ):
        return _coop_moe_permute_pad_op(
            x,
            gather_indices,
            top_scores=top_scores,
            padded_group_end_offsets=padded_group_end_offsets,
            top_k=top_k,
            zero_slack_tail=zero_slack_tail,
        )
    return torch_moe_permute_pad(
        x,
        gather_indices,
        top_scores=top_scores,
        padded_group_end_offsets=padded_group_end_offsets,
        top_k=top_k,
        zero_slack_tail=zero_slack_tail,
    )


def moe_unpermute_combine(
    padded_out: torch.Tensor,
    scatter_indices: torch.Tensor,
    *,
    top_k: int = 1,
    top_scores: Optional[torch.Tensor] = None,
    kernel_preference: KernelPreference = KernelPreference.AUTO,
    require_coop_cutlass: bool = False,
) -> torch.Tensor:
    """Fused MoE unpermute and ``top_k`` weighted token reduction."""
    if _should_use_coop(
        padded_out.device,
        kernel_preference,
        require_coop=require_coop_cutlass,
    ):
        return _coop_moe_unpermute_combine_op(
            padded_out,
            scatter_indices,
            top_k=top_k,
            top_scores=top_scores,
        )
    return torch_moe_unpermute_combine(
        padded_out,
        scatter_indices,
        top_k=top_k,
        top_scores=top_scores,
    )


def moe_permute_rht_quantize_mxfp8(
    x: torch.Tensor,
    gather_indices: torch.Tensor,
    *,
    rht_matrix: Optional[torch.Tensor] = None,
    top_scores: Optional[torch.Tensor] = None,
    padded_group_end_offsets: Optional[torch.Tensor] = None,
    top_k: int = 1,
    scaling_mode: str | ScaleCalculationMode = "rceil",
    blocked_scale_output: bool = True,
    round_rht_to_bf16: bool = False,
    zero_slack_tail: bool = False,
    kernel_preference: KernelPreference = KernelPreference.AUTO,
    require_coop_cutlass: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass fused MoE token gather, optional router score scaling,
    ``16x16`` Tensor Core Random Hadamard Transform (``warp.MmaF16BF16Op``),
    and ``cuda.coop.cutlass`` sub-warp ``1x32`` MXFP8 quantization + blocked
    E8M0 scale packing across SM80-SM121+ GPUs.
    """
    mode_str, _ = _normalize_scaling_mode(scaling_mode)
    rht = get_default_rht_matrix(x.device) if rht_matrix is None else rht_matrix
    if _should_use_coop(
        x.device,
        kernel_preference,
        require_coop=require_coop_cutlass,
    ):
        return _coop_moe_permute_rht_quantize_mxfp8_op(
            x,
            gather_indices,
            rht,
            top_scores=top_scores,
            padded_group_end_offsets=padded_group_end_offsets,
            top_k=top_k,
            scaling_mode=mode_str,
            blocked_scale_output=blocked_scale_output,
            round_rht_to_bf16=round_rht_to_bf16,
            zero_slack_tail=zero_slack_tail,
        )
    return torch_moe_permute_rht_quantize_mxfp8(
        x,
        gather_indices,
        rht_matrix=rht,
        top_scores=top_scores,
        padded_group_end_offsets=padded_group_end_offsets,
        top_k=top_k,
        scaling_mode=mode_str,
        blocked_scale_output=blocked_scale_output,
        round_rht_to_bf16=round_rht_to_bf16,
        zero_slack_tail=zero_slack_tail,
    )


def tcgen05_rht_outlier_quantize_mxfp8(
    x: torch.Tensor,
    *,
    rht_matrix: Optional[torch.Tensor] = None,
    outliers_per_tile: int = 8,
    scaling_mode: str | ScaleCalculationMode = "rceil",
    blocked_scale_output: bool = True,
    kernel_preference: KernelPreference = KernelPreference.AUTO,
    require_tcgen05_tmem: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``tcgen05`` UMMA + Tensor Memory (``TMEM``) + ``coop.topk_max_pairs``
    outlier-aware ``16x16`` Random Hadamard Transform and ``1x32`` MXFP8
    residual quantization on SM 10.x (B200, GB200, B300, GB300, Vera Rubin).

    Falls back to ``torch_rht_outlier_quantize_mxfp8`` when ``KernelPreference.EMULATED``
    or on non-``tcgen05`` architectures unless ``require_tcgen05_tmem=True``.
    """
    mode_str, _ = _normalize_scaling_mode(scaling_mode)
    rht = get_default_rht_matrix(x.device) if rht_matrix is None else rht_matrix
    if require_tcgen05_tmem:
        if x.device.type != "cuda":
            raise NotImplementedError(
                f"tcgen05_rht_outlier_quantize_mxfp8 requires a CUDA tensor, got {x.device}"
            )
        dev_idx = (
            x.device.index
            if x.device.index is not None
            else torch.cuda.current_device()
        )
        coop_cutlass_utils.raise_if_coop_tcgen05_tmem_unavailable(
            "tcgen05_rht_outlier_quantize_mxfp8", dev_idx
        )
        return _coop_tcgen05_rht_outlier_quantize_mxfp8_op(
            x,
            rht,
            outliers_per_tile=outliers_per_tile,
            scaling_mode=mode_str,
            blocked_scale_output=blocked_scale_output,
        )

    use_tcgen05 = (
        kernel_preference != KernelPreference.EMULATED
        and x.device.type == "cuda"
        and coop_cutlass_utils.coop_tcgen05_tmem_kernels_available(x.device.index)
    )
    if use_tcgen05:
        return _coop_tcgen05_rht_outlier_quantize_mxfp8_op(
            x,
            rht,
            outliers_per_tile=outliers_per_tile,
            scaling_mode=mode_str,
            blocked_scale_output=blocked_scale_output,
        )
    return torch_rht_outlier_quantize_mxfp8(
        x,
        rht_matrix=rht,
        outliers_per_tile=outliers_per_tile,
        scaling_mode=mode_str,
        blocked_scale_output=blocked_scale_output,
    )


# =============================================================================
# Differentiable Autograd MoE Routing + Quantization / Permutation APIs
# =============================================================================


class _MoEPermuteQuantizeMXFP8Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        gather_indices: torch.Tensor,
        scatter_indices: torch.Tensor,
        padded_group_end_offsets: Optional[torch.Tensor],
        top_scores: Optional[torch.Tensor],
        top_k: int,
        scaling_mode_str: str,
        blocked_scale_output: bool,
        zero_slack_tail: bool,
        kernel_preference: KernelPreference,
    ) -> MXTensor:
        q_data, scales = moe_permute_quantize_mxfp8(
            x,
            gather_indices,
            top_scores=top_scores,
            padded_group_end_offsets=padded_group_end_offsets,
            top_k=top_k,
            scaling_mode=scaling_mode_str,
            blocked_scale_output=blocked_scale_output,
            zero_slack_tail=zero_slack_tail,
            kernel_preference=kernel_preference,
        )
        ctx.has_scores = top_scores is not None
        ctx.top_k = top_k
        ctx.kernel_preference = kernel_preference
        if top_scores is not None:
            ctx.save_for_backward(x, scatter_indices, top_scores)
        else:
            ctx.save_for_backward(scatter_indices)

        return MXTensor.from_qdata_and_scales(
            q_data,
            scales,
            orig_dtype=x.dtype,
            block_size=32,
            kernel_preference=kernel_preference,
            is_swizzled_scales=blocked_scale_output,
        )

    @staticmethod
    def backward(ctx, grad_padded):
        if isinstance(grad_padded, MXTensor):
            grad_padded = grad_padded.dequantize(grad_padded.orig_dtype)

        top_k = ctx.top_k
        pref = ctx.kernel_preference
        need_x_grad = ctx.needs_input_grad[0]
        need_s_grad = ctx.has_scores and ctx.needs_input_grad[4]

        grad_x = None
        grad_scores = None
        if ctx.has_scores:
            x, scatter_indices, top_scores = ctx.saved_tensors
            if need_s_grad:
                if _should_use_coop(grad_padded.device, pref):
                    gx, gs = _coop_moe_unpermute_combine_scores_bwd_op(
                        grad_padded,
                        x,
                        scatter_indices,
                        top_scores,
                        top_k=top_k,
                    )
                else:
                    gx, gs = torch_moe_unpermute_combine_scores_bwd(
                        grad_padded,
                        x,
                        scatter_indices,
                        top_scores,
                        top_k=top_k,
                    )
                if need_x_grad:
                    grad_x = gx
                grad_scores = gs.view_as(top_scores)
            elif need_x_grad:
                grad_x = moe_unpermute_combine(
                    grad_padded,
                    scatter_indices,
                    top_k=top_k,
                    top_scores=top_scores,
                    kernel_preference=pref,
                )
        else:
            (scatter_indices,) = ctx.saved_tensors
            if need_x_grad:
                grad_x = moe_unpermute_combine(
                    grad_padded,
                    scatter_indices,
                    top_k=top_k,
                    top_scores=None,
                    kernel_preference=pref,
                )

        return (
            grad_x,
            None,
            None,
            None,
            grad_scores,
            None,
            None,
            None,
            None,
            None,
        )


class _MoEPermutePadFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        gather_indices: torch.Tensor,
        scatter_indices: torch.Tensor,
        padded_group_end_offsets: Optional[torch.Tensor],
        top_scores: Optional[torch.Tensor],
        top_k: int,
        zero_slack_tail: bool,
        kernel_preference: KernelPreference,
    ) -> torch.Tensor:
        out = moe_permute_pad(
            x,
            gather_indices,
            top_scores=top_scores,
            padded_group_end_offsets=padded_group_end_offsets,
            top_k=top_k,
            zero_slack_tail=zero_slack_tail,
            kernel_preference=kernel_preference,
        )
        ctx.has_scores = top_scores is not None
        ctx.top_k = top_k
        ctx.kernel_preference = kernel_preference
        if top_scores is not None:
            ctx.save_for_backward(x, scatter_indices, top_scores)
        else:
            ctx.save_for_backward(scatter_indices)
        return out

    @staticmethod
    def backward(ctx, grad_padded: torch.Tensor):
        top_k = ctx.top_k
        pref = ctx.kernel_preference
        need_x_grad = ctx.needs_input_grad[0]
        need_s_grad = ctx.has_scores and ctx.needs_input_grad[4]

        grad_x = None
        grad_scores = None
        if ctx.has_scores:
            x, scatter_indices, top_scores = ctx.saved_tensors
            if need_s_grad:
                if _should_use_coop(grad_padded.device, pref):
                    gx, gs = _coop_moe_unpermute_combine_scores_bwd_op(
                        grad_padded,
                        x,
                        scatter_indices,
                        top_scores,
                        top_k=top_k,
                    )
                else:
                    gx, gs = torch_moe_unpermute_combine_scores_bwd(
                        grad_padded,
                        x,
                        scatter_indices,
                        top_scores,
                        top_k=top_k,
                    )
                if need_x_grad:
                    grad_x = gx
                grad_scores = gs.view_as(top_scores)
            elif need_x_grad:
                grad_x = moe_unpermute_combine(
                    grad_padded,
                    scatter_indices,
                    top_k=top_k,
                    top_scores=top_scores,
                    kernel_preference=pref,
                )
        else:
            (scatter_indices,) = ctx.saved_tensors
            if need_x_grad:
                grad_x = moe_unpermute_combine(
                    grad_padded,
                    scatter_indices,
                    top_k=top_k,
                    top_scores=None,
                    kernel_preference=pref,
                )

        return grad_x, None, None, None, grad_scores, None, None, None


class _MoEUnpermuteCombineFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        padded_out: torch.Tensor,
        gather_indices: torch.Tensor,
        scatter_indices: torch.Tensor,
        padded_group_end_offsets: Optional[torch.Tensor],
        top_scores: Optional[torch.Tensor],
        top_k: int,
        kernel_preference: KernelPreference,
    ) -> torch.Tensor:
        out = moe_unpermute_combine(
            padded_out,
            scatter_indices,
            top_k=top_k,
            top_scores=top_scores,
            kernel_preference=kernel_preference,
        )
        ctx.has_scores = top_scores is not None
        ctx.top_k = top_k
        ctx.kernel_preference = kernel_preference
        if top_scores is not None:
            ctx.save_for_backward(
                padded_out,
                gather_indices,
                scatter_indices,
                padded_group_end_offsets,
                top_scores,
            )
        else:
            ctx.save_for_backward(gather_indices, padded_group_end_offsets)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        top_k = ctx.top_k
        pref = ctx.kernel_preference
        need_p_grad = ctx.needs_input_grad[0]
        need_s_grad = ctx.has_scores and ctx.needs_input_grad[4]

        grad_padded = None
        grad_scores = None
        if ctx.has_scores:
            (
                padded_out,
                gather_indices,
                scatter_indices,
                padded_group_end_offsets,
                top_scores,
            ) = ctx.saved_tensors
            if need_p_grad:
                grad_padded = moe_permute_pad(
                    grad_out,
                    gather_indices,
                    top_scores=top_scores,
                    padded_group_end_offsets=padded_group_end_offsets,
                    top_k=top_k,
                    zero_slack_tail=True,
                    kernel_preference=pref,
                )
            if need_s_grad:
                if _should_use_coop(grad_out.device, pref):
                    _, gs = _coop_moe_unpermute_combine_scores_bwd_op(
                        padded_out,
                        grad_out,
                        scatter_indices,
                        top_scores,
                        top_k=top_k,
                    )
                else:
                    _, gs = torch_moe_unpermute_combine_scores_bwd(
                        padded_out,
                        grad_out,
                        scatter_indices,
                        top_scores,
                        top_k=top_k,
                    )
                grad_scores = gs.view_as(top_scores)
        else:
            gather_indices, padded_group_end_offsets = ctx.saved_tensors
            if need_p_grad:
                grad_padded = moe_permute_pad(
                    grad_out,
                    gather_indices,
                    top_scores=None,
                    padded_group_end_offsets=padded_group_end_offsets,
                    top_k=top_k,
                    zero_slack_tail=True,
                    kernel_preference=pref,
                )

        return grad_padded, None, None, None, grad_scores, None, None


def moe_route_and_quantize_mxfp8(
    x: torch.Tensor,
    selected_experts_indices: torch.Tensor,
    num_experts: int,
    *,
    top_scores: Optional[torch.Tensor] = None,
    alignment: int = 128,
    min_expert_size: int = 0,
    scaling_mode: str | ScaleCalculationMode = ScaleCalculationMode.RCEIL,
    blocked_scale_output: bool = True,
    zero_slack_tail: bool = False,
    kernel_preference: KernelPreference = KernelPreference.AUTO,
) -> tuple[MXTensor, MoERoutingMetadata]:
    """End-to-end differentiable MoE routing, permutation, and MXFP8 quantization.

    Eliminates intermediate ``histc``, 64-bit ``argsort``, BF16 token gather,
    score multiply, ``pad_token_groups``, and separate ``mxfp8_quantize_2d``
    passes, returning an ``MXTensor`` ready to feed directly into both ``w1``
    and ``w3`` grouped GEMMs alongside device-resident ``MoERoutingMetadata``.
    """
    if x.ndim != 2:
        raise ValueError(f"x must be 2D (num_tokens, K), got {x.shape}")
    top_k = selected_experts_indices.numel() // max(1, x.shape[0])
    if x.shape[0] == 0:
        top_k = (
            selected_experts_indices.shape[-1]
            if selected_experts_indices.ndim == 2
            else 1
        )
    mode_str, _ = _normalize_scaling_mode(scaling_mode)

    with torch.no_grad():
        (
            gather_indices,
            scatter_indices,
            counts,
            padded_starts,
            padded_ends,
        ) = moe_route_indices(
            selected_experts_indices,
            num_experts=num_experts,
            alignment=alignment,
            min_expert_size=min_expert_size,
            kernel_preference=kernel_preference,
        )

    mx_out = _MoEPermuteQuantizeMXFP8Fn.apply(
        x,
        gather_indices,
        scatter_indices,
        padded_ends,
        top_scores,
        int(top_k),
        mode_str,
        blocked_scale_output,
        zero_slack_tail,
        kernel_preference,
    )
    meta = MoERoutingMetadata(
        gather_indices=gather_indices,
        scatter_indices=scatter_indices,
        num_tokens_per_expert=counts,
        padded_group_start_offsets=padded_starts,
        padded_group_end_offsets=padded_ends,
        top_k=int(top_k),
    )
    return mx_out, meta


def moe_route_and_pad(
    x: torch.Tensor,
    selected_experts_indices: torch.Tensor,
    num_experts: int,
    *,
    top_scores: Optional[torch.Tensor] = None,
    alignment: int = 128,
    min_expert_size: int = 0,
    zero_slack_tail: bool = False,
    kernel_preference: KernelPreference = KernelPreference.AUTO,
) -> tuple[torch.Tensor, MoERoutingMetadata]:
    """Differentiable MoE routing + tile-aligned high-precision token permutation."""
    if x.ndim != 2:
        raise ValueError(f"x must be 2D (num_tokens, K), got {x.shape}")
    top_k = selected_experts_indices.numel() // max(1, x.shape[0])
    if x.shape[0] == 0:
        top_k = (
            selected_experts_indices.shape[-1]
            if selected_experts_indices.ndim == 2
            else 1
        )

    with torch.no_grad():
        (
            gather_indices,
            scatter_indices,
            counts,
            padded_starts,
            padded_ends,
        ) = moe_route_indices(
            selected_experts_indices,
            num_experts=num_experts,
            alignment=alignment,
            min_expert_size=min_expert_size,
            kernel_preference=kernel_preference,
        )

    padded_x = _MoEPermutePadFn.apply(
        x,
        gather_indices,
        scatter_indices,
        padded_ends,
        top_scores,
        int(top_k),
        zero_slack_tail,
        kernel_preference,
    )
    meta = MoERoutingMetadata(
        gather_indices=gather_indices,
        scatter_indices=scatter_indices,
        num_tokens_per_expert=counts,
        padded_group_start_offsets=padded_starts,
        padded_group_end_offsets=padded_ends,
        top_k=int(top_k),
    )
    return padded_x, meta


class _MoEPermuteRhtQuantizeMXFP8Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        gather_indices: torch.Tensor,
        scatter_indices: torch.Tensor,
        rht_matrix: torch.Tensor,
        padded_group_end_offsets: Optional[torch.Tensor],
        top_scores: Optional[torch.Tensor],
        top_k: int,
        scaling_mode_str: str,
        blocked_scale_output: bool,
        round_rht_to_bf16: bool,
        zero_slack_tail: bool,
        kernel_preference: KernelPreference,
    ) -> MXTensor:
        q_data, scales = moe_permute_rht_quantize_mxfp8(
            x,
            gather_indices,
            rht_matrix=rht_matrix,
            top_scores=top_scores,
            padded_group_end_offsets=padded_group_end_offsets,
            top_k=top_k,
            scaling_mode=scaling_mode_str,
            blocked_scale_output=blocked_scale_output,
            round_rht_to_bf16=round_rht_to_bf16,
            zero_slack_tail=zero_slack_tail,
            kernel_preference=kernel_preference,
        )
        ctx.has_scores = top_scores is not None
        ctx.top_k = top_k
        ctx.kernel_preference = kernel_preference
        if top_scores is not None:
            ctx.save_for_backward(x, scatter_indices, rht_matrix, top_scores)
        else:
            ctx.save_for_backward(scatter_indices, rht_matrix)

        return MXTensor.from_qdata_and_scales(
            q_data,
            scales,
            orig_dtype=x.dtype,
            block_size=32,
            kernel_preference=kernel_preference,
            is_swizzled_scales=blocked_scale_output,
        )

    @staticmethod
    def backward(ctx, grad_padded):
        if isinstance(grad_padded, MXTensor):
            grad_padded = grad_padded.dequantize(grad_padded.orig_dtype)

        top_k = ctx.top_k
        pref = ctx.kernel_preference
        need_x_grad = ctx.needs_input_grad[0]
        need_s_grad = ctx.has_scores and ctx.needs_input_grad[5]

        if ctx.has_scores:
            x, scatter_indices, rht_matrix, top_scores = ctx.saved_tensors
        else:
            scatter_indices, rht_matrix = ctx.saved_tensors

        # Inverse orthogonal Hadamard transform along 16-channel blocks: grad @ R^T
        M_pad, K = grad_padded.shape
        grad_unrotated = (
            (
                grad_padded.reshape(-1, 16).to(torch.float32)
                @ rht_matrix.to(torch.float32).t()
            )
            .reshape(M_pad, K)
            .to(grad_padded.dtype)
        )

        grad_x = None
        grad_scores = None
        if ctx.has_scores:
            if need_s_grad:
                if _should_use_coop(grad_unrotated.device, pref):
                    gx, gs = _coop_moe_unpermute_combine_scores_bwd_op(
                        grad_unrotated,
                        x,
                        scatter_indices,
                        top_scores,
                        top_k=top_k,
                    )
                else:
                    gx, gs = torch_moe_unpermute_combine_scores_bwd(
                        grad_unrotated,
                        x,
                        scatter_indices,
                        top_scores,
                        top_k=top_k,
                    )
                if need_x_grad:
                    grad_x = gx
                grad_scores = gs.view_as(top_scores)
            elif need_x_grad:
                grad_x = moe_unpermute_combine(
                    grad_unrotated,
                    scatter_indices,
                    top_k=top_k,
                    top_scores=top_scores,
                    kernel_preference=pref,
                )
        else:
            if need_x_grad:
                grad_x = moe_unpermute_combine(
                    grad_unrotated,
                    scatter_indices,
                    top_k=top_k,
                    top_scores=None,
                    kernel_preference=pref,
                )

        return (
            grad_x,
            None,
            None,
            None,
            None,
            grad_scores,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def moe_route_rht_and_quantize_mxfp8(
    x: torch.Tensor,
    selected_experts_indices: torch.Tensor,
    num_experts: int,
    *,
    rht_matrix: Optional[torch.Tensor] = None,
    top_scores: Optional[torch.Tensor] = None,
    alignment: int = 128,
    min_expert_size: int = 0,
    scaling_mode: str | ScaleCalculationMode = ScaleCalculationMode.RCEIL,
    blocked_scale_output: bool = True,
    round_rht_to_bf16: bool = False,
    zero_slack_tail: bool = False,
    kernel_preference: KernelPreference = KernelPreference.AUTO,
) -> tuple[MXTensor, MoERoutingMetadata]:
    """Differentiable MoE routing + Tensor Core ``16x16`` Hadamard RHT + MXFP8 quantization.

    Fuses token gather, router score scaling, alignment zero-padding, ``16x16``
    Tensor Core Hadamard rotation, and ``cuda.coop.cutlass`` sub-warp ``1x32``
    MXFP8 quantization into a single kernel pass.
    """
    if x.ndim != 2:
        raise ValueError(f"x must be 2D (num_tokens, K), got {x.shape}")
    top_k = selected_experts_indices.numel() // max(1, x.shape[0])
    if x.shape[0] == 0:
        top_k = (
            selected_experts_indices.shape[-1]
            if selected_experts_indices.ndim == 2
            else 1
        )
    mode_str, _ = _normalize_scaling_mode(scaling_mode)
    rht = get_default_rht_matrix(x.device) if rht_matrix is None else rht_matrix

    with torch.no_grad():
        (
            gather_indices,
            scatter_indices,
            counts,
            padded_starts,
            padded_ends,
        ) = moe_route_indices(
            selected_experts_indices,
            num_experts=num_experts,
            alignment=alignment,
            min_expert_size=min_expert_size,
            kernel_preference=kernel_preference,
        )

    mx_out = _MoEPermuteRhtQuantizeMXFP8Fn.apply(
        x,
        gather_indices,
        scatter_indices,
        rht,
        padded_ends,
        top_scores,
        int(top_k),
        mode_str,
        blocked_scale_output,
        round_rht_to_bf16,
        zero_slack_tail,
        kernel_preference,
    )
    meta = MoERoutingMetadata(
        gather_indices=gather_indices,
        scatter_indices=scatter_indices,
        num_tokens_per_expert=counts,
        padded_group_start_offsets=padded_starts,
        padded_group_end_offsets=padded_ends,
        top_k=int(top_k),
    )
    return mx_out, meta


def moe_unpermute_and_combine(
    padded_expert_out: torch.Tensor,
    routing_metadata: MoERoutingMetadata,
    *,
    top_scores: Optional[torch.Tensor] = None,
    kernel_preference: KernelPreference = KernelPreference.AUTO,
) -> torch.Tensor:
    """Differentiable post-expert unpermute and ``top_k`` reduction."""
    return _MoEUnpermuteCombineFn.apply(
        padded_expert_out,
        routing_metadata.gather_indices,
        routing_metadata.scatter_indices,
        routing_metadata.padded_group_end_offsets,
        top_scores,
        routing_metadata.top_k,
        kernel_preference,
    )


__all__ = [
    "MoERoutingMetadata",
    "get_default_rht_matrix",
    "moe_permute_pad",
    "moe_permute_quantize_mxfp8",
    "moe_permute_rht_quantize_mxfp8",
    "moe_route_and_pad",
    "moe_route_and_quantize_mxfp8",
    "moe_route_indices",
    "moe_route_rht_and_quantize_mxfp8",
    "moe_unpermute_and_combine",
    "moe_unpermute_combine",
    "tcgen05_rht_outlier_quantize_mxfp8",
    "torch_moe_permute_pad",
    "torch_moe_permute_quantize_mxfp8",
    "torch_moe_permute_rht_quantize_mxfp8",
    "torch_moe_route_indices",
    "torch_moe_unpermute_combine",
    "torch_moe_unpermute_combine_scores_bwd",
    "torch_rht_outlier_quantize_mxfp8",
]
