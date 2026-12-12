# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Benchmark ``cuda.coop.cutlass`` fused MoE routing, permutation, MXFP8
quantization, top-k combine, and end-to-end SwiGLU MoE layer latency and
effective HBM bandwidth against ``torchao``'s existing pipelines.
"""

import argparse
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from tabulate import tabulate
from triton.testing import do_bench

from torchao.float8.float8_utils import compute_error
from torchao.prototype.moe_training.ep.kernels import generate_permute_indices
from torchao.prototype.moe_training.kernels.coop_cutlass_utils import (
    coop_tcgen05_tmem_kernels_available,
    raise_if_coop_cutlass_unavailable,
    resolve_coop_target_arch,
)
from torchao.prototype.moe_training.kernels.moe_routing import (
    _coop_moe_unpermute_combine_scores_bwd_op,
    get_default_rht_matrix,
    moe_permute_quantize_mxfp8,
    moe_permute_rht_quantize_mxfp8,
    moe_route_and_pad,
    moe_route_and_quantize_mxfp8,
    moe_route_indices,
    moe_route_rht_and_quantize_mxfp8,
    moe_unpermute_and_combine,
    moe_unpermute_combine,
    tcgen05_rht_outlier_quantize_mxfp8,
    torch_rht_outlier_quantize_mxfp8,
)
from torchao.prototype.moe_training.kernels.mxfp8.quant import (
    mxfp8_quantize_2d_1x32_cutedsl,
    triton_mx_block_rearrange_per_group_3d,
)
from torchao.prototype.moe_training.mxfp8_grouped_mm import (
    _sm100_kernels_available,
    _to_mxfp8_then_scaled_grouped_mm,
)
from torchao.prototype.mx_formats.config import ScaleCalculationMode
from torchao.prototype.mx_formats.kernels import triton_to_mxfp8_dim0
from torchao.prototype.mx_formats.mx_tensor import MXTensor, to_mx
from torchao.prototype.mx_formats.utils import to_blocked
from torchao.utils import ceil_div


def _can_run_cutedsl_mxfp8_quant() -> bool:
    try:
        x = torch.zeros((128, 128), device="cuda", dtype=torch.bfloat16)
        offs = torch.tensor([128], device="cuda", dtype=torch.int32)
        mxfp8_quantize_2d_1x32_cutedsl(
            x, block_size=32, scaling_mode="rceil", offs=offs
        )
        torch.cuda.synchronize()
        return True
    except Exception:
        return False


def _can_run_scaled_grouped_mm_mxfp8() -> bool:
    try:
        a = torch.zeros((128, 128), device="cuda", dtype=torch.float8_e4m3fn)
        b = torch.zeros((1, 128, 128), device="cuda", dtype=torch.float8_e4m3fn)
        sa = torch.zeros((128, 4), device="cuda", dtype=torch.float8_e8m0fnu)
        sb = torch.zeros((128, 4), device="cuda", dtype=torch.float8_e8m0fnu)
        offs = torch.tensor([128], device="cuda", dtype=torch.int32)
        torch._scaled_grouped_mm(
            a, b.transpose(-2, -1), sa, sb, offs=offs, out_dtype=torch.bfloat16
        )
        torch.cuda.synchronize()
        return True
    except Exception:
        return False


def _free_vram_gib() -> float:
    free_bytes, _ = torch.cuda.mem_get_info()
    return free_bytes / (1024**3)


def _bench_us(fn, warmup: int = 25, rep: int = 100) -> float:
    return float(do_bench(fn, warmup=warmup, rep=rep, return_mode="median")) * 1e3


def _measure_peak_mib(fn) -> float:
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    out = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    del out
    return max(0.0, peak / (1024**2))


@dataclass(frozen=True)
class MoEShape:
    name: str
    num_tokens: int
    num_experts: int
    top_k: int
    dim: int
    hidden_dim: int


DEFAULT_SHAPES = [
    MoEShape("Llama4-16E-k1-T1024", 1024, 16, 1, 5120, 8192),
    MoEShape("Llama4-16E-k1-T4096", 4096, 16, 1, 5120, 8192),
    MoEShape("Llama4-128E-k1-T4096", 4096, 128, 1, 5120, 8192),
    MoEShape("DSV3-EP32E-k8-T512", 512, 32, 8, 7168, 2048),
    MoEShape("DSV3-EP32E-k8-T2048", 2048, 32, 8, 7168, 2048),
    MoEShape("DSV3-256E-k8-T1024", 1024, 256, 8, 7168, 2048),
    MoEShape("DSV3-256E-k8-T4096", 4096, 256, 8, 7168, 2048),
]


def _baseline_route_only(
    selected_experts: torch.Tensor,
    num_experts: int,
    alignment: int = 128,
):
    """TorchTitan / torchao current routing + EP aligned index generation."""
    flat = selected_experts.view(-1)
    R = flat.numel()
    max_len = ceil_div(R + num_experts * alignment, alignment) * alignment
    counts = torch.histc(flat, bins=num_experts, min=0, max=num_experts).to(torch.int32)
    sorted_pos = torch.argsort(flat, stable=True)
    permuted_indices, m_sizes, m_offsets = generate_permute_indices(
        counts,
        experts_per_rank=num_experts,
        num_ranks=1,
        max_len=max_len,
        alignment=alignment,
    )
    return sorted_pos, permuted_indices, counts, m_sizes, m_offsets


def _baseline_route_permute_quantize_mxfp8(
    x: torch.Tensor,
    selected_experts: torch.Tensor,
    top_scores: torch.Tensor,
    num_experts: int,
    top_k: int,
    use_sm100_cutedsl_quant: bool,
    alignment: int = 128,
):
    """Current torchao multi-kernel pre-GEMM MXFP8 preparation pipeline."""
    flat = selected_experts.view(-1)
    R = flat.numel()
    max_len = ceil_div(R + num_experts * alignment, alignment) * alignment
    counts = torch.histc(flat, bins=num_experts, min=0, max=num_experts).to(torch.int32)
    sorted_pos = torch.argsort(flat, stable=True)
    sorted_scores = top_scores.view(-1)[sorted_pos]

    routed = x[sorted_pos // top_k]
    routed = (routed.to(torch.float32) * sorted_scores.unsqueeze(-1)).to(x.dtype)

    permuted_indices, _, m_offsets = generate_permute_indices(
        counts,
        experts_per_rank=num_experts,
        num_ranks=1,
        max_len=max_len,
        alignment=alignment,
    )
    routed_with_dummy = torch.vstack((routed, routed.new_zeros((1, routed.shape[-1]))))
    padded_bf16 = routed_with_dummy[permuted_indices, :]

    if use_sm100_cutedsl_quant:
        q_data, scales_blocked = mxfp8_quantize_2d_1x32_cutedsl(
            padded_bf16,
            block_size=32,
            scaling_mode="rceil",
            offs=m_offsets,
        )
    else:
        q_data, scales_rm = triton_to_mxfp8_dim0(
            padded_bf16, inner_block_size=32, scaling_mode="rceil"
        )
        psc = ceil_div(x.shape[1] // 32, 4) * 4
        scales_blocked = to_blocked(scales_rm, use_triton_kernel=True).view(
            max_len, psc
        )
    return q_data, scales_blocked, m_offsets


def _baseline_unpermute_combine(
    padded_out: torch.Tensor,
    permuted_indices: torch.Tensor,
    sorted_pos: torch.Tensor,
    num_tokens: int,
    top_k: int,
) -> torch.Tensor:
    R = num_tokens * top_k
    dim = padded_out.shape[1]
    unpadded_buf = padded_out.new_empty((R + 1, dim))
    unpadded_buf[permuted_indices, :] = padded_out
    routed_out = unpadded_buf[:-1]

    unsorted = torch.zeros((R, dim), dtype=padded_out.dtype, device=padded_out.device)
    unsorted[sorted_pos] = routed_out
    return unsorted.view(num_tokens, top_k, dim).sum(dim=1)


def _bench_one_routing_shape(s: MoEShape) -> list:
    R = s.num_tokens * s.top_k
    torch.manual_seed(0)
    selected = torch.randint(
        0, s.num_experts, (s.num_tokens, s.top_k), device="cuda", dtype=torch.int64
    )
    selected_i32 = selected.to(torch.int32)

    base_us = _bench_us(lambda: _baseline_route_only(selected, s.num_experts, 128))
    coop_i64_us = _bench_us(
        lambda: moe_route_indices(
            selected, s.num_experts, alignment=128, require_coop_cutlass=True
        )
    )
    coop_i32_us = _bench_us(
        lambda: moe_route_indices(
            selected_i32, s.num_experts, alignment=128, require_coop_cutlass=True
        )
    )
    return [
        s.name,
        R,
        s.num_experts,
        f"{base_us:.1f}",
        f"{coop_i64_us:.1f}",
        f"{coop_i32_us:.1f}",
        f"{base_us / coop_i32_us:.2f}x",
    ]


def run_routing_benchmarks(shapes: list[MoEShape]) -> None:
    print("\n=== 1. Standalone MoE Token Routing & Aligned Offset Generation ===")
    rows = []
    for s in shapes:
        torch.cuda.empty_cache()
        rows.append(_bench_one_routing_shape(s))
        torch.cuda.empty_cache()
    print(
        tabulate(
            rows,
            headers=[
                "Shape",
                "Routed (T*k)",
                "Experts",
                "TorchAO Baseline (us)",
                "Coop int64 (us)",
                "Coop int32 (us)",
                "Speedup",
            ],
            tablefmt="github",
        )
    )


def _bench_one_permute_quantize_shape(s: MoEShape, is_sm100: bool) -> list:
    torch.manual_seed(1)
    x = torch.randn(s.num_tokens, s.dim, device="cuda", dtype=torch.bfloat16)
    selected = torch.randint(
        0, s.num_experts, (s.num_tokens, s.top_k), device="cuda", dtype=torch.int32
    )
    scores = torch.rand(s.num_tokens, s.top_k, device="cuda", dtype=torch.float32)

    g, _, _, _, pe = moe_route_indices(
        selected, s.num_experts, alignment=128, require_coop_cutlass=True
    )
    active_rows = int(pe[-1].item())
    R = s.num_tokens * s.top_k
    max_len = g.numel()

    logical_bytes = (
        R * s.dim * 2
        + R * 4
        + active_rows * s.dim * 1
        + active_rows * (s.dim // 32) * 1
    )
    baseline_phys_bytes = (
        R * s.dim * 2
        + R * s.dim * 2
        + R * s.dim * 4
        + R * s.dim * 2 * 2
        + (R + max_len) * s.dim * 2
        + max_len * s.dim * (2 + 1)
        + max_len * (s.dim // 32) * (1 if is_sm100 else 3)
    )

    coop_quant_only_us = _bench_us(
        lambda: moe_permute_quantize_mxfp8(
            x,
            g,
            top_scores=scores,
            padded_group_end_offsets=pe,
            top_k=s.top_k,
            require_coop_cutlass=True,
        )
    )
    coop_e2e_us = _bench_us(
        lambda: moe_route_and_quantize_mxfp8(
            x,
            selected,
            s.num_experts,
            top_scores=scores,
            alignment=128,
        )
    )
    coop_peak_mib = _measure_peak_mib(
        lambda: moe_route_and_quantize_mxfp8(
            x,
            selected,
            s.num_experts,
            top_scores=scores,
            alignment=128,
        )
    )
    coop_gbps = (logical_bytes / (coop_e2e_us * 1e-6)) / 1e9
    coop_kernel_gbps = (logical_bytes / (coop_quant_only_us * 1e-6)) / 1e9

    try:
        torch.cuda.empty_cache()
        base_peak_mib = _measure_peak_mib(
            lambda: _baseline_route_permute_quantize_mxfp8(
                x, selected, scores, s.num_experts, s.top_k, is_sm100, 128
            )
        )
        base_e2e_us = _bench_us(
            lambda: _baseline_route_permute_quantize_mxfp8(
                x, selected, scores, s.num_experts, s.top_k, is_sm100, 128
            )
        )
        base_us_str = f"{base_e2e_us:.1f}"
        speedup_str = f"{base_e2e_us / coop_e2e_us:.2f}x"
        base_gbps = (logical_bytes / (base_e2e_us * 1e-6)) / 1e9
        bw_str = f"{base_gbps:.0f} -> {coop_gbps:.0f} ({coop_kernel_gbps:.0f})"
        mem_str = f"{base_peak_mib:.0f} -> {coop_peak_mib:.0f}"
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        base_us_str = "OOM"
        speedup_str = "OOM -> OK"
        bw_str = f"OOM -> {coop_gbps:.0f} ({coop_kernel_gbps:.0f})"
        mem_str = f"OOM -> {coop_peak_mib:.0f}"

    return [
        s.name,
        f"{active_rows}/{max_len}",
        base_us_str,
        f"{coop_e2e_us:.1f}",
        f"{coop_quant_only_us:.1f}",
        speedup_str,
        bw_str,
        mem_str,
        f"{baseline_phys_bytes / logical_bytes:.2f}x",
    ]


def run_permute_quantize_benchmarks(shapes: list[MoEShape]) -> None:
    has_cutedsl_mxfp8 = _can_run_cutedsl_mxfp8_quant()
    quant_tag = "CuteDSL-SM100" if has_cutedsl_mxfp8 else "Triton"
    print(
        f"\n=== 2. Fused Route + Gather + Score-Scale + Pad + MXFP8 1x32 Quantize (vs {quant_tag} Baseline) ==="
    )
    rows = []
    for s in shapes:
        torch.cuda.empty_cache()
        rows.append(_bench_one_permute_quantize_shape(s, has_cutedsl_mxfp8))
        torch.cuda.empty_cache()

    print(
        tabulate(
            rows,
            headers=[
                "Shape",
                "Active/Alloc M",
                "Baseline E2E (us)",
                "Coop Route+Quant (us)",
                "Coop Quant Kernel (us)",
                "E2E Speedup",
                "Logical BW GB/s: Base -> Coop (Kernel)",
                "Peak Mem MiB (Base -> Coop)",
                "HBM Traffic Saved",
            ],
            tablefmt="github",
        )
    )


def _bench_one_unpermute_shape(s: MoEShape) -> list:
    torch.manual_seed(2)
    selected = torch.randint(
        0, s.num_experts, (s.num_tokens, s.top_k), device="cuda", dtype=torch.int64
    )
    sorted_pos, permuted_indices, _, _, _ = _baseline_route_only(
        selected, s.num_experts, 128
    )
    _, scatter_idx, _, _, _ = moe_route_indices(
        selected.to(torch.int32),
        s.num_experts,
        alignment=128,
        require_coop_cutlass=True,
    )
    M_pad = permuted_indices.numel()
    padded_out = torch.randn(M_pad, s.dim, device="cuda", dtype=torch.bfloat16)
    probe_x = torch.randn(s.num_tokens, s.dim, device="cuda", dtype=torch.bfloat16)
    scores = torch.rand(s.num_tokens, s.top_k, device="cuda", dtype=torch.float32)

    coop_fwd_us = _bench_us(
        lambda: moe_unpermute_combine(
            padded_out,
            scatter_idx,
            top_k=s.top_k,
            require_coop_cutlass=True,
        )
    )
    coop_bwd_us = _bench_us(
        lambda: _coop_moe_unpermute_combine_scores_bwd_op(
            padded_out, probe_x, scatter_idx, scores, s.top_k
        )
    )
    try:
        base_fwd_us = _bench_us(
            lambda: _baseline_unpermute_combine(
                padded_out, permuted_indices, sorted_pos, s.num_tokens, s.top_k
            )
        )
        base_str = f"{base_fwd_us:.1f}"
        speedup_str = f"{base_fwd_us / coop_fwd_us:.2f}x"
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        base_str = "OOM"
        speedup_str = "OOM -> OK"

    logical_fwd_bytes = (s.num_tokens * s.top_k + s.num_tokens) * s.dim * 2
    fwd_gbps = (logical_fwd_bytes / (coop_fwd_us * 1e-6)) / 1e9

    return [
        s.name,
        s.top_k,
        base_str,
        f"{coop_fwd_us:.1f}",
        speedup_str,
        f"{fwd_gbps:.0f}",
        f"{coop_bwd_us:.1f}",
    ]


def run_unpermute_combine_benchmarks(shapes: list[MoEShape]) -> None:
    print(
        "\n=== 3. Post-GEMM Unpermute + Top-K Combine (Forward & Backward w/ grad_scores) ==="
    )
    rows = []
    for s in shapes:
        torch.cuda.empty_cache()
        rows.append(_bench_one_unpermute_shape(s))
        torch.cuda.empty_cache()

    print(
        tabulate(
            rows,
            headers=[
                "Shape",
                "top_k",
                "Baseline Fwd (us)",
                "Coop Fwd (us)",
                "Fwd Speedup",
                "Coop Fwd Logical GB/s",
                "Coop Bwd grad_x+grad_s (us)",
            ],
            tablefmt="github",
        )
    )


def _bench_one_layer_shape(s: MoEShape, is_sm100: bool) -> list[list]:
    torch.manual_seed(3)
    w1 = (
        torch.randn(
            s.num_experts, s.hidden_dim, s.dim, device="cuda", dtype=torch.bfloat16
        )
        * 0.02
    ).requires_grad_(True)
    w2 = (
        torch.randn(
            s.num_experts, s.dim, s.hidden_dim, device="cuda", dtype=torch.bfloat16
        )
        * 0.02
    ).requires_grad_(True)
    w3 = (
        torch.randn(
            s.num_experts, s.hidden_dim, s.dim, device="cuda", dtype=torch.bfloat16
        )
        * 0.02
    ).requires_grad_(True)
    x = torch.randn(
        s.num_tokens, s.dim, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    scores = torch.rand(
        s.num_tokens,
        s.top_k,
        device="cuda",
        dtype=torch.float32,
        requires_grad=True,
    )
    selected = torch.randint(
        0, s.num_experts, (s.num_tokens, s.top_k), device="cuda", dtype=torch.int64
    )
    selected_i32 = selected.to(torch.int32)
    grad_out = torch.randn(s.num_tokens, s.dim, device="cuda", dtype=torch.bfloat16)

    use_cpp_sm100 = is_sm100 and _sm100_kernels_available()
    if use_cpp_sm100:

        def baseline_layer_fwd():
            flat = selected.view(-1)
            counts = torch.histc(flat, bins=s.num_experts, min=0, max=s.num_experts).to(
                torch.int32
            )
            offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
            sorted_pos = torch.argsort(flat, stable=True)
            sorted_scores = scores.view(-1)[sorted_pos]
            routed = (
                x[sorted_pos // s.top_k].to(torch.float32) * sorted_scores.unsqueeze(-1)
            ).to(torch.bfloat16)
            h1 = _to_mxfp8_then_scaled_grouped_mm(
                routed,
                w1.transpose(-2, -1),
                offs=offs,
                wgrad_with_hp=True,
                pad_token_groups_for_grouped_mm=True,
            )
            h3 = _to_mxfp8_then_scaled_grouped_mm(
                routed,
                w3.transpose(-2, -1),
                offs=offs,
                wgrad_with_hp=True,
                pad_token_groups_for_grouped_mm=True,
            )
            y_routed = _to_mxfp8_then_scaled_grouped_mm(
                F.silu(h1) * h3,
                w2.transpose(-2, -1),
                offs=offs,
                wgrad_with_hp=True,
                pad_token_groups_for_grouped_mm=True,
            )
            unsorted = torch.zeros(
                (s.num_tokens * s.top_k, s.dim),
                dtype=x.dtype,
                device=x.device,
            )
            unsorted[sorted_pos] = y_routed
            return unsorted.view(s.num_tokens, s.top_k, s.dim).sum(dim=1)

        def coop_layer_fwd():
            routed_mx, meta = moe_route_and_quantize_mxfp8(
                x,
                selected_i32,
                s.num_experts,
                top_scores=scores,
                alignment=128,
            )
            offs = meta.padded_group_end_offsets
            h1 = _to_mxfp8_then_scaled_grouped_mm(
                routed_mx,
                w1.transpose(-2, -1),
                offs=offs,
                wgrad_with_hp=True,
                pad_token_groups_for_grouped_mm=False,
            )
            h3 = _to_mxfp8_then_scaled_grouped_mm(
                routed_mx,
                w3.transpose(-2, -1),
                offs=offs,
                wgrad_with_hp=True,
                pad_token_groups_for_grouped_mm=False,
            )
            y_pad = _to_mxfp8_then_scaled_grouped_mm(
                F.silu(h1) * h3,
                w2.transpose(-2, -1),
                offs=offs,
                wgrad_with_hp=True,
                pad_token_groups_for_grouped_mm=False,
            )
            return moe_unpermute_and_combine(y_pad, meta)

    else:

        def baseline_layer_fwd():
            sorted_pos, permuted_indices, _, _, m_offsets = _baseline_route_only(
                selected, s.num_experts, 128
            )
            sorted_scores = scores.view(-1)[sorted_pos]
            routed = (
                x[sorted_pos // s.top_k].to(torch.float32) * sorted_scores.unsqueeze(-1)
            ).to(torch.bfloat16)
            routed_pad = torch.vstack((routed, routed.new_zeros((1, s.dim))))[
                permuted_indices, :
            ]
            h = F.silu(
                torch._grouped_mm(routed_pad, w1.transpose(-2, -1), offs=m_offsets)
            ) * torch._grouped_mm(routed_pad, w3.transpose(-2, -1), offs=m_offsets)
            y_pad = torch._grouped_mm(h, w2.transpose(-2, -1), offs=m_offsets)
            return _baseline_unpermute_combine(
                y_pad, permuted_indices, sorted_pos, s.num_tokens, s.top_k
            )

        def coop_layer_fwd():
            routed_pad, meta = moe_route_and_pad(
                x,
                selected_i32,
                s.num_experts,
                top_scores=scores,
                alignment=128,
            )
            offs = meta.padded_group_end_offsets
            h = F.silu(
                torch._grouped_mm(routed_pad, w1.transpose(-2, -1), offs=offs)
            ) * torch._grouped_mm(routed_pad, w3.transpose(-2, -1), offs=offs)
            y_pad = torch._grouped_mm(h, w2.transpose(-2, -1), offs=offs)
            return moe_unpermute_and_combine(y_pad, meta)

    def base_fwd_no_grad():
        with torch.no_grad():
            return baseline_layer_fwd()

    def coop_fwd_no_grad():
        with torch.no_grad():
            return coop_layer_fwd()

    def base_fwd_bwd():
        x.grad = scores.grad = w1.grad = w2.grad = w3.grad = None
        out = baseline_layer_fwd()
        out.backward(grad_out)

    def coop_fwd_bwd():
        x.grad = scores.grad = w1.grad = w2.grad = w3.grad = None
        out = coop_layer_fwd()
        out.backward(grad_out)

    base_fwd_ms = _bench_us(base_fwd_no_grad) / 1e3
    coop_fwd_ms = _bench_us(coop_fwd_no_grad) / 1e3
    base_fb_ms = _bench_us(base_fwd_bwd) / 1e3
    coop_fb_ms = _bench_us(coop_fwd_bwd) / 1e3

    out_rows = [
        [
            s.name,
            "MXFP8" if use_cpp_sm100 else "BF16",
            f"{base_fwd_ms:.3f}",
            f"{coop_fwd_ms:.3f}",
            f"{base_fwd_ms / coop_fwd_ms:.2f}x",
            f"{base_fb_ms:.3f}",
            f"{coop_fb_ms:.3f}",
            f"{base_fb_ms / coop_fb_ms:.2f}x",
        ]
    ]

    if is_sm100:
        with torch.no_grad():
            w1_q, w1_s = triton_to_mxfp8_dim0(w1, 32, "rceil")
            w1_sb = triton_mx_block_rearrange_per_group_3d(w1_s)
            w3_q, w3_s = triton_to_mxfp8_dim0(w3, 32, "rceil")
            w3_sb = triton_mx_block_rearrange_per_group_3d(w3_s)
            w2_q, w2_s = triton_to_mxfp8_dim0(w2, 32, "rceil")
            w2_sb = triton_mx_block_rearrange_per_group_3d(w2_s)

            def sm100_mxfp8_base_fwd():
                sp, pi, _, _, mo = _baseline_route_only(selected, s.num_experts, 128)
                ss = scores.view(-1)[sp]
                routed = (x[sp // s.top_k].to(torch.float32) * ss.unsqueeze(-1)).to(
                    torch.bfloat16
                )
                rpad = torch.vstack((routed, routed.new_zeros((1, s.dim))))[pi, :]
                q1, s1 = mxfp8_quantize_2d_1x32_cutedsl(
                    rpad, scaling_mode="rceil", offs=mo
                )
                h1 = torch._scaled_grouped_mm(
                    q1,
                    w1_q.transpose(-2, -1),
                    s1,
                    w1_sb,
                    offs=mo,
                    out_dtype=torch.bfloat16,
                )
                q3, s3 = mxfp8_quantize_2d_1x32_cutedsl(
                    rpad, scaling_mode="rceil", offs=mo
                )
                h3 = torch._scaled_grouped_mm(
                    q3,
                    w3_q.transpose(-2, -1),
                    s3,
                    w3_sb,
                    offs=mo,
                    out_dtype=torch.bfloat16,
                )
                qh, sh = mxfp8_quantize_2d_1x32_cutedsl(
                    F.silu(h1) * h3, scaling_mode="rceil", offs=mo
                )
                yp = torch._scaled_grouped_mm(
                    qh,
                    w2_q.transpose(-2, -1),
                    sh,
                    w2_sb,
                    offs=mo,
                    out_dtype=torch.bfloat16,
                )
                return _baseline_unpermute_combine(yp, pi, sp, s.num_tokens, s.top_k)

            def sm100_mxfp8_coop_fwd():
                rmx, mt = moe_route_and_quantize_mxfp8(
                    x,
                    selected_i32,
                    s.num_experts,
                    top_scores=scores,
                    alignment=128,
                )
                mo = mt.padded_group_end_offsets
                h1 = torch._scaled_grouped_mm(
                    rmx.qdata,
                    w1_q.transpose(-2, -1),
                    rmx.scale,
                    w1_sb,
                    offs=mo,
                    out_dtype=torch.bfloat16,
                )
                h3 = torch._scaled_grouped_mm(
                    rmx.qdata,
                    w3_q.transpose(-2, -1),
                    rmx.scale,
                    w3_sb,
                    offs=mo,
                    out_dtype=torch.bfloat16,
                )
                qh, sh = mxfp8_quantize_2d_1x32_cutedsl(
                    F.silu(h1) * h3, scaling_mode="rceil", offs=mo
                )
                yp = torch._scaled_grouped_mm(
                    qh,
                    w2_q.transpose(-2, -1),
                    sh,
                    w2_sb,
                    offs=mo,
                    out_dtype=torch.bfloat16,
                )
                return moe_unpermute_and_combine(yp, mt)

            mx_base_ms = _bench_us(sm100_mxfp8_base_fwd) / 1e3
            mx_coop_ms = _bench_us(sm100_mxfp8_coop_fwd) / 1e3
            out_rows.append(
                [
                    s.name,
                    "SM100-MXFP8-Fwd",
                    f"{mx_base_ms:.3f}",
                    f"{mx_coop_ms:.3f}",
                    f"{mx_base_ms / mx_coop_ms:.2f}x",
                    "-",
                    "-",
                    "-",
                ]
            )
    return out_rows


def run_end_to_end_moe_layer_benchmarks() -> None:
    torch.cuda.empty_cache()
    can_scaled_gmm = (
        _can_run_scaled_grouped_mm_mxfp8() and _can_run_cutedsl_mxfp8_quant()
    )
    free_gib = _free_vram_gib()
    if free_gib >= 24.0:
        layer_shapes = [
            MoEShape("Llama4-8E-k1-T2048", 2048, 8, 1, 5120, 8192),
            MoEShape("Llama4-16E-k2-T2048", 2048, 16, 2, 5120, 8192),
            MoEShape("DSV3-EP16E-k8-T1024", 1024, 16, 8, 7168, 2048),
            MoEShape("DSV3-EP32E-k8-T1024", 1024, 32, 8, 7168, 2048),
        ]
    else:
        layer_shapes = [
            MoEShape("Llama4-EP4E-k1-T1024", 1024, 4, 1, 5120, 8192),
            MoEShape("Llama4-EP8E-k2-T512", 512, 8, 2, 5120, 4096),
            MoEShape("DSV3-EP8E-k8-T256", 256, 8, 8, 7168, 2048),
            MoEShape("DSV3-EP16E-k8-T512", 512, 16, 8, 7168, 2048),
        ]

    print(
        f"\n=== 4. End-to-End SwiGLU MoE Layer (Routing + Permute + 3x Grouped GEMM + Combine, HW_MXFP8={can_scaled_gmm}, FreeVRAM={free_gib:.1f}GiB) ==="
    )
    rows = []
    for s in layer_shapes:
        torch.cuda.empty_cache()
        rows.extend(_bench_one_layer_shape(s, can_scaled_gmm))
        torch.cuda.empty_cache()

    print(
        tabulate(
            rows,
            headers=[
                "Layer Shape",
                "GEMM Mode",
                "Base Fwd (ms)",
                "Coop Fwd (ms)",
                "Fwd Speedup",
                "Base Fwd+Bwd (ms)",
                "Coop Fwd+Bwd (ms)",
                "Fwd+Bwd Speedup",
            ],
            tablefmt="github",
        )
    )


def _baseline_route_permute_rht_quantize_mxfp8(
    x: torch.Tensor,
    selected_experts: torch.Tensor,
    top_scores: torch.Tensor,
    rht_mat: torch.Tensor,
    num_experts: int,
    top_k: int,
    use_sm100_cutedsl_quant: bool,
    alignment: int = 128,
):
    """Unfused multi-kernel MoE route -> gather -> score -> pad -> 16x16 RHT GEMM -> MXFP8 quantize."""
    flat = selected_experts.view(-1)
    R = flat.numel()
    max_len = ceil_div(R + num_experts * alignment, alignment) * alignment
    counts = torch.histc(flat, bins=num_experts, min=0, max=num_experts).to(torch.int32)
    sorted_pos = torch.argsort(flat, stable=True)
    sorted_scores = top_scores.view(-1)[sorted_pos]

    routed = x[sorted_pos // top_k]
    routed = (routed.to(torch.float32) * sorted_scores.unsqueeze(-1)).to(torch.bfloat16)

    permuted_indices, _, m_offsets = generate_permute_indices(
        counts,
        experts_per_rank=num_experts,
        num_ranks=1,
        max_len=max_len,
        alignment=alignment,
    )
    routed_with_dummy = torch.vstack((routed, routed.new_zeros((1, routed.shape[-1]))))
    padded_bf16 = routed_with_dummy[permuted_indices, :]

    # 16x16 Hadamard RHT via cuBLAS BF16 Tensor Core GEMM
    rotated_bf16 = (padded_bf16.reshape(-1, 16) @ rht_mat).reshape(max_len, x.shape[1])

    if use_sm100_cutedsl_quant:
        q_data, scales_blocked = mxfp8_quantize_2d_1x32_cutedsl(
            rotated_bf16,
            block_size=32,
            scaling_mode="rceil",
            offs=m_offsets,
        )
    else:
        q_data, scales_rm = triton_to_mxfp8_dim0(
            rotated_bf16, inner_block_size=32, scaling_mode="rceil"
        )
        psc = ceil_div(x.shape[1] // 32, 4) * 4
        scales_blocked = to_blocked(scales_rm, use_triton_kernel=True).view(
            max_len, psc
        )
    return q_data, scales_blocked, m_offsets


def _bench_one_tensor_core_rht_shape(s: MoEShape, has_cutedsl_mxfp8: bool) -> list:
    torch.manual_seed(11)
    x = torch.randn(s.num_tokens, s.dim, device="cuda", dtype=torch.bfloat16)
    scores = torch.rand(s.num_tokens, s.top_k, device="cuda", dtype=torch.float32)
    selected = torch.randint(
        0, s.num_experts, (s.num_tokens, s.top_k), device="cuda", dtype=torch.int64
    )
    selected_i32 = selected.to(torch.int32)
    rht_mat = get_default_rht_matrix("cuda")

    g, _, _, _, pe = moe_route_indices(
        selected_i32,
        s.num_experts,
        alignment=128,
        require_coop_cutlass=True,
    )
    active_rows = int(pe[-1].item())
    logical_bytes = (
        s.num_tokens * s.dim * 2
        + active_rows * s.dim * 1
        + active_rows * (s.dim // 32) * 1
    )

    coop_rht_kernel_us = _bench_us(
        lambda: moe_permute_rht_quantize_mxfp8(
            x,
            g,
            rht_matrix=rht_mat,
            top_scores=scores,
            padded_group_end_offsets=pe,
            top_k=s.top_k,
            require_coop_cutlass=True,
        )
    )
    coop_rht_e2e_us = _bench_us(
        lambda: moe_route_rht_and_quantize_mxfp8(
            x,
            selected_i32,
            s.num_experts,
            rht_matrix=rht_mat,
            top_scores=scores,
            alignment=128,
        )
    )
    coop_peak_mib = _measure_peak_mib(
        lambda: moe_route_rht_and_quantize_mxfp8(
            x,
            selected_i32,
            s.num_experts,
            rht_matrix=rht_mat,
            top_scores=scores,
            alignment=128,
        )
    )
    coop_gbps = (logical_bytes / (coop_rht_e2e_us * 1e-6)) / 1e9
    coop_kernel_gbps = (logical_bytes / (coop_rht_kernel_us * 1e-6)) / 1e9

    try:
        torch.cuda.empty_cache()
        base_peak_mib = _measure_peak_mib(
            lambda: _baseline_route_permute_rht_quantize_mxfp8(
                x,
                selected,
                scores,
                rht_mat,
                s.num_experts,
                s.top_k,
                has_cutedsl_mxfp8,
                128,
            )
        )
        base_e2e_us = _bench_us(
            lambda: _baseline_route_permute_rht_quantize_mxfp8(
                x,
                selected,
                scores,
                rht_mat,
                s.num_experts,
                s.top_k,
                has_cutedsl_mxfp8,
                128,
            )
        )
        base_us_str = f"{base_e2e_us:.1f}"
        speedup_str = f"{base_e2e_us / coop_rht_e2e_us:.2f}x"
        base_gbps = (logical_bytes / (base_e2e_us * 1e-6)) / 1e9
        bw_str = f"{base_gbps:.0f} -> {coop_gbps:.0f} ({coop_kernel_gbps:.0f})"
        mem_str = f"{base_peak_mib:.0f} -> {coop_peak_mib:.0f}"
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        base_us_str = "OOM"
        speedup_str = "OOM -> OK"
        bw_str = f"OOM -> {coop_gbps:.0f} ({coop_kernel_gbps:.0f})"
        mem_str = f"OOM -> {coop_peak_mib:.0f}"

    return [
        s.name,
        base_us_str,
        f"{coop_rht_e2e_us:.1f}",
        f"{coop_rht_kernel_us:.1f}",
        speedup_str,
        bw_str,
        mem_str,
    ]


def run_tensor_core_rht_moe_benchmarks(shapes: list[MoEShape]) -> None:
    has_cutedsl_mxfp8 = _can_run_cutedsl_mxfp8_quant()
    quant_tag = (
        "cuBLAS-RHT + CuteDSL-SM100" if has_cutedsl_mxfp8 else "cuBLAS-RHT + Triton"
    )
    print(
        f"\n=== 5. Tensor Core Fusion A: Fused MoE Gather + Score + Warp MMA 16x16 RHT + coop.reduce MXFP8 (vs {quant_tag}) ==="
    )
    rows = []
    for s in shapes:
        torch.cuda.empty_cache()
        rows.append(_bench_one_tensor_core_rht_shape(s, has_cutedsl_mxfp8))
        torch.cuda.empty_cache()

    print(
        tabulate(
            rows,
            headers=[
                "Shape",
                "Unfused RHT+MXFP8 (us)",
                "Coop+TC Route+RHT+Q (us)",
                "Coop+TC RHT+Q Kernel (us)",
                "E2E Speedup",
                "Logical BW GB/s: Base -> Coop (Kernel)",
                "Peak Mem MiB (Base -> Coop)",
            ],
            tablefmt="github",
        )
    )


def _bench_one_tcgen05_outlier_shape(M: int, K: int, outliers_per_tile: int) -> list:
    torch.manual_seed(29)
    rht_mat = get_default_rht_matrix("cuda")
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    # Inject realistic heavy-tailed sparse outliers (~0.2% of activations at 64x std)
    y_tmp = (x.reshape(-1, 16).float() @ rht_mat.float()).reshape(M, K)
    num_spikes = max(1, (M // 128) * (K // 32) * (outliers_per_tile // 2))
    spike_rows = torch.randint(0, M, (num_spikes,), device="cuda")
    spike_cols = torch.randint(0, K, (num_spikes,), device="cuda")
    y_tmp[spike_rows, spike_cols] *= 64.0
    x = (y_tmp.reshape(-1, 16) @ rht_mat.float().t()).reshape(M, K).to(torch.bfloat16)
    del y_tmp

    # Measure SQNR improvement of outlier-aware MXFP8 vs plain RHT+MXFP8
    with torch.no_grad():
        exact_rot = (x.reshape(-1, 16).float() @ rht_mat.float()).reshape(M, K)
        plain_s, plain_q = to_mx(
            exact_rot,
            elem_dtype=torch.float8_e4m3fn,
            block_size=32,
            scaling_mode=ScaleCalculationMode.RCEIL,
        )
        plain_deq = MXTensor.from_qdata_and_scales(
            plain_q, plain_s, orig_dtype=torch.float32, block_size=32
        ).dequantize(torch.float32)
        plain_sqnr = float(compute_error(exact_rot, plain_deq).item())

        q_tc, s_tc, ov_tc, oi_tc = tcgen05_rht_outlier_quantize_mxfp8(
            x,
            rht_matrix=rht_mat,
            outliers_per_tile=outliers_per_tile,
            blocked_scale_output=False,
            require_tcgen05_tmem=True,
        )
        recon = MXTensor.from_qdata_and_scales(
            q_tc, s_tc, orig_dtype=torch.float32, block_size=32
        ).dequantize(torch.float32)
        recon.view(-1).scatter_add_(
            0, oi_tc.reshape(-1).to(torch.int64), ov_tc.reshape(-1)
        )
        outlier_sqnr = float(compute_error(exact_rot, recon).item())
        del exact_rot, plain_s, plain_q, plain_deq, q_tc, s_tc, ov_tc, oi_tc, recon

    tcgen05_us = _bench_us(
        lambda: tcgen05_rht_outlier_quantize_mxfp8(
            x,
            rht_matrix=rht_mat,
            outliers_per_tile=outliers_per_tile,
            blocked_scale_output=True,
            require_tcgen05_tmem=True,
        )
    )
    unfused_us = _bench_us(
        lambda: torch_rht_outlier_quantize_mxfp8(
            x,
            rht_matrix=rht_mat,
            outliers_per_tile=outliers_per_tile,
            blocked_scale_output=True,
        )
    )

    num_tiles = (M // 128) * (K // 32)
    logical_bytes = (
        M * K * 2 + M * K * 1 + M * (K // 32) * 1 + num_tiles * outliers_per_tile * 8
    )
    tcgen05_gbps = (logical_bytes / (tcgen05_us * 1e-6)) / 1e9
    unfused_gbps = (logical_bytes / (unfused_us * 1e-6)) / 1e9

    return [
        f"({M}, {K}) k={outliers_per_tile}",
        f"{unfused_us:.1f}",
        f"{tcgen05_us:.1f}",
        f"{unfused_us / tcgen05_us:.2f}x",
        f"{unfused_gbps:.0f} -> {tcgen05_gbps:.0f}",
        f"{plain_sqnr:.1f} -> {outlier_sqnr:.1f} dB (+{outlier_sqnr - plain_sqnr:.1f} dB)",
    ]


def run_tcgen05_tmem_outlier_benchmarks() -> None:
    if not coop_tcgen05_tmem_kernels_available():
        cap = torch.cuda.get_device_capability()
        print(
            f"\n=== 6. Tensor Core Fusion B: tcgen05 UMMA + TMEM + coop.topk_max_pairs skipped on SM{cap[0]}{cap[1]} (requires SM 10.x TMEM) ==="
        )
        return

    arch = resolve_coop_target_arch(require_tcgen05=True)
    print(
        f"\n=== 6. Tensor Core Fusion B: tcgen05 UMMA + TMEM + coop.topk_max_pairs Outlier-Aware RHT + MXFP8 (target={arch}) ==="
    )
    tile_shapes = [
        (1024, 4096, 8),
        (4096, 4096, 8),
        (4096, 7168, 8),
        (8192, 7168, 16),
    ]
    rows = []
    for M, K, k_out in tile_shapes:
        torch.cuda.empty_cache()
        rows.append(_bench_one_tcgen05_outlier_shape(M, K, k_out))
        torch.cuda.empty_cache()

    print(
        tabulate(
            rows,
            headers=[
                "Matrix Shape & Tile Top-K",
                "Unfused PyTorch+TopK+MX (us)",
                "tcgen05+TMEM+coop.topk (us)",
                "Speedup",
                "Logical BW GB/s (Base -> Fused)",
                "Outlier SQNR (Plain MXFP8 -> TMEM+TopK)",
            ],
            tablefmt="github",
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark cuda.coop.cutlass fused MoE routing, MXFP8 quantization, and Tensor Core fusions in torchao"
    )
    parser.add_argument(
        "--skip-layer",
        action="store_true",
        help="Skip end-to-end 3x grouped GEMM MoE layer benchmarks",
    )
    parser.add_argument(
        "--only-tensor-core",
        action="store_true",
        help="Run only Tensor Core + cuda.coop.cutlass fusion benchmarks (Sections 5 & 6)",
    )
    args = parser.parse_args()

    raise_if_coop_cutlass_unavailable("bench_coop_moe_routing")
    props = torch.cuda.get_device_properties(0)
    print(
        f"GPU: {props.name} (SM{props.major}{props.minor}, "
        f"{props.total_memory / (1024**3):.1f} GiB, "
        f"target={resolve_coop_target_arch()}, "
        f"tcgen05_tmem={coop_tcgen05_tmem_kernels_available()}) | "
        f"PyTorch {torch.__version__}"
    )

    free_gib = _free_vram_gib()
    shapes = DEFAULT_SHAPES
    if free_gib < 20.0:
        # Avoid host/swap thrashing on <=16 GiB cards for the 32,768-row x 7,168 DSV3-4096 case
        shapes = [
            s for s in DEFAULT_SHAPES if (s.num_tokens * s.top_k * s.dim * 2) <= 3e8
        ]

    if not args.only_tensor_core:
        run_routing_benchmarks(DEFAULT_SHAPES)
        run_permute_quantize_benchmarks(shapes)
        run_unpermute_combine_benchmarks(shapes)
        if not args.skip_layer:
            run_end_to_end_moe_layer_benchmarks()

    run_tensor_core_rht_moe_benchmarks(shapes)
    run_tcgen05_tmem_outlier_benchmarks()


if __name__ == "__main__":
    main()
