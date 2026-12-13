# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

if not torch.cuda.is_available():
    pytest.skip("CUDA not available", allow_module_level=True)

from torchao.float8.float8_utils import compute_error
from torchao.prototype.moe_training.kernels import coop_cutlass_utils
from torchao.prototype.moe_training.kernels.coop_cutlass_utils import (
    coop_cutlass_kernels_available,
    coop_cutlass_unavailable_reason,
    coop_tcgen05_tmem_kernels_available,
    resolve_coop_target_arch,
)
from torchao.prototype.moe_training.kernels.moe_routing import (
    get_default_rht_matrix,
    moe_permute_pad,
    moe_permute_quantize_mxfp8,
    moe_permute_rht_quantize_mxfp8,
    moe_route_and_pad,
    moe_route_and_quantize_mxfp8,
    moe_route_indices,
    moe_route_rht_and_quantize_mxfp8,
    moe_unpermute_and_combine,
    tcgen05_rht_outlier_quantize_mxfp8,
    torch_moe_permute_quantize_mxfp8,
    torch_moe_permute_rht_quantize_mxfp8,
    torch_moe_route_indices,
    torch_rht_outlier_quantize_mxfp8,
)
from torchao.prototype.moe_training.mxfp8_grouped_mm import (
    _sm100_kernels_available,
    _to_mxfp8_then_scaled_grouped_mm,
)
from torchao.prototype.moe_training.nvfp4_training import hadamard_cutedsl_utils
from torchao.prototype.mx_formats.config import ScaleCalculationMode
from torchao.quantization.quantize_.common import KernelPreference

torch._dynamo.config.cache_size_limit = 1000

_COOP_AVAILABLE = coop_cutlass_kernels_available()
_SKIP_IF_NO_COOP = pytest.mark.skipif(
    not _COOP_AVAILABLE,
    reason=f"cuda.coop.cutlass unavailable: {coop_cutlass_unavailable_reason()}",
)


def _assert_mxfp8_bit_exact(
    q_actual: torch.Tensor,
    s_actual: torch.Tensor,
    q_expected: torch.Tensor,
    s_expected: torch.Tensor,
) -> None:
    assert q_actual.shape == q_expected.shape
    assert s_actual.shape == s_expected.shape
    assert torch.equal(s_actual.view(torch.uint8), s_expected.view(torch.uint8)), (
        f"Scale mismatch at "
        f"{(s_actual.view(torch.uint8) != s_expected.view(torch.uint8)).nonzero()[:5]}"
    )
    qa_u8 = q_actual.view(torch.uint8)
    qe_u8 = q_expected.view(torch.uint8)
    both_nan = q_actual.isnan() & q_expected.isnan()
    mismatch = (qa_u8 != qe_u8) & (~both_nan)
    assert not mismatch.any(), f"Quantized FP8 mismatch at {mismatch.nonzero()[:5]}"


@_SKIP_IF_NO_COOP
@pytest.mark.parametrize("num_experts", [1, 4, 8, 12, 16, 64, 128, 255, 256])
@pytest.mark.parametrize("num_routed", [0, 1, 17, 512, 2048, 4096, 4097, 16384])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("alignment,min_size", [(32, 0), (128, 0), (128, 128)])
def test_moe_route_indices_bit_exact(
    num_experts: int,
    num_routed: int,
    dtype: torch.dtype,
    alignment: int,
    min_size: int,
):
    torch.manual_seed(1234 + num_experts + num_routed)
    if num_routed == 4097 and num_experts > 1:
        # Highly skewed distribution with empty intermediate experts
        expert_ids = torch.zeros(num_routed, device="cuda", dtype=dtype)
        expert_ids[::7] = num_experts - 1
    else:
        expert_ids = torch.randint(
            0, num_experts, (num_routed,), device="cuda", dtype=dtype
        )

    coop_res = moe_route_indices(
        expert_ids,
        num_experts,
        alignment=alignment,
        min_expert_size=min_size,
        require_coop_cutlass=True,
    )
    ref_res = torch_moe_route_indices(
        expert_ids,
        num_experts,
        alignment=alignment,
        min_expert_size=min_size,
    )

    for actual, expected, name in zip(
        coop_res,
        ref_res,
        (
            "gather_indices",
            "scatter_indices",
            "num_tokens_per_expert",
            "padded_group_start_offsets",
            "padded_group_end_offsets",
        ),
    ):
        assert torch.equal(actual, expected), f"{name} mismatch"


@_SKIP_IF_NO_COOP
@pytest.mark.parametrize("K", [32, 64, 96, 128, 256, 1408, 2048])
@pytest.mark.parametrize("scaling_mode", ["rceil", "floor"])
@pytest.mark.parametrize("blocked_scale_output", [False, True])
@pytest.mark.parametrize("x_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("score_dtype", [None, torch.float32, torch.bfloat16])
def test_moe_permute_quantize_mxfp8_bit_exact(
    K: int,
    scaling_mode: str,
    blocked_scale_output: bool,
    x_dtype: torch.dtype,
    score_dtype: torch.dtype | None,
):
    torch.manual_seed(42 + K)
    num_tokens = 83
    top_k = 2
    num_experts = 8
    x = torch.randn(num_tokens, K, device="cuda", dtype=x_dtype)
    # Inject IEEE-754 edge cases: all-zero block, subnormal, Inf, NaN
    x[0, :32] = 0.0
    if x_dtype == torch.float32:
        x[1, :4] = 1e-40
    x[2, 0] = float("inf")
    x[3, 0] = float("nan")

    selected = torch.randint(
        0, num_experts, (num_tokens, top_k), device="cuda", dtype=torch.int32
    )
    top_scores = (
        torch.rand(num_tokens, top_k, device="cuda", dtype=score_dtype)
        if score_dtype is not None
        else None
    )

    gather_idx, _, _, _, padded_ends = moe_route_indices(
        selected, num_experts, alignment=128, require_coop_cutlass=True
    )

    # 1. Full buffer comparison (zero_slack_tail=True)
    q_coop, s_coop = moe_permute_quantize_mxfp8(
        x,
        gather_idx,
        top_scores=top_scores,
        padded_group_end_offsets=padded_ends,
        top_k=top_k,
        scaling_mode=scaling_mode,
        blocked_scale_output=blocked_scale_output,
        zero_slack_tail=True,
        require_coop_cutlass=True,
    )
    q_ref, s_ref = torch_moe_permute_quantize_mxfp8(
        x,
        gather_idx,
        top_scores=top_scores,
        padded_group_end_offsets=padded_ends,
        top_k=top_k,
        scaling_mode=scaling_mode,
        blocked_scale_output=blocked_scale_output,
        zero_slack_tail=True,
    )
    _assert_mxfp8_bit_exact(q_coop, s_coop, q_ref, s_ref)

    # 2. Fast-path early-exit past offs[-1] (zero_slack_tail=False):
    # Active prefix [0, offs[-1]) must be bit-exact in both qdata and blocked scales.
    q_fast, s_fast = moe_permute_quantize_mxfp8(
        x,
        gather_idx,
        top_scores=top_scores,
        padded_group_end_offsets=padded_ends,
        top_k=top_k,
        scaling_mode=scaling_mode,
        blocked_scale_output=blocked_scale_output,
        zero_slack_tail=False,
        require_coop_cutlass=True,
    )
    active_rows = int(padded_ends[-1].item())
    _assert_mxfp8_bit_exact(
        q_fast[:active_rows],
        s_fast[:active_rows],
        q_ref[:active_rows],
        s_ref[:active_rows],
    )


@_SKIP_IF_NO_COOP
def test_ep_dummy_row_sentinel_compatibility():
    """Verify gather_indices using dummy row index ``num_tokens * top_k`` (EP convention)
    produces zero-padded rows identically to ``-1`` sentinels.
    """
    torch.manual_seed(7)
    num_tokens, K = 64, 256
    x = torch.randn(num_tokens, K, device="cuda", dtype=torch.bfloat16)
    gather_neg1 = torch.full((128,), -1, device="cuda", dtype=torch.int32)
    gather_neg1[:num_tokens] = torch.arange(
        num_tokens, device="cuda", dtype=torch.int32
    )
    gather_ep = torch.where(
        gather_neg1 < 0,
        torch.full_like(gather_neg1, num_tokens),
        gather_neg1,
    )

    q1, s1 = moe_permute_quantize_mxfp8(x, gather_neg1, require_coop_cutlass=True)
    q2, s2 = moe_permute_quantize_mxfp8(x, gather_ep, require_coop_cutlass=True)
    _assert_mxfp8_bit_exact(q1, s1, q2, s2)

    p1 = moe_permute_pad(x, gather_neg1, require_coop_cutlass=True)
    p2 = moe_permute_pad(x, gather_ep, require_coop_cutlass=True)
    assert torch.equal(p1, p2)


@_SKIP_IF_NO_COOP
@pytest.mark.parametrize("K", [76, 256])
@pytest.mark.parametrize("top_k", [1, 2, 4])
@pytest.mark.parametrize("score_before_experts", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_moe_permute_pad_and_unpermute_autograd_parity(
    K: int,
    top_k: int,
    score_before_experts: bool,
    dtype: torch.dtype,
):
    torch.manual_seed(99 + K + top_k)
    num_tokens = 91
    num_experts = 8
    x_ref = torch.randn(num_tokens, K, device="cuda", dtype=dtype, requires_grad=True)
    x_coop = x_ref.detach().clone().requires_grad_(True)
    scores_ref = torch.rand(
        num_tokens,
        top_k,
        device="cuda",
        dtype=torch.float32,
        requires_grad=True,
    )
    scores_coop = scores_ref.detach().clone().requires_grad_(True)
    selected = torch.randint(
        0, num_experts, (num_tokens, top_k), device="cuda", dtype=torch.int64
    )

    padded_coop, meta_coop = moe_route_and_pad(
        x_coop,
        selected,
        num_experts,
        top_scores=scores_coop if score_before_experts else None,
        alignment=32,
        zero_slack_tail=True,
        kernel_preference=KernelPreference.AUTO,
    )
    padded_ref, meta_ref = moe_route_and_pad(
        x_ref,
        selected,
        num_experts,
        top_scores=scores_ref if score_before_experts else None,
        alignment=32,
        zero_slack_tail=True,
        kernel_preference=KernelPreference.EMULATED,
    )
    assert torch.equal(padded_coop, padded_ref)

    # Apply a smooth per-column linear scaling to simulate expert transformation
    col_weight = torch.linspace(0.5, 1.5, K, device="cuda", dtype=dtype)
    expert_coop = padded_coop * col_weight
    expert_ref = padded_ref * col_weight

    out_coop = moe_unpermute_and_combine(
        expert_coop,
        meta_coop,
        top_scores=None if score_before_experts else scores_coop,
        kernel_preference=KernelPreference.AUTO,
    )
    out_ref = moe_unpermute_and_combine(
        expert_ref,
        meta_ref,
        top_scores=None if score_before_experts else scores_ref,
        kernel_preference=KernelPreference.EMULATED,
    )

    grad_upstream = torch.randn_like(out_ref)
    out_coop.backward(grad_upstream)
    out_ref.backward(grad_upstream)

    tol = (1e-2, 1e-2) if dtype == torch.bfloat16 else (1e-5, 1e-5)
    torch.testing.assert_close(out_coop, out_ref, rtol=tol[0], atol=tol[1])
    torch.testing.assert_close(x_coop.grad, x_ref.grad, rtol=tol[0], atol=tol[1])
    torch.testing.assert_close(scores_coop.grad, scores_ref.grad, rtol=1e-4, atol=1e-4)


@_SKIP_IF_NO_COOP
@pytest.mark.parametrize("score_before_experts", [True, False])
def test_end_to_end_mxfp8_moe_layer_fwd_bwd(score_before_experts: bool):
    """Verify pre-swizzled ``MXTensor`` from ``moe_route_and_quantize_mxfp8``
    drives ``w1`` and ``w3`` ``_to_mxfp8_then_scaled_grouped_mm`` without
    redundant quantization or padding, and propagates accurate gradients to
    ``x``, ``top_scores``, and ``w1, w2, w3``.
    """
    torch.manual_seed(2026)
    num_tokens, dim, hidden_dim = 256, 256, 512
    num_experts, top_k = 8, 2

    mm_pref = (
        KernelPreference.AUTO
        if _sm100_kernels_available()
        else KernelPreference.EMULATED
    )

    x_bf16 = torch.randn(
        num_tokens, dim, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    x_mx = x_bf16.detach().clone().requires_grad_(True)
    scores_bf16 = torch.rand(
        num_tokens,
        top_k,
        device="cuda",
        dtype=torch.float32,
        requires_grad=True,
    )
    scores_mx = scores_bf16.detach().clone().requires_grad_(True)
    selected = torch.randint(
        0, num_experts, (num_tokens, top_k), device="cuda", dtype=torch.int32
    )

    w1_ref = (
        torch.randn(num_experts, hidden_dim, dim, device="cuda", dtype=torch.bfloat16)
        * 0.02
    ).requires_grad_(True)
    w2_ref = (
        torch.randn(num_experts, dim, hidden_dim, device="cuda", dtype=torch.bfloat16)
        * 0.02
    ).requires_grad_(True)
    w3_ref = (
        torch.randn(num_experts, hidden_dim, dim, device="cuda", dtype=torch.bfloat16)
        * 0.02
    ).requires_grad_(True)

    w1_mx = w1_ref.detach().clone().requires_grad_(True)
    w2_mx = w2_ref.detach().clone().requires_grad_(True)
    w3_mx = w3_ref.detach().clone().requires_grad_(True)

    # BF16 reference MoE forward + backward
    routed_ref, meta_ref = moe_route_and_pad(
        x_bf16,
        selected,
        num_experts,
        top_scores=scores_bf16 if score_before_experts else None,
        alignment=128,
        kernel_preference=KernelPreference.EMULATED,
    )
    offs_ref = meta_ref.padded_group_end_offsets
    h_ref = F.silu(
        torch._grouped_mm(routed_ref, w1_ref.transpose(-2, -1), offs=offs_ref)
    ) * torch._grouped_mm(routed_ref, w3_ref.transpose(-2, -1), offs=offs_ref)
    y_pad_ref = torch._grouped_mm(h_ref, w2_ref.transpose(-2, -1), offs=offs_ref)
    out_ref = moe_unpermute_and_combine(
        y_pad_ref,
        meta_ref,
        top_scores=None if score_before_experts else scores_bf16,
        kernel_preference=KernelPreference.EMULATED,
    )

    # Fused coop MXFP8 MoE forward + backward (single MXTensor shared by w1 & w3)
    routed_mx, meta_mx = moe_route_and_quantize_mxfp8(
        x_mx,
        selected,
        num_experts,
        top_scores=scores_mx if score_before_experts else None,
        alignment=128,
        scaling_mode=ScaleCalculationMode.RCEIL,
        blocked_scale_output=True,
    )
    offs_mx = meta_mx.padded_group_end_offsets
    h1_mx = _to_mxfp8_then_scaled_grouped_mm(
        routed_mx,
        w1_mx.transpose(-2, -1),
        offs=offs_mx,
        kernel_preference=mm_pref,
        wgrad_with_hp=True,
        scale_calculation_mode=ScaleCalculationMode.RCEIL,
    )
    h3_mx = _to_mxfp8_then_scaled_grouped_mm(
        routed_mx,
        w3_mx.transpose(-2, -1),
        offs=offs_mx,
        kernel_preference=mm_pref,
        wgrad_with_hp=True,
        scale_calculation_mode=ScaleCalculationMode.RCEIL,
    )
    y_pad_mx = _to_mxfp8_then_scaled_grouped_mm(
        F.silu(h1_mx) * h3_mx,
        w2_mx.transpose(-2, -1),
        offs=offs_mx,
        kernel_preference=mm_pref,
        wgrad_with_hp=True,
        scale_calculation_mode=ScaleCalculationMode.RCEIL,
    )
    out_mx = moe_unpermute_and_combine(
        y_pad_mx,
        meta_mx,
        top_scores=None if score_before_experts else scores_mx,
    )

    # 1. Compare fused coop MXFP8 against unfused PyTorch MXFP8 reference: must match!
    x_mx_emu = x_bf16.detach().clone().requires_grad_(True)
    scores_mx_emu = scores_bf16.detach().clone().requires_grad_(True)
    w1_emu = w1_ref.detach().clone().requires_grad_(True)
    w2_emu = w2_ref.detach().clone().requires_grad_(True)
    w3_emu = w3_ref.detach().clone().requires_grad_(True)

    routed_emu, meta_emu = moe_route_and_quantize_mxfp8(
        x_mx_emu,
        selected,
        num_experts,
        top_scores=scores_mx_emu if score_before_experts else None,
        alignment=128,
        scaling_mode=ScaleCalculationMode.RCEIL,
        blocked_scale_output=True,
        kernel_preference=KernelPreference.EMULATED,
    )
    offs_emu = meta_emu.padded_group_end_offsets
    h1_emu = _to_mxfp8_then_scaled_grouped_mm(
        routed_emu,
        w1_emu.transpose(-2, -1),
        offs=offs_emu,
        kernel_preference=mm_pref,
        wgrad_with_hp=True,
        scale_calculation_mode=ScaleCalculationMode.RCEIL,
    )
    h3_emu = _to_mxfp8_then_scaled_grouped_mm(
        routed_emu,
        w3_emu.transpose(-2, -1),
        offs=offs_emu,
        kernel_preference=mm_pref,
        wgrad_with_hp=True,
        scale_calculation_mode=ScaleCalculationMode.RCEIL,
    )
    y_pad_emu = _to_mxfp8_then_scaled_grouped_mm(
        F.silu(h1_emu) * h3_emu,
        w2_emu.transpose(-2, -1),
        offs=offs_emu,
        kernel_preference=mm_pref,
        wgrad_with_hp=True,
        scale_calculation_mode=ScaleCalculationMode.RCEIL,
    )
    out_emu = moe_unpermute_and_combine(
        y_pad_emu,
        meta_emu,
        top_scores=None if score_before_experts else scores_mx_emu,
        kernel_preference=KernelPreference.EMULATED,
    )

    labels = torch.ones_like(out_ref)
    F.mse_loss(out_ref, labels).backward()
    F.mse_loss(out_mx, labels).backward()
    F.mse_loss(out_emu, labels).backward()

    torch.testing.assert_close(out_mx, out_emu, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(x_mx.grad, x_mx_emu.grad, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(scores_mx.grad, scores_mx_emu.grad, rtol=1e-4, atol=1e-5)

    # 2. Pure 3-stage MXFP8 SwiGLU MoE vs BF16 SQNR checks
    assert compute_error(out_ref, out_mx).item() >= 22.5
    assert compute_error(x_bf16.grad, x_mx.grad).item() >= 22.5
    assert compute_error(scores_bf16.grad, scores_mx.grad).item() >= 14.0
    assert compute_error(w1_ref.grad, w1_mx.grad).item() >= 21.0
    assert compute_error(w2_ref.grad, w2_mx.grad).item() >= 21.0
    assert compute_error(w3_ref.grad, w3_mx.grad).item() >= 21.0


def test_fake_tensor_registrations():
    """Verify FakeTensor meta propagation on all registered custom ops."""
    with FakeTensorMode():
        x = torch.empty((128, 256), device="cuda", dtype=torch.bfloat16)
        ids = torch.empty((128, 2), device="cuda", dtype=torch.int32)
        scores = torch.empty((128, 2), device="cuda", dtype=torch.float32)

        g, s, c, ps, pe = torch.ops.torchao.coop_moe_route_indices.default(
            ids, 8, 128, 0
        )
        assert g.shape == (128 * 2 + 8 * 128,)
        assert s.shape == (256,)
        assert c.shape == ps.shape == pe.shape == (8,)

        q, sc = torch.ops.torchao.coop_moe_permute_quantize_mxfp8.default(
            x, g, scores, pe, 2, "rceil", True, True, False
        )
        assert q.shape == (g.shape[0], 256)
        assert q.dtype == torch.float8_e4m3fn
        assert sc.shape == (g.shape[0], 8)
        assert sc.dtype == torch.float8_e8m0fnu

        p = torch.ops.torchao.coop_moe_permute_pad.default(x, g, scores, pe, 2, False)
        assert p.shape == (g.shape[0], 256)

        u = torch.ops.torchao.coop_moe_unpermute_combine.default(p, s, 2, scores)
        assert u.shape == (128, 256)

        gx, gs = torch.ops.torchao.coop_moe_unpermute_combine_scores_bwd.default(
            p, x, s, scores, 2
        )
        assert gx.shape == x.shape
        assert gs.shape == scores.shape


@_SKIP_IF_NO_COOP
def test_torch_compile_fullgraph_and_dynamic_shapes():
    """Verify ``torch.compile(fullgraph=True, dynamic=True)`` traces and executes
    both single-CTA and multi-CTA token counts without graph breaks or D2H syncs.
    """
    num_experts, top_k, dim, hidden_dim = 8, 2, 256, 512
    w1 = (
        torch.randn(num_experts, hidden_dim, dim, device="cuda", dtype=torch.bfloat16)
        * 0.02
    )
    w2 = (
        torch.randn(num_experts, dim, hidden_dim, device="cuda", dtype=torch.bfloat16)
        * 0.02
    )
    w3 = (
        torch.randn(num_experts, hidden_dim, dim, device="cuda", dtype=torch.bfloat16)
        * 0.02
    )

    def moe_step(x, selected, scores):
        padded, meta = moe_route_and_pad(
            x, selected, num_experts, top_scores=scores, alignment=128
        )
        with torch.no_grad():
            q, s = moe_permute_quantize_mxfp8(
                x,
                meta.gather_indices,
                top_scores=scores,
                padded_group_end_offsets=meta.padded_group_end_offsets,
                top_k=top_k,
            )
        offs = meta.padded_group_end_offsets
        h = F.silu(
            torch._grouped_mm(padded, w1.transpose(-2, -1), offs=offs)
        ) * torch._grouped_mm(padded, w3.transpose(-2, -1), offs=offs)
        y_pad = torch._grouped_mm(h, w2.transpose(-2, -1), offs=offs)
        out = moe_unpermute_and_combine(y_pad, meta)
        return out, q, s

    compiled_step = torch.compile(moe_step, fullgraph=True, dynamic=True)

    # Span single-CTA (73*2=146) and multi-CTA (2300*2=4600 > 4096) shapes
    for num_tokens in (73, 512, 2300):
        torch.manual_seed(num_tokens)
        x = torch.randn(
            num_tokens,
            dim,
            device="cuda",
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        x_eager = x.detach().clone().requires_grad_(True)
        scores = torch.rand(
            num_tokens,
            top_k,
            device="cuda",
            dtype=torch.float32,
            requires_grad=True,
        )
        scores_eager = scores.detach().clone().requires_grad_(True)
        selected = torch.randint(
            0,
            num_experts,
            (num_tokens, top_k),
            device="cuda",
            dtype=torch.int32,
        )

        out_c, q_c, s_c = compiled_step(x, selected, scores)
        out_e, q_e, s_e = moe_step(x_eager, selected, scores_eager)

        out_c.sum().backward()
        out_e.sum().backward()

        torch.testing.assert_close(out_c, out_e, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(x.grad, x_eager.grad, rtol=1e-2, atol=1e-2)
        # Inductor fuses silu*mul backward in FP32 vs eager BF16 intermediates
        torch.testing.assert_close(
            scores.grad, scores_eager.grad, rtol=2e-2, atol=1.5e-2
        )
        assert compute_error(scores_eager.grad, scores.grad).item() >= 35.0
        assert q_c.shape == q_e.shape and s_c.shape == s_e.shape


def test_graceful_fallback_when_coop_unavailable(monkeypatch):
    """When ``coop_cutlass_kernels_available()`` returns ``False`` (e.g. CUDA 12
    or missing ``cuda-coop-cutlass``), ``KernelPreference.AUTO`` must fall back
    transparently while ``require_coop_cutlass=True`` raises ``NotImplementedError``.
    """
    monkeypatch.setattr(
        coop_cutlass_utils, "coop_cutlass_kernels_available", lambda: False
    )

    torch.manual_seed(0)
    x = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    scores = torch.rand(64, 2, device="cuda", dtype=torch.float32, requires_grad=True)
    selected = torch.randint(0, 8, (64, 2), device="cuda", dtype=torch.int32)

    with pytest.raises(NotImplementedError, match="cuda-coop-cutlass"):
        moe_route_indices(selected, 8, require_coop_cutlass=True)

    # AUTO falls back cleanly even under torch.compile(fullgraph=True)
    def fallback_fn(x_in, sel_in, sc_in):
        padded, meta = moe_route_and_pad(
            x_in, sel_in, 8, top_scores=sc_in, alignment=32
        )
        with torch.no_grad():
            q, s = moe_permute_quantize_mxfp8(
                x_in, meta.gather_indices, top_scores=sc_in, top_k=2
            )
        out = moe_unpermute_and_combine(padded, meta)
        return out, q, s

    compiled_fallback = torch.compile(fallback_fn, fullgraph=True)
    out, q, s = compiled_fallback(x, selected, scores)
    out.sum().backward()
    assert out.shape == (64, 128)
    assert q.shape[1] == 128
    assert x.grad is not None and scores.grad is not None

    # num_experts > 256 also falls back transparently under AUTO
    sel_large = torch.randint(0, 300, (64, 2), device="cuda", dtype=torch.int32)
    g, sc_idx, cnts, _, _ = moe_route_indices(sel_large, 300, alignment=32)
    assert cnts.shape == (300,) and int(cnts.sum().item()) == 128


@pytest.mark.parametrize(
    "cap,expected_std,expected_tcgen05",
    [
        ((10, 0), "sm_100a", "sm_100a"),  # B200 / GB200
        ((10, 3), "sm_103a", "sm_103a"),  # B300 / GB300
        ((10, 7), "sm_103f", "sm_103f"),  # Vera Rubin on CUDA 13.2 NVRTC
        ((12, 0), "sm_120a", None),  # RTX 5080 / RTX PRO 6000
        ((12, 1), "sm_121a", None),  # DGX Spark GB10
    ],
)
def test_target_arch_resolution_and_tcgen05_gating(
    monkeypatch, cap, expected_std, expected_tcgen05
):
    """Verify target resolution across Blackwell, Blackwell Ultra, DGX Spark,
    and Vera Rubin (SM 10.7 family fallback ``sm_103f`` on CUDA 13.2 NVRTC), and
    confirm ``tcgen05`` gating excludes SM 12.x consumer/workstation Blackwell.
    """
    monkeypatch.delenv("CUTE_DSL_ARCH", raising=False)
    monkeypatch.setattr(coop_cutlass_utils, "_coop_cutlass_toolchain_issue", lambda: "")
    monkeypatch.setattr(
        coop_cutlass_utils,
        "_get_nvrtc_supported_archs",
        lambda: (75, 80, 86, 89, 90, 100, 103, 110, 120, 121),
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **kw: cap)

    assert resolve_coop_target_arch(require_tcgen05=False) == expected_std
    assert resolve_coop_target_arch(require_tcgen05=True) == expected_tcgen05
    assert hadamard_cutedsl_utils._is_tcgen05_sm() == (cap[0] in (10, 11))


@_SKIP_IF_NO_COOP
@pytest.mark.parametrize(
    "num_tokens,num_experts,top_k,K",
    [
        (19, 4, 1, 32),
        (45, 8, 2, 64),
        (73, 16, 4, 96),
        (128, 32, 8, 256),
    ],
)
@pytest.mark.parametrize("blocked_scale_output", [False, True])
@pytest.mark.parametrize("scaling_mode", ["rceil", "floor"])
@pytest.mark.parametrize("has_scores", [False, True])
def test_moe_permute_rht_quantize_mxfp8_bit_exact(
    num_tokens: int,
    num_experts: int,
    top_k: int,
    K: int,
    blocked_scale_output: bool,
    scaling_mode: str,
    has_scores: bool,
):
    """Bit-exact validation of Warp Tensor Core ``16x16`` Hadamard RHT +
    ``coop.reduce`` sub-warp MXFP8 quantization against PyTorch reference.
    """
    torch.manual_seed(101 + num_tokens + K)
    x = torch.randn(num_tokens, K, device="cuda", dtype=torch.bfloat16)
    selected = torch.randint(
        0, num_experts, (num_tokens, top_k), device="cuda", dtype=torch.int32
    )
    scores = (
        torch.rand(num_tokens, top_k, device="cuda", dtype=torch.float32)
        if has_scores
        else None
    )
    gather_idx, _, _, _, padded_ends = moe_route_indices(
        selected, num_experts=num_experts, alignment=128
    )

    q_coop, s_coop = moe_permute_rht_quantize_mxfp8(
        x,
        gather_idx,
        top_scores=scores,
        padded_group_end_offsets=padded_ends,
        top_k=top_k,
        scaling_mode=scaling_mode,
        blocked_scale_output=blocked_scale_output,
        zero_slack_tail=True,
        require_coop_cutlass=True,
    )
    q_ref, s_ref = torch_moe_permute_rht_quantize_mxfp8(
        x,
        gather_idx,
        top_scores=scores,
        padded_group_end_offsets=padded_ends,
        top_k=top_k,
        scaling_mode=scaling_mode,
        blocked_scale_output=blocked_scale_output,
    )
    assert torch.equal(q_coop.view(torch.uint8), q_ref.view(torch.uint8))
    assert torch.equal(s_coop.view(torch.uint8), s_ref.view(torch.uint8))


@_SKIP_IF_NO_COOP
def test_moe_route_rht_and_quantize_mxfp8_autograd_and_compile():
    """Verify end-to-end Hadamard-rotated MXFP8 MoE forward, backward (inverse
    ``R^T`` unrotation + score gradient), and ``torch.compile(fullgraph=True)``.
    """
    torch.manual_seed(77)
    T, D, H, E, K = 128, 256, 512, 8, 2
    mm_pref = (
        KernelPreference.AUTO
        if _sm100_kernels_available()
        else KernelPreference.EMULATED
    )
    rht = get_default_rht_matrix("cuda")

    x_base = torch.randn(T, D, device="cuda", dtype=torch.bfloat16)
    s_base = torch.softmax(
        torch.randn(T, K, device="cuda", dtype=torch.float32), dim=-1
    )
    ids = torch.randint(0, E, (T, K), device="cuda", dtype=torch.int32)
    w1_base = torch.randn(E, H, D, device="cuda", dtype=torch.bfloat16) * 0.05
    w1_rot = (
        (w1_base.reshape(-1, 16).float() @ rht.float())
        .reshape_as(w1_base)
        .to(torch.bfloat16)
    )

    x_tc = x_base.clone().requires_grad_(True)
    s_tc = s_base.clone().requires_grad_(True)
    w_tc = w1_rot.clone().requires_grad_(True)
    mx_tc, meta_tc = moe_route_rht_and_quantize_mxfp8(
        x_tc, ids, E, rht_matrix=rht, top_scores=s_tc
    )
    y_tc = _to_mxfp8_then_scaled_grouped_mm(
        mx_tc,
        w_tc.transpose(-2, -1),
        offs=meta_tc.padded_group_end_offsets,
        kernel_preference=mm_pref,
        wgrad_with_hp=True,
    )
    out_tc = moe_unpermute_and_combine(y_tc, meta_tc)

    x_em = x_base.clone().requires_grad_(True)
    s_em = s_base.clone().requires_grad_(True)
    w_em = w1_rot.clone().requires_grad_(True)
    mx_em, meta_em = moe_route_rht_and_quantize_mxfp8(
        x_em,
        ids,
        E,
        rht_matrix=rht,
        top_scores=s_em,
        kernel_preference=KernelPreference.EMULATED,
    )
    y_em = _to_mxfp8_then_scaled_grouped_mm(
        mx_em,
        w_em.transpose(-2, -1),
        offs=meta_em.padded_group_end_offsets,
        kernel_preference=mm_pref,
        wgrad_with_hp=True,
    )
    out_em = moe_unpermute_and_combine(
        y_em, meta_em, kernel_preference=KernelPreference.EMULATED
    )

    grad_out = torch.randn_like(out_tc)
    out_tc.backward(grad_out)
    out_em.backward(grad_out)

    torch.testing.assert_close(out_tc, out_em, rtol=0, atol=0)
    torch.testing.assert_close(x_tc.grad, x_em.grad, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(s_tc.grad, s_em.grad, rtol=1e-4, atol=1e-4)

    @torch.compile(fullgraph=True, dynamic=True)
    def compiled_rht_route(x_in, ids_in, sc_in):
        mx, meta = moe_route_rht_and_quantize_mxfp8(x_in, ids_in, E, top_scores=sc_in)
        return mx.qdata, mx.scale, meta.num_tokens_per_expert

    qd, sc_o, cnt = compiled_rht_route(x_base, ids, s_base)
    assert qd.shape[1] == D and int(cnt.sum().item()) == T * K
    assert sc_o.dtype == torch.float8_e8m0fnu


@_SKIP_IF_NO_COOP
def test_coop_010_histogram_fallback_sentinel_safety_and_rht_device_check(monkeypatch):
    """Verify PyPI 0.1.0 (_HAS_HISTOGRAM_COMPOSITE=False) single-CTA routing parity,
    out-of-range (-1) sentinel safety across single-CTA and multi-CTA, and RHT
    device-consistency validation.
    """
    from torchao.prototype.moe_training.kernels import _coop_moe_kernels_impl as impl

    orig_has_hc = bool(impl._HAS_HISTOGRAM_COMPOSITE)
    with monkeypatch.context() as mp:
        mp.setattr(impl, "_HAS_HISTOGRAM_COMPOSITE", False)
        for num_tokens, num_experts, top_k in ((64, 8, 2), (128, 256, 4)):
            torch.manual_seed(300 + num_experts)
            ids = torch.randint(
                0, num_experts, (num_tokens, top_k), device="cuda", dtype=torch.int32
            )
            g_coop, s_coop, c_coop, ps_coop, pe_coop = moe_route_indices(
                ids, num_experts=num_experts, alignment=128, require_coop_cutlass=True
            )
            g_ref, s_ref, c_ref, ps_ref, pe_ref = moe_route_indices(
                ids,
                num_experts=num_experts,
                alignment=128,
                kernel_preference=KernelPreference.EMULATED,
            )
            assert torch.equal(g_coop, g_ref)
            assert torch.equal(s_coop, s_ref)
            assert torch.equal(c_coop, c_ref)
            assert torch.equal(ps_coop, ps_ref)
            assert torch.equal(pe_coop, pe_ref)

    # Out-of-range (-1 and >= num_experts) sentinels across both 16 and 256 experts
    # (including valid tokens routed to expert 255) across single-CTA (both composite
    # and 0.1.0 fallback) and multi-CTA.
    for use_hc in (False, True):
        if use_hc and not orig_has_hc:
            continue
        monkeypatch.setattr(impl, "_HAS_HISTOGRAM_COMPOSITE", use_hc)
        for num_experts in (16, 256):
            for num_tokens in (64, 2400):
                torch.manual_seed(700 + num_experts + num_tokens)
                ids_sent = torch.randint(
                    0, num_experts, (num_tokens, 2), device="cuda", dtype=torch.int32
                )
                ids_sent[1, 0] = num_experts - 1  # Ensure real max expert (e.g. 255) is present
                ids_sent.view(-1)[::17] = -1
                ids_sent.view(-1)[3::29] = num_experts + 5
                g_s, sc_s, cnt_s, ps_s, pe_s = moe_route_indices(
                    ids_sent,
                    num_experts=num_experts,
                    alignment=32,
                    require_coop_cutlass=True,
                )
                g_r, sc_r, cnt_r, ps_r, pe_r = moe_route_indices(
                    ids_sent,
                    num_experts=num_experts,
                    alignment=32,
                    kernel_preference=KernelPreference.EMULATED,
                )
                assert torch.equal(g_s, g_r)
                assert torch.equal(sc_s, sc_r)
                assert torch.equal(cnt_s, cnt_r)
                assert torch.equal(ps_s, ps_r)
                assert torch.equal(pe_s, pe_r)

    # Mismatched CPU rht_matrix raises a clear ValueError before launch.
    x = torch.randn(32, 64, device="cuda", dtype=torch.bfloat16)
    g_ok, _, _, _, pe_ok = moe_route_indices(
        torch.randint(0, 4, (32, 1), device="cuda", dtype=torch.int32),
        num_experts=4,
        alignment=32,
    )
    rht_cpu = get_default_rht_matrix("cpu")
    with pytest.raises(ValueError, match="rht_matrix device"):
        moe_permute_rht_quantize_mxfp8(
            x,
            g_ok,
            rht_matrix=rht_cpu,
            padded_group_end_offsets=pe_ok,
            require_coop_cutlass=True,
        )


def test_tcgen05_rht_outlier_quantize_mxfp8_and_fake_tensor():
    """Validate ``tcgen05`` UMMA + ``TMEM`` + ``coop.topk_max_pairs`` outlier-aware
    Hadamard RHT + MXFP8 quantization (live on SM 10.x; FakeTensor + fallback on SM 12.x/8.x).
    """
    with FakeTensorMode():
        fx = torch.empty(256, 128, device="cuda", dtype=torch.bfloat16)
        frht = torch.empty(16, 16, device="cuda", dtype=torch.bfloat16)
        fq, fs, fov, foi = (
            torch.ops.torchao.coop_tcgen05_rht_outlier_quantize_mxfp8.default(
                fx, frht, 8, "rceil", True
            )
        )
        assert fq.shape == (256, 128) and fq.dtype == torch.float8_e4m3fn
        assert fs.shape == (256, 4) and fs.dtype == torch.float8_e8m0fnu
        assert fov.shape == (8, 8) and fov.dtype == torch.float32
        assert foi.shape == (8, 8) and foi.dtype == torch.int32

        # Near-limit int32 flat index capacity succeeds; >= 2^31 elements raises ValueError.
        fx_ok = torch.empty(65536, 32736, device="cuda", dtype=torch.bfloat16)
        _, _, _, foi_ok = (
            torch.ops.torchao.coop_tcgen05_rht_outlier_quantize_mxfp8.default(
                fx_ok, frht, 8, "rceil", True
            )
        )
        assert foi_ok.dtype == torch.int32

        fx_huge = torch.empty(65536, 32768, device="cuda", dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="int32"):
            torch.ops.torchao.coop_tcgen05_rht_outlier_quantize_mxfp8.default(
                fx_huge, frht, 8, "rceil", True
            )
        with pytest.raises(ValueError, match="int32"):
            tcgen05_rht_outlier_quantize_mxfp8(
                fx_huge,
                rht_matrix=frht,
                kernel_preference=KernelPreference.EMULATED,
            )

        frht_cpu = torch.empty(16, 16, device="cpu", dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="rht_matrix device"):
            torch.ops.torchao.coop_tcgen05_rht_outlier_quantize_mxfp8.default(
                fx, frht_cpu, 8, "rceil", True
            )
        with pytest.raises(ValueError, match="rht_matrix device"):
            tcgen05_rht_outlier_quantize_mxfp8(
                fx,
                rht_matrix=frht_cpu,
                kernel_preference=KernelPreference.EMULATED,
            )

    torch.manual_seed(2027)
    M, K, k_out = 256, 128, 8
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    # Inject distinct massive outliers so top-k selection is tie-free and boosts residual SQNR
    rht = get_default_rht_matrix("cuda")
    y_rot = (x.reshape(-1, 16).float() @ rht.float()).reshape(M, K)
    # Construct x whose rotated form has unambiguous per-tile outliers
    for tm in range(M // 128):
        for tk in range(K // 32):
            for j in range(k_out):
                y_rot[tm * 128 + j * 7, tk * 32 + (j * 3) % 32] = float(
                    (50.0 + 5.0 * j) * (1 if j % 2 == 0 else -1)
                )
    x = (y_rot.reshape(-1, 16) @ rht.float().t()).reshape(M, K).to(torch.bfloat16)

    q_ref, s_ref, ov_ref, oi_ref = torch_rht_outlier_quantize_mxfp8(
        x, rht_matrix=rht, outliers_per_tile=k_out, blocked_scale_output=True
    )

    if coop_tcgen05_tmem_kernels_available():
        q_tc, s_tc, ov_tc, oi_tc = tcgen05_rht_outlier_quantize_mxfp8(
            x,
            rht_matrix=rht,
            outliers_per_tile=k_out,
            blocked_scale_output=True,
            require_tcgen05_tmem=True,
        )
        assert torch.equal(q_tc.view(torch.uint8), q_ref.view(torch.uint8))
        assert torch.equal(s_tc.view(torch.uint8), s_ref.view(torch.uint8))
        # coop.topk_max_pairs returns unsorted top-k pairs; sort per tile by index to compare
        order_tc = torch.argsort(oi_tc, dim=-1)
        order_ref = torch.argsort(oi_ref, dim=-1)
        assert torch.equal(
            torch.gather(oi_tc, 1, order_tc), torch.gather(oi_ref, 1, order_ref)
        )
        torch.testing.assert_close(
            torch.gather(ov_tc, 1, order_tc),
            torch.gather(ov_ref, 1, order_ref),
            rtol=0,
            atol=0,
        )
    else:
        with pytest.raises(NotImplementedError, match="tcgen05"):
            tcgen05_rht_outlier_quantize_mxfp8(
                x, outliers_per_tile=k_out, require_tcgen05_tmem=True
            )
        q_auto, s_auto, ov_auto, oi_auto = tcgen05_rht_outlier_quantize_mxfp8(
            x, rht_matrix=rht, outliers_per_tile=k_out, blocked_scale_output=True
        )
        assert torch.equal(q_auto.view(torch.uint8), q_ref.view(torch.uint8))
        assert torch.equal(s_auto.view(torch.uint8), s_ref.view(torch.uint8))
        assert torch.equal(oi_auto, oi_ref)
        torch.testing.assert_close(ov_auto, ov_ref, rtol=0, atol=0)
