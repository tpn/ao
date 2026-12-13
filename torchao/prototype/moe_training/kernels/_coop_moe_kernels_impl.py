# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""LTO-inlined ``cuda.coop.cutlass`` CuTe DSL kernels for MoE routing,
tile-aligned token permutation, on-the-fly MXFP8 quantization, and top-k combine.

This module is imported lazily only after ``coop_cutlass_kernels_available()``
succeeds, so importing ``torchao`` never loads ``cutlass`` or ``cuda.coop`` on
machines without the CUDA 13 NVRTC/nvJitLink toolchain.
"""

import functools
from typing import Optional

import cuda.bindings.driver as cuda
import cuda.coop.cutlass as coop
import cutlass
import cutlass.memory
import cutlass.pipeline as pipeline
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass import Int32, Int64, Uint8, Uint32, cute
from cutlass._mlir import ir
from cutlass._mlir.dialects import arith
from cutlass.cute.nvgpu import OperandMajorMode, tcgen05, warp
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
from cutlass.cutlass_dsl import T, dsl_user_op

from torchao.prototype.moe_training.kernels.coop_cutlass_utils import (
    resolve_coop_target_arch,
)
from torchao.utils import ceil_div

_COMPILE_OPTS_BASE = "--enable-tvm-ffi --divmod-semantics=python"
_SINGLE_CTA_MAX_ITEMS = 4096
_MULTI_TILE_ITEMS = 2048
_MAX_COOP_EXPERTS = 256
_HAS_HISTOGRAM_COMPOSITE = hasattr(coop, "histogram_init") and hasattr(
    coop, "histogram_composite"
)


def _get_compile_opts(device_index: int, *, require_tcgen05: bool = False) -> str:
    arch = resolve_coop_target_arch(device_index, require_tcgen05=require_tcgen05)
    if arch:
        return f"{_COMPILE_OPTS_BASE} --gpu-arch {arch}"
    return _COMPILE_OPTS_BASE


@dsl_user_op
def _bitcast_scalar(x, dtype, *, loc=None, ip=None):
    """Bitcast a CuTe scalar to another scalar of equal bit-width."""
    dst_type = (
        T.i(dtype.width)
        if ir.IntegerType.isinstance(dtype.mlir_type)
        else dtype.mlir_type
    )
    return dtype(
        arith.bitcast(
            dst_type,
            x.ir_value(loc=loc, ip=ip),
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _compute_mxfp8_scale_and_rcp(
    amax_bits: Uint32,
    USE_RCEIL: cutlass.Constexpr[bool],
):
    """Compute IEEE-754 E8M0 biased scale and FP32 reciprocal matching ``to_mx``."""
    scale_i32 = Int32(0)

    if cutlass.const_expr(USE_RCEIL):
        amax_f32 = _bitcast_scalar(amax_bits, cutlass.Float32)
        descale = amax_f32 * cutlass.Float32(1.0 / 448.0)
        d_bits = _bitcast_scalar(descale, Uint32)
        biased_exp = Int32((d_bits >> Uint32(23)) & Uint32(0xFF))
        mantissa = d_bits & Uint32(0x7FFFFF)
        round_up = cutlass.select_(
            biased_exp == Int32(0),
            cutlass.select_(mantissa > Uint32(0x400000), Int32(1), Int32(0)),
            cutlass.select_(mantissa != Uint32(0), Int32(1), Int32(0)),
        )
        scale_i32 = biased_exp + round_up
    else:
        biased_exp = Int32((amax_bits >> Uint32(23)) & Uint32(0xFF))
        unclamped = biased_exp - Int32(8)
        scale_i32 = cutlass.select_(
            unclamped < Int32(0),
            Int32(0),
            cutlass.select_(unclamped > Int32(255), Int32(255), unclamped),
        )

    # Inf / NaN amax poisons the block with E8M0 NaN (0xFF) and FP32 NaN reciprocal.
    is_nonfinite = amax_bits >= Uint32(0x7F800000)
    scale_i32 = cutlass.select_(is_nonfinite, Int32(255), scale_i32)

    rcp_biased = Int32(254) - scale_i32
    rcp_normal = Uint32(rcp_biased) << Uint32(23)
    rcp_bits = cutlass.select_(
        scale_i32 == Int32(255),
        Uint32(0x7FC00000),
        cutlass.select_(
            rcp_biased == Int32(0),
            Uint32(0x00400000),
            rcp_normal,
        ),
    )
    return Uint8(scale_i32), _bitcast_scalar(rcp_bits, cutlass.Float32)


# =============================================================================
# 1. Cooperative MoE Token Routing & Aligned Group-Offset Generation
# =============================================================================


@functools.cache
def _compile_single_cta_route(
    device_index: int,
    is_int64: bool,
    num_experts: int,
    items_per_thread: int,
    use_hist_composite: bool = True,
):
    compile_opts = _get_compile_opts(device_index)
    KEY_DTYPE = Int64 if is_int64 else Int32
    R_BITS = min(8, max(1, num_experts.bit_length()))
    # For 8-bit digits (128..256 experts), BlockRadixRank allocates 516 B/thread
    # of counters; BLOCK=128 keeps static SMEM ~69 KB (<99 KB across SM80-SM120).
    BLOCK = 128 if R_BITS >= 8 else 256
    BINS = num_experts + 1
    BINS_PER_THREAD = (BINS + BLOCK - 1) // BLOCK
    NUM_DIGITS = 1 << R_BITS
    MAX_DIGIT = NUM_DIGITS - 1
    PREFIX_PER_THREAD = max(1, (NUM_DIGITS + BLOCK - 1) // BLOCK)

    @cute.struct
    class SharedMem:
        padded_starts: cute.struct.MemRange[Int32, 256]
        digit_prefixes: cute.struct.MemRange[Int32, 256]
        fallback_counts: cute.struct.MemRange[Int32, 257]

    @cute.kernel
    def _kernel(
        expert_ids: cute.Tensor,
        gather_indices: cute.Tensor,
        scatter_indices: cute.Tensor,
        counts_out: cute.Tensor,
        padded_starts_out: cute.Tensor,
        padded_ends_out: cute.Tensor,
        total_items: Int32,
        max_len: Int32,
        alignment: Int32,
        min_expert_size: Int32,
    ):
        block = coop.this_block()
        tid = block.rank_as(Int32)
        scratch = coop.TempStorage()
        smem = cutlass.memory.SmemAllocator()
        shared = smem.allocate(SharedMem)
        s_starts = shared.padded_starts.get_tensor(cute.make_layout(256))
        s_prefix = shared.digit_prefixes.get_tensor(cute.make_layout(256))
        if cutlass.const_expr(use_hist_composite):
            s_counts = coop.histogram_init(block, bins=BINS)
        else:
            s_counts = shared.fallback_counts.get_tensor(cute.make_layout(257))

        # Pre-fill gather_indices with -1 across the CTA
        idx = tid
        while idx < max_len:
            gather_indices[idx] = Int32(-1)
            idx = idx + Int32(BLOCK)

        # 1. Load tile once with sentinel oob_default = num_experts, and clamp any
        # out-of-range expert ID (< 0 or >= num_experts) to sentinel bin num_experts
        # so coop.histogram never indexes outside [0, BINS).
        raw = coop.load(
            block,
            expert_ids.iterator,
            items_per_thread=items_per_thread,
            valid_items=total_items,
            oob_default=num_experts,
        )
        hist_keys = coop.ThreadData.from_fn(
            items_per_thread,
            lambda i: cutlass.select_(
                (raw[i] >= KEY_DTYPE(0)) & (raw[i] < KEY_DTYPE(num_experts)),
                Int32(raw[i]),
                Int32(num_experts),
            ),
            dtype=Int32,
        )

        # 2. Accumulate into shared histogram with sentinel bin `num_experts` for partial tiles
        if cutlass.const_expr(use_hist_composite):
            coop.histogram_composite(block, hist_keys, s_counts)
            for bi in cutlass.range_constexpr(BINS_PER_THREAD):
                bin_idx = tid + Int32(bi * BLOCK)
                if bin_idx < Int32(num_experts):
                    counts_out[bin_idx] = s_counts[bin_idx]
        else:
            tile_c = coop.histogram(
                block,
                hist_keys,
                bins=BINS,
                bins_per_thread=BINS_PER_THREAD,
                temp_storage=scratch,
            )
            for bi in cutlass.range_constexpr(BINS_PER_THREAD):
                bin_idx = tid + Int32(bi * BLOCK)
                if bin_idx < Int32(BINS):
                    s_counts[bin_idx] = tile_c[bi]
                if bin_idx < Int32(num_experts):
                    counts_out[bin_idx] = tile_c[bi]
            block.sync()

        # 3. Compute tile-aligned group start/end offsets via coop.exclusive_sum
        if cutlass.const_expr(num_experts <= BLOCK):
            c = Int32(0)
            if tid < Int32(num_experts):
                c = s_counts[tid]
            c_eff = cutlass.select_(c < min_expert_size, min_expert_size, c)
            aligned_c = ((c_eff + alignment - Int32(1)) // alignment) * alignment
            aligned_c = cutlass.select_(tid < Int32(num_experts), aligned_c, Int32(0))
            p_start = coop.exclusive_sum(block, aligned_c, temp_storage=scratch)
            if tid < Int32(num_experts):
                padded_starts_out[tid] = p_start
                padded_ends_out[tid] = p_start + aligned_c
                s_starts[tid] = p_start
        else:
            aligned_td = coop.ThreadData(2, dtype=Int32)
            for ei in cutlass.range_constexpr(2):
                e_idx = tid * Int32(2) + Int32(ei)
                c = Int32(0)
                if e_idx < Int32(num_experts):
                    c = s_counts[e_idx]
                c_eff = cutlass.select_(c < min_expert_size, min_expert_size, c)
                ac = ((c_eff + alignment - Int32(1)) // alignment) * alignment
                aligned_td[ei] = cutlass.select_(
                    e_idx < Int32(num_experts), ac, Int32(0)
                )
            p_start_td = coop.exclusive_sum(block, aligned_td, temp_storage=scratch)
            for ei in cutlass.range_constexpr(2):
                e_idx = tid * Int32(2) + Int32(ei)
                if e_idx < Int32(num_experts):
                    ps = p_start_td[ei]
                    padded_starts_out[e_idx] = ps
                    padded_ends_out[e_idx] = ps + aligned_td[ei]
                    s_starts[e_idx] = ps
        scratch.sync()

        # 4. Bit-sliced radix rank over R_BITS <= 8 bits (stable intra-expert order)
        rank_keys = coop.ThreadData.from_fn(
            items_per_thread,
            lambda i: cutlass.select_(
                hist_keys[i] == Int32(num_experts),
                Int32(MAX_DIGIT),
                hist_keys[i],
            ),
            dtype=Int32,
        )
        prefix_td = coop.ThreadData(PREFIX_PER_THREAD)
        ranks = coop.radix_rank_keys(
            block,
            rank_keys,
            begin_bit=0,
            radix_bits=R_BITS,
            exclusive_digit_prefix=prefix_td,
        )
        for pi in cutlass.range_constexpr(PREFIX_PER_THREAD):
            d_idx = tid * Int32(PREFIX_PER_THREAD) + Int32(pi)
            if d_idx < Int32(NUM_DIGITS):
                s_prefix[d_idx] = prefix_td[pi]
        block.sync()

        # 5. Write gather_indices (padded -> routed) and scatter_indices (routed -> padded)
        # When num_experts == 256 (8-bit radix), MAX_DIGIT == 255 is shared with sentinel 256,
        # so subtract prior sentinel count from expert-255 intra-ranks to keep slots contiguous.
        if cutlass.const_expr(num_experts == 256):
            sent_flags = coop.ThreadData.from_fn(
                items_per_thread,
                lambda i: cutlass.select_(
                    hist_keys[i] == Int32(num_experts), Int32(1), Int32(0)
                ),
                dtype=Int32,
            )
            sent_before = coop.exclusive_sum(block, sent_flags, temp_storage=scratch)
        base_pos = tid * Int32(items_per_thread)
        for i in cutlass.range_constexpr(items_per_thread):
            pos = base_pos + Int32(i)
            if pos < total_items:
                if hist_keys[i] < Int32(num_experts):
                    e = rank_keys[i]
                    intra = ranks[i] - s_prefix[e]
                    if cutlass.const_expr(num_experts == 256):
                        if e == Int32(MAX_DIGIT):
                            intra = intra - sent_before[i]
                    dst = s_starts[e] + intra
                    gather_indices[dst] = pos
                    scatter_indices[pos] = dst
                else:
                    scatter_indices[pos] = Int32(-1)

    @cute.jit
    def _launch(
        expert_ids: cute.Tensor,
        gather_indices: cute.Tensor,
        scatter_indices: cute.Tensor,
        counts_out: cute.Tensor,
        padded_starts_out: cute.Tensor,
        padded_ends_out: cute.Tensor,
        total_items: Int32,
        max_len: Int32,
        alignment: Int32,
        min_expert_size: Int32,
        stream: cuda.CUstream,
    ):
        _kernel(
            expert_ids,
            gather_indices,
            scatter_indices,
            counts_out,
            padded_starts_out,
            padded_ends_out,
            total_items,
            max_len,
            alignment,
            min_expert_size,
        ).launch(grid=1, block=BLOCK, stream=stream)

    return cute.compile(
        _launch,
        make_fake_tensor(KEY_DTYPE, (cute.sym_int(),), stride=(1,)),
        make_fake_tensor(Int32, (cute.sym_int(),), stride=(1,)),
        make_fake_tensor(Int32, (cute.sym_int(),), stride=(1,)),
        make_fake_tensor(Int32, (num_experts,), stride=(1,)),
        make_fake_tensor(Int32, (num_experts,), stride=(1,)),
        make_fake_tensor(Int32, (num_experts,), stride=(1,)),
        Int32(0),
        Int32(0),
        Int32(128),
        Int32(0),
        make_fake_stream(),
        options=compile_opts,
    )


@functools.cache
def _compile_multi_cta_route(
    device_index: int,
    is_int64: bool,
    num_experts: int,
):
    compile_opts = _get_compile_opts(device_index)
    KEY_DTYPE = Int64 if is_int64 else Int32
    R_BITS = min(8, max(1, num_experts.bit_length()))
    RANK_BLOCK = 128 if R_BITS >= 8 else 256
    ITEMS = _MULTI_TILE_ITEMS // RANK_BLOCK
    TILE = RANK_BLOCK * ITEMS  # 2048
    BINS = num_experts + 1
    BINS_PER_THREAD = (BINS + RANK_BLOCK - 1) // RANK_BLOCK
    NUM_DIGITS = 1 << R_BITS
    MAX_DIGIT = NUM_DIGITS - 1
    PREFIX_PER_THREAD = max(1, (NUM_DIGITS + RANK_BLOCK - 1) // RANK_BLOCK)
    SCAN_BLOCK = 256

    @cute.struct
    class TileRankShared:
        digit_prefixes: cute.struct.MemRange[Int32, 256]

    @cute.kernel
    def _tile_rank_kernel(
        expert_ids: cute.Tensor,
        gather_indices: cute.Tensor,
        tile_counts: cute.Tensor,
        intra_ranks: cute.Tensor,
        expert_i32_cache: cute.Tensor,
        total_items: Int32,
        max_len: Int32,
        num_tiles: Int32,
    ):
        block = coop.this_block()
        tid = block.rank_as(Int32)
        bidx, _, _ = cute.arch.block_idx()
        bidx_i32 = Int32(bidx)

        scratch = coop.TempStorage()
        smem = cutlass.memory.SmemAllocator()
        shared = smem.allocate(TileRankShared)
        s_prefix = shared.digit_prefixes.get_tensor(cute.make_layout(256))

        # Grid-stride prefill of gather_indices to -1 across all CTAs
        fill_idx = bidx_i32 * Int32(RANK_BLOCK) + tid
        stride = num_tiles * Int32(RANK_BLOCK)
        while fill_idx < max_len:
            gather_indices[fill_idx] = Int32(-1)
            fill_idx = fill_idx + stride

        tile_offset = bidx_i32 * Int32(TILE)
        rem = total_items - tile_offset
        valid = cutlass.select_(
            rem <= Int32(0),
            Int32(0),
            cutlass.select_(rem < Int32(TILE), rem, Int32(TILE)),
        )

        raw = coop.load(
            block,
            expert_ids.iterator,
            items_per_thread=ITEMS,
            offset=tile_offset,
            valid_items=valid,
            oob_default=num_experts,
        )
        hist_keys = coop.ThreadData.from_fn(
            ITEMS,
            lambda i: cutlass.select_(
                (raw[i] >= KEY_DTYPE(0)) & (raw[i] < KEY_DTYPE(num_experts)),
                Int32(raw[i]),
                Int32(num_experts),
            ),
            dtype=Int32,
        )

        counts = coop.histogram(
            block,
            hist_keys,
            bins=BINS,
            bins_per_thread=BINS_PER_THREAD,
            temp_storage=scratch,
        )
        for bi in cutlass.range_constexpr(BINS_PER_THREAD):
            bin_idx = tid + Int32(bi * RANK_BLOCK)
            if bin_idx < Int32(num_experts):
                tile_counts[bin_idx * num_tiles + bidx_i32] = counts[bi]

        rank_keys = coop.ThreadData.from_fn(
            ITEMS,
            lambda i: cutlass.select_(
                hist_keys[i] == Int32(num_experts),
                Int32(MAX_DIGIT),
                hist_keys[i],
            ),
            dtype=Int32,
        )
        prefix_td = coop.ThreadData(PREFIX_PER_THREAD)
        ranks = coop.radix_rank_keys(
            block,
            rank_keys,
            begin_bit=0,
            radix_bits=R_BITS,
            exclusive_digit_prefix=prefix_td,
        )
        for pi in cutlass.range_constexpr(PREFIX_PER_THREAD):
            d_idx = tid * Int32(PREFIX_PER_THREAD) + Int32(pi)
            if d_idx < Int32(NUM_DIGITS):
                s_prefix[d_idx] = prefix_td[pi]
        block.sync()

        if cutlass.const_expr(num_experts == 256):
            sent_flags = coop.ThreadData.from_fn(
                ITEMS,
                lambda i: cutlass.select_(
                    hist_keys[i] == Int32(num_experts), Int32(1), Int32(0)
                ),
                dtype=Int32,
            )
            sent_before = coop.exclusive_sum(block, sent_flags, temp_storage=scratch)
        base_pos = tile_offset + tid * Int32(ITEMS)
        for i in cutlass.range_constexpr(ITEMS):
            pos = base_pos + Int32(i)
            if pos < total_items:
                if hist_keys[i] < Int32(num_experts):
                    e = rank_keys[i]
                    intra = ranks[i] - s_prefix[e]
                    if cutlass.const_expr(num_experts == 256):
                        if e == Int32(MAX_DIGIT):
                            intra = intra - sent_before[i]
                    intra_ranks[pos] = intra
                    expert_i32_cache[pos] = e
                else:
                    intra_ranks[pos] = Int32(-1)
                    expert_i32_cache[pos] = Int32(-1)

    @cute.struct
    class ScanShared:
        expert_totals: cute.struct.MemRange[Int32, 256]

    @cute.kernel
    def _scan_offsets_kernel(
        tile_counts: cute.Tensor,
        tile_offsets: cute.Tensor,
        counts_out: cute.Tensor,
        padded_starts_out: cute.Tensor,
        padded_ends_out: cute.Tensor,
        num_tiles: Int32,
        alignment: Int32,
        min_expert_size: Int32,
    ):
        block = coop.this_block()
        warp = coop.this_warp()
        tid = block.rank_as(Int32)
        warp_id = tid >> Int32(5)
        lane = tid & Int32(31)
        scratch = coop.TempStorage()
        smem = cutlass.memory.SmemAllocator()
        shared = smem.allocate(ScanShared)
        s_totals = shared.expert_totals.get_tensor(cute.make_layout(256))

        # 8 warps cooperatively scan tile_counts[e, 0..num_tiles-1] via WarpScan
        e = warp_id
        while e < Int32(num_experts):
            running = Int32(0)
            t_base = Int32(0)
            while t_base < num_tiles:
                t_idx = t_base + lane
                val = Int32(0)
                if t_idx < num_tiles:
                    val = tile_counts[e * num_tiles + t_idx]
                chunk_agg = coop.ThreadData(1)
                pref = coop.exclusive_sum(warp, val, aggregate_output=chunk_agg)
                if t_idx < num_tiles:
                    tile_offsets[e * num_tiles + t_idx] = running + pref
                running = running + chunk_agg[0]
                t_base = t_base + Int32(32)
            if lane == Int32(0):
                s_totals[e] = running
            e = e + Int32(8)

        block.sync()

        c = cutlass.select_(tid < Int32(num_experts), s_totals[tid], Int32(0))
        if tid < Int32(num_experts):
            counts_out[tid] = c

        c_eff = cutlass.select_(c < min_expert_size, min_expert_size, c)
        aligned_c = ((c_eff + alignment - Int32(1)) // alignment) * alignment
        aligned_c = cutlass.select_(tid < Int32(num_experts), aligned_c, Int32(0))
        p_start = coop.exclusive_sum(block, aligned_c, temp_storage=scratch)
        if tid < Int32(num_experts):
            padded_starts_out[tid] = p_start
            padded_ends_out[tid] = p_start + aligned_c

    @cute.struct
    class ScatterShared:
        tile_expert_base: cute.struct.MemRange[Int32, 256]

    @cute.kernel
    def _scatter_kernel(
        expert_i32_cache: cute.Tensor,
        intra_ranks: cute.Tensor,
        tile_offsets: cute.Tensor,
        padded_starts_out: cute.Tensor,
        gather_indices: cute.Tensor,
        scatter_indices: cute.Tensor,
        total_items: Int32,
        num_tiles: Int32,
    ):
        block = coop.this_block()
        tid = block.rank_as(Int32)
        bidx, _, _ = cute.arch.block_idx()
        bidx_i32 = Int32(bidx)
        SCATTER_ITEMS = _MULTI_TILE_ITEMS // SCAN_BLOCK  # 8

        smem = cutlass.memory.SmemAllocator()
        shared = smem.allocate(ScatterShared)
        s_base = shared.tile_expert_base.get_tensor(cute.make_layout(256))

        if tid < Int32(num_experts):
            s_base[tid] = (
                padded_starts_out[tid] + tile_offsets[tid * num_tiles + bidx_i32]
            )
        block.sync()

        base_pos = bidx_i32 * Int32(_MULTI_TILE_ITEMS) + tid * Int32(SCATTER_ITEMS)
        for i in cutlass.range_constexpr(SCATTER_ITEMS):
            pos = base_pos + Int32(i)
            if pos < total_items:
                e = expert_i32_cache[pos]
                if e >= Int32(0):
                    dst = s_base[e] + intra_ranks[pos]
                    gather_indices[dst] = pos
                    scatter_indices[pos] = dst
                else:
                    scatter_indices[pos] = Int32(-1)

    @cute.jit
    def _launch_multi(
        expert_ids: cute.Tensor,
        gather_indices: cute.Tensor,
        scatter_indices: cute.Tensor,
        counts_out: cute.Tensor,
        padded_starts_out: cute.Tensor,
        padded_ends_out: cute.Tensor,
        tile_counts: cute.Tensor,
        tile_offsets: cute.Tensor,
        intra_ranks: cute.Tensor,
        expert_i32_cache: cute.Tensor,
        total_items: Int32,
        max_len: Int32,
        num_tiles: Int32,
        alignment: Int32,
        min_expert_size: Int32,
        stream: cuda.CUstream,
    ):
        _tile_rank_kernel(
            expert_ids,
            gather_indices,
            tile_counts,
            intra_ranks,
            expert_i32_cache,
            total_items,
            max_len,
            num_tiles,
        ).launch(grid=num_tiles, block=RANK_BLOCK, stream=stream)
        _scan_offsets_kernel(
            tile_counts,
            tile_offsets,
            counts_out,
            padded_starts_out,
            padded_ends_out,
            num_tiles,
            alignment,
            min_expert_size,
        ).launch(grid=1, block=SCAN_BLOCK, stream=stream)
        _scatter_kernel(
            expert_i32_cache,
            intra_ranks,
            tile_offsets,
            padded_starts_out,
            gather_indices,
            scatter_indices,
            total_items,
            num_tiles,
        ).launch(grid=num_tiles, block=SCAN_BLOCK, stream=stream)

    return cute.compile(
        _launch_multi,
        make_fake_tensor(KEY_DTYPE, (cute.sym_int(),), stride=(1,)),
        make_fake_tensor(Int32, (cute.sym_int(),), stride=(1,)),
        make_fake_tensor(Int32, (cute.sym_int(),), stride=(1,)),
        make_fake_tensor(Int32, (num_experts,), stride=(1,)),
        make_fake_tensor(Int32, (num_experts,), stride=(1,)),
        make_fake_tensor(Int32, (num_experts,), stride=(1,)),
        make_fake_tensor(Int32, (cute.sym_int(),), stride=(1,)),
        make_fake_tensor(Int32, (cute.sym_int(),), stride=(1,)),
        make_fake_tensor(Int32, (cute.sym_int(),), stride=(1,)),
        make_fake_tensor(Int32, (cute.sym_int(),), stride=(1,)),
        Int32(0),
        Int32(0),
        Int32(1),
        Int32(128),
        Int32(0),
        make_fake_stream(),
        options=compile_opts,
    )


def _coop_moe_route_indices_impl(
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
    if alignment <= 0:
        raise ValueError(f"alignment must be positive, got {alignment}")
    if min_expert_size < 0:
        raise ValueError(f"min_expert_size must be >= 0, got {min_expert_size}")
    if expert_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"expert_ids must be int32 or int64, got {expert_ids.dtype}")

    flat = expert_ids.reshape(-1).contiguous()
    R = flat.numel()
    eff_extra = max(alignment, ceil_div(min_expert_size, alignment) * alignment)
    max_len = ceil_div(R + num_experts * eff_extra, alignment) * alignment

    device = flat.device
    gather_indices = torch.empty((max_len,), dtype=torch.int32, device=device)
    scatter_indices = torch.empty((R,), dtype=torch.int32, device=device)
    counts = torch.empty((num_experts,), dtype=torch.int32, device=device)
    padded_starts = torch.empty((num_experts,), dtype=torch.int32, device=device)
    padded_ends = torch.empty((num_experts,), dtype=torch.int32, device=device)

    if R == 0:
        gather_indices.fill_(-1)
        counts.zero_()
        per_expert = ceil_div(min_expert_size, alignment) * alignment
        if per_expert == 0:
            padded_starts.zero_()
            padded_ends.zero_()
        else:
            idx = torch.arange(num_experts, dtype=torch.int32, device=device)
            padded_starts.copy_(idx * per_expert)
            padded_ends.copy_((idx + 1) * per_expert)
        return (
            gather_indices,
            scatter_indices,
            counts,
            padded_starts,
            padded_ends,
        )

    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    stream = cuda.CUstream(int(torch.cuda.current_stream(device).cuda_stream))
    is_i64 = flat.dtype == torch.int64

    r_bits = min(8, max(1, num_experts.bit_length()))
    single_cta_max = 2048 if r_bits >= 8 else _SINGLE_CTA_MAX_ITEMS
    if R <= single_cta_max:
        block = 128 if r_bits >= 8 else 256
        items = 4 if R <= 4 * block else (8 if R <= 8 * block else 16)
        fn = _compile_single_cta_route(
            dev_idx,
            is_i64,
            num_experts,
            items,
            bool(_HAS_HISTOGRAM_COMPOSITE),
        )
        fn(
            flat,
            gather_indices,
            scatter_indices,
            counts,
            padded_starts,
            padded_ends,
            int(R),
            int(max_len),
            int(alignment),
            int(min_expert_size),
            stream,
        )
    else:
        num_tiles = ceil_div(R, _MULTI_TILE_ITEMS)
        tile_counts = torch.empty(
            (num_experts * num_tiles,), dtype=torch.int32, device=device
        )
        tile_offsets = torch.empty(
            (num_experts * num_tiles,), dtype=torch.int32, device=device
        )
        intra_ranks = torch.empty((R,), dtype=torch.int32, device=device)
        expert_i32 = torch.empty((R,), dtype=torch.int32, device=device)
        fn = _compile_multi_cta_route(dev_idx, is_i64, num_experts)
        fn(
            flat,
            gather_indices,
            scatter_indices,
            counts,
            padded_starts,
            padded_ends,
            tile_counts,
            tile_offsets,
            intra_ranks,
            expert_i32,
            int(R),
            int(max_len),
            int(num_tiles),
            int(alignment),
            int(min_expert_size),
            stream,
        )

    return gather_indices, scatter_indices, counts, padded_starts, padded_ends


# =============================================================================
# 2. Fused Gather + Score Scale + Zero-Padding + Sub-Warp MXFP8 Quantize
# =============================================================================


@functools.cache
def _compile_permute_quantize_mxfp8_kernel(
    device_index: int,
    input_is_bf16: bool,
    score_dtype_str: str,  # "none", "fp32", "bf16"
    use_rceil: bool,
    blocked_scale_output: bool,
    has_offs: bool,
    round_scaled_to_bf16: bool,
    k_chunks_per_cta: int,
):
    compile_opts = _get_compile_opts(device_index)
    IN_DTYPE = cutlass.BFloat16 if input_is_bf16 else cutlass.Float32
    SCORE_DTYPE = cutlass.BFloat16 if score_dtype_str == "bf16" else cutlass.Float32
    HAS_SCORES = score_dtype_str != "none"
    WARPS_PER_CTA = 8
    THREADS_PER_BLOCK = WARPS_PER_CTA * 32  # 256
    ELEMS_PER_LANE = 8
    TILE_K = 32 * ELEMS_PER_LANE  # 256

    @cute.kernel
    def _kernel(
        x_mk: cute.Tensor,
        gather_idx: cute.Tensor,
        scores_t: Optional[cute.Tensor],
        offs_t: Optional[cute.Tensor],
        out_q: cute.Tensor,
        out_s: cute.Tensor,
        total_routed: Int32,
        M_padded: Int32,
        K: Int32,
        k_blocks: Int32,
        padded_scale_rows: Int32,
        padded_scale_cols: Int32,
        top_k: Int32,
        num_experts: Int32,
        blocked_scale_layout: cute.Layout,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()
        warp_id = Int32(tid) >> Int32(5)
        lane = Int32(tid) & Int32(31)
        subwarp = coop.this_warp().group_by(4)
        sub_rank = subwarp.rank_as(Int32)
        sub_id = lane >> Int32(2)  # 0..7 within warp

        m_pad = Int32(bidy) * Int32(WARPS_PER_CTA) + warp_id
        active_limit = (
            padded_scale_rows if cutlass.const_expr(blocked_scale_output) else M_padded
        )
        if cutlass.const_expr(has_offs):
            active_limit = offs_t[num_experts - Int32(1)]

        if m_pad < active_limit:
            routed_idx = Int32(-1)
            if m_pad < M_padded:
                routed_idx = gather_idx[m_pad]
            is_valid_token = (routed_idx >= Int32(0)) and (routed_idx < total_routed)

            score_f32 = cutlass.Float32(1.0)
            if cutlass.const_expr(HAS_SCORES):
                if is_valid_token:
                    score_f32 = cutlass.Float32(scores_t[routed_idx])

            scales_u32 = cute.recast_tensor(
                cute.make_tensor(out_s.iterator, blocked_scale_layout)
                if cutlass.const_expr(blocked_scale_output)
                else out_s,
                Uint32,
            )

            for kc in cutlass.range_constexpr(k_chunks_per_cta):
                k_chunk_idx = Int32(bidx) * Int32(k_chunks_per_cta) + Int32(kc)
                k_chunk_base = k_chunk_idx * Int32(TILE_K)
                k_col = k_chunk_base + lane * Int32(ELEMS_PER_LANE)
                kb = (k_chunk_base >> Int32(5)) + sub_id

                if is_valid_token:
                    src_row = routed_idx // top_k
                    vals_reg = cute.make_rmem_tensor((ELEMS_PER_LANE,), cutlass.Float32)
                    if k_col < K:
                        raw_reg = cute.make_rmem_tensor((ELEMS_PER_LANE,), IN_DTYPE)
                        row_offset = cutlass.Int64(src_row) * cutlass.Int64(
                            K
                        ) + cutlass.Int64(k_col)
                        cute.autovec_copy(
                            cute.make_tensor(
                                (x_mk.iterator + row_offset).align(16),
                                cute.make_layout(ELEMS_PER_LANE),
                            ),
                            raw_reg,
                        )
                        for i in cutlass.range_constexpr(ELEMS_PER_LANE):
                            v = cutlass.Float32(raw_reg[i])
                            if cutlass.const_expr(HAS_SCORES):
                                v = v * score_f32
                                if cutlass.const_expr(
                                    round_scaled_to_bf16 and input_is_bf16
                                ):
                                    v = cutlass.Float32(cutlass.BFloat16(v))
                            vals_reg[i] = v
                    else:
                        for i in cutlass.range_constexpr(ELEMS_PER_LANE):
                            vals_reg[i] = cutlass.Float32(0.0)

                    # Cooperative 4-lane x 8-elem = 32-elem MXFP8 block amax
                    vals_td = coop.ThreadData.from_register_tensor(vals_reg)
                    abs_bits_td = coop.ThreadData.from_fn(
                        ELEMS_PER_LANE,
                        lambda i: _bitcast_scalar(cute.absf(vals_td[i]), Uint32),
                        dtype=Uint32,
                    )
                    amax_bits = coop.reduce(subwarp, abs_bits_td, binary_op="max")

                    scale_u8 = Uint8(0)
                    rcp_f32 = cutlass.Float32(0.0)
                    if sub_rank == Int32(0):
                        scale_u8, rcp_f32 = _compute_mxfp8_scale_and_rcp(
                            amax_bits, use_rceil
                        )

                    leader_lane = lane & Int32(28)
                    rcp_bits_bcast = cute.arch.shuffle_sync(
                        _bitcast_scalar(rcp_f32, Uint32), leader_lane
                    )
                    rcp_bcast = _bitcast_scalar(rcp_bits_bcast, cutlass.Float32)

                    if k_col < K and m_pad < M_padded:
                        scaled_td = coop.ThreadData.from_fn(
                            ELEMS_PER_LANE,
                            lambda i: vals_td[i] * rcp_bcast,
                            dtype=cutlass.Float32,
                        )
                        vals_reg.store(scaled_td.to_tensor_ssa(like=vals_reg))
                        q_fp8 = cute.make_rmem_tensor(
                            (ELEMS_PER_LANE,), cutlass.Float8E4M3FN
                        )
                        q_fp8.store(vals_reg.load().to(cutlass.Float8E4M3FN))
                        out_offset = cutlass.Int64(m_pad) * cutlass.Int64(
                            K
                        ) + cutlass.Int64(k_col)
                        cute.autovec_copy(
                            q_fp8,
                            cute.make_tensor(
                                (out_q.iterator + out_offset).align(8),
                                cute.make_layout(ELEMS_PER_LANE),
                            ),
                        )

                    if cutlass.const_expr(blocked_scale_output):
                        half_base = lane & Int32(16)
                        kb_quad = (k_chunk_base >> Int32(5)) + (half_base >> Int32(2))
                        s_u32 = Uint32(scale_u8)
                        s0 = cute.arch.shuffle_sync(s_u32, half_base + Int32(0))
                        s1 = cute.arch.shuffle_sync(s_u32, half_base + Int32(4))
                        s2 = cute.arch.shuffle_sync(s_u32, half_base + Int32(8))
                        s3 = cute.arch.shuffle_sync(s_u32, half_base + Int32(12))
                        if (lane == half_base) and (kb_quad < padded_scale_cols):
                            packed_s = (
                                s0
                                | (s1 << Uint32(8))
                                | (s2 << Uint32(16))
                                | (s3 << Uint32(24))
                            )
                            scales_u32[
                                cutlass.Int64(m_pad),
                                cutlass.Int64(kb_quad >> Int32(2)),
                            ] = packed_s
                    else:
                        if (
                            (sub_rank == Int32(0))
                            and (kb < k_blocks)
                            and (m_pad < M_padded)
                        ):
                            out_s[cutlass.Int64(m_pad), cutlass.Int64(kb)] = scale_u8
                else:
                    # Padded row: write deterministic zeros without global read
                    if k_col < K and m_pad < M_padded:
                        z_fp8 = cute.make_rmem_tensor(
                            (ELEMS_PER_LANE,), cutlass.Float8E4M3FN
                        )
                        for i in cutlass.range_constexpr(ELEMS_PER_LANE):
                            z_fp8[i] = cutlass.Float8E4M3FN(0.0)
                        out_offset = cutlass.Int64(m_pad) * cutlass.Int64(
                            K
                        ) + cutlass.Int64(k_col)
                        cute.autovec_copy(
                            z_fp8,
                            cute.make_tensor(
                                (out_q.iterator + out_offset).align(8),
                                cute.make_layout(ELEMS_PER_LANE),
                            ),
                        )
                    if cutlass.const_expr(blocked_scale_output):
                        half_base = lane & Int32(16)
                        kb_quad = (k_chunk_base >> Int32(5)) + (half_base >> Int32(2))
                        if (lane == half_base) and (kb_quad < padded_scale_cols):
                            scales_u32[
                                cutlass.Int64(m_pad),
                                cutlass.Int64(kb_quad >> Int32(2)),
                            ] = Uint32(0)
                    else:
                        if (
                            (sub_rank == Int32(0))
                            and (kb < k_blocks)
                            and (m_pad < M_padded)
                        ):
                            out_s[cutlass.Int64(m_pad), cutlass.Int64(kb)] = Uint8(0)

    @cute.jit
    def _launch(
        x_mk: cute.Tensor,
        gather_idx: cute.Tensor,
        scores_t: Optional[cute.Tensor],
        offs_t: Optional[cute.Tensor],
        out_q: cute.Tensor,
        out_s: cute.Tensor,
        total_routed: Int32,
        M_padded: Int32,
        K: Int32,
        k_blocks: Int32,
        padded_scale_rows: Int32,
        padded_scale_cols: Int32,
        top_k: Int32,
        num_experts: Int32,
        m_cta_tiles: Int32,
        k_cta_tiles: Int32,
        stream: cuda.CUstream,
    ):
        blocked_scale_layout = cute.make_layout((1,))
        if cutlass.const_expr(blocked_scale_output):
            m_block_tiles = cutlass.Int64(padded_scale_rows >> Int32(7))
            k_block_tiles = cutlass.Int64(padded_scale_cols >> Int32(2))
            psc_i64 = cutlass.Int64(padded_scale_cols)
            blocked_scale_layout = cute.make_layout(
                ((32, 4, m_block_tiles), (4, k_block_tiles)),
                stride=(
                    (16, 4, cutlass.Int64(128) * psc_i64),
                    (1, cutlass.Int64(512)),
                ),
            )
        _kernel(
            x_mk,
            gather_idx,
            scores_t,
            offs_t,
            out_q,
            out_s,
            total_routed,
            M_padded,
            K,
            k_blocks,
            padded_scale_rows,
            padded_scale_cols,
            top_k,
            num_experts,
            blocked_scale_layout,
        ).launch(
            grid=(k_cta_tiles, m_cta_tiles, 1),
            block=(THREADS_PER_BLOCK, 1, 1),
            stream=stream,
        )

    sym_t = cute.sym_int()
    sym_m = cute.sym_int()
    sym_k = cute.sym_int(divisibility=32)
    sym_kb = cute.sym_int()
    fake_x = make_fake_tensor(IN_DTYPE, (sym_t, sym_k), stride=(sym_k, 1))
    fake_gather = make_fake_tensor(Int32, (sym_m,), stride=(1,))
    fake_scores = (
        make_fake_tensor(SCORE_DTYPE, (cute.sym_int(),), stride=(1,))
        if HAS_SCORES
        else None
    )
    fake_offs = (
        make_fake_tensor(Int32, (cute.sym_int(),), stride=(1,)) if has_offs else None
    )
    fake_out_q = make_fake_tensor(
        cutlass.Float8E4M3FN, (sym_m, sym_k), stride=(sym_k, 1)
    )
    if blocked_scale_output:
        fake_out_s = make_fake_tensor(Uint8, (cute.sym_int(),), stride=(1,))
    else:
        fake_out_s = make_fake_tensor(Uint8, (sym_m, sym_kb), stride=(sym_kb, 1))

    return cute.compile(
        _launch,
        fake_x,
        fake_gather,
        fake_scores,
        fake_offs,
        fake_out_q,
        fake_out_s,
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(128),
        Int32(4),
        Int32(1),
        Int32(1),
        Int32(1),
        Int32(1),
        make_fake_stream(),
        options=compile_opts,
    )


def _coop_moe_permute_quantize_mxfp8_impl(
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
    if x.ndim != 2:
        raise ValueError(f"x must be 2D (num_tokens, K), got {x.shape}")
    if x.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(f"x must be bfloat16 or float32, got {x.dtype}")
    num_tokens, K = x.shape
    if K % 32 != 0:
        raise ValueError(f"K must be divisible by MXFP8 block_size=32, got {K}")
    if gather_indices.ndim != 1 or gather_indices.dtype != torch.int32:
        raise ValueError("gather_indices must be a 1D int32 tensor")
    if top_k <= 0:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    mode = scaling_mode.lower()
    if mode not in ("rceil", "floor"):
        raise ValueError(
            f"scaling_mode must be 'rceil' or 'floor', got {scaling_mode!r}"
        )

    x_contig = x.contiguous()
    gather_contig = gather_indices.contiguous()
    M_padded = gather_contig.numel()
    k_blocks = K // 32
    padded_scale_rows = ceil_div(M_padded, 128) * 128
    padded_scale_cols = ceil_div(k_blocks, 4) * 4

    out_q = torch.empty((M_padded, K), device=x.device, dtype=torch.float8_e4m3fn)
    if blocked_scale_output:
        out_s_u8 = torch.empty(
            (padded_scale_rows * padded_scale_cols,),
            device=x.device,
            dtype=torch.uint8,
        )
    else:
        out_s_u8 = torch.empty((M_padded, k_blocks), device=x.device, dtype=torch.uint8)

    if M_padded == 0:
        scales = out_s_u8.view(torch.float8_e8m0fnu)
        scales = (
            scales.view(padded_scale_rows, padded_scale_cols)
            if blocked_scale_output
            else scales.view(M_padded, k_blocks)
        )
        return out_q, scales

    scores_flat: Optional[torch.Tensor] = None
    score_dtype_str = "none"
    if top_scores is not None:
        if top_scores.dtype not in (torch.bfloat16, torch.float32):
            raise TypeError(
                f"top_scores must be bfloat16 or float32, got {top_scores.dtype}"
            )
        scores_flat = top_scores.reshape(-1).contiguous()
        score_dtype_str = "bf16" if scores_flat.dtype == torch.bfloat16 else "fp32"

    use_offs = (padded_group_end_offsets is not None) and (not zero_slack_tail)
    offs_contig: Optional[torch.Tensor] = None
    num_experts = 1
    if use_offs:
        assert padded_group_end_offsets is not None
        if (
            padded_group_end_offsets.ndim != 1
            or padded_group_end_offsets.dtype != torch.int32
        ):
            raise ValueError("padded_group_end_offsets must be a 1D int32 tensor")
        offs_contig = padded_group_end_offsets.contiguous()
        num_experts = offs_contig.numel()

    k_chunks_per_cta = 4 if K >= 1024 else 1
    tile_rows = padded_scale_rows if blocked_scale_output else M_padded
    m_cta_tiles = ceil_div(tile_rows, 8)
    k_cta_tiles = ceil_div(K, 256 * k_chunks_per_cta)

    dev_idx = (
        x.device.index if x.device.index is not None else torch.cuda.current_device()
    )
    fn = _compile_permute_quantize_mxfp8_kernel(
        dev_idx,
        x.dtype == torch.bfloat16,
        score_dtype_str,
        mode == "rceil",
        blocked_scale_output,
        use_offs,
        round_scaled_to_bf16,
        k_chunks_per_cta,
    )
    stream = cuda.CUstream(int(torch.cuda.current_stream(x.device).cuda_stream))
    fn(
        x_contig,
        gather_contig,
        scores_flat,
        offs_contig,
        out_q,
        out_s_u8,
        int(num_tokens * top_k),
        int(M_padded),
        int(K),
        int(k_blocks),
        int(padded_scale_rows),
        int(padded_scale_cols),
        int(top_k),
        int(num_experts),
        int(m_cta_tiles),
        int(k_cta_tiles),
        stream,
    )

    scales = out_s_u8.view(torch.float8_e8m0fnu)
    scales = (
        scales.view(padded_scale_rows, padded_scale_cols)
        if blocked_scale_output
        else scales.view(M_padded, k_blocks)
    )
    return out_q, scales


# =============================================================================
# 3. Companion BF16 / FP32 Fused Gather + Score Scale + Zero-Padding Kernel
# =============================================================================


@functools.cache
def _compile_permute_pad_kernel(
    device_index: int,
    input_is_bf16: bool,
    score_dtype_str: str,  # "none", "fp32", "bf16"
    has_offs: bool,
    vec8: bool,
):
    compile_opts = _get_compile_opts(device_index)
    DTYPE = cutlass.BFloat16 if input_is_bf16 else cutlass.Float32
    SCORE_DTYPE = cutlass.BFloat16 if score_dtype_str == "bf16" else cutlass.Float32
    HAS_SCORES = score_dtype_str != "none"
    WARPS_PER_CTA = 8
    THREADS_PER_BLOCK = WARPS_PER_CTA * 32  # 256
    ELEMS = 8 if vec8 else 1
    ALIGN_BYTES = (16 if input_is_bf16 else 32) if vec8 else 2
    TILE_K = 32 * ELEMS

    @cute.kernel
    def _kernel(
        x_mk: cute.Tensor,
        gather_idx: cute.Tensor,
        scores_t: Optional[cute.Tensor],
        offs_t: Optional[cute.Tensor],
        out_mk: cute.Tensor,
        total_routed: Int32,
        M_padded: Int32,
        K: Int32,
        top_k: Int32,
        num_experts: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()
        warp_id = Int32(tid) >> Int32(5)
        lane = Int32(tid) & Int32(31)

        m_pad = Int32(bidy) * Int32(WARPS_PER_CTA) + warp_id
        active_limit = M_padded
        if cutlass.const_expr(has_offs):
            active_limit = offs_t[num_experts - Int32(1)]

        if m_pad < active_limit and m_pad < M_padded:
            routed_idx = gather_idx[m_pad]
            is_valid = (routed_idx >= Int32(0)) and (routed_idx < total_routed)
            k_col = Int32(bidx) * Int32(TILE_K) + lane * Int32(ELEMS)

            if k_col < K:
                out_offset = cutlass.Int64(m_pad) * cutlass.Int64(K) + cutlass.Int64(
                    k_col
                )
                if is_valid:
                    src_row = routed_idx // top_k
                    score_f32 = cutlass.Float32(1.0)
                    if cutlass.const_expr(HAS_SCORES):
                        score_f32 = cutlass.Float32(scores_t[routed_idx])
                    in_offset = cutlass.Int64(src_row) * cutlass.Int64(
                        K
                    ) + cutlass.Int64(k_col)
                    if cutlass.const_expr(vec8):
                        raw = cute.make_rmem_tensor((ELEMS,), DTYPE)
                        out_reg = cute.make_rmem_tensor((ELEMS,), DTYPE)
                        cute.autovec_copy(
                            cute.make_tensor(
                                (x_mk.iterator + in_offset).align(ALIGN_BYTES),
                                cute.make_layout(ELEMS),
                            ),
                            raw,
                        )
                        for i in cutlass.range_constexpr(ELEMS):
                            if cutlass.const_expr(HAS_SCORES):
                                out_reg[i] = DTYPE(cutlass.Float32(raw[i]) * score_f32)
                            else:
                                out_reg[i] = raw[i]
                        cute.autovec_copy(
                            out_reg,
                            cute.make_tensor(
                                (out_mk.iterator + out_offset).align(ALIGN_BYTES),
                                cute.make_layout(ELEMS),
                            ),
                        )
                    else:
                        v = x_mk[cutlass.Int64(src_row), cutlass.Int64(k_col)]
                        if cutlass.const_expr(HAS_SCORES):
                            v = DTYPE(cutlass.Float32(v) * score_f32)
                        out_mk[cutlass.Int64(m_pad), cutlass.Int64(k_col)] = v
                else:
                    if cutlass.const_expr(vec8):
                        z_reg = cute.make_rmem_tensor((ELEMS,), DTYPE)
                        for i in cutlass.range_constexpr(ELEMS):
                            z_reg[i] = DTYPE(0.0)
                        cute.autovec_copy(
                            z_reg,
                            cute.make_tensor(
                                (out_mk.iterator + out_offset).align(ALIGN_BYTES),
                                cute.make_layout(ELEMS),
                            ),
                        )
                    else:
                        out_mk[cutlass.Int64(m_pad), cutlass.Int64(k_col)] = DTYPE(0.0)

    @cute.jit
    def _launch(
        x_mk: cute.Tensor,
        gather_idx: cute.Tensor,
        scores_t: Optional[cute.Tensor],
        offs_t: Optional[cute.Tensor],
        out_mk: cute.Tensor,
        total_routed: Int32,
        M_padded: Int32,
        K: Int32,
        top_k: Int32,
        num_experts: Int32,
        m_cta_tiles: Int32,
        k_cta_tiles: Int32,
        stream: cuda.CUstream,
    ):
        _kernel(
            x_mk,
            gather_idx,
            scores_t,
            offs_t,
            out_mk,
            total_routed,
            M_padded,
            K,
            top_k,
            num_experts,
        ).launch(
            grid=(k_cta_tiles, m_cta_tiles, 1),
            block=(THREADS_PER_BLOCK, 1, 1),
            stream=stream,
        )

    sym_t = cute.sym_int()
    sym_m = cute.sym_int()
    sym_k = cute.sym_int(divisibility=8) if vec8 else cute.sym_int()
    return cute.compile(
        _launch,
        make_fake_tensor(DTYPE, (sym_t, sym_k), stride=(sym_k, 1)),
        make_fake_tensor(Int32, (sym_m,), stride=(1,)),
        (
            make_fake_tensor(SCORE_DTYPE, (cute.sym_int(),), stride=(1,))
            if HAS_SCORES
            else None
        ),
        (make_fake_tensor(Int32, (cute.sym_int(),), stride=(1,)) if has_offs else None),
        make_fake_tensor(DTYPE, (sym_m, sym_k), stride=(sym_k, 1)),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(1),
        Int32(1),
        Int32(1),
        Int32(1),
        make_fake_stream(),
        options=compile_opts,
    )


def _coop_moe_permute_pad_impl(
    x: torch.Tensor,
    gather_indices: torch.Tensor,
    top_scores: Optional[torch.Tensor] = None,
    padded_group_end_offsets: Optional[torch.Tensor] = None,
    top_k: int = 1,
    zero_slack_tail: bool = False,
) -> torch.Tensor:
    if x.ndim != 2:
        raise ValueError(f"x must be 2D (num_tokens, K), got {x.shape}")
    if x.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(f"x must be bfloat16 or float32, got {x.dtype}")
    if gather_indices.ndim != 1 or gather_indices.dtype != torch.int32:
        raise ValueError("gather_indices must be a 1D int32 tensor")
    if top_k <= 0:
        raise ValueError(f"top_k must be >= 1, got {top_k}")

    num_tokens, K = x.shape
    M_padded = gather_indices.numel()
    out = torch.empty((M_padded, K), device=x.device, dtype=x.dtype)
    if M_padded == 0 or K == 0:
        return out

    x_contig = x.contiguous()
    gather_contig = gather_indices.contiguous()

    scores_flat: Optional[torch.Tensor] = None
    score_dtype_str = "none"
    if top_scores is not None:
        if top_scores.dtype not in (torch.bfloat16, torch.float32):
            raise TypeError(
                f"top_scores must be bfloat16 or float32, got {top_scores.dtype}"
            )
        scores_flat = top_scores.reshape(-1).contiguous()
        score_dtype_str = "bf16" if scores_flat.dtype == torch.bfloat16 else "fp32"

    use_offs = (padded_group_end_offsets is not None) and (not zero_slack_tail)
    offs_contig: Optional[torch.Tensor] = None
    num_experts = 1
    if use_offs:
        assert padded_group_end_offsets is not None
        offs_contig = padded_group_end_offsets.contiguous()
        num_experts = offs_contig.numel()

    vec8 = (K % 8) == 0
    tile_k = 256 if vec8 else 32
    m_cta_tiles = ceil_div(M_padded, 8)
    k_cta_tiles = ceil_div(K, tile_k)

    dev_idx = (
        x.device.index if x.device.index is not None else torch.cuda.current_device()
    )
    fn = _compile_permute_pad_kernel(
        dev_idx,
        x.dtype == torch.bfloat16,
        score_dtype_str,
        use_offs,
        vec8,
    )
    stream = cuda.CUstream(int(torch.cuda.current_stream(x.device).cuda_stream))
    fn(
        x_contig,
        gather_contig,
        scores_flat,
        offs_contig,
        out,
        int(num_tokens * top_k),
        int(M_padded),
        int(K),
        int(top_k),
        int(num_experts),
        int(m_cta_tiles),
        int(k_cta_tiles),
        stream,
    )
    return out


# =============================================================================
# 4. Fused Unpermute + Top-K Weighted Combine (+ Cooperative Warp grad_scores)
# =============================================================================


@functools.cache
def _compile_unpermute_combine_kernel(
    device_index: int,
    input_is_bf16: bool,
    score_dtype_str: str,  # "none", "fp32", "bf16"
    vec8: bool,
):
    compile_opts = _get_compile_opts(device_index)
    DTYPE = cutlass.BFloat16 if input_is_bf16 else cutlass.Float32
    SCORE_DTYPE = cutlass.BFloat16 if score_dtype_str == "bf16" else cutlass.Float32
    HAS_SCORES = score_dtype_str != "none"
    WARPS_PER_CTA = 8
    THREADS_PER_BLOCK = WARPS_PER_CTA * 32  # 256
    ELEMS = 8 if vec8 else 1
    ALIGN_BYTES = (16 if input_is_bf16 else 32) if vec8 else 2
    TILE_K = 32 * ELEMS

    @cute.kernel
    def _kernel(
        padded_mk: cute.Tensor,
        scatter_idx: cute.Tensor,
        scores_t: Optional[cute.Tensor],
        out_tk: cute.Tensor,
        num_tokens: Int32,
        M_padded: Int32,
        K: Int32,
        top_k: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()
        warp_id = Int32(tid) >> Int32(5)
        lane = Int32(tid) & Int32(31)

        tok = Int32(bidy) * Int32(WARPS_PER_CTA) + warp_id
        k_col = Int32(bidx) * Int32(TILE_K) + lane * Int32(ELEMS)

        if tok < num_tokens and k_col < K:
            acc = cute.make_rmem_tensor((ELEMS,), cutlass.Float32)
            for i in cutlass.range_constexpr(ELEMS):
                acc[i] = cutlass.Float32(0.0)

            base_r = tok * top_k
            k_idx = Int32(0)
            while k_idx < top_k:
                r = base_r + k_idx
                dst = scatter_idx[r]
                if dst >= Int32(0) and dst < M_padded:
                    w = cutlass.Float32(1.0)
                    if cutlass.const_expr(HAS_SCORES):
                        w = cutlass.Float32(scores_t[r])
                    if cutlass.const_expr(vec8):
                        raw = cute.make_rmem_tensor((ELEMS,), DTYPE)
                        in_offset = cutlass.Int64(dst) * cutlass.Int64(
                            K
                        ) + cutlass.Int64(k_col)
                        cute.autovec_copy(
                            cute.make_tensor(
                                (padded_mk.iterator + in_offset).align(ALIGN_BYTES),
                                cute.make_layout(ELEMS),
                            ),
                            raw,
                        )
                        for i in cutlass.range_constexpr(ELEMS):
                            acc[i] = acc[i] + cutlass.Float32(raw[i]) * w
                    else:
                        v = padded_mk[cutlass.Int64(dst), cutlass.Int64(k_col)]
                        acc[0] = acc[0] + cutlass.Float32(v) * w
                k_idx = k_idx + Int32(1)

            if cutlass.const_expr(vec8):
                out_reg = cute.make_rmem_tensor((ELEMS,), DTYPE)
                for i in cutlass.range_constexpr(ELEMS):
                    out_reg[i] = DTYPE(acc[i])
                out_offset = cutlass.Int64(tok) * cutlass.Int64(K) + cutlass.Int64(
                    k_col
                )
                cute.autovec_copy(
                    out_reg,
                    cute.make_tensor(
                        (out_tk.iterator + out_offset).align(ALIGN_BYTES),
                        cute.make_layout(ELEMS),
                    ),
                )
            else:
                out_tk[cutlass.Int64(tok), cutlass.Int64(k_col)] = DTYPE(acc[0])

    @cute.jit
    def _launch(
        padded_mk: cute.Tensor,
        scatter_idx: cute.Tensor,
        scores_t: Optional[cute.Tensor],
        out_tk: cute.Tensor,
        num_tokens: Int32,
        M_padded: Int32,
        K: Int32,
        top_k: Int32,
        m_cta_tiles: Int32,
        k_cta_tiles: Int32,
        stream: cuda.CUstream,
    ):
        _kernel(
            padded_mk,
            scatter_idx,
            scores_t,
            out_tk,
            num_tokens,
            M_padded,
            K,
            top_k,
        ).launch(
            grid=(k_cta_tiles, m_cta_tiles, 1),
            block=(THREADS_PER_BLOCK, 1, 1),
            stream=stream,
        )

    sym_m = cute.sym_int()
    sym_t = cute.sym_int()
    sym_k = cute.sym_int(divisibility=8) if vec8 else cute.sym_int()
    return cute.compile(
        _launch,
        make_fake_tensor(DTYPE, (sym_m, sym_k), stride=(sym_k, 1)),
        make_fake_tensor(Int32, (cute.sym_int(),), stride=(1,)),
        (
            make_fake_tensor(SCORE_DTYPE, (cute.sym_int(),), stride=(1,))
            if HAS_SCORES
            else None
        ),
        make_fake_tensor(DTYPE, (sym_t, sym_k), stride=(sym_k, 1)),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(1),
        Int32(1),
        Int32(1),
        make_fake_stream(),
        options=compile_opts,
    )


@functools.cache
def _compile_unpermute_combine_scores_bwd_kernel(
    device_index: int,
    input_is_bf16: bool,
    score_is_bf16: bool,
    vec8: bool,
):
    compile_opts = _get_compile_opts(device_index)
    DTYPE = cutlass.BFloat16 if input_is_bf16 else cutlass.Float32
    SCORE_DTYPE = cutlass.BFloat16 if score_is_bf16 else cutlass.Float32
    WARPS_PER_CTA = 4
    THREADS_PER_BLOCK = WARPS_PER_CTA * 32  # 128
    ELEMS = 8 if vec8 else 1
    ALIGN_BYTES = (16 if input_is_bf16 else 32) if vec8 else 2
    STRIDE_K = 32 * ELEMS

    @cute.kernel
    def _kernel(
        grad_padded: cute.Tensor,
        probe_x: cute.Tensor,
        scatter_idx: cute.Tensor,
        scores_t: cute.Tensor,
        grad_x_out: cute.Tensor,
        grad_scores_out: cute.Tensor,
        num_tokens: Int32,
        M_padded: Int32,
        K: Int32,
        top_k: Int32,
    ):
        warp = coop.this_warp()
        tid, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp_id = Int32(tid) >> Int32(5)
        lane = Int32(tid) & Int32(31)

        tok = Int32(bidx) * Int32(WARPS_PER_CTA) + warp_id
        if tok < num_tokens:
            base_r = tok * top_k

            # Pass 1 across K in chunks: compute grad_x[tok, :]
            k_base = Int32(0)
            while k_base < K:
                k_col = k_base + lane * Int32(ELEMS)
                if k_col < K:
                    gx_acc = cute.make_rmem_tensor((ELEMS,), cutlass.Float32)
                    for i in cutlass.range_constexpr(ELEMS):
                        gx_acc[i] = cutlass.Float32(0.0)
                    k_idx = Int32(0)
                    while k_idx < top_k:
                        r = base_r + k_idx
                        dst = scatter_idx[r]
                        if dst >= Int32(0) and dst < M_padded:
                            s_val = cutlass.Float32(scores_t[r])
                            if cutlass.const_expr(vec8):
                                g_raw = cute.make_rmem_tensor((ELEMS,), DTYPE)
                                g_off = cutlass.Int64(dst) * cutlass.Int64(
                                    K
                                ) + cutlass.Int64(k_col)
                                cute.autovec_copy(
                                    cute.make_tensor(
                                        (grad_padded.iterator + g_off).align(
                                            ALIGN_BYTES
                                        ),
                                        cute.make_layout(ELEMS),
                                    ),
                                    g_raw,
                                )
                                for i in cutlass.range_constexpr(ELEMS):
                                    gx_acc[i] = (
                                        gx_acc[i] + cutlass.Float32(g_raw[i]) * s_val
                                    )
                            else:
                                gv = grad_padded[
                                    cutlass.Int64(dst), cutlass.Int64(k_col)
                                ]
                                gx_acc[0] = gx_acc[0] + cutlass.Float32(gv) * s_val
                        k_idx = k_idx + Int32(1)

                    if cutlass.const_expr(vec8):
                        gx_out = cute.make_rmem_tensor((ELEMS,), DTYPE)
                        for i in cutlass.range_constexpr(ELEMS):
                            gx_out[i] = DTYPE(gx_acc[i])
                        x_off = cutlass.Int64(tok) * cutlass.Int64(K) + cutlass.Int64(
                            k_col
                        )
                        cute.autovec_copy(
                            gx_out,
                            cute.make_tensor(
                                (grad_x_out.iterator + x_off).align(ALIGN_BYTES),
                                cute.make_layout(ELEMS),
                            ),
                        )
                    else:
                        grad_x_out[cutlass.Int64(tok), cutlass.Int64(k_col)] = DTYPE(
                            gx_acc[0]
                        )
                k_base = k_base + Int32(STRIDE_K)

            # Pass 2: warp-cooperative dot product for grad_scores[tok, k] via coop.sum
            k_idx = Int32(0)
            while k_idx < top_k:
                r = base_r + k_idx
                dst = scatter_idx[r]
                dot_acc = cute.make_rmem_tensor((ELEMS,), cutlass.Float32)
                for i in cutlass.range_constexpr(ELEMS):
                    dot_acc[i] = cutlass.Float32(0.0)

                if dst >= Int32(0) and dst < M_padded:
                    kb = Int32(0)
                    while kb < K:
                        k_col = kb + lane * Int32(ELEMS)
                        if k_col < K:
                            if cutlass.const_expr(vec8):
                                g_raw = cute.make_rmem_tensor((ELEMS,), DTYPE)
                                x_raw = cute.make_rmem_tensor((ELEMS,), DTYPE)
                                g_off = cutlass.Int64(dst) * cutlass.Int64(
                                    K
                                ) + cutlass.Int64(k_col)
                                x_off = cutlass.Int64(tok) * cutlass.Int64(
                                    K
                                ) + cutlass.Int64(k_col)
                                cute.autovec_copy(
                                    cute.make_tensor(
                                        (grad_padded.iterator + g_off).align(
                                            ALIGN_BYTES
                                        ),
                                        cute.make_layout(ELEMS),
                                    ),
                                    g_raw,
                                )
                                cute.autovec_copy(
                                    cute.make_tensor(
                                        (probe_x.iterator + x_off).align(ALIGN_BYTES),
                                        cute.make_layout(ELEMS),
                                    ),
                                    x_raw,
                                )
                                for i in cutlass.range_constexpr(ELEMS):
                                    dot_acc[i] = dot_acc[i] + cutlass.Float32(
                                        g_raw[i]
                                    ) * cutlass.Float32(x_raw[i])
                            else:
                                gv = grad_padded[
                                    cutlass.Int64(dst), cutlass.Int64(k_col)
                                ]
                                xv = probe_x[cutlass.Int64(tok), cutlass.Int64(k_col)]
                                dot_acc[0] = dot_acc[0] + cutlass.Float32(
                                    gv
                                ) * cutlass.Float32(xv)
                        kb = kb + Int32(STRIDE_K)

                dot_td = coop.ThreadData.from_register_tensor(dot_acc)
                total_dot = coop.sum(warp, dot_td)
                if lane == Int32(0):
                    grad_scores_out[r] = SCORE_DTYPE(total_dot)
                k_idx = k_idx + Int32(1)

    @cute.jit
    def _launch(
        grad_padded: cute.Tensor,
        probe_x: cute.Tensor,
        scatter_idx: cute.Tensor,
        scores_t: cute.Tensor,
        grad_x_out: cute.Tensor,
        grad_scores_out: cute.Tensor,
        num_tokens: Int32,
        M_padded: Int32,
        K: Int32,
        top_k: Int32,
        m_cta_tiles: Int32,
        stream: cuda.CUstream,
    ):
        _kernel(
            grad_padded,
            probe_x,
            scatter_idx,
            scores_t,
            grad_x_out,
            grad_scores_out,
            num_tokens,
            M_padded,
            K,
            top_k,
        ).launch(
            grid=(m_cta_tiles, 1, 1),
            block=(THREADS_PER_BLOCK, 1, 1),
            stream=stream,
        )

    sym_m = cute.sym_int()
    sym_t = cute.sym_int()
    sym_k = cute.sym_int(divisibility=8) if vec8 else cute.sym_int()
    sym_r = cute.sym_int()
    return cute.compile(
        _launch,
        make_fake_tensor(DTYPE, (sym_m, sym_k), stride=(sym_k, 1)),
        make_fake_tensor(DTYPE, (sym_t, sym_k), stride=(sym_k, 1)),
        make_fake_tensor(Int32, (sym_r,), stride=(1,)),
        make_fake_tensor(SCORE_DTYPE, (sym_r,), stride=(1,)),
        make_fake_tensor(DTYPE, (sym_t, sym_k), stride=(sym_k, 1)),
        make_fake_tensor(SCORE_DTYPE, (sym_r,), stride=(1,)),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(1),
        Int32(1),
        make_fake_stream(),
        options=compile_opts,
    )


def _coop_moe_unpermute_combine_impl(
    padded_out: torch.Tensor,
    scatter_indices: torch.Tensor,
    num_tokens: int,
    top_k: int = 1,
    top_scores: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if padded_out.ndim != 2:
        raise ValueError(f"padded_out must be 2D (M_padded, K), got {padded_out.shape}")
    if padded_out.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(
            f"padded_out must be bfloat16 or float32, got {padded_out.dtype}"
        )
    if scatter_indices.ndim != 1 or scatter_indices.dtype != torch.int32:
        raise ValueError("scatter_indices must be a 1D int32 tensor")
    if num_tokens < 0 or top_k <= 0:
        raise ValueError(f"Invalid num_tokens={num_tokens} or top_k={top_k}")

    M_padded, K = padded_out.shape
    out = torch.empty((num_tokens, K), device=padded_out.device, dtype=padded_out.dtype)
    if num_tokens == 0 or K == 0:
        return out

    padded_contig = padded_out.contiguous()
    scatter_contig = scatter_indices.contiguous()

    scores_flat: Optional[torch.Tensor] = None
    score_dtype_str = "none"
    if top_scores is not None:
        if top_scores.dtype not in (torch.bfloat16, torch.float32):
            raise TypeError(
                f"top_scores must be bfloat16 or float32, got {top_scores.dtype}"
            )
        scores_flat = top_scores.reshape(-1).contiguous()
        score_dtype_str = "bf16" if scores_flat.dtype == torch.bfloat16 else "fp32"

    vec8 = (K % 8) == 0
    tile_k = 256 if vec8 else 32
    m_cta_tiles = ceil_div(num_tokens, 8)
    k_cta_tiles = ceil_div(K, tile_k)

    dev_idx = (
        padded_out.device.index
        if padded_out.device.index is not None
        else torch.cuda.current_device()
    )
    fn = _compile_unpermute_combine_kernel(
        dev_idx,
        padded_out.dtype == torch.bfloat16,
        score_dtype_str,
        vec8,
    )
    stream = cuda.CUstream(
        int(torch.cuda.current_stream(padded_out.device).cuda_stream)
    )
    fn(
        padded_contig,
        scatter_contig,
        scores_flat,
        out,
        int(num_tokens),
        int(M_padded),
        int(K),
        int(top_k),
        int(m_cta_tiles),
        int(k_cta_tiles),
        stream,
    )
    return out


def _coop_moe_unpermute_combine_scores_bwd_impl(
    grad_padded: torch.Tensor,
    probe_x: torch.Tensor,
    scatter_indices: torch.Tensor,
    top_scores: torch.Tensor,
    top_k: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    if grad_padded.ndim != 2 or probe_x.ndim != 2:
        raise ValueError("grad_padded and probe_x must be 2D tensors")
    if grad_padded.dtype != probe_x.dtype or grad_padded.dtype not in (
        torch.bfloat16,
        torch.float32,
    ):
        raise TypeError("grad_padded and probe_x must share dtype bfloat16 or float32")
    if top_scores.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(
            f"top_scores must be bfloat16 or float32, got {top_scores.dtype}"
        )

    num_tokens, K = probe_x.shape
    M_padded = grad_padded.shape[0]
    scores_flat = top_scores.reshape(-1).contiguous()
    grad_x = torch.empty((num_tokens, K), device=probe_x.device, dtype=probe_x.dtype)
    grad_scores = torch.empty(
        (scores_flat.numel(),),
        device=top_scores.device,
        dtype=top_scores.dtype,
    )
    if num_tokens == 0 or K == 0:
        grad_x.zero_()
        grad_scores.zero_()
        return grad_x, grad_scores.view_as(top_scores)

    vec8 = (K % 8) == 0
    m_cta_tiles = ceil_div(num_tokens, 4)
    dev_idx = (
        probe_x.device.index
        if probe_x.device.index is not None
        else torch.cuda.current_device()
    )
    fn = _compile_unpermute_combine_scores_bwd_kernel(
        dev_idx,
        probe_x.dtype == torch.bfloat16,
        top_scores.dtype == torch.bfloat16,
        vec8,
    )
    stream = cuda.CUstream(int(torch.cuda.current_stream(probe_x.device).cuda_stream))
    fn(
        grad_padded.contiguous(),
        probe_x.contiguous(),
        scatter_indices.contiguous(),
        scores_flat,
        grad_x,
        grad_scores,
        int(num_tokens),
        int(M_padded),
        int(K),
        int(top_k),
        int(m_cta_tiles),
        stream,
    )
    return grad_x, grad_scores.view_as(top_scores)


# =============================================================================
# 5. Cross-Architecture Warp Tensor Core (mma.sync m16n8k16) + coop.reduce
#    Fused MoE Gather + Score Scale + 16x16 Hadamard RHT + MXFP8 Quantize
# =============================================================================


@functools.cache
def _compile_permute_rht_quantize_mxfp8_kernel(
    device_index: int,
    input_is_bf16: bool,
    score_dtype_str: str,  # "none", "fp32", "bf16"
    use_rceil: bool,
    blocked_scale_output: bool,
    has_offs: bool,
    round_rht_to_bf16: bool,
):
    compile_opts = _get_compile_opts(device_index)
    IN_DTYPE = cutlass.BFloat16 if input_is_bf16 else cutlass.Float32
    IN_ALIGN = 16 if input_is_bf16 else 32
    SCORE_DTYPE = cutlass.BFloat16 if score_dtype_str == "bf16" else cutlass.Float32
    HAS_SCORES = score_dtype_str != "none"

    WARPS_PER_CTA = 4
    THREADS_PER_BLOCK = WARPS_PER_CTA * 32  # 128
    M_WARP = 16
    M_CTA = WARPS_PER_CTA * M_WARP  # 64 padded rows per CTA
    SMEM_STRIDE = 36  # 32 cols + 4 pad avoids 32-bank SMEM conflicts
    K_STEPS = 4  # 4 x 32-col MXFP8 blocks = 128 cols = 1 packed Uint32 scale word

    @cute.struct
    class WarpRhtShared:
        s_in: cute.struct.Align[
            cute.struct.MemRange[
                cutlass.BFloat16, WARPS_PER_CTA * M_WARP * SMEM_STRIDE
            ],
            16,
        ]
        s_out: cute.struct.Align[
            cute.struct.MemRange[
                cutlass.Float8E4M3FN, WARPS_PER_CTA * M_WARP * SMEM_STRIDE
            ],
            16,
        ]

    @cute.kernel
    def _kernel(
        x_mk: cute.Tensor,
        gather_idx: cute.Tensor,
        rht_bt: cute.Tensor,  # (16, 16) bf16 = R^T, K-major
        scores_t: Optional[cute.Tensor],
        offs_t: Optional[cute.Tensor],
        out_q: cute.Tensor,
        out_s: cute.Tensor,
        total_routed: Int32,
        M_padded: Int32,
        K: Int32,
        k_blocks: Int32,
        padded_scale_rows: Int32,
        padded_scale_cols: Int32,
        top_k: Int32,
        num_experts: Int32,
        blocked_scale_layout: cute.Layout,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()
        warp_id = Int32(tid) >> Int32(5)
        lane = Int32(tid) & Int32(31)

        subwarp = coop.this_warp().group_by(4)
        sub_rank = subwarp.rank_as(Int32)  # 0..3
        sub_id = lane >> Int32(2)  # 0..7

        smem = cutlass.memory.SmemAllocator()
        shared = smem.allocate(WarpRhtShared)

        mma_op = warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (16, 8, 16))
        tiled_mma = cute.make_tiled_mma(mma_op)
        thr_mma = tiled_mma.get_slice(lane)

        m_warp_base = Int32(bidy) * Int32(M_CTA) + warp_id * Int32(M_WARP)
        active_limit = (
            padded_scale_rows if cutlass.const_expr(blocked_scale_output) else M_padded
        )
        if cutlass.const_expr(has_offs):
            raw_end = offs_t[num_experts - Int32(1)]
            if cutlass.const_expr(blocked_scale_output):
                active_limit = ((raw_end + Int32(127)) >> Int32(7)) << Int32(7)
            else:
                active_limit = raw_end

        if m_warp_base < active_limit:
            # Load 16x16 BF16 RHT^T operand B into warp MMA registers once.
            tCgB = thr_mma.partition_B(rht_bt)
            tCrB = tiled_mma.make_fragment_B(tCgB)
            cute.autovec_copy(tCgB, tCrB)

            row0 = m_warp_base + sub_id
            row1 = row0 + Int32(8)

            routed0 = Int32(-1)
            if row0 < M_padded:
                routed0 = gather_idx[row0]
            valid0 = (routed0 >= Int32(0)) and (routed0 < total_routed)
            src0 = cutlass.select_(valid0, routed0 // top_k, Int32(0))
            score0 = cutlass.Float32(1.0)
            if cutlass.const_expr(HAS_SCORES):
                if valid0:
                    score0 = cutlass.Float32(scores_t[routed0])

            routed1 = Int32(-1)
            if row1 < M_padded:
                routed1 = gather_idx[row1]
            valid1 = (routed1 >= Int32(0)) and (routed1 < total_routed)
            src1 = cutlass.select_(valid1, routed1 // top_k, Int32(0))
            score1 = cutlass.Float32(1.0)
            if cutlass.const_expr(HAS_SCORES):
                if valid1:
                    score1 = cutlass.Float32(scores_t[routed1])

            warp_smem_off = warp_id * Int32(M_WARP * SMEM_STRIDE)
            s_in_base = shared.s_in.data_ptr() + warp_smem_off
            s_out_base = shared.s_out.data_ptr() + warp_smem_off

            sA0 = cute.make_tensor(
                s_in_base, cute.make_layout((16, 16), stride=(SMEM_STRIDE, 1))
            )
            sA1 = cute.make_tensor(
                s_in_base + Int32(16),
                cute.make_layout((16, 16), stride=(SMEM_STRIDE, 1)),
            )
            s_in_warp = cute.make_tensor(
                s_in_base, cute.make_layout((16, SMEM_STRIDE), stride=(SMEM_STRIDE, 1))
            )
            s_out_warp = cute.make_tensor(
                s_out_base, cute.make_layout((16, SMEM_STRIDE), stride=(SMEM_STRIDE, 1))
            )

            tCsA0 = thr_mma.partition_A(sA0)
            tCsA1 = thr_mma.partition_A(sA1)
            tCrA0 = tiled_mma.make_fragment_A(tCsA0)
            tCrA1 = tiled_mma.make_fragment_A(tCsA1)

            cC_dummy = cute.make_identity_tensor((16, 16))
            tCcC = thr_mma.partition_C(cC_dummy)
            tCrC0 = cute.make_rmem_tensor(tCcC.shape, cutlass.Float32)
            tCrC1 = cute.make_rmem_tensor(tCcC.shape, cutlass.Float32)

            scales_u32 = cute.recast_tensor(
                cute.make_tensor(out_s.iterator, blocked_scale_layout)
                if cutlass.const_expr(blocked_scale_output)
                else out_s,
                Uint32,
            )

            packed_s0 = Uint32(0)
            packed_s1 = Uint32(0)
            col_vec_off = sub_rank * Int32(8)
            col_pair_off = sub_rank * Int32(2)

            for step in cutlass.range_constexpr(K_STEPS):
                kb = Int32(bidx) * Int32(K_STEPS) + Int32(step)
                k_base = kb * Int32(32)

                if k_base < K:
                    # 1. Coalesced 128b/256b vectorized gather + score scale into warp SMEM
                    if valid0:
                        raw0 = cute.make_rmem_tensor((8,), IN_DTYPE)
                        off0 = cutlass.Int64(src0) * cutlass.Int64(K) + cutlass.Int64(
                            k_base + col_vec_off
                        )
                        cute.autovec_copy(
                            cute.make_tensor(
                                (x_mk.iterator + off0).align(IN_ALIGN),
                                cute.make_layout(8),
                            ),
                            raw0,
                        )
                        for i in cutlass.range_constexpr(8):
                            v0 = cutlass.Float32(raw0[i])
                            if cutlass.const_expr(HAS_SCORES):
                                v0 = v0 * score0
                            s_in_warp[sub_id, col_vec_off + Int32(i)] = (
                                cutlass.BFloat16(v0)
                            )
                    else:
                        for i in cutlass.range_constexpr(8):
                            s_in_warp[sub_id, col_vec_off + Int32(i)] = (
                                cutlass.BFloat16(0.0)
                            )

                    if valid1:
                        raw1 = cute.make_rmem_tensor((8,), IN_DTYPE)
                        off1 = cutlass.Int64(src1) * cutlass.Int64(K) + cutlass.Int64(
                            k_base + col_vec_off
                        )
                        cute.autovec_copy(
                            cute.make_tensor(
                                (x_mk.iterator + off1).align(IN_ALIGN),
                                cute.make_layout(8),
                            ),
                            raw1,
                        )
                        for i in cutlass.range_constexpr(8):
                            v1 = cutlass.Float32(raw1[i])
                            if cutlass.const_expr(HAS_SCORES):
                                v1 = v1 * score1
                            s_in_warp[sub_id + Int32(8), col_vec_off + Int32(i)] = (
                                cutlass.BFloat16(v1)
                            )
                    else:
                        for i in cutlass.range_constexpr(8):
                            s_in_warp[sub_id + Int32(8), col_vec_off + Int32(i)] = (
                                cutlass.BFloat16(0.0)
                            )

                    cute.arch.sync_warp()

                    # 2. Warp-level Tensor Core 16x16 Hadamard MMAs (two 16-col blocks = 32 cols)
                    cute.autovec_copy(tCsA0, tCrA0)
                    cute.autovec_copy(tCsA1, tCrA1)
                    tCrC0.fill(cutlass.Float32(0.0))
                    tCrC1.fill(cutlass.Float32(0.0))
                    cute.gemm(tiled_mma, tCrC0, tCrA0, tCrB, tCrC0)
                    cute.gemm(tiled_mma, tCrC1, tCrA1, tCrB, tCrC1)

                    flat_c0 = cute.group_modes(tCrC0, 0, cute.rank(tCrC0))
                    flat_c1 = cute.group_modes(tCrC1, 0, cute.rank(tCrC1))

                    # In m16n8k16 (unrolled 2x along N=16):
                    # indices (0, 1, 4, 5) belong to row0 (m = sub_id)
                    # indices (2, 3, 6, 7) belong to row1 (m = sub_id + 8)
                    vals0 = cute.make_rmem_tensor((8,), cutlass.Float32)
                    vals1 = cute.make_rmem_tensor((8,), cutlass.Float32)
                    vals0[0] = flat_c0[0]
                    vals0[1] = flat_c0[1]
                    vals0[2] = flat_c0[4]
                    vals0[3] = flat_c0[5]
                    vals0[4] = flat_c1[0]
                    vals0[5] = flat_c1[1]
                    vals0[6] = flat_c1[4]
                    vals0[7] = flat_c1[5]

                    vals1[0] = flat_c0[2]
                    vals1[1] = flat_c0[3]
                    vals1[2] = flat_c0[6]
                    vals1[3] = flat_c0[7]
                    vals1[4] = flat_c1[2]
                    vals1[5] = flat_c1[3]
                    vals1[6] = flat_c1[6]
                    vals1[7] = flat_c1[7]

                    if cutlass.const_expr(round_rht_to_bf16):
                        for i in cutlass.range_constexpr(8):
                            vals0[i] = cutlass.Float32(cutlass.BFloat16(vals0[i]))
                            vals1[i] = cutlass.Float32(cutlass.BFloat16(vals1[i]))

                    # 3. Cooperative 4-lane x 8-elem = 32-elem MXFP8 block amax via cuda.coop.cutlass
                    vals0_td = coop.ThreadData.from_register_tensor(vals0)
                    abs0_td = coop.ThreadData.from_fn(
                        8,
                        lambda i: _bitcast_scalar(cute.absf(vals0_td[i]), Uint32),
                        dtype=Uint32,
                    )
                    amax0_bits = coop.reduce(subwarp, abs0_td, binary_op="max")

                    vals1_td = coop.ThreadData.from_register_tensor(vals1)
                    abs1_td = coop.ThreadData.from_fn(
                        8,
                        lambda i: _bitcast_scalar(cute.absf(vals1_td[i]), Uint32),
                        dtype=Uint32,
                    )
                    amax1_bits = coop.reduce(subwarp, abs1_td, binary_op="max")

                    scale0_u8 = Uint8(0)
                    rcp0_f32 = cutlass.Float32(0.0)
                    scale1_u8 = Uint8(0)
                    rcp1_f32 = cutlass.Float32(0.0)
                    if sub_rank == Int32(0):
                        if valid0:
                            scale0_u8, rcp0_f32 = _compute_mxfp8_scale_and_rcp(
                                amax0_bits, use_rceil
                            )
                        if valid1:
                            scale1_u8, rcp1_f32 = _compute_mxfp8_scale_and_rcp(
                                amax1_bits, use_rceil
                            )

                    leader_lane = lane & Int32(28)
                    rcp0_bcast = _bitcast_scalar(
                        cute.arch.shuffle_sync(
                            _bitcast_scalar(rcp0_f32, Uint32), leader_lane
                        ),
                        cutlass.Float32,
                    )
                    rcp1_bcast = _bitcast_scalar(
                        cute.arch.shuffle_sync(
                            _bitcast_scalar(rcp1_f32, Uint32), leader_lane
                        ),
                        cutlass.Float32,
                    )

                    # 4. Quantize to Float8E4M3FN and stage through SMEM for 64-bit coalesced STG.E.64
                    q0_reg = cute.make_rmem_tensor((8,), cutlass.Float8E4M3FN)
                    q1_reg = cute.make_rmem_tensor((8,), cutlass.Float8E4M3FN)
                    scaled0_td = coop.ThreadData.from_fn(
                        8, lambda i: vals0_td[i] * rcp0_bcast, dtype=cutlass.Float32
                    )
                    scaled1_td = coop.ThreadData.from_fn(
                        8, lambda i: vals1_td[i] * rcp1_bcast, dtype=cutlass.Float32
                    )
                    vals0.store(scaled0_td.to_tensor_ssa(like=vals0))
                    vals1.store(scaled1_td.to_tensor_ssa(like=vals1))
                    q0_reg.store(vals0.load().to(cutlass.Float8E4M3FN))
                    q1_reg.store(vals1.load().to(cutlass.Float8E4M3FN))

                    s_out_warp[sub_id, col_pair_off + Int32(0)] = q0_reg[0]
                    s_out_warp[sub_id, col_pair_off + Int32(1)] = q0_reg[1]
                    s_out_warp[sub_id, col_pair_off + Int32(8)] = q0_reg[2]
                    s_out_warp[sub_id, col_pair_off + Int32(9)] = q0_reg[3]
                    s_out_warp[sub_id, col_pair_off + Int32(16)] = q0_reg[4]
                    s_out_warp[sub_id, col_pair_off + Int32(17)] = q0_reg[5]
                    s_out_warp[sub_id, col_pair_off + Int32(24)] = q0_reg[6]
                    s_out_warp[sub_id, col_pair_off + Int32(25)] = q0_reg[7]

                    s_out_warp[sub_id + Int32(8), col_pair_off + Int32(0)] = q1_reg[0]
                    s_out_warp[sub_id + Int32(8), col_pair_off + Int32(1)] = q1_reg[1]
                    s_out_warp[sub_id + Int32(8), col_pair_off + Int32(8)] = q1_reg[2]
                    s_out_warp[sub_id + Int32(8), col_pair_off + Int32(9)] = q1_reg[3]
                    s_out_warp[sub_id + Int32(8), col_pair_off + Int32(16)] = q1_reg[4]
                    s_out_warp[sub_id + Int32(8), col_pair_off + Int32(17)] = q1_reg[5]
                    s_out_warp[sub_id + Int32(8), col_pair_off + Int32(24)] = q1_reg[6]
                    s_out_warp[sub_id + Int32(8), col_pair_off + Int32(25)] = q1_reg[7]

                    cute.arch.sync_warp()

                    if row0 < M_padded:
                        out0_vec = cute.make_rmem_tensor((8,), cutlass.Float8E4M3FN)
                        for i in cutlass.range_constexpr(8):
                            out0_vec[i] = s_out_warp[sub_id, col_vec_off + Int32(i)]
                        out_off0 = cutlass.Int64(row0) * cutlass.Int64(
                            K
                        ) + cutlass.Int64(k_base + col_vec_off)
                        cute.autovec_copy(
                            out0_vec,
                            cute.make_tensor(
                                (out_q.iterator + out_off0).align(8),
                                cute.make_layout(8),
                            ),
                        )

                    if row1 < M_padded:
                        out1_vec = cute.make_rmem_tensor((8,), cutlass.Float8E4M3FN)
                        for i in cutlass.range_constexpr(8):
                            out1_vec[i] = s_out_warp[
                                sub_id + Int32(8), col_vec_off + Int32(i)
                            ]
                        out_off1 = cutlass.Int64(row1) * cutlass.Int64(
                            K
                        ) + cutlass.Int64(k_base + col_vec_off)
                        cute.autovec_copy(
                            out1_vec,
                            cute.make_tensor(
                                (out_q.iterator + out_off1).align(8),
                                cute.make_layout(8),
                            ),
                        )

                    if cutlass.const_expr(blocked_scale_output):
                        if sub_rank == Int32(0):
                            packed_s0 = packed_s0 | (
                                Uint32(scale0_u8) << Uint32(step * 8)
                            )
                            packed_s1 = packed_s1 | (
                                Uint32(scale1_u8) << Uint32(step * 8)
                            )
                    else:
                        if (sub_rank == Int32(0)) and (kb < k_blocks):
                            if row0 < M_padded:
                                out_s[cutlass.Int64(row0), cutlass.Int64(kb)] = (
                                    scale0_u8
                                )
                            if row1 < M_padded:
                                out_s[cutlass.Int64(row1), cutlass.Int64(kb)] = (
                                    scale1_u8
                                )

                    cute.arch.sync_warp()

            if cutlass.const_expr(blocked_scale_output):
                kb_quad = Int32(bidx) * Int32(4)
                if (sub_rank == Int32(0)) and (kb_quad < padded_scale_cols):
                    if row0 < padded_scale_rows:
                        scales_u32[cutlass.Int64(row0), cutlass.Int64(bidx)] = packed_s0
                    if row1 < padded_scale_rows:
                        scales_u32[cutlass.Int64(row1), cutlass.Int64(bidx)] = packed_s1

    @cute.jit
    def _launch(
        x_mk: cute.Tensor,
        gather_idx: cute.Tensor,
        rht_bt: cute.Tensor,
        scores_t: Optional[cute.Tensor],
        offs_t: Optional[cute.Tensor],
        out_q: cute.Tensor,
        out_s: cute.Tensor,
        total_routed: Int32,
        M_padded: Int32,
        K: Int32,
        k_blocks: Int32,
        padded_scale_rows: Int32,
        padded_scale_cols: Int32,
        top_k: Int32,
        num_experts: Int32,
        m_cta_tiles: Int32,
        k_cta_tiles: Int32,
        stream: cuda.CUstream,
    ):
        blocked_scale_layout = cute.make_layout((1,))
        if cutlass.const_expr(blocked_scale_output):
            m_block_tiles = cutlass.Int64(padded_scale_rows >> Int32(7))
            k_block_tiles = cutlass.Int64(padded_scale_cols >> Int32(2))
            psc_i64 = cutlass.Int64(padded_scale_cols)
            blocked_scale_layout = cute.make_layout(
                ((32, 4, m_block_tiles), (4, k_block_tiles)),
                stride=(
                    (16, 4, cutlass.Int64(128) * psc_i64),
                    (1, cutlass.Int64(512)),
                ),
            )
        _kernel(
            x_mk,
            gather_idx,
            rht_bt,
            scores_t,
            offs_t,
            out_q,
            out_s,
            total_routed,
            M_padded,
            K,
            k_blocks,
            padded_scale_rows,
            padded_scale_cols,
            top_k,
            num_experts,
            blocked_scale_layout,
        ).launch(
            grid=(k_cta_tiles, m_cta_tiles, 1),
            block=(THREADS_PER_BLOCK, 1, 1),
            stream=stream,
        )

    sym_t = cute.sym_int()
    sym_m = cute.sym_int()
    sym_k = cute.sym_int(divisibility=32)
    sym_kb = cute.sym_int()
    fake_x = make_fake_tensor(IN_DTYPE, (sym_t, sym_k), stride=(sym_k, 1))
    fake_gather = make_fake_tensor(Int32, (sym_m,), stride=(1,))
    fake_rht = make_fake_tensor(cutlass.BFloat16, (16, 16), stride=(16, 1))
    fake_scores = (
        make_fake_tensor(SCORE_DTYPE, (cute.sym_int(),), stride=(1,))
        if HAS_SCORES
        else None
    )
    fake_offs = (
        make_fake_tensor(Int32, (cute.sym_int(),), stride=(1,)) if has_offs else None
    )
    fake_out_q = make_fake_tensor(
        cutlass.Float8E4M3FN, (sym_m, sym_k), stride=(sym_k, 1)
    )
    if blocked_scale_output:
        fake_out_s = make_fake_tensor(Uint8, (cute.sym_int(),), stride=(1,))
    else:
        fake_out_s = make_fake_tensor(Uint8, (sym_m, sym_kb), stride=(sym_kb, 1))

    return cute.compile(
        _launch,
        fake_x,
        fake_gather,
        fake_rht,
        fake_scores,
        fake_offs,
        fake_out_q,
        fake_out_s,
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(128),
        Int32(4),
        Int32(1),
        Int32(1),
        Int32(1),
        Int32(1),
        make_fake_stream(),
        options=compile_opts,
    )


def _coop_moe_permute_rht_quantize_mxfp8_impl(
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
    if x.ndim != 2:
        raise ValueError(f"x must be 2D (num_tokens, K), got {x.shape}")
    if x.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(f"x must be bfloat16 or float32, got {x.dtype}")
    num_tokens, K = x.shape
    if K % 32 != 0:
        raise ValueError(f"K must be divisible by MXFP8 block_size=32, got {K}")
    if rht_matrix.shape != (16, 16) or rht_matrix.dtype != torch.bfloat16:
        raise ValueError(
            f"rht_matrix must be (16, 16) bfloat16, got {rht_matrix.shape} {rht_matrix.dtype}"
        )
    if rht_matrix.device != x.device:
        raise ValueError(
            f"rht_matrix device ({rht_matrix.device}) must match x device ({x.device})"
        )
    if gather_indices.ndim != 1 or gather_indices.dtype != torch.int32:
        raise ValueError("gather_indices must be a 1D int32 tensor")
    if gather_indices.device != x.device:
        raise ValueError(
            f"gather_indices device ({gather_indices.device}) must match x device ({x.device})"
        )
    if top_k <= 0:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    mode = scaling_mode.lower()
    if mode not in ("rceil", "floor"):
        raise ValueError(
            f"scaling_mode must be 'rceil' or 'floor', got {scaling_mode!r}"
        )

    x_contig = x.contiguous()
    gather_contig = gather_indices.contiguous()
    rht_bt = rht_matrix.t().contiguous()
    M_padded = gather_contig.numel()
    k_blocks = K // 32
    padded_scale_rows = ceil_div(M_padded, 128) * 128
    padded_scale_cols = ceil_div(k_blocks, 4) * 4

    out_q = torch.empty((M_padded, K), device=x.device, dtype=torch.float8_e4m3fn)
    if blocked_scale_output:
        out_s_u8 = torch.empty(
            (padded_scale_rows * padded_scale_cols,),
            device=x.device,
            dtype=torch.uint8,
        )
    else:
        out_s_u8 = torch.empty((M_padded, k_blocks), device=x.device, dtype=torch.uint8)

    if M_padded == 0:
        out_s_u8.zero_()
        scales_out = (
            out_s_u8.view(torch.float8_e8m0fnu).view(
                padded_scale_rows, padded_scale_cols
            )
            if blocked_scale_output
            else out_s_u8.view(torch.float8_e8m0fnu)
        )
        return out_q, scales_out

    scores_flat: Optional[torch.Tensor] = None
    score_dtype_str = "none"
    if top_scores is not None:
        if top_scores.dtype not in (torch.bfloat16, torch.float32):
            raise TypeError(
                f"top_scores must be bfloat16 or float32, got {top_scores.dtype}"
            )
        scores_flat = top_scores.reshape(-1).contiguous()
        score_dtype_str = "bf16" if scores_flat.dtype == torch.bfloat16 else "fp32"

    offs_contig: Optional[torch.Tensor] = None
    num_experts = 1
    if padded_group_end_offsets is not None and not zero_slack_tail:
        if (
            padded_group_end_offsets.ndim != 1
            or padded_group_end_offsets.dtype != torch.int32
        ):
            raise ValueError("padded_group_end_offsets must be a 1D int32 tensor")
        offs_contig = padded_group_end_offsets.contiguous()
        num_experts = offs_contig.numel()

    row_bound = padded_scale_rows if blocked_scale_output else M_padded
    m_cta_tiles = ceil_div(row_bound, 64)
    k_cta_tiles = ceil_div(K, 128)

    dev_idx = (
        x.device.index if x.device.index is not None else torch.cuda.current_device()
    )
    fn = _compile_permute_rht_quantize_mxfp8_kernel(
        dev_idx,
        x.dtype == torch.bfloat16,
        score_dtype_str,
        mode == "rceil",
        blocked_scale_output,
        offs_contig is not None,
        round_rht_to_bf16,
    )
    stream = cuda.CUstream(int(torch.cuda.current_stream(x.device).cuda_stream))
    fn(
        x_contig,
        gather_contig,
        rht_bt,
        scores_flat,
        offs_contig,
        out_q,
        out_s_u8,
        int(num_tokens * top_k),
        int(M_padded),
        int(K),
        int(k_blocks),
        int(padded_scale_rows),
        int(padded_scale_cols),
        int(top_k),
        int(num_experts),
        int(m_cta_tiles),
        int(k_cta_tiles),
        stream,
    )

    if blocked_scale_output:
        scales_out = out_s_u8.view(torch.float8_e8m0fnu).view(
            padded_scale_rows, padded_scale_cols
        )
    else:
        scales_out = out_s_u8.view(torch.float8_e8m0fnu)
    return out_q, scales_out


# =============================================================================
# 6. Datacenter Blackwell / Rubin (SM 10.x) tcgen05 UMMA + TMEM +
#    coop.topk_max_pairs Outlier-Aware 16x16 Hadamard RHT + MXFP8 Quantize
# =============================================================================


@functools.cache
def _compile_tcgen05_rht_outlier_quantize_mxfp8_kernel(
    device_index: int,
    outliers_per_tile: int,
    use_rceil: bool,
    blocked_scale_output: bool,
):
    compile_opts = _get_compile_opts(device_index, require_tcgen05=True)
    _M = 128
    _N = 16
    _K = 16
    _TILE_COLS = 32
    _TILE_ITEMS = _M * _TILE_COLS  # 4096 elements per CTA (128 rows x 32 cols)
    K_OUTLIERS = outliers_per_tile

    @cute.struct
    class Tcgen05OutlierShared:
        barrier: Int64
        tmem_address: Int32
        outlier_slot: cute.struct.Align[cute.struct.MemRange[Uint8, _TILE_ITEMS], 16]

    @cute.kernel
    def _kernel(
        x_mk: cute.Tensor,
        rht_bt: cute.Tensor,  # (16, 16) bf16 = R^T
        out_q: cute.Tensor,
        out_s: cute.Tensor,
        outlier_vals: cute.Tensor,  # (num_tiles, K_OUTLIERS) fp32
        outlier_idxs: cute.Tensor,  # (num_tiles, K_OUTLIERS) i32
        K: Int32,
        k_blocks: Int32,
        mma: cute.TiledMma,
        a_layout: cute.ComposedLayout,
        b_layout: cute.ComposedLayout,
        blocked_scale_layout: cute.Layout,
    ):
        thread, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        block = coop.this_block()
        scratch = coop.TempStorage()
        smem = cutlass.memory.SmemAllocator()
        storage = smem.allocate(Tcgen05OutlierShared)
        s_slot = storage.outlier_slot.get_tensor(cute.make_layout(_TILE_ITEMS))

        a = smem.allocate_tensor(cutlass.BFloat16, a_layout.outer, 128, a_layout.inner)
        b = smem.allocate_tensor(cutlass.BFloat16, b_layout.outer, 128, b_layout.inner)
        a_coords = mma.get_slice(0).partition_A(cute.make_identity_tensor((_M, _K)))
        b_coords = mma.get_slice(0).partition_B(cute.make_identity_tensor((_N, _K)))
        a_fragment = mma.make_fragment_A(a)
        b_fragment = mma.make_fragment_B(b)
        accumulator = mma.make_fragment_C(mma.partition_shape_C((_M, _N)))

        tmem = cutlass.memory.TmemAllocator(
            storage.tmem_address.ptr,
            barrier_for_retrieve=pipeline.NamedBarrier(1, _M),
        )
        tmem.allocate(32)
        if warp_idx == 0:
            with cute.arch.elect_one():
                cute.arch.mbarrier_init(storage.barrier.ptr, 1)
        cute.arch.mbarrier_init_fence()
        tmem.wait_for_alloc()
        pointer = tmem.retrieve_ptr(cutlass.Float32)
        accumulator = cute.make_tensor(pointer, accumulator.layout)
        tmem.relinquish_alloc_permit()

        load_copy = tcgen05.make_tmem_copy(
            cute.make_copy_atom(
                tcgen05.Ld32x32bOp(tcgen05.Repetition.x16), cutlass.Float32
            ),
            accumulator[(None, None), 0, 0],
        )
        source = load_copy.get_slice(thread).partition_S(
            accumulator[(None, None), 0, 0]
        )
        c_coords_all = mma.get_slice(0).partition_C(cute.make_identity_tensor((_M, _N)))
        reg_coords = load_copy.get_slice(thread).partition_D(
            c_coords_all[(None, None), 0, 0]
        )
        registers = cute.make_rmem_tensor(reg_coords.shape, cutlass.Float32)

        # Load 16x16 BF16 RHT^T into UMMA SMEM operand B once and clear outlier_slot.
        for idx in cutlass.range_constexpr((_N * _K) // _M):
            off = Int32(thread) + Int32(idx * _M)
            col_b, k_b = b_coords[off]
            b[off] = rht_bt[col_b, k_b]
        for item in cutlass.range_constexpr(_TILE_COLS):
            s_slot[Int32(thread) * Int32(_TILE_COLS) + Int32(item)] = Uint8(0)

        m_base = Int32(bidy) * Int32(_M)
        k_base = Int32(bidx) * Int32(_TILE_COLS)
        tile_id = Int32(bidy) * k_blocks + Int32(bidx)

        vals32 = cute.make_rmem_tensor((_TILE_COLS,), cutlass.Float32)
        coords32 = cute.make_rmem_tensor((_TILE_COLS,), Int32)
        phase = Int32(0)

        # Execute two 128x16x16 tcgen05 Hadamard UMMAs into TMEM -> 32 registers/thread.
        for half in cutlass.range_constexpr(2):
            half_col_off = Int32(half * _N)
            for idx in cutlass.range_constexpr((_M * _K) // _M):
                off = Int32(thread) + Int32(idx * _M)
                r_a, k_a = a_coords[off]
                a[off] = x_mk[
                    cutlass.Int64(m_base + Int32(r_a)),
                    cutlass.Int64(k_base + half_col_off + Int32(k_a)),
                ]
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.sync_threads()

            if warp_idx == 0:
                mma.set(tcgen05.Field.ACCUMULATE, False)
                cute.gemm(
                    mma,
                    accumulator,
                    a_fragment[None, None, None, 0],
                    b_fragment[None, None, None, 0],
                    accumulator,
                )
                with cute.arch.elect_one():
                    tcgen05.commit(storage.barrier.ptr)
            cute.arch.mbarrier_wait(storage.barrier.ptr, phase)
            phase = phase ^ Int32(1)

            cute.copy(load_copy, source, registers)
            flat_regs = cute.group_modes(registers, 0, cute.rank(registers))
            flat_rc = cute.group_modes(reg_coords, 0, cute.rank(reg_coords))
            for item in cutlass.range_constexpr(_N):
                rc = flat_rc[item]
                vals32[half * _N + item] = flat_regs[item]
                coords32[half * _N + item] = (
                    Int32(rc[0]) * Int32(_TILE_COLS) + half_col_off + Int32(rc[1])
                )
            cute.arch.fence_view_async_tmem_load()
            cute.arch.sync_threads()

        # Extract top-K outlier (|val|, coord) pairs directly from TMEM-loaded registers.
        vals_td = coop.ThreadData.from_register_tensor(vals32)
        coords_td = coop.ThreadData.from_register_tensor(coords32)
        abs_td = coop.ThreadData.from_fn(
            _TILE_COLS, lambda i: cute.absf(vals_td[i]), dtype=cutlass.Float32
        )
        _, sel_coords_td = coop.topk_max_pairs(
            block, abs_td, coords_td, k=K_OUTLIERS, temp_storage=scratch
        )

        for item in cutlass.range_constexpr(_TILE_COLS):
            rank_pos = Int32(thread) * Int32(_TILE_COLS) + Int32(item)
            if rank_pos < Int32(K_OUTLIERS):
                s_slot[sel_coords_td[item]] = Uint8(rank_pos + Int32(1))
        cute.arch.sync_threads()

        # Emit sparse exact FP32 outliers and zero them out of the MXFP8 residual.
        amax_bits = Uint32(0)
        for item in cutlass.range_constexpr(_TILE_COLS):
            c = coords32[item]
            slot = Int32(s_slot[c])
            v = vals32[item]
            if slot > Int32(0):
                local_r = c >> Int32(5)
                local_c = c & Int32(31)
                g_flat = (m_base + local_r) * K + (k_base + local_c)
                outlier_vals[cutlass.Int64(tile_id), cutlass.Int64(slot - Int32(1))] = v
                outlier_idxs[cutlass.Int64(tile_id), cutlass.Int64(slot - Int32(1))] = (
                    g_flat
                )
                v = cutlass.Float32(0.0)
                vals32[item] = v
            v_bits = _bitcast_scalar(cute.absf(v), Uint32)
            amax_bits = cutlass.select_(v_bits > amax_bits, v_bits, amax_bits)

        scale_u8, rcp_f32 = _compute_mxfp8_scale_and_rcp(amax_bits, use_rceil)

        for item in cutlass.range_constexpr(_TILE_COLS):
            c = coords32[item]
            local_r = c >> Int32(5)
            local_c = c & Int32(31)
            q_val = cutlass.Float8E4M3FN(vals32[item] * rcp_f32)
            out_q[cutlass.Int64(m_base + local_r), cutlass.Int64(k_base + local_c)] = (
                q_val
            )

        row_owned = coords32[0] >> Int32(5)
        g_row = m_base + row_owned
        if cutlass.const_expr(blocked_scale_output):
            scales_b = cute.make_tensor(out_s.iterator, blocked_scale_layout)
            scales_b[cutlass.Int64(g_row), cutlass.Int64(bidx)] = scale_u8
        else:
            out_s[cutlass.Int64(g_row), cutlass.Int64(bidx)] = scale_u8

        tmem.free(pointer)

    @cute.jit
    def _launch(
        x_mk: cute.Tensor,
        rht_bt: cute.Tensor,
        out_q: cute.Tensor,
        out_s: cute.Tensor,
        outlier_vals: cute.Tensor,
        outlier_idxs: cute.Tensor,
        M: Int32,
        K: Int32,
        k_blocks: Int32,
        padded_scale_cols: Int32,
        m_tiles: Int32,
        stream: cuda.CUstream,
    ):
        mma = cute.make_tiled_mma(
            tcgen05.MmaF16BF16Op(
                cutlass.BFloat16,
                cutlass.Float32,
                (_M, _N, _K),
                tcgen05.CtaGroup.ONE,
                tcgen05.OperandSource.SMEM,
                OperandMajorMode.K,
                OperandMajorMode.K,
            )
        )
        a_layout = sm100_utils.make_smem_layout_a(
            mma, (_M, _N, _K), cutlass.BFloat16, 1
        )
        b_layout = sm100_utils.make_smem_layout_b(
            mma, (_M, _N, _K), cutlass.BFloat16, 1
        )
        blocked_scale_layout = cute.make_layout((1,))
        if cutlass.const_expr(blocked_scale_output):
            m_block_tiles = cutlass.Int64(M >> Int32(7))
            k_block_tiles = cutlass.Int64(padded_scale_cols >> Int32(2))
            psc_i64 = cutlass.Int64(padded_scale_cols)
            blocked_scale_layout = cute.make_layout(
                ((32, 4, m_block_tiles), (4, k_block_tiles)),
                stride=(
                    (16, 4, cutlass.Int64(128) * psc_i64),
                    (1, cutlass.Int64(512)),
                ),
            )
        _kernel(
            x_mk,
            rht_bt,
            out_q,
            out_s,
            outlier_vals,
            outlier_idxs,
            K,
            k_blocks,
            mma,
            a_layout,
            b_layout,
            blocked_scale_layout,
        ).launch(grid=(k_blocks, m_tiles, 1), block=(_M, 1, 1), stream=stream)

    sym_m = cute.sym_int(divisibility=128)
    sym_k = cute.sym_int(divisibility=32)
    sym_kb = cute.sym_int()
    sym_nt = cute.sym_int()
    fake_x = make_fake_tensor(cutlass.BFloat16, (sym_m, sym_k), stride=(sym_k, 1))
    fake_rht = make_fake_tensor(cutlass.BFloat16, (16, 16), stride=(16, 1))
    fake_q = make_fake_tensor(cutlass.Float8E4M3FN, (sym_m, sym_k), stride=(sym_k, 1))
    if blocked_scale_output:
        fake_s = make_fake_tensor(Uint8, (cute.sym_int(),), stride=(1,))
    else:
        fake_s = make_fake_tensor(Uint8, (sym_m, sym_kb), stride=(sym_kb, 1))
    fake_ov = make_fake_tensor(
        cutlass.Float32, (sym_nt, K_OUTLIERS), stride=(K_OUTLIERS, 1)
    )
    fake_oi = make_fake_tensor(Int32, (sym_nt, K_OUTLIERS), stride=(K_OUTLIERS, 1))

    return cute.compile(
        _launch,
        fake_x,
        fake_rht,
        fake_q,
        fake_s,
        fake_ov,
        fake_oi,
        Int32(128),
        Int32(32),
        Int32(1),
        Int32(4),
        Int32(1),
        make_fake_stream(),
        options=compile_opts,
    )


def _coop_tcgen05_rht_outlier_quantize_mxfp8_impl(
    x: torch.Tensor,
    rht_matrix: torch.Tensor,
    outliers_per_tile: int = 8,
    scaling_mode: str = "rceil",
    blocked_scale_output: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if x.ndim != 2 or x.dtype != torch.bfloat16:
        raise ValueError(f"x must be 2D bfloat16, got {x.shape} {x.dtype}")
    M, K = x.shape
    if M % 128 != 0 or K % 32 != 0:
        raise ValueError(
            f"tcgen05_rht_outlier_quantize_mxfp8 requires M % 128 == 0 and K % 32 == 0, got ({M}, {K})"
        )
    if int(M) * int(K) > 2**31 - 1:
        raise ValueError(
            f"tcgen05_rht_outlier_quantize_mxfp8 stores int32 flat outlier indices "
            f"and requires M * K <= 2**31 - 1, got M={M}, K={K} ({int(M) * int(K)} elements)"
        )
    if not (1 <= outliers_per_tile <= 128):
        raise ValueError(
            f"outliers_per_tile must be in [1, 128], got {outliers_per_tile}"
        )
    if rht_matrix.shape != (16, 16) or rht_matrix.dtype != torch.bfloat16:
        raise ValueError(
            f"rht_matrix must be (16, 16) bfloat16, got {rht_matrix.shape} {rht_matrix.dtype}"
        )
    if rht_matrix.device != x.device:
        raise ValueError(
            f"rht_matrix device ({rht_matrix.device}) must match x device ({x.device})"
        )
    mode = scaling_mode.lower()
    if mode not in ("rceil", "floor"):
        raise ValueError(
            f"scaling_mode must be 'rceil' or 'floor', got {scaling_mode!r}"
        )

    k_blocks = K // 32
    m_tiles = M // 128
    num_tiles = m_tiles * k_blocks
    padded_scale_cols = ceil_div(k_blocks, 4) * 4

    out_q = torch.empty((M, K), device=x.device, dtype=torch.float8_e4m3fn)
    if blocked_scale_output:
        if padded_scale_cols > k_blocks:
            out_s_u8 = torch.zeros(
                (M * padded_scale_cols,), device=x.device, dtype=torch.uint8
            )
        else:
            out_s_u8 = torch.empty(
                (M * padded_scale_cols,), device=x.device, dtype=torch.uint8
            )
    else:
        out_s_u8 = torch.empty((M, k_blocks), device=x.device, dtype=torch.uint8)

    outlier_vals = torch.empty(
        (num_tiles, outliers_per_tile), device=x.device, dtype=torch.float32
    )
    outlier_idxs = torch.empty(
        (num_tiles, outliers_per_tile), device=x.device, dtype=torch.int32
    )
    if num_tiles == 0:
        scales_out = (
            out_s_u8.view(torch.float8_e8m0fnu).view(M, padded_scale_cols)
            if blocked_scale_output
            else out_s_u8.view(torch.float8_e8m0fnu)
        )
        return out_q, scales_out, outlier_vals, outlier_idxs

    dev_idx = (
        x.device.index if x.device.index is not None else torch.cuda.current_device()
    )
    fn = _compile_tcgen05_rht_outlier_quantize_mxfp8_kernel(
        dev_idx,
        int(outliers_per_tile),
        mode == "rceil",
        blocked_scale_output,
    )
    stream = cuda.CUstream(int(torch.cuda.current_stream(x.device).cuda_stream))
    fn(
        x.contiguous(),
        rht_matrix.t().contiguous(),
        out_q,
        out_s_u8,
        outlier_vals,
        outlier_idxs,
        int(M),
        int(K),
        int(k_blocks),
        int(padded_scale_cols),
        int(m_tiles),
        stream,
    )
    if blocked_scale_output:
        scales_out = out_s_u8.view(torch.float8_e8m0fnu).view(M, padded_scale_cols)
    else:
        scales_out = out_s_u8.view(torch.float8_e8m0fnu)
    return out_q, scales_out, outlier_vals, outlier_idxs
