# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-safe NVFP4, MoE, sink-attention, and BT.709 NV12 kernels for MAGI-2.

Every operator in this module performs zero host-device synchronization and uses
fixed launch grids so complete 40-layer denoising and VAE decode steps capture
into raw CUDA graphs replayed natively by Helios.
"""

from __future__ import annotations

import math
import os

if "TRITON_LIBCUDA_PATH" not in os.environ and os.path.exists("/run/opengl-driver/lib/libcuda.so.1"):
    os.environ["TRITON_LIBCUDA_PATH"] = "/run/opengl-driver/lib"

import torch
import triton
import triton.language as tl


@triton.jit
def _e4m3(x):
    """Decode raw FP8 E4M3FN byte to FP32 without native FP8 load requirements."""
    v = x.to(tl.uint16)
    bits = ((v & 127) << 7) | ((v & 128) << 8)
    f = bits.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    return tl.where((v & 127) == 127, float("nan"), f * 256.0)


@triton.jit
def _e2m1(x):
    """Decode 4-bit E2M1 nibble to FP32."""
    bits = ((x & 7) << 9) | ((x & 8) << 12)
    return bits.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32) * 16384.0


@triton.jit
def _unpack_nvfp4_kernel(
    Q,
    Scales,
    Extra,
    Out,
    WIDTH: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    base = tl.program_id(0) * BLOCK
    idx = base + tl.arange(0, BLOCK)
    row = idx // WIDTH
    v = tl.load(Q + idx).to(tl.int32)
    col = (idx % WIDTH) // 8
    tile = (row // 128) * (WIDTH // 32) + col // 4
    offset = tile * 512 + (row % 32) * 16 + (row // 32 % 4) * 4 + col % 4
    s = _e4m3(tl.load(Scales + offset)) * tl.load(Extra + row // ROWS)
    first = _e2m1(v >> 4)
    second = _e2m1(v & 15)
    out = tl.interleave((first * s).to(tl.bfloat16), (second * s).to(tl.bfloat16))
    tl.store(Out + base * 2 + tl.arange(0, BLOCK * 2), out)


@triton.jit
def _swiglu7_kernel(Pairs, Out, count, D: tl.constexpr, BLOCK: tl.constexpr):
    i = (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    src = i + (i // D) * D
    gate = tl.load(Pairs + src, mask=i < count, other=0.0).to(tl.float32)
    up = tl.load(Pairs + src + D, mask=i < count, other=0.0).to(tl.float32)
    gate = tl.minimum(gate, 7.0)
    up = tl.clamp(up, -7.0, 7.0)
    v = gate * tl.sigmoid(1.702 * gate) * (up + 1.0)
    tl.store(Out + i, v, mask=i < count)


@triton.jit
def _count_experts_kernel(Ids, Counts, N, BLOCK: tl.constexpr):
    """CUDA-graph-safe GPU histogram over expert IDs in [0, E)."""
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < N
    e = tl.load(Ids + idx, mask=mask, other=0)
    tl.atomic_add(Counts + e, 1, mask=mask)


@triton.jit
def _build_moe_tile_table_kernel(
    Offsets,
    TileTable,
    TotalTiles,
    NUM_EXPERTS: tl.constexpr,
    BM: tl.constexpr,
):
    """Build GPU-resident (start, end, expert) tile table from expert_offsets[E+1]."""
    tile_idx = 0
    for e in range(NUM_EXPERTS):
        start = tl.load(Offsets + e)
        end = tl.load(Offsets + e + 1)
        count = end - start
        if count > 0:
            n_tiles = (count + BM - 1) // BM
            for t in range(n_tiles):
                row_start = start + t * BM
                base = tile_idx * 3
                tl.store(TileTable + base, row_start)
                tl.store(TileTable + base + 1, end)
                tl.store(TileTable + base + 2, e)
                tile_idx += 1
    tl.store(TotalTiles, tile_idx)


@triton.jit
def _nvfp4_grouped_mm_persistent_kernel(
    X,
    Wq,
    Ws,
    Ws2,
    Y,
    TileTable,
    TotalTiles,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    NUM_CTAS: tl.constexpr,
):
    """Persistent W4A16 NVFP4 grouped GEMM with fixed grid and in-register dequant."""
    total_m_tiles = tl.load(TotalTiles)
    n_tiles = N // BN
    total_work = total_m_tiles * n_tiles
    k_iters = K // BK
    half_k = K // 2
    scale_cols = K // 16
    expert_q_stride = N * half_k
    expert_s_stride = N * scale_cols

    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk = tl.arange(0, BK)
    rk_half = tl.arange(0, BK // 2)
    rk_sc_sub = rk_half // 8  # 0..3 for BK=64

    pid = tl.program_id(0)
    while pid < total_work:
        m_tile = pid // n_tiles
        n_tile = pid % n_tiles

        base_meta = m_tile * 3
        row_start = tl.load(TileTable + base_meta)
        row_end = tl.load(TileTable + base_meta + 1)
        expert = tl.load(TileTable + base_meta + 2)

        rows = row_start + rm
        row_mask = rows < row_end
        cols = n_tile * BN + rn

        extra_scale = tl.load(Ws2 + expert)
        wq_base = Wq + expert.to(tl.int64) * expert_q_stride
        ws_base = Ws + expert.to(tl.int64) * expert_s_stride

        # cuBLAS scale tile geometry along N (independent of k_tile):
        col_row_tile = cols // 128
        col_intra_tile = (cols % 32) * 16 + ((cols // 32) % 4) * 4

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for kt in range(k_iters):
            a_ptrs = X + rows[:, None].to(tl.int64) * K + (kt * BK + rk)[None, :]
            a = tl.load(a_ptrs, mask=row_mask[:, None], other=0.0)

            q_ptrs = wq_base + cols[:, None].to(tl.int64) * half_k + (kt * (BK // 2) + rk_half)[None, :]
            q = tl.load(q_ptrs).to(tl.int32)

            # Since BK=64, each K-tile spans exactly 1 cuBLAS column tile (4 scale cols).
            tile_id = col_row_tile * k_iters + kt
            s_off = tile_id[:, None].to(tl.int64) * 512 + col_intra_tile[:, None] + rk_sc_sub[None, :]
            s = _e4m3(tl.load(ws_base + s_off)) * extra_scale

            b_hi = (_e2m1(q >> 4) * s).to(tl.bfloat16)
            b_lo = (_e2m1(q & 15) * s).to(tl.bfloat16)
            b = tl.interleave(b_hi, b_lo)

            acc = tl.dot(a, tl.trans(b), acc)

        y_ptrs = Y + rows[:, None].to(tl.int64) * N + cols[None, :]
        tl.store(y_ptrs, acc.to(tl.bfloat16), mask=row_mask[:, None])
        pid += NUM_CTAS


def unpack_nvfp4(q: torch.Tensor, block_scales: torch.Tensor, global_scales: torch.Tensor) -> torch.Tensor:
    """Decode packed NVFP4 tensor (2D [N, K//2] or 3D [E, N, K//2]) into contiguous BF16."""
    k = q.shape[-1] * 2
    out = q.new_empty((*q.shape[:-1], k), dtype=torch.bfloat16)
    with torch.cuda.device(q.device):
        _unpack_nvfp4_kernel[(q.numel() // 1024,)](
            q,
            block_scales.view(torch.uint8),
            global_scales.reshape(-1),
            out,
            q.shape[-1],
            q.shape[-2],
            1024,
            num_warps=4,
        )
    return out


def swiglu7_fast(pair: torch.Tensor) -> torch.Tensor:
    """CUDA-graph-safe clamped SwiGLU7 in FP32 returning BF16."""
    d = pair.shape[-1] // 2
    out = pair.new_empty((*pair.shape[:-1], d))
    with torch.cuda.device(pair.device):
        _swiglu7_kernel[(triton.cdiv(out.numel(), 1024),)](
            pair, out, out.numel(), d, 1024, num_warps=4
        )
    return out


def count_experts(flat_ids: torch.Tensor, counts: torch.Tensor) -> None:
    """Zero-host-sync GPU histogram of `flat_ids` into preallocated int32 `counts[E]`."""
    counts.zero_()
    n = flat_ids.numel()
    with torch.cuda.device(flat_ids.device):
        _count_experts_kernel[(triton.cdiv(n, 1024),)](flat_ids, counts, n, BLOCK=1024, num_warps=4)


def build_moe_tile_table(
    expert_offsets: torch.Tensor,
    tile_table: torch.Tensor,
    total_tiles: torch.Tensor,
    *,
    num_experts: int = 256,
    bm: int = 64,
) -> None:
    """Populate GPU tile table from `expert_offsets[num_experts + 1]` without host sync."""
    with torch.cuda.device(expert_offsets.device):
        _build_moe_tile_table_kernel[(1,)](
            expert_offsets,
            tile_table,
            total_tiles,
            NUM_EXPERTS=num_experts,
            BM=bm,
            num_warps=1,
        )


def nvfp4_grouped_mm(
    x: torch.Tensor,
    w_q: torch.Tensor,
    w_scale: torch.Tensor,
    w_scale_2: torch.Tensor,
    tile_table: torch.Tensor,
    total_tiles: torch.Tensor,
    *,
    bm: int = 64,
    bn: int = 64,
    bk: int = 64,
    num_ctas: int = 376,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """CUDA-graph-safe persistent W4A16 NVFP4 grouped GEMM over GPU-sorted expert tokens."""
    n = w_q.shape[1]
    k = w_q.shape[2] * 2
    if out is None:
        out = x.new_empty((x.shape[0], n))
    with torch.cuda.device(x.device):
        _nvfp4_grouped_mm_persistent_kernel[(num_ctas,)](
            x,
            w_q,
            w_scale.view(torch.uint8),
            w_scale_2,
            out,
            tile_table,
            total_tiles,
            N=n,
            K=k,
            BM=bm,
            BN=bn,
            BK=bk,
            NUM_CTAS=num_ctas,
            num_warps=4,
            num_stages=3,
        )
    return out


@triton.jit
def _sinkhorn_4x4_kernel(Res, Out, T, BLOCK_T: tl.constexpr):
    """Fused softmax + 20-step Sinkhorn normalization for [T, 4, 4] mHC mixing matrices."""
    t_idx = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    mask = t_idx < T
    ri = tl.arange(0, 4)
    rj = tl.arange(0, 4)
    ptrs = t_idx[:, None, None].to(tl.int64) * 16 + ri[None, :, None] * 4 + rj[None, None, :]
    x = tl.load(Res + ptrs, mask=mask[:, None, None], other=0.0).to(tl.float32)
    x = x - tl.max(x, axis=2, keep_dims=True)
    m = tl.exp(x)
    m = m / tl.sum(m, axis=2, keep_dims=True) + 1e-12
    for _ in tl.static_range(20):
        m = m / (tl.sum(m, axis=1, keep_dims=True) + 1e-12)
        m = m / (tl.sum(m, axis=2, keep_dims=True) + 1e-12)
    tl.store(Out + ptrs, m.to(tl.bfloat16), mask=mask[:, None, None])


@triton.jit
def _mhc_pre_mix_4_kernel(S, Pre, Out, T, C: tl.constexpr, BLOCK_C: tl.constexpr):
    """Fused 4-stream mHC pre-mix: Out[t, c] = sum_n sigmoid(Pre[t, n]).bf16 * S[t, n, c]."""
    t = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = c < C
    p_base = Pre + t * 4
    w0 = tl.sigmoid(tl.load(p_base + 0).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    w1 = tl.sigmoid(tl.load(p_base + 1).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    w2 = tl.sigmoid(tl.load(p_base + 2).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    w3 = tl.sigmoid(tl.load(p_base + 3).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    s_base = S + t * (4 * C)
    s0 = tl.load(s_base + 0 * C + c, mask=mask, other=0.0).to(tl.float32)
    s1 = tl.load(s_base + 1 * C + c, mask=mask, other=0.0).to(tl.float32)
    s2 = tl.load(s_base + 2 * C + c, mask=mask, other=0.0).to(tl.float32)
    s3 = tl.load(s_base + 3 * C + c, mask=mask, other=0.0).to(tl.float32)
    acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * s3
    tl.store(Out + t * C + c, acc.to(tl.bfloat16), mask=mask)


@triton.jit
def _mhc_post_4_kernel(S, BranchOut, HPost, HRes, Dst, T, C: tl.constexpr, BLOCK_C: tl.constexpr):
    """Fused 4-stream mHC post-mix: Dst[t, i, c] = sum_j HRes[t, i, j] * S[t, j, c] + HPost[t, i] * BranchOut[t, c]."""
    t = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = c < C
    s_base = S + t * (4 * C)
    s0 = tl.load(s_base + 0 * C + c, mask=mask, other=0.0).to(tl.float32)
    s1 = tl.load(s_base + 1 * C + c, mask=mask, other=0.0).to(tl.float32)
    s2 = tl.load(s_base + 2 * C + c, mask=mask, other=0.0).to(tl.float32)
    s3 = tl.load(s_base + 3 * C + c, mask=mask, other=0.0).to(tl.float32)
    bo = tl.load(BranchOut + t * C + c, mask=mask, other=0.0).to(tl.float32)
    hp_base = HPost + t * 4
    hr_base = HRes + t * 16
    dst_base = Dst + t * (4 * C)
    for i in tl.static_range(4):
        p = tl.load(hp_base + i).to(tl.float32)
        r0 = tl.load(hr_base + i * 4 + 0).to(tl.float32)
        r1 = tl.load(hr_base + i * 4 + 1).to(tl.float32)
        r2 = tl.load(hr_base + i * 4 + 2).to(tl.float32)
        r3 = tl.load(hr_base + i * 4 + 3).to(tl.float32)
        val = r0 * s0 + r1 * s1 + r2 * s2 + r3 * s3 + p * bo
        tl.store(dst_base + i * C + c, val.to(tl.bfloat16), mask=mask)


def sinkhorn_4x4(res: torch.Tensor) -> torch.Tensor:
    """Fused softmax + 20-iter Sinkhorn on `[T, 4, 4]` FP32 -> `[T, 4, 4]` BF16."""
    res_c = res.contiguous()
    t = res_c.shape[0]
    out = torch.empty((t, 4, 4), dtype=torch.bfloat16, device=res_c.device)
    with torch.cuda.device(res_c.device):
        _sinkhorn_4x4_kernel[(triton.cdiv(t, 64),)](res_c, out, t, BLOCK_T=64, num_warps=4)
    return out


def mhc_pre_mix_4(
    s: torch.Tensor, pre_logits: torch.Tensor, *, out: torch.Tensor | None = None
) -> torch.Tensor:
    """Fused 4-stream mHC pre-mix `[T, 4, C]` BF16 x `[T, 4]` FP32 -> `[T, C]` BF16."""
    s_c = s.contiguous()
    p_c = pre_logits.contiguous()
    t, _, c = s_c.shape
    if out is None:
        out = torch.empty((t, c), dtype=torch.bfloat16, device=s_c.device)
    with torch.cuda.device(s_c.device):
        _mhc_pre_mix_4_kernel[(t, triton.cdiv(c, 256))](s_c, p_c, out, t, C=c, BLOCK_C=256, num_warps=4)
    return out


def mhc_post_4(s: torch.Tensor, branch_out: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor) -> torch.Tensor:
    """Fused 4-stream mHC post-mix `[T, 4, C]` BF16 -> `[T, 4, C]` BF16."""
    s_c = s.contiguous()
    b_c = branch_out.contiguous()
    hp_c = h_post.contiguous()
    hr_c = h_res.contiguous()
    t, _, c = s_c.shape
    dst = torch.empty_like(s_c)
    with torch.cuda.device(s_c.device):
        _mhc_post_4_kernel[(t, triton.cdiv(c, 256))](s_c, b_c, hp_c, hr_c, dst, t, C=c, BLOCK_C=256, num_warps=4)
    return dst


@triton.jit
def _mhc_add_post_4_kernel(S, BranchOut, HPost, T, C: tl.constexpr, BLOCK_C: tl.constexpr):
    """In-place additive 4-stream mHC branch update: S[t, i, c] += HPost[t, i] * BranchOut[t, c]."""
    t = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = c < C
    bo = tl.load(BranchOut + t * C + c, mask=mask, other=0.0).to(tl.float32)
    hp_base = HPost + t * 4
    s_base = S + t * (4 * C)
    for i in tl.static_range(4):
        p = tl.load(hp_base + i).to(tl.float32)
        cur = tl.load(s_base + i * C + c, mask=mask, other=0.0).to(tl.float32)
        tl.store(s_base + i * C + c, (cur + p * bo).to(tl.bfloat16), mask=mask)


def mhc_post_4_inplace(
    s: torch.Tensor, branch_out: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor
) -> torch.Tensor:
    """In-place fused 4-stream mHC post-mix `[T, 4, C]` BF16 (zero extra residual allocation).

    Each `(t, c_block)` program loads all 4 input streams into registers before overwriting `s[t, 0..3, c]`.
    """
    assert s.is_contiguous(), "mhc_post_4_inplace requires contiguous residual stream tensor"
    b_c = branch_out.contiguous()
    hp_c = h_post.contiguous()
    hr_c = h_res.contiguous()
    t, _, c = s.shape
    with torch.cuda.device(s.device):
        _mhc_post_4_kernel[(t, triton.cdiv(c, 256))](s, b_c, hp_c, hr_c, s, t, C=c, BLOCK_C=256, num_warps=4)
    return s


def mhc_add_post_4_inplace(
    s: torch.Tensor, branch_out: torch.Tensor, h_post: torch.Tensor
) -> torch.Tensor:
    """In-place additive 4-stream mHC update `s[t, i, c] += h_post[t, i] * branch_out[t, c]`."""
    assert s.is_contiguous(), "mhc_add_post_4_inplace requires contiguous residual stream tensor"
    b_c = branch_out.contiguous()
    hp_c = h_post.contiguous()
    t, _, c = s.shape
    with torch.cuda.device(s.device):
        _mhc_add_post_4_kernel[(t, triton.cdiv(c, 256))](s, b_c, hp_c, t, C=c, BLOCK_C=256, num_warps=4)
    return s


@triton.jit
def _expand_magi2_ref_rope_coords_kernel(
    RefItems,
    RefItemCountPtr,
    TextLenPtr,
    SecondsPtr,
    OutCoords,
    SECONDS,
    USE_SEC_PTR: tl.constexpr,
    MAX_ITEMS: tl.constexpr,
    MAX_REF_TOKENS: tl.constexpr,
):
    """Expand per-item `RefItems[64, 6]` into exact MAGI-2 4-axis coords `[MAX_REF_TOKENS, 4]` FP32.

    Matches `MAGI-2/inference/pipeline/data_proxy.py:_coords` verbatim:
    - Each reference item gets text-axis group `2 + text_len + 1 + item_order` (images first, then videos)
    - Images have `span = 0.0` and `t = start`; videos have `span = (1 + (T - 1) * 4) / 12.5`
      and `t = start + video_positions(T, 12.5)`, advancing `start += (span + 1.0) * 5.0`.
    """
    tok = tl.program_id(0).to(tl.int64)
    if tok >= MAX_REF_TOKENS:
        return
    n_items = tl.minimum(tl.load(RefItemCountPtr).to(tl.int32), MAX_ITEMS)
    dst = OutCoords + tok * 4
    if n_items <= 0:
        tl.store(dst + 0, 0.0)
        tl.store(dst + 1, 0.0)
        tl.store(dst + 2, 0.0)
        tl.store(dst + 3, 0.0)
        return

    text_len = tl.load(TextLenPtr).to(tl.int32)
    clip_sec = tl.load(SecondsPtr).to(tl.float32) if USE_SEC_PTR else SECONDS

    p0 = 0.0
    p1 = 0.0
    p2 = 0.0
    p3 = 0.0

    cursor = (2 + text_len + 1).to(tl.float32)
    start_t = (clip_sec + 1.0) * 5.0

    # Pass 1: reference images (`media_kind == 0`).
    for i in range(n_items):
        base = i * 6
        kind = tl.load(RefItems + base + 0)
        if kind == 0:
            tok_off = tl.load(RefItems + base + 2).to(tl.int64)
            h_lat = tl.load(RefItems + base + 4).to(tl.int64)
            w_lat = tl.load(RefItems + base + 5).to(tl.int64)
            n_tok = h_lat * w_lat
            if tok >= tok_off and tok < tok_off + n_tok:
                local = tok - tok_off
                hi = local // w_lat
                wi = local % w_lat
                p0 = cursor
                p1 = start_t
                p2 = hi.to(tl.float32) - (h_lat.to(tl.float32) - 1.0) * 0.5
                p3 = wi.to(tl.float32) - (w_lat.to(tl.float32) - 1.0) * 0.5
            cursor += 1.0
            start_t += 5.0

    # Pass 2: reference videos (`media_kind == 1`, encoded at 12.5 fps).
    for i in range(n_items):
        base = i * 6
        kind = tl.load(RefItems + base + 0)
        if kind == 1:
            tok_off = tl.load(RefItems + base + 2).to(tl.int64)
            t_lat = tl.load(RefItems + base + 3).to(tl.int64)
            h_lat = tl.load(RefItems + base + 4).to(tl.int64)
            w_lat = tl.load(RefItems + base + 5).to(tl.int64)
            hw = h_lat * w_lat
            n_tok = t_lat * hw
            span = (1.0 + (t_lat.to(tl.float32) - 1.0) * 4.0) / 12.5
            if tok >= tok_off and tok < tok_off + n_tok:
                local = tok - tok_off
                ti = local // hw
                rem = local % hw
                hi = rem // w_lat
                wi = rem % w_lat
                if ti == 0 or t_lat <= 1:
                    t_rel = 0.0
                else:
                    chunk = (span - (1.0 / 12.5)) / (t_lat.to(tl.float32) - 1.0)
                    t_rel = ((1.0 / 12.5) + chunk * ((ti.to(tl.float32) - 1.0) + 0.5)) * 5.0
                p0 = cursor
                p1 = start_t + t_rel
                p2 = hi.to(tl.float32) - (h_lat.to(tl.float32) - 1.0) * 0.5
                p3 = wi.to(tl.float32) - (w_lat.to(tl.float32) - 1.0) * 0.5
            cursor += 1.0
            start_t += (span + 1.0) * 5.0

    tl.store(dst + 0, p0)
    tl.store(dst + 1, p1)
    tl.store(dst + 2, p2)
    tl.store(dst + 3, p3)


def expand_magi2_ref_rope_coords(
    ref_items: torch.Tensor,
    ref_item_count: torch.Tensor,
    text_length: torch.Tensor,
    *,
    seconds: float = 0.0,
    seconds_tensor: torch.Tensor | None = None,
    max_ref_tokens: int,
) -> torch.Tensor:
    """Expand `ref_items [MAX_ITEMS, 6]` int32 -> exact `[max_ref_tokens, 4]` FP32 MAGI-2 RoPE positions."""
    max_items = int(ref_items.shape[0])
    out = torch.empty((max_ref_tokens, 4), dtype=torch.float32, device=ref_items.device)
    use_sec_ptr = seconds_tensor is not None
    sec_ptr = seconds_tensor.reshape(1).to(torch.float32) if use_sec_ptr else out
    with torch.cuda.device(ref_items.device):
        _expand_magi2_ref_rope_coords_kernel[(max_ref_tokens,)](
            ref_items.contiguous(),
            ref_item_count.reshape(1).to(torch.int32),
            text_length.reshape(1).to(torch.int32),
            sec_ptr,
            out,
            float(seconds),
            USE_SEC_PTR=use_sec_ptr,
            MAX_ITEMS=max_items,
            MAX_REF_TOKENS=int(max_ref_tokens),
            num_warps=2,
        )
    return out


@triton.jit
def _compute_magi2_local_rope_kernel(
    VidT,
    AudT,
    Bands,
    LatHPtr,
    LatWPtr,
    TLatPtr,
    RefCoords,
    RefActPtr,
    Out,
    LOCAL_START,
    LOCAL_ROWS,
    T_LAT,
    V_MAX,
    REF_MAX,
    AUDIO_LEN,
    MAX_TEXT,
    HAS_REF: tl.constexpr,
    PACKED_REF: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """Compute exact 96-dim 4-axis MAGI-2 Fourier RoPE `[LOCAL_ROWS, 96]` dynamically from device `(lat_h, lat_w)` + refs."""
    r_local = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    r_mask = r_local < LOCAL_ROWS
    r = (LOCAL_START + r_local).to(tl.int64)

    lat_h = tl.load(LatHPtr).to(tl.int64)
    lat_w = tl.load(LatWPtr).to(tl.int64)
    t_lat = tl.load(TLatPtr).to(tl.int64) if PACKED_REF else T_LAT
    hw = lat_h * lat_w
    v_active = t_lat * hw
    ref_end = V_MAX if PACKED_REF else (V_MAX + REF_MAX)
    ref_act = tl.load(RefActPtr).to(tl.int64) if HAS_REF else 0

    is_vid = r < v_active
    if PACKED_REF:
        is_ref = (r >= v_active) & (r < v_active + ref_act) if HAS_REF else (r < 0)
    else:
        is_ref = (r >= V_MAX) & (r < V_MAX + ref_act) if HAS_REF else (r < 0)
    is_aud = (r >= ref_end) & (r < ref_end + AUDIO_LEN)
    is_txt = (r >= ref_end + AUDIO_LEN) & (r < ref_end + AUDIO_LEN + MAX_TEXT)

    # Video coordinates (ti, hi, wi)
    r_vid = tl.where(is_vid, r, 0)
    ti = r_vid // hw
    rem = r_vid % hw
    hi = rem // lat_w
    wi = rem % lat_w

    t_vid_val = tl.load(VidT + ti, mask=r_mask & is_vid, other=0.0).to(tl.float32)
    h_vid_val = hi.to(tl.float32) - (lat_h.to(tl.float32) - 1.0) * 0.5
    w_vid_val = wi.to(tl.float32) - (lat_w.to(tl.float32) - 1.0) * 0.5

    # Audio coordinates
    ai = tl.where(is_aud, r - ref_end, 0)
    t_aud_val = tl.load(AudT + ai, mask=r_mask & is_aud, other=0.0).to(tl.float32)

    # 4-axis positions: [text_pos, time, height, width]
    p0 = tl.where(is_aud, 1.0, tl.where(is_txt, 2.0 + (r - (ref_end + AUDIO_LEN)).to(tl.float32), 0.0))
    p1 = tl.where(is_vid, t_vid_val, tl.where(is_aud, t_aud_val, 0.0))
    p2 = tl.where(is_vid, h_vid_val, 0.0)
    p3 = tl.where(is_vid, w_vid_val, 0.0)

    if HAS_REF:
        ref_base = v_active if PACKED_REF else V_MAX
        ri = tl.where(is_ref, r - ref_base, 0)
        rc_base = RefCoords + ri * 4
        rm = r_mask & is_ref
        rp0 = tl.load(rc_base + 0, mask=rm, other=0.0).to(tl.float32)
        rp1 = tl.load(rc_base + 1, mask=rm, other=0.0).to(tl.float32)
        rp2 = tl.load(rc_base + 2, mask=rm, other=0.0).to(tl.float32)
        rp3 = tl.load(rc_base + 3, mask=rm, other=0.0).to(tl.float32)
        p0 = tl.where(is_ref, rp0, p0)
        p1 = tl.where(is_ref, rp1, p1)
        p2 = tl.where(is_ref, rp2, p2)
        p3 = tl.where(is_ref, rp3, p3)

    b_idx = tl.arange(0, 16)
    b_mask = b_idx < 12
    bands = tl.load(Bands + b_idx, mask=b_mask, other=0.0).to(tl.float32)  # [16]

    out_base = Out + r_local[:, None].to(tl.int64) * 96
    store_mask = r_mask[:, None] & b_mask[None, :]

    a0 = p0[:, None] * bands[None, :]
    a1 = p1[:, None] * bands[None, :]
    a2 = p2[:, None] * bands[None, :]
    a3 = p3[:, None] * bands[None, :]

    tl.store(out_base + 0 + b_idx[None, :], tl.sin(a0), mask=store_mask)
    tl.store(out_base + 12 + b_idx[None, :], tl.sin(a1), mask=store_mask)
    tl.store(out_base + 24 + b_idx[None, :], tl.sin(a2), mask=store_mask)
    tl.store(out_base + 36 + b_idx[None, :], tl.sin(a3), mask=store_mask)
    tl.store(out_base + 48 + b_idx[None, :], tl.cos(a0), mask=store_mask)
    tl.store(out_base + 60 + b_idx[None, :], tl.cos(a1), mask=store_mask)
    tl.store(out_base + 72 + b_idx[None, :], tl.cos(a2), mask=store_mask)
    tl.store(out_base + 84 + b_idx[None, :], tl.cos(a3), mask=store_mask)


def compute_magi2_local_rope(
    vid_t: torch.Tensor,
    aud_t: torch.Tensor,
    bands: torch.Tensor,
    lat_h: torch.Tensor,
    lat_w: torch.Tensor,
    *,
    local_start: int,
    local_rows: int,
    video_latents: int,
    v_max: int,
    audio_len: int,
    max_text_len: int,
    ref_max: int = 0,
    ref_coords: torch.Tensor | None = None,
    ref_active: torch.Tensor | None = None,
    packed_ref: bool = False,
    t_lat_tensor: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute `[local_rows, 96]` FP32 Fourier RoPE on GPU for dynamic `(lat_h, lat_w)` + refs (zero host sync)."""
    out = torch.empty((local_rows, 96), dtype=torch.float32, device=vid_t.device)
    has_ref = ref_max > 0 and ref_coords is not None and ref_active is not None
    rc_arg = ref_coords.contiguous() if has_ref else vid_t
    ra_arg = ref_active.reshape(1).to(torch.int64) if has_ref else lat_h
    t_lat_arg = t_lat_tensor.reshape(1).to(torch.int64) if (packed_ref and t_lat_tensor is not None) else lat_h
    with torch.cuda.device(vid_t.device):
        _compute_magi2_local_rope_kernel[(triton.cdiv(local_rows, 64),)](
            vid_t,
            aud_t,
            bands,
            lat_h,
            lat_w,
            t_lat_arg,
            rc_arg,
            ra_arg,
            out,
            LOCAL_START=local_start,
            LOCAL_ROWS=local_rows,
            T_LAT=video_latents,
            V_MAX=v_max,
            REF_MAX=ref_max,
            AUDIO_LEN=audio_len,
            MAX_TEXT=max_text_len,
            HAS_REF=has_ref,
            PACKED_REF=packed_ref,
            BLOCK_R=64,
            num_warps=4,
        )
    return out


@triton.jit
def _merge_tail_and_sinks_kernel(
    Q_chunk,
    O_prefix,
    Lse_prefix,
    K_tail,
    V_tail,
    TailValid,
    Sinks,
    Out,
    C,
    TAIL_LEN,
    stride_q_s,
    stride_q_h,
    stride_op_h,
    stride_op_s,
    stride_lse_h,
    stride_kt_g,
    stride_kt_k,
    stride_vt_g,
    stride_vt_k,
    stride_out_s,
    stride_out_h,
    SCALE: tl.constexpr,
    PER_KV: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    """Fused online-softmax merge of FlashAttention prefix + masked tail keys + zero-value sinks.

    Each CTA owns one `(q_block, head)` tile, loads `q` into registers once, tiles over all
    `TAIL_LEN` tail keys (tail video + audio + text) in SRAM with zero HBM score allocation,
    folds in the per-head sink, and writes directly to `Out` (safe when `Out == Q_chunk` in-place).
    """
    pid_m = tl.program_id(0)
    h = tl.program_id(1)
    kv_h = h // PER_KV

    rm = pid_m * BM + tl.arange(0, BM)
    m_mask = rm < C
    rd = tl.arange(0, D)

    # Load Q [BM, D] BF16, prefix output [BM, D] FP32, and prefix LSE [BM] FP32.
    q_ptrs = Q_chunk + rm[:, None].to(tl.int64) * stride_q_s + h.to(tl.int64) * stride_q_h + rd[None, :]
    q = tl.load(q_ptrs, mask=m_mask[:, None], other=0.0).to(tl.bfloat16)

    op_ptrs = O_prefix + h.to(tl.int64) * stride_op_h + rm[:, None].to(tl.int64) * stride_op_s + rd[None, :]
    o_acc = tl.load(op_ptrs, mask=m_mask[:, None], other=0.0).to(tl.float32)

    lse_ptrs = Lse_prefix + h.to(tl.int64) * stride_lse_h + rm.to(tl.int64)
    m_acc = tl.load(lse_ptrs, mask=m_mask, other=0.0).to(tl.float32)
    d_acc = tl.full((BM,), 1.0, dtype=tl.float32)

    kt_base = K_tail + kv_h.to(tl.int64) * stride_kt_g
    vt_base = V_tail + kv_h.to(tl.int64) * stride_vt_g

    for k0 in range(0, TAIL_LEN, BN):
        rk = k0 + tl.arange(0, BN)
        k_in = rk < TAIL_LEN
        k_valid = tl.load(TailValid + rk, mask=k_in, other=0) != 0
        k_ok = k_in & k_valid

        k_blk = tl.load(kt_base + rk[:, None].to(tl.int64) * stride_kt_k + rd[None, :], mask=k_in[:, None], other=0.0).to(tl.bfloat16)
        s = tl.dot(q, tl.trans(k_blk)) * SCALE
        s = tl.where(k_ok[None, :], s, float("-inf"))

        m_blk = tl.max(s, axis=1)
        m_new = tl.maximum(m_acc, m_blk)
        alpha = tl.exp(m_acc - m_new)
        p = tl.exp(s - m_new[:, None])

        v_blk = tl.load(vt_base + rk[:, None].to(tl.int64) * stride_vt_k + rd[None, :], mask=k_in[:, None], other=0.0).to(tl.bfloat16)
        o_acc = o_acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v_blk)
        d_acc = d_acc * alpha + tl.sum(p, axis=1)
        m_acc = m_new

    sv = tl.load(Sinks + h).to(tl.float32)
    m_final = tl.maximum(m_acc, sv)
    alpha_f = tl.exp(m_acc - m_final)
    w_sink = tl.exp(sv - m_final)
    out_val = (o_acc * alpha_f[:, None]) / (d_acc * alpha_f + w_sink)[:, None]

    out_ptrs = Out + rm[:, None].to(tl.int64) * stride_out_s + h.to(tl.int64) * stride_out_h + rd[None, :]
    tl.store(out_ptrs, out_val.to(tl.bfloat16), mask=m_mask[:, None])


@triton.jit
def _rms_norm_2d_kernel(
    X,
    W,
    Out,
    stride_x,
    stride_o,
    T,
    C: tl.constexpr,
    EPS: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Fused single-kernel row-wise RMSNorm `[T, C]` -> `[T, C]` (zero FP32 HBM scratch)."""
    row = tl.program_id(0).to(tl.int64)
    if row >= T:
        return
    x_row = X + row * stride_x
    o_row = Out + row * stride_o

    sum_sq = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for c0 in range(0, C, BLOCK_C):
        rc = c0 + tl.arange(0, BLOCK_C)
        m = rc < C
        v = tl.load(x_row + rc, mask=m, other=0.0).to(tl.float32)
        sum_sq += v * v
    inv_rms = tl.rsqrt(tl.sum(sum_sq, axis=0) / C + EPS)

    for c0 in range(0, C, BLOCK_C):
        rc = c0 + tl.arange(0, BLOCK_C)
        m = rc < C
        v = tl.load(x_row + rc, mask=m, other=0.0).to(tl.float32) * inv_rms
        if HAS_WEIGHT:
            w = tl.load(W + rc, mask=m, other=1.0).to(tl.float32)
            v = v * w
        tl.store(o_row + rc, v.to(Out.dtype.element_ty), mask=m)


def rms_norm_2d_triton(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
    out_dtype: torch.dtype,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-launch fused 2D RMSNorm `[T, C]` -> `[T, C]` (zero FP32 intermediate HBM)."""
    t, c = x.shape
    if out is None:
        out = torch.empty((t, c), dtype=out_dtype, device=x.device)
    has_w = weight is not None
    w_arg = weight.contiguous() if has_w else x
    block_c = 1024 if c >= 1024 else triton.next_power_of_2(c)
    num_warps = 8 if block_c >= 1024 else 4
    with torch.cuda.device(x.device):
        _rms_norm_2d_kernel[(t,)](
            x,
            w_arg,
            out,
            x.stride(0),
            out.stride(0),
            t,
            C=c,
            EPS=float(eps),
            HAS_WEIGHT=has_w,
            BLOCK_C=block_c,
            num_warps=num_warps,
        )
    return out


@triton.jit
def _qk_norm_rope_into_kernel(
    Src,
    Weight,
    Rope,
    Dst,
    stride_src_r,
    stride_src_h,
    stride_dst_r,
    stride_dst_h,
    stride_rope_r,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    HALF_ROPE: tl.constexpr,
    EPS: tl.constexpr,
):
    """Fused per-head RMSNorm + 4-axis Fourier RoPE on first `2*HALF_ROPE` dims, writing BF16 into `Dst`."""
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    if row >= T:
        return
    rd = tl.arange(0, D)
    src_ptr = Src + row * stride_src_r + head * stride_src_h
    x = tl.load(src_ptr + rd).to(tl.float32)
    w = tl.load(Weight + rd).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / D + EPS)
    xn = x * inv_rms * w

    # Rotate [0 : HALF_ROPE] and [HALF_ROPE : 2*HALF_ROPE]; leave [2*HALF_ROPE : D] untouched.
    # For D=128, HALF_ROPE=48: load paired indices via two half-vectors (64 wide, masked to 48).
    rh = tl.arange(0, 64)
    hm = rh < HALF_ROPE
    rope_base = Rope + row * stride_rope_r
    sin_v = tl.load(rope_base + rh, mask=hm, other=0.0).to(tl.float32)
    cos_v = tl.load(rope_base + HALF_ROPE + rh, mask=hm, other=1.0).to(tl.float32)

    x1 = tl.load(src_ptr + rh, mask=hm, other=0.0).to(tl.float32) * inv_rms * tl.load(Weight + rh, mask=hm, other=1.0).to(tl.float32)
    x2 = tl.load(src_ptr + HALF_ROPE + rh, mask=hm, other=0.0).to(tl.float32) * inv_rms * tl.load(Weight + HALF_ROPE + rh, mask=hm, other=1.0).to(tl.float32)

    dst_ptr = Dst + row * stride_dst_r + head * stride_dst_h
    # Disjoint stores across [0:HALF_ROPE), [HALF_ROPE:2*HALF_ROPE), and [2*HALF_ROPE:D) — zero intra-CTA overlap!
    tl.store(dst_ptr + rd, xn.to(tl.bfloat16), mask=rd >= 2 * HALF_ROPE)
    tl.store(dst_ptr + rh, (x1 * cos_v - x2 * sin_v).to(tl.bfloat16), mask=hm)
    tl.store(dst_ptr + HALF_ROPE + rh, (x2 * cos_v + x1 * sin_v).to(tl.bfloat16), mask=hm)


def qk_norm_rope_into(
    src: torch.Tensor,
    weight: torch.Tensor,
    rope: torch.Tensor,
    dst: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> None:
    """Fused Q/K head-RMSNorm + Fourier RoPE writing directly into `dst [T, H, D]` BF16."""
    t, h, d = src.shape
    half_rope = rope.shape[-1] // 2
    with torch.cuda.device(src.device):
        _qk_norm_rope_into_kernel[(t, h)](
            src,
            weight,
            rope,
            dst,
            src.stride(0),
            src.stride(1),
            dst.stride(0),
            dst.stride(1),
            rope.stride(0),
            t,
            H=h,
            D=d,
            HALF_ROPE=half_rope,
            EPS=float(eps),
            num_warps=4,
        )


@triton.jit
def _quant_q_fp8_local_a2a_kernel(
    Q,
    Q8,
    QScale,
    S,
    stride_qs,
    stride_qh,
    stride_q8s,
    stride_q8h,
    H: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr,
):
    """Per-(BM-block, head) FP8 E4M3 quantize local Q `[S, H, D]` -> `[S, H, D]` FP8 + `[S//BM, H]` FP32."""
    nb = tl.program_id(0)
    h = tl.program_id(1)
    rs = nb * BM + tl.arange(0, BM)
    mask = rs < S
    rd = tl.arange(0, D)
    ptrs = Q + rs[:, None].to(tl.int64) * stride_qs + h.to(tl.int64) * stride_qh + rd[None, :]
    q = tl.load(ptrs, mask=mask[:, None], other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(q))
    sc = tl.maximum(amax / 448.0, 1e-12)
    q8 = tl.clamp(q / sc, -448.0, 448.0).to(tl.float8e4nv)
    out_ptrs = Q8 + rs[:, None].to(tl.int64) * stride_q8s + h.to(tl.int64) * stride_q8h + rd[None, :]
    tl.store(out_ptrs, q8, mask=mask[:, None])
    tl.store(QScale + nb.to(tl.int64) * H + h, sc)


def quant_q_fp8_local_for_a2a(
    q: torch.Tensor,
    *,
    out_q8: torch.Tensor | None = None,
    bm: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize local `[S, H, D]` BF16 Q into `[S, H, D]` FP8 + `[S // bm, H]` FP32 scales prior to `seq_to_head`."""
    s, h, d = q.shape
    assert s % bm == 0, f"local_rows ({s}) must be divisible by BM ({bm}) for pre-DMA FP8 Q quantization"
    num_blks = s // bm
    q8 = out_q8 if out_q8 is not None else torch.empty((s, h, d), dtype=torch.float8_e4m3fn, device=q.device)
    q_scale = torch.empty((num_blks, h), dtype=torch.float32, device=q.device)
    with torch.cuda.device(q.device):
        _quant_q_fp8_local_a2a_kernel[(num_blks, h)](
            q,
            q8,
            q_scale,
            s,
            q.stride(0),
            q.stride(1),
            q8.stride(0),
            q8.stride(1),
            H=h,
            D=d,
            BM=bm,
            num_warps=4,
        )
    return q8, q_scale


@triton.jit
def _quant_k_smooth_fp8_local_a2a_kernel(
    K,
    KMean,
    K8,
    KScale,
    S,
    stride_ks,
    stride_kg,
    stride_k8s,
    stride_k8g,
    G: tl.constexpr,
    D: tl.constexpr,
    BN: tl.constexpr,
):
    """Per-(BN-block, kv_head) K-smoothed FP8 quantize local `(K - KMean)` `[S, G, D]` -> `[S, G, D]` FP8 + `[S//BN, G]` FP32."""
    nb = tl.program_id(0)
    g = tl.program_id(1)
    rn = nb * BN + tl.arange(0, BN)
    mask = rn < S
    rd = tl.arange(0, D)
    ptrs = K + rn[:, None].to(tl.int64) * stride_ks + g.to(tl.int64) * stride_kg + rd[None, :]
    k = tl.load(ptrs, mask=mask[:, None], other=0.0).to(tl.float32)
    km = tl.load(KMean + g.to(tl.int64) * D + rd).to(tl.float32)
    k = tl.where(mask[:, None], k - km[None, :], 0.0)
    amax = tl.max(tl.abs(k))
    sc = tl.maximum(amax / 448.0, 1e-12)
    k8 = tl.clamp(k / sc, -448.0, 448.0).to(tl.float8e4nv)
    out_ptrs = K8 + rn[:, None].to(tl.int64) * stride_k8s + g.to(tl.int64) * stride_k8g + rd[None, :]
    tl.store(out_ptrs, k8, mask=mask[:, None])
    tl.store(KScale + nb.to(tl.int64) * G + g, sc)


def quant_k_smooth_fp8_local_for_a2a(
    k: torch.Tensor,
    k_mean: torch.Tensor,
    *,
    bn: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """K-smooth & quantize local `[S, G, D]` BF16 K into `[S, G, D]` FP8 + `[S // bn, G]` FP32 scales prior to `seq_to_head`."""
    s, g, d = k.shape
    assert s % bn == 0, f"local_rows ({s}) must be divisible by BN ({bn}) for pre-DMA FP8 K quantization"
    num_blks = s // bn
    k8 = torch.empty((s, g, d), dtype=torch.float8_e4m3fn, device=k.device)
    k_scale = torch.empty((num_blks, g), dtype=torch.float32, device=k.device)
    with torch.cuda.device(k.device):
        _quant_k_smooth_fp8_local_a2a_kernel[(num_blks, g)](
            k,
            k_mean.contiguous(),
            k8,
            k_scale,
            s,
            k.stride(0),
            k.stride(1),
            k8.stride(0),
            k8.stride(1),
            G=g,
            D=d,
            BN=bn,
            num_warps=4,
        )
    return k8, k_scale


@triton.jit
def _v_per_channel_scale_part_kernel(
    V,
    PartMax,
    LIMIT,
    stride_vs,
    stride_vg,
    D: tl.constexpr,
    CHUNK_S: tl.constexpr,
):
    """Single-pass partial per-channel absmax reduction over `V[:LIMIT]` (zero temporary copy)."""
    chunk = tl.program_id(0)
    g = tl.program_id(1)
    rd = tl.arange(0, D)
    s0 = chunk * CHUNK_S
    v_base = V + g.to(tl.int64) * stride_vg
    acc = tl.zeros((D,), dtype=tl.float32)
    for step in range(0, CHUNK_S, 64):
        rs = s0 + step + tl.arange(0, 64)
        m = rs < LIMIT
        v = tl.load(v_base + rs[:, None].to(tl.int64) * stride_vs + rd[None, :], mask=m[:, None], other=0.0).to(
            tl.float32
        )
        acc = tl.maximum(acc, tl.max(tl.abs(v), axis=0))
    num_chunks = (LIMIT + CHUNK_S - 1) // CHUNK_S
    tl.store(PartMax + (g.to(tl.int64) * num_chunks + chunk) * D + rd, acc)


def compute_v_per_channel_scale(v: torch.Tensor, active_limit: int, *, head_first: bool = False) -> torch.Tensor:
    """Zero-copy per-channel FP8 V scale `[G, D]` FP32 over `v[:active_limit]` (supports strided head-first `[G, S, D]`)."""
    if head_first:
        groups, rows, dim = v.shape
        stride_vg, stride_vs = v.stride(0), v.stride(1)
    else:
        rows, groups, dim = v.shape
        stride_vs, stride_vg = v.stride(0), v.stride(1)
    limit = max(1, min(int(rows), int(active_limit)))
    chunk_s = 2048
    num_chunks = triton.cdiv(limit, chunk_s)
    part_max = torch.empty((groups, num_chunks, dim), dtype=torch.float32, device=v.device)
    with torch.cuda.device(v.device):
        _v_per_channel_scale_part_kernel[(num_chunks, groups)](
            v,
            part_max,
            limit,
            stride_vs,
            stride_vg,
            D=dim,
            CHUNK_S=chunk_s,
            num_warps=4,
        )
    return (part_max.amax(dim=1) / 448.0).clamp_(min=1e-12).contiguous()


@triton.jit
def _quant_block_q_fp8_with_shift_kernel(
    Q,
    KMean,
    Q8,
    QScale,
    QShift,
    S,
    stride_qs,
    stride_qh,
    SM_SCALE: tl.constexpr,
    PER_KV: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr,
):
    """Per-(BM-block, head) FP8 E4M3 quantize Q [S, H, D] -> Q8 [H, S_pad, D] and compute `q · k_mean * sm_scale`."""
    nb = tl.program_id(0)
    h = tl.program_id(1)
    kv_h = h // PER_KV
    rs = nb * BM + tl.arange(0, BM)
    mask = rs < S
    rd = tl.arange(0, D)
    ptrs = Q + rs[:, None].to(tl.int64) * stride_qs + h.to(tl.int64) * stride_qh + rd[None, :]
    q = tl.load(ptrs, mask=mask[:, None], other=0.0).to(tl.float32)

    # Exact sink-shift term for K-smoothing: shift[m] = (q[m] · k_mean[kv_h]) * sm_scale
    km = tl.load(KMean + kv_h.to(tl.int64) * D + rd).to(tl.float32)
    q_shift = tl.sum(q * km[None, :], axis=1) * SM_SCALE
    num_blks = (S + BM - 1) // BM
    s_pad = num_blks * BM
    tl.store(QShift + h.to(tl.int64) * s_pad + rs, q_shift, mask=mask)

    amax = tl.max(tl.abs(q))
    sc = tl.maximum(amax / 448.0, 1e-12)
    q8 = tl.clamp(q / sc, -448.0, 448.0).to(tl.float8e4nv)
    out_ptrs = Q8 + (h.to(tl.int64) * s_pad + rs[:, None].to(tl.int64)) * D + rd[None, :]
    tl.store(out_ptrs, q8, mask=mask[:, None])
    tl.store(QScale + h.to(tl.int64) * num_blks + nb, sc)


@triton.jit
def _quant_block_k_smooth_fp8_kernel(
    K,
    KMean,
    K8,
    KScale,
    S,
    stride_ks,
    stride_kg,
    D: tl.constexpr,
    BN: tl.constexpr,
):
    """Per-(BN-block, kv_head) K-smoothed FP8 E4M3 quantize `(K - KMean)` -> K8 [G, S_pad, D]."""
    nb = tl.program_id(0)
    g = tl.program_id(1)
    rn = nb * BN + tl.arange(0, BN)
    mask = rn < S
    rd = tl.arange(0, D)
    ptrs = K + rn[:, None].to(tl.int64) * stride_ks + g.to(tl.int64) * stride_kg + rd[None, :]
    k = tl.load(ptrs, mask=mask[:, None], other=0.0).to(tl.float32)
    km = tl.load(KMean + g.to(tl.int64) * D + rd).to(tl.float32)
    k = tl.where(mask[:, None], k - km[None, :], 0.0)
    amax = tl.max(tl.abs(k))
    sc = tl.maximum(amax / 448.0, 1e-12)
    k8 = tl.clamp(k / sc, -448.0, 448.0).to(tl.float8e4nv)
    num_blks = (S + BN - 1) // BN
    s_pad = num_blks * BN
    out_ptrs = K8 + (g.to(tl.int64) * s_pad + rn[:, None].to(tl.int64)) * D + rd[None, :]
    tl.store(out_ptrs, k8, mask=mask[:, None])
    tl.store(KScale + g.to(tl.int64) * num_blks + nb, sc)


@triton.jit
def _quant_v_per_channel_fp8_t_kernel(
    V,
    V8_T,
    VScale,
    S,
    stride_vs,
    stride_vg,
    D: tl.constexpr,
    BN: tl.constexpr,
):
    """Per-channel FP8 E4M3 quantize V [S, G, D] -> V8_T [G, num_blks, D, BN] (K-contiguous for SM120 FP8 MMA)."""
    nb = tl.program_id(0)
    g = tl.program_id(1)
    rn = nb * BN + tl.arange(0, BN)
    mask = rn < S
    rd = tl.arange(0, D)
    v_ptrs = V + rn[:, None].to(tl.int64) * stride_vs + g.to(tl.int64) * stride_vg + rd[None, :]
    v = tl.load(v_ptrs, mask=mask[:, None], other=0.0).to(tl.float32)
    sc = tl.load(VScale + g.to(tl.int64) * D + rd)
    vq = tl.clamp(v / sc[None, :], -448.0, 448.0).to(tl.float8e4nv)
    vq_t = tl.trans(vq)
    num_blks = (S + BN - 1) // BN
    out_base = V8_T + ((g.to(tl.int64) * num_blks + nb) * D) * BN
    tl.store(out_base + rd[:, None].to(tl.int64) * BN + tl.arange(0, BN)[None, :], vq_t)


@triton.jit
def _sage_fp8_flash_attn_sinks_kernel(
    Q8,
    K8,
    V8_T,
    QScale,
    KScale,
    VScale,
    QShift,
    Sinks,
    Out,
    V_ACT_PTR,
    REF_ACT_PTR,
    TEXT_LEN_PTR,
    S_TOTAL,
    V_MAX,
    REF_END,
    VA_LEN,
    Q_SPAD,
    K_SPAD,
    NUM_Q_BLKS,
    NUM_K_BLKS,
    stride_os,
    stride_oh,
    SM_SCALE: tl.constexpr,
    PER_KV: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    """Fused SM120 SageFP8 FlashAttention with K-smoothing, learned sinks, and dynamic video/ref/text masking."""
    pid_m = tl.program_id(0)
    h = tl.program_id(1)
    kv_h = h // PER_KV

    rm = pid_m * BM + tl.arange(0, BM)
    m_mask = rm < S_TOTAL
    rd = tl.arange(0, D)
    rbn = tl.arange(0, BN)

    v_act = tl.load(V_ACT_PTR).to(tl.int32)
    ref_act = tl.load(REF_ACT_PTR).to(tl.int32)
    text_len = tl.load(TEXT_LEN_PTR).to(tl.int32)
    ref_valid_end = V_MAX + ref_act
    valid_end = VA_LEN + text_len

    # Fast early-out for completely inactive query tiles (e.g. unused ref padding when ref_act == 0).
    tile_start = pid_m * BM
    tile_end = tile_start + BM
    tile_has_active = (
        (tile_start < v_act)
        | ((ref_act > 0) & (tile_end > V_MAX) & (tile_start < ref_valid_end))
        | ((tile_end > REF_END) & (tile_start < valid_end))
    )
    if not tile_has_active:
        o_ptrs = Out + rm[:, None].to(tl.int64) * stride_os + h.to(tl.int64) * stride_oh + rd[None, :]
        tl.store(o_ptrs, tl.zeros((BM, D), dtype=tl.bfloat16), mask=m_mask[:, None])
        return

    q_base = Q8 + (h.to(tl.int64) * Q_SPAD + pid_m * BM) * D
    q = tl.load(q_base + tl.arange(0, BM)[:, None].to(tl.int64) * D + rd[None, :])
    qs_scaled = tl.load(QScale + h.to(tl.int64) * NUM_Q_BLKS + pid_m) * (SM_SCALE * 1.4426950408889634)

    m_i = tl.full((BM,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BM,), dtype=tl.float32)
    acc = tl.zeros((BM, D), dtype=tl.float32)

    k_head = K8 + kv_h.to(tl.int64) * K_SPAD * D
    ks_head = KScale + kv_h.to(tl.int64) * NUM_K_BLKS
    v_head = V8_T + kv_h.to(tl.int64) * NUM_K_BLKS * D * BN

    # Loop 1: Fast unmasked inner loop for full video blocks [0 : n_full * BN).
    n_full = v_act // BN
    for nb in range(0, n_full):
        k_blk = tl.load(k_head + (nb * BN + rbn[:, None]).to(tl.int64) * D + rd[None, :])
        s_k = qs_scaled * tl.load(ks_head + nb)
        qk_raw = tl.dot(q, tl.trans(k_blk))
        m_ij = tl.maximum(m_i, tl.max(qk_raw, axis=1) * s_k)
        alpha = tl.math.exp2(m_i - m_ij)
        bias_m = 8.0 - m_ij
        p256 = tl.math.exp2(tl.fma(qk_raw, s_k, bias_m[:, None]))
        acc = acc * alpha[:, None]
        v_t = tl.load(v_head + nb.to(tl.int64) * (D * BN) + rd[:, None].to(tl.int64) * BN + rbn[None, :])
        acc = tl.dot(p256.to(tl.float8e4nv), tl.trans(v_t), acc)
        l_i = tl.fma(l_i, alpha, tl.sum(p256, axis=1))
        m_i = m_ij

    # Partial video tail block [n_full * BN : v_act).
    if n_full * BN < v_act:
        rn = n_full * BN + rbn
        ok = rn < v_act
        k_blk = tl.load(k_head + rn[:, None].to(tl.int64) * D + rd[None, :])
        s_k = qs_scaled * tl.load(ks_head + n_full)
        qk = tl.dot(q, tl.trans(k_blk)) * s_k
        qk = tl.where(ok[None, :], qk, float("-inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.math.exp2(m_i - m_ij)
        p256 = tl.math.exp2(qk + (8.0 - m_ij)[:, None])
        acc = acc * alpha[:, None]
        v_t = tl.load(v_head + n_full.to(tl.int64) * (D * BN) + rd[:, None].to(tl.int64) * BN + rbn[None, :])
        acc = tl.dot(p256.to(tl.float8e4nv), tl.trans(v_t), acc)
        l_i = tl.fma(l_i, alpha, tl.sum(p256, axis=1))
        m_i = m_ij

    # Loop 2: Active reference image/video latent tokens [V_MAX : V_MAX + ref_act) — skipped when ref_act == 0!
    if ref_act > 0:
        ref_start_blk = V_MAX // BN
        ref_end_blk = (ref_valid_end + BN - 1) // BN
        for nb in range(ref_start_blk, ref_end_blk):
            rn = nb * BN + rbn
            ok = (rn >= V_MAX) & (rn < ref_valid_end)
            k_blk = tl.load(k_head + rn[:, None].to(tl.int64) * D + rd[None, :])
            s_k = qs_scaled * tl.load(ks_head + nb)
            qk = tl.dot(q, tl.trans(k_blk)) * s_k
            qk = tl.where(ok[None, :], qk, float("-inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            alpha = tl.math.exp2(m_i - m_ij)
            p256 = tl.math.exp2(qk + (8.0 - m_ij)[:, None])
            acc = acc * alpha[:, None]
            v_t = tl.load(v_head + nb.to(tl.int64) * (D * BN) + rd[:, None].to(tl.int64) * BN + rbn[None, :])
            acc = tl.dot(p256.to(tl.float8e4nv), tl.trans(v_t), acc)
            l_i = tl.fma(l_i, alpha, tl.sum(p256, axis=1))
            m_i = m_ij

    # Loop 3: Audio + active text [REF_END : valid_end).
    at_start_blk = REF_END // BN
    at_end_blk = (valid_end + BN - 1) // BN
    for nb in range(at_start_blk, at_end_blk):
        rn = nb * BN + rbn
        ok = (rn >= REF_END) & (rn < valid_end)
        k_blk = tl.load(k_head + rn[:, None].to(tl.int64) * D + rd[None, :])
        s_k = qs_scaled * tl.load(ks_head + nb)
        qk = tl.dot(q, tl.trans(k_blk)) * s_k
        qk = tl.where(ok[None, :], qk, float("-inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.math.exp2(m_i - m_ij)
        p256 = tl.math.exp2(qk + (8.0 - m_ij)[:, None])
        acc = acc * alpha[:, None]
        v_t = tl.load(v_head + nb.to(tl.int64) * (D * BN) + rd[:, None].to(tl.int64) * BN + rbn[None, :])
        acc = tl.dot(p256.to(tl.float8e4nv), tl.trans(v_t), acc)
        l_i = tl.fma(l_i, alpha, tl.sum(p256, axis=1))
        m_i = m_ij

    # Rescale by per-channel VScale (factor of 256 cancels between acc and l_i + w_sink256)
    # and fold learned zero-value sink (shifted by q · k_mean * sm_scale).
    vs = tl.load(VScale + kv_h.to(tl.int64) * D + rd)
    q_shift = tl.load(QShift + h.to(tl.int64) * Q_SPAD + rm, mask=m_mask, other=0.0)
    sv = (tl.load(Sinks + h).to(tl.float32) - q_shift) * 1.4426950408889634
    m_f = tl.maximum(m_i, sv)
    alpha_f = tl.math.exp2(m_i - m_f)
    w_sink256 = tl.math.exp2(sv - m_f + 8.0)
    out = (acc * (alpha_f[:, None] * vs[None, :])) / (l_i * alpha_f + w_sink256)[:, None]

    q_ok = m_mask & (
        (rm < v_act)
        | ((rm >= V_MAX) & (rm < ref_valid_end))
        | ((rm >= REF_END) & (rm < valid_end))
    )
    out = tl.where(q_ok[:, None], out, 0.0)
    o_ptrs = Out + rm[:, None].to(tl.int64) * stride_os + h.to(tl.int64) * stride_oh + rd[None, :]
    tl.store(o_ptrs, out.to(tl.bfloat16), mask=m_mask[:, None])


@triton.jit
def _sage_fp8_prequant_sinks_kernel(
    Q8,
    K8,
    V8_T,
    QScale,
    KScale,
    VScale,
    KMean,
    Sinks,
    Out,
    V_ACT_PTR,
    REF_ACT_PTR,
    TEXT_LEN_PTR,
    STEP_TAU_PTR,
    HEAD_OFFSET,
    S_TOTAL,
    V_MAX,
    REF_END,
    VA_LEN,
    NUM_Q_BLKS,
    NUM_K_BLKS,
    stride_q8_h,
    stride_q8_s,
    stride_k8_g,
    stride_k8_s,
    stride_os,
    stride_oh,
    SM_SCALE: tl.constexpr,
    PER_KV: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    HAS_SPARK: tl.constexpr = False,
    OUT_FP8_PACKED: tl.constexpr = False,
):
    """Fused SM120 SageFP8 FlashAttention on pre-quantized FP8 Q/K with in-register `q · k_mean` sink shift."""
    if HAS_SPARK:
        if tl.load(STEP_TAU_PTR) > 0.0:
            return
    pid_m = tl.program_id(0)
    h_local = tl.program_id(1)
    h = HEAD_OFFSET + h_local
    kv_h = h // PER_KV

    rm = pid_m * BM + tl.arange(0, BM)
    m_mask = rm < S_TOTAL
    rd = tl.arange(0, D)
    rbn = tl.arange(0, BN)

    v_act = tl.load(V_ACT_PTR).to(tl.int32)
    ref_act = tl.load(REF_ACT_PTR).to(tl.int32)
    text_len = tl.load(TEXT_LEN_PTR).to(tl.int32)
    ref_valid_end = V_MAX + ref_act
    valid_end = VA_LEN + text_len

    # Fast early-out for completely inactive query tiles.
    tile_start = pid_m * BM
    tile_end = tile_start + BM
    tile_has_active = (
        (tile_start < v_act)
        | ((ref_act > 0) & (tile_end > V_MAX) & (tile_start < ref_valid_end))
        | ((tile_end > REF_END) & (tile_start < valid_end))
    )
    if not tile_has_active:
        if OUT_FP8_PACKED:
            o_row_base = Out + rm.to(tl.int64) * stride_os + h_local.to(tl.int64) * stride_oh
            tl.store(o_row_base[:, None] + rd[None, :], tl.zeros((BM, D), dtype=tl.uint8), mask=m_mask[:, None])
            tl.store((o_row_base + D).to(tl.pointer_type(tl.float32)), tl.zeros((BM,), dtype=tl.float32), mask=m_mask)
        else:
            o_ptrs = Out + rm[:, None].to(tl.int64) * stride_os + h_local.to(tl.int64) * stride_oh + rd[None, :]
            tl.store(o_ptrs, tl.zeros((BM, D), dtype=tl.bfloat16), mask=m_mask[:, None])
        return

    q_base = Q8 + h.to(tl.int64) * stride_q8_h
    q = tl.load(q_base + rm[:, None].to(tl.int64) * stride_q8_s + rd[None, :], mask=m_mask[:, None], other=0.0)
    qs_scaled = tl.load(QScale + h.to(tl.int64) * NUM_Q_BLKS + pid_m) * (SM_SCALE * 1.4426950408889634)

    m_i = tl.full((BM,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BM,), dtype=tl.float32)
    acc = tl.zeros((BM, D), dtype=tl.float32)

    k_head = K8 + kv_h.to(tl.int64) * stride_k8_g
    ks_head = KScale + kv_h.to(tl.int64) * NUM_K_BLKS
    v_head = V8_T + kv_h.to(tl.int64) * NUM_K_BLKS * D * BN

    # Loop 1: Fast unmasked inner loop for full video blocks [0 : n_full * BN).
    n_full = v_act // BN
    for nb in range(0, n_full):
        k_blk = tl.load(k_head + (nb * BN + rbn[:, None]).to(tl.int64) * stride_k8_s + rd[None, :])
        s_k = qs_scaled * tl.load(ks_head + nb)
        qk_raw = tl.dot(q, tl.trans(k_blk))
        m_ij = tl.maximum(m_i, tl.max(qk_raw, axis=1) * s_k)
        alpha = tl.math.exp2(m_i - m_ij)
        bias_m = 8.0 - m_ij
        p256 = tl.math.exp2(tl.fma(qk_raw, s_k, bias_m[:, None]))
        acc = acc * alpha[:, None]
        v_t = tl.load(v_head + nb.to(tl.int64) * (D * BN) + rd[:, None].to(tl.int64) * BN + rbn[None, :])
        acc = tl.dot(p256.to(tl.float8e4nv), tl.trans(v_t), acc)
        l_i = tl.fma(l_i, alpha, tl.sum(p256, axis=1))
        m_i = m_ij

    # Partial video tail block [n_full * BN : v_act).
    if n_full * BN < v_act:
        rn = n_full * BN + rbn
        ok = rn < v_act
        k_blk = tl.load(k_head + rn[:, None].to(tl.int64) * stride_k8_s + rd[None, :])
        s_k = qs_scaled * tl.load(ks_head + n_full)
        qk = tl.dot(q, tl.trans(k_blk)) * s_k
        qk = tl.where(ok[None, :], qk, float("-inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.math.exp2(m_i - m_ij)
        p256 = tl.math.exp2(qk + (8.0 - m_ij)[:, None])
        acc = acc * alpha[:, None]
        v_t = tl.load(v_head + n_full.to(tl.int64) * (D * BN) + rd[:, None].to(tl.int64) * BN + rbn[None, :])
        acc = tl.dot(p256.to(tl.float8e4nv), tl.trans(v_t), acc)
        l_i = tl.fma(l_i, alpha, tl.sum(p256, axis=1))
        m_i = m_ij

    # Loop 2: Active reference image/video latent tokens [V_MAX : V_MAX + ref_act).
    if ref_act > 0:
        ref_start_blk = V_MAX // BN
        ref_end_blk = (ref_valid_end + BN - 1) // BN
        for nb in range(ref_start_blk, ref_end_blk):
            rn = nb * BN + rbn
            ok = (rn >= V_MAX) & (rn < ref_valid_end)
            k_blk = tl.load(k_head + rn[:, None].to(tl.int64) * stride_k8_s + rd[None, :])
            s_k = qs_scaled * tl.load(ks_head + nb)
            qk = tl.dot(q, tl.trans(k_blk)) * s_k
            qk = tl.where(ok[None, :], qk, float("-inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            alpha = tl.math.exp2(m_i - m_ij)
            p256 = tl.math.exp2(qk + (8.0 - m_ij)[:, None])
            acc = acc * alpha[:, None]
            v_t = tl.load(v_head + nb.to(tl.int64) * (D * BN) + rd[:, None].to(tl.int64) * BN + rbn[None, :])
            acc = tl.dot(p256.to(tl.float8e4nv), tl.trans(v_t), acc)
            l_i = tl.fma(l_i, alpha, tl.sum(p256, axis=1))
            m_i = m_ij

    # Loop 3: Audio + active text [REF_END : valid_end).
    at_start_blk = REF_END // BN
    at_end_blk = (valid_end + BN - 1) // BN
    for nb in range(at_start_blk, at_end_blk):
        rn = nb * BN + rbn
        ok = (rn >= REF_END) & (rn < valid_end)
        k_blk = tl.load(k_head + rn[:, None].to(tl.int64) * stride_k8_s + rd[None, :])
        s_k = qs_scaled * tl.load(ks_head + nb)
        qk = tl.dot(q, tl.trans(k_blk)) * s_k
        qk = tl.where(ok[None, :], qk, float("-inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.math.exp2(m_i - m_ij)
        p256 = tl.math.exp2(qk + (8.0 - m_ij)[:, None])
        acc = acc * alpha[:, None]
        v_t = tl.load(v_head + nb.to(tl.int64) * (D * BN) + rd[:, None].to(tl.int64) * BN + rbn[None, :])
        acc = tl.dot(p256.to(tl.float8e4nv), tl.trans(v_t), acc)
        l_i = tl.fma(l_i, alpha, tl.sum(p256, axis=1))
        m_i = m_ij

    # Exact in-register sink shift for K-smoothing: `q_dequant · k_mean * sm_scale * log2(e)`.
    vs = tl.load(VScale + kv_h.to(tl.int64) * D + rd)
    km = tl.load(KMean + kv_h.to(tl.int64) * D + rd).to(tl.float32)
    q_shift_log2 = tl.sum(q.to(tl.float32) * km[None, :], axis=1) * qs_scaled
    sv = tl.load(Sinks + h).to(tl.float32) * 1.4426950408889634 - q_shift_log2
    m_f = tl.maximum(m_i, sv)
    alpha_f = tl.math.exp2(m_i - m_f)
    w_sink256 = tl.math.exp2(sv - m_f + 8.0)
    out = (acc * (alpha_f[:, None] * vs[None, :])) / (l_i * alpha_f + w_sink256)[:, None]

    q_ok = m_mask & (
        (rm < v_act)
        | ((rm >= V_MAX) & (rm < ref_valid_end))
        | ((rm >= REF_END) & (rm < valid_end))
    )
    out = tl.where(q_ok[:, None], out, 0.0)
    if OUT_FP8_PACKED:
        row_sc = tl.maximum(tl.max(tl.abs(out), axis=1) / 448.0, 1e-12)
        out_q8 = tl.clamp(out / row_sc[:, None], -448.0, 448.0).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
        o_row_base = Out + rm.to(tl.int64) * stride_os + h_local.to(tl.int64) * stride_oh
        tl.store(o_row_base[:, None] + rd[None, :], out_q8, mask=m_mask[:, None])
        tl.store((o_row_base + D).to(tl.pointer_type(tl.float32)), row_sc, mask=m_mask)
    else:
        o_ptrs = Out + rm[:, None].to(tl.int64) * stride_os + h_local.to(tl.int64) * stride_oh + rd[None, :]
        tl.store(o_ptrs, out.to(tl.bfloat16), mask=m_mask[:, None])


# ---------------------------------------------------------------------------
# SM120 FP8 Spark-Attn-Adaptive (Key Grouping + Anchor Summary + Adaptive Tau)
# ---------------------------------------------------------------------------


@triton.jit
def _spark_sample_qk_kernel(
    Q8,
    K8,
    QScale,
    KScale,
    KMean,
    QSamp,
    KSamp,
    V_ACT_PTR,
    STEP_TAU_PTR,
    NUM_Q_BLKS,
    NUM_K_BLKS,
    stride_q8_h,
    stride_q8_s,
    stride_k8_g,
    stride_k8_s,
    PER_KV: tl.constexpr,
    D: tl.constexpr,
    N_QSAMP: tl.constexpr,
    N_KSAMP: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    """Golden-ratio strided sample of active Q (pooled across GQA heads) and K (with KMean restored)."""
    if tl.load(STEP_TAU_PTR) <= 0.0:
        return
    pid = tl.program_id(0)
    g = tl.program_id(1)
    v_act = tl.load(V_ACT_PTR).to(tl.int32)
    if v_act <= 0:
        return

    rd = tl.arange(0, D)
    km = tl.load(KMean + g.to(tl.int64) * D + rd).to(tl.float32)

    rs = pid * BLOCK_S + tl.arange(0, BLOCK_S)
    q_mask = rs < N_QSAMP
    if pid * BLOCK_S < N_QSAMP:
        step_q = tl.maximum(1, v_act // N_QSAMP)
        cnt_q = tl.maximum(1, v_act // step_q)
        idx_q = rs % cnt_q
        h_off = idx_q.to(tl.uint32) * 2654435769
        off_q = ((h_off.to(tl.uint64) * step_q.to(tl.uint64)) >> 32).to(tl.int32)
        row_q = tl.minimum(idx_q * step_q + off_q, v_act - 1)
        qh = g * PER_KV + (rs % PER_KV)
        q_ptrs = Q8 + qh[:, None].to(tl.int64) * stride_q8_h + row_q[:, None].to(tl.int64) * stride_q8_s + rd[None, :]
        q_val = tl.load(q_ptrs, mask=q_mask[:, None], other=0.0).to(tl.float32)
        qs = tl.load(QScale + qh.to(tl.int64) * NUM_Q_BLKS + (row_q >> 7), mask=q_mask, other=0.0)
        tl.store(
            QSamp + (g.to(tl.int64) * N_QSAMP + rs[:, None].to(tl.int64)) * D + rd[None, :],
            q_val * qs[:, None],
            mask=q_mask[:, None],
        )

    if pid * BLOCK_S < N_KSAMP:
        k_mask = rs < N_KSAMP
        step_k = tl.maximum(1, v_act // N_KSAMP)
        cnt_k = tl.maximum(1, v_act // step_k)
        idx_k = rs % cnt_k
        h_off_k = idx_k.to(tl.uint32) * 2654435769
        off_k = ((h_off_k.to(tl.uint64) * step_k.to(tl.uint64)) >> 32).to(tl.int32)
        row_k = tl.minimum(idx_k * step_k + off_k, v_act - 1)
        k_ptrs = K8 + g.to(tl.int64) * stride_k8_g + row_k[:, None].to(tl.int64) * stride_k8_s + rd[None, :]
        k_val = tl.load(k_ptrs, mask=k_mask[:, None], other=0.0).to(tl.float32)
        ks = tl.load(KScale + g.to(tl.int64) * NUM_K_BLKS + (row_k >> 7), mask=k_mask, other=0.0)
        tl.store(
            KSamp + (g.to(tl.int64) * N_KSAMP + rs[:, None].to(tl.int64)) * D + rd[None, :],
            k_val * ks[:, None] + km[None, :],
            mask=k_mask[:, None],
        )


@triton.jit
def _spark_moments_kernel(
    QSamp,
    KSamp,
    MMat,
    SMat,
    STEP_TAU_PTR,
    D: tl.constexpr,
    N_QSAMP: tl.constexpr,
    N_KSAMP: tl.constexpr,
    BT: tl.constexpr,
):
    """Compute `M = Cov(QSamp) + 1e-6 I` and `S = E[KSamp^T KSamp] + 1e-6 I` (`[G, D, D]` FP32) in 32x32 tiles."""
    if tl.load(STEP_TAU_PTR) <= 0.0:
        return
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    g = tl.program_id(2)
    rr = pid_r * BT + tl.arange(0, BT)
    rc = pid_c * BT + tl.arange(0, BT)

    q_base = QSamp + g.to(tl.int64) * N_QSAMP * D
    q_sum_r = tl.zeros((BT,), dtype=tl.float32)
    q_sum_c = tl.zeros((BT,), dtype=tl.float32)
    m_acc = tl.zeros((BT, BT), dtype=tl.float32)
    for s0 in range(0, N_QSAMP, 64):
        rs = s0 + tl.arange(0, 64)
        qr = tl.load(q_base + rs[:, None].to(tl.int64) * D + rr[None, :])
        qc = tl.load(q_base + rs[:, None].to(tl.int64) * D + rc[None, :])
        q_sum_r += tl.sum(qr, axis=0)
        q_sum_c += tl.sum(qc, axis=0)
        m_acc = tl.dot(tl.trans(qr), qc, m_acc, input_precision="tf32")
    eye = (rr[:, None] == rc[None, :]).to(tl.float32)
    m_val = m_acc / N_QSAMP - (q_sum_r / N_QSAMP)[:, None] * (q_sum_c / N_QSAMP)[None, :] + 1e-6 * eye
    tl.store(MMat + (g.to(tl.int64) * D + rr[:, None].to(tl.int64)) * D + rc[None, :], m_val)

    k_base = KSamp + g.to(tl.int64) * N_KSAMP * D
    s_acc = tl.zeros((BT, BT), dtype=tl.float32)
    for s0 in range(0, N_KSAMP, 64):
        rs = s0 + tl.arange(0, 64)
        kr = tl.load(k_base + rs[:, None].to(tl.int64) * D + rr[None, :])
        kc = tl.load(k_base + rs[:, None].to(tl.int64) * D + rc[None, :])
        s_acc = tl.dot(tl.trans(kr), kc, s_acc, input_precision="tf32")
    s_val = s_acc / N_KSAMP + 1e-6 * eye
    tl.store(SMat + (g.to(tl.int64) * D + rr[:, None].to(tl.int64)) * D + rc[None, :], s_val)


@triton.jit
def _spark_basis_16_kernel(
    MMat,
    SMat,
    WOut,
    STEP_TAU_PTR,
    D: tl.constexpr,
    R: tl.constexpr,
):
    """Compute Spark-Attn 16-dim `M S` subspace basis `W [G, D, 16]` FP32 (2 steps of subspace iteration)."""
    if tl.load(STEP_TAU_PTR) <= 0.0:
        return
    g = tl.program_id(0)
    rd = tl.arange(0, D)
    rr = tl.arange(0, R)
    m_base = MMat + g.to(tl.int64) * D * D
    s_base = SMat + g.to(tl.int64) * D * D

    diag_m = tl.load(m_base + rd.to(tl.int64) * (D + 1))
    diag_s = tl.load(s_base + rd.to(tl.int64) * (D + 1))
    score = diag_m * diag_s
    gt = (score[None, :] > score[:, None]) | ((score[None, :] == score[:, None]) & (rd[None, :] < rd[:, None]))
    ranks = tl.sum(gt.to(tl.int32), axis=1)
    z = (ranks[:, None] == rr[None, :]).to(tl.float32)

    top_idx = tl.sum(tl.where(ranks[:, None] == rr[None, :], rd[:, None], 0), axis=0)
    w = tl.load(m_base + rd[:, None].to(tl.int64) * D + top_idx[None, :].to(tl.int64))

    for it in tl.static_range(3):
        for j in tl.static_range(R):
            col_mask = (rr == j).to(tl.float32)[None, :]
            zj = tl.sum(z * col_mask, axis=1)
            wj = tl.sum(w * col_mask, axis=1)
            norm2 = tl.sum(zj * wj, axis=0)
            inv = tl.where(norm2 > 1e-12, tl.rsqrt(tl.maximum(norm2, 1e-12)), 0.0)
            zj = zj * inv
            wj = wj * inv
            z = tl.where(rr[None, :] == j, zj[:, None], z)
            w = tl.where(rr[None, :] == j, wj[:, None], w)
            if j + 1 < R:
                proj = tl.sum(wj[:, None] * z, axis=0) * (rr > j).to(tl.float32)
                z = z - zj[:, None] * proj[None, :]
                w = w - wj[:, None] * proj[None, :]
        if it < 2:
            tl.store(WOut + (g.to(tl.int64) * D + rd[:, None].to(tl.int64)) * R + rr[None, :], w)
            tl.debug_barrier()
            z_new = tl.zeros((D, R), dtype=tl.float32)
            for k0 in tl.static_range(0, D, 32):
                rk = k0 + tl.arange(0, 32)
                s_blk = tl.load(s_base + rd[:, None].to(tl.int64) * D + rk[None, :])
                w_blk = tl.load(WOut + (g.to(tl.int64) * D + rk[:, None].to(tl.int64)) * R + rr[None, :])
                z_new = tl.dot(s_blk, w_blk, z_new, input_precision="tf32")
            z = z_new
            tl.store(WOut + (g.to(tl.int64) * D + rd[:, None].to(tl.int64)) * R + rr[None, :], z)
            tl.debug_barrier()
            w_new = tl.zeros((D, R), dtype=tl.float32)
            for k0 in tl.static_range(0, D, 32):
                rk = k0 + tl.arange(0, 32)
                m_blk = tl.load(m_base + rd[:, None].to(tl.int64) * D + rk[None, :])
                z_blk = tl.load(WOut + (g.to(tl.int64) * D + rk[:, None].to(tl.int64)) * R + rr[None, :])
                w_new = tl.dot(m_blk, z_blk, w_new, input_precision="tf32")
            w = w_new

    tl.store(WOut + (g.to(tl.int64) * D + rd[:, None].to(tl.int64)) * R + rr[None, :], w)


@triton.jit
def _spark_project_keys_kernel(
    K8,
    KScale,
    KMean,
    W,
    Feat,
    Ord,
    SortKey,
    V_ACT_PTR,
    STEP_TAU_PTR,
    S_TOTAL,
    NUM_K_BLKS,
    stride_k8_g,
    stride_k8_s,
    D: tl.constexpr,
    R: tl.constexpr,
    BN: tl.constexpr,
):
    """Project active keys `[0 : v_act)` onto unit 16-dim `Feat`, init `Ord=id`, and fill tail `SortKey`."""
    if tl.load(STEP_TAU_PTR) <= 0.0:
        return
    nb = tl.program_id(0)
    g = tl.program_id(1)
    v_act = tl.load(V_ACT_PTR).to(tl.int32)
    rn = nb * BN + tl.arange(0, BN)
    in_s = rn < S_TOTAL
    tl.store(Ord + g.to(tl.int64) * S_TOTAL + rn, rn.to(tl.int32), mask=in_s)
    tail_m = in_s & (rn >= v_act)
    if nb * BN + BN > v_act:
        tl.store(SortKey + g.to(tl.int64) * S_TOTAL + rn, (0x40000000 + rn).to(tl.int32), mask=tail_m)
    if nb * BN >= v_act:
        return

    rd = tl.arange(0, D)
    rr = tl.arange(0, R)
    active = rn < v_act
    k_ptrs = K8 + g.to(tl.int64) * stride_k8_g + rn[:, None].to(tl.int64) * stride_k8_s + rd[None, :]
    k = tl.load(k_ptrs, mask=active[:, None], other=0.0).to(tl.float32)
    ks = tl.load(KScale + g.to(tl.int64) * NUM_K_BLKS + nb)
    km = tl.load(KMean + g.to(tl.int64) * D + rd).to(tl.float32)
    k = k * ks + km[None, :]

    w = tl.load(W + (g.to(tl.int64) * D + rd[:, None].to(tl.int64)) * R + rr[None, :])
    f = tl.dot(k, w, input_precision="tf32")
    inv_norm = tl.rsqrt(tl.sum(f * f, axis=1) + 1e-12)
    f_unit = (f * inv_norm[:, None]).to(tl.float16)
    tl.store(Feat + (g.to(tl.int64) * S_TOTAL + rn[:, None].to(tl.int64)) * R + rr[None, :], f_unit, mask=active[:, None])


@triton.jit
def _spark_morton_pca_score_kernel(
    Feat,
    Ord,
    SortKey,
    V_ACT_PTR,
    STEP_TAU_PTR,
    S_TOTAL,
    LEVEL,
    R: tl.constexpr,
    BN: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """4-level hierarchical local Morton-PCA bucket scoring (replaces 4 binary tree levels per sort!).

    Each CTA owns one `(bucket b, kv_head g)` at depth `LEVEL` (`0`, `4`, or `8`), computes the local
    top 4 orthogonal principal directions via deflated 16x16 covariance, and packs an interleaved
    16-bit Morton Z-order key `(b << 16) | morton4x4(q0, q1, q2, q3)` so 3 passes span up to 12 tree levels!
    """
    if tl.load(STEP_TAU_PTR) <= 0.0:
        return
    b = tl.program_id(0)
    g = tl.program_id(1)
    v_act = tl.load(V_ACT_PTR).to(tl.int32)
    n_blks = (v_act + BN - 1) // BN
    blk_s = (b * n_blks) >> LEVEL
    blk_e = ((b + 1) * n_blks) >> LEVEL
    start_tok = tl.minimum(blk_s * BN, v_act)
    end_tok = tl.minimum(blk_e * BN, v_act)
    count = end_tok - start_tok
    if count <= 0:
        return

    ord_base = Ord + g.to(tl.int64) * S_TOTAL
    key_base = SortKey + g.to(tl.int64) * S_TOTAL

    if blk_e - blk_s <= 1:
        rt = tl.arange(0, BN)
        pos = start_tok + rt
        mask = pos < end_tok
        k_val = (b << 16) + rt
        tl.store(key_base + pos, k_val.to(tl.int32), mask=mask)
        return

    feat_base = Feat + g.to(tl.int64) * S_TOTAL * R
    rr = tl.arange(0, R)

    step = tl.maximum(1, count // 2048)
    n_samp = (count + step - 1) // step
    f_sum = tl.zeros((R,), dtype=tl.float32)
    f_xx = tl.zeros((R, R), dtype=tl.float32)
    for i0 in range(0, n_samp, 64):
        ri = i0 + tl.arange(0, 64)
        m = ri < n_samp
        pos = start_tok + ri * step
        row_id = tl.load(ord_base + pos, mask=m, other=0)
        fv = tl.load(feat_base + row_id[:, None].to(tl.int64) * R + rr[None, :], mask=m[:, None], other=0.0).to(tl.float32)
        f_sum += tl.sum(fv, axis=0)
        f_xx = tl.dot(tl.trans(fv), fv, f_xx, input_precision="tf32")
    inv_n = 1.0 / n_samp.to(tl.float32)
    f_mean = f_sum * inv_n
    cov = f_xx * inv_n - f_mean[:, None] * f_mean[None, :]
    eye_r = (rr[:, None] == rr[None, :]).to(tl.float32)

    # Extract top 4 orthogonal principal directions (v0..v3) via repeated squaring + rank-1 deflation.
    v0 = tl.zeros((R,), dtype=tl.float32)
    v1 = tl.zeros((R,), dtype=tl.float32)
    v2 = tl.zeros((R,), dtype=tl.float32)
    v3 = tl.zeros((R,), dtype=tl.float32)
    mu0 = 0.0
    mu1 = 0.0
    mu2 = 0.0
    mu3 = 0.0
    sc0 = 1.0
    sc1 = 1.0
    sc2 = 1.0
    sc3 = 1.0
    c_cur = cov
    for k in tl.static_range(4):
        p = c_cur
        for _ in tl.static_range(5):
            tr = tl.sum(p * eye_r)
            p = p / tl.maximum(tr, 1e-20)
            p = tl.dot(p, p, input_precision="tf32")
        diag_p = tl.sum(p * eye_r, axis=1)
        best_col = tl.argmax(diag_p, axis=0)
        vk = tl.sum(tl.where(rr[None, :] == best_col, p, 0.0), axis=1)
        vk = vk * tl.rsqrt(tl.sum(vk * vk, axis=0) + 1e-20)
        cv = tl.sum(c_cur * vk[None, :], axis=1)
        var_k = tl.sum(vk * cv, axis=0)
        mu_k = tl.sum(f_mean * vk, axis=0)
        inv_sp = 15.0 / (4.0 * tl.sqrt(tl.maximum(var_k, 1e-10)))
        if k == 0:
            v0, mu0, sc0 = vk, mu_k, inv_sp
        elif k == 1:
            v1, mu1, sc1 = vk, mu_k, inv_sp
        elif k == 2:
            v2, mu2, sc2 = vk, mu_k, inv_sp
        else:
            v3, mu3, sc3 = vk, mu_k, inv_sp
        if k < 3:
            c_cur = c_cur + var_k * vk[:, None] * vk[None, :] - vk[:, None] * cv[None, :] - cv[:, None] * vk[None, :]

    # Score every token along (v0, v1, v2, v3) and interleave into a 16-bit Morton Z-order key.
    b_prefix = (b << 16).to(tl.int32)
    for t0 in range(0, count, BLOCK_T):
        rt = t0 + tl.arange(0, BLOCK_T)
        m = rt < count
        pos = start_tok + rt
        row_id = tl.load(ord_base + pos, mask=m, other=0)
        fv = tl.load(feat_base + row_id[:, None].to(tl.int64) * R + rr[None, :], mask=m[:, None], other=0.0).to(tl.float32)
        q0 = tl.clamp((tl.sum(fv * v0[None, :], axis=1) - mu0) * sc0 + 7.5, 0.0, 15.0).to(tl.int32)
        q1 = tl.clamp((tl.sum(fv * v1[None, :], axis=1) - mu1) * sc1 + 7.5, 0.0, 15.0).to(tl.int32)
        q2 = tl.clamp((tl.sum(fv * v2[None, :], axis=1) - mu2) * sc2 + 7.5, 0.0, 15.0).to(tl.int32)
        q3 = tl.clamp((tl.sum(fv * v3[None, :], axis=1) - mu3) * sc3 + 7.5, 0.0, 15.0).to(tl.int32)
        # Interleave 4 bits of (q0, q1, q2, q3): bit b of q0..q3 -> positions 4b+3..4b.
        morton = (
            (((q0 >> 3) & 1) << 15) | (((q1 >> 3) & 1) << 14) | (((q2 >> 3) & 1) << 13) | (((q3 >> 3) & 1) << 12)
            | (((q0 >> 2) & 1) << 11) | (((q1 >> 2) & 1) << 10) | (((q2 >> 2) & 1) << 9) | (((q3 >> 2) & 1) << 8)
            | (((q0 >> 1) & 1) << 7) | (((q1 >> 1) & 1) << 6) | (((q2 >> 1) & 1) << 5) | (((q3 >> 1) & 1) << 4)
            | ((q0 & 1) << 3) | ((q1 & 1) << 2) | ((q2 & 1) << 1) | (q3 & 1)
        )
        tl.store(key_base + pos, b_prefix | morton, mask=m)


@triton.jit
def _spark_gather_ord_kernel(
    OrdSrc,
    Perm,
    OrdDst,
    V_ACT_PTR,
    STEP_TAU_PTR,
    S_TOTAL,
    BLOCK_T: tl.constexpr,
):
    """Apply argsort permutation `OrdDst[g, i] = OrdSrc[g, Perm[g, i]]` for active rows, identity for tail."""
    if tl.load(STEP_TAU_PTR) <= 0.0:
        return
    t0 = tl.program_id(0) * BLOCK_T
    g = tl.program_id(1)
    v_act = tl.load(V_ACT_PTR).to(tl.int32)
    rt = t0 + tl.arange(0, BLOCK_T)
    in_s = rt < S_TOTAL
    base = g.to(tl.int64) * S_TOTAL
    if t0 >= v_act:
        tl.store(OrdDst + base + rt, rt.to(tl.int32), mask=in_s)
        return
    m = rt < v_act
    idx = tl.load(Perm + base + rt, mask=m, other=0)
    val = tl.load(OrdSrc + base + idx, mask=m, other=0)
    out_val = tl.where(m, val, rt.to(tl.int32))
    tl.store(OrdDst + base + rt, out_val, mask=in_s)


@triton.jit
def _spark_reorder_kv_centroids_kernel(
    K8,
    KScale,
    VHead,
    VScale,
    Ord,
    K8Ord,
    KScaleOrd,
    V8_T,
    KCen,
    V_ACT_PTR,
    STEP_TAU_PTR,
    S_TOTAL,
    NUM_K_BLKS,
    stride_k8_g,
    stride_k8_s,
    stride_vs,
    stride_vg,
    D: tl.constexpr,
    BN: tl.constexpr,
):
    """Fused V quantize (raster for dense or non-video tail) + Spark grouped K/V reorder & KCen."""
    nb = tl.program_id(0)
    g = tl.program_id(1)
    rbn = tl.arange(0, BN)
    rd = tl.arange(0, D)
    pos = nb * BN + rbn
    in_s = pos < S_TOTAL
    vsc = tl.load(VScale + g.to(tl.int64) * D + rd)
    out_base = V8_T + ((g.to(tl.int64) * NUM_K_BLKS + nb) * D) * BN

    is_sparse = tl.load(STEP_TAU_PTR) > 0.0
    v_act = tl.load(V_ACT_PTR).to(tl.int32)
    n_vid_blks = (v_act + BN - 1) // BN
    if (not is_sparse) or (nb >= n_vid_blks):
        v_ptrs = VHead + g.to(tl.int64) * stride_vg + pos[:, None].to(tl.int64) * stride_vs + rd[None, :]
        v = tl.load(v_ptrs, mask=in_s[:, None], other=0.0).to(tl.float32)
        vq = tl.clamp(v / vsc[None, :], -448.0, 448.0).to(tl.float8e4nv)
        tl.store(out_base + rd[:, None].to(tl.int64) * BN + rbn[None, :], tl.trans(vq))
        return

    active = pos < v_act
    n_live = tl.minimum(BN, v_act - nb * BN)
    row_id = tl.load(Ord + g.to(tl.int64) * S_TOTAL + pos, mask=active, other=0)

    k_ptrs = K8 + g.to(tl.int64) * stride_k8_g + row_id[:, None].to(tl.int64) * stride_k8_s + rd[None, :]
    k_raw = tl.load(k_ptrs, mask=active[:, None], other=0.0).to(tl.float32)
    ks_row = tl.load(KScale + g.to(tl.int64) * NUM_K_BLKS + (row_id >> 7), mask=active, other=0.0)
    k_f = tl.where(active[:, None], k_raw * ks_row[:, None], 0.0)

    amax = tl.max(tl.abs(k_f))
    sc = tl.maximum(amax / 448.0, 1e-12)
    k_q = tl.clamp(k_f / sc, -448.0, 448.0).to(tl.float8e4nv)
    tl.store(
        K8Ord + (g.to(tl.int64) * S_TOTAL + pos[:, None].to(tl.int64)) * D + rd[None, :],
        k_q,
        mask=in_s[:, None],
    )
    tl.store(KScaleOrd + g.to(tl.int64) * NUM_K_BLKS + nb, sc)

    k_cen = tl.sum(k_f, axis=0) / tl.maximum(n_live.to(tl.float32), 1.0)
    tl.store(KCen + (g.to(tl.int64) * NUM_K_BLKS + nb) * D + rd, k_cen)

    v_ptrs = VHead + g.to(tl.int64) * stride_vg + row_id[:, None].to(tl.int64) * stride_vs + rd[None, :]
    v_f = tl.load(v_ptrs, mask=active[:, None], other=0.0).to(tl.float32)
    vq = tl.clamp(v_f / vsc[None, :], -448.0, 448.0).to(tl.float8e4nv)
    tl.store(out_base + rd[:, None].to(tl.int64) * BN + rbn[None, :], tl.trans(vq))


@triton.jit
def _spark_q_centroids_kernel(
    Q8,
    QScale,
    Ord,
    QCen,
    V_ACT_PTR,
    STEP_TAU_PTR,
    S_TOTAL,
    NUM_Q_BLKS,
    stride_q8_h,
    stride_q8_s,
    PER_KV: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr,
):
    """Compute per-grouped-block Q centroids `QCen [H, NUM_Q_BLKS, D]` FP32 by reading Q8 through Ord."""
    if tl.load(STEP_TAU_PTR) <= 0.0:
        return
    qb = tl.program_id(0)
    h = tl.program_id(1)
    v_act = tl.load(V_ACT_PTR).to(tl.int32)
    n_vid_blks = (v_act + BM - 1) // BM
    if qb >= n_vid_blks:
        return
    kv_h = h // PER_KV
    rm = tl.arange(0, BM)
    rd = tl.arange(0, D)
    pos = qb * BM + rm
    active = pos < v_act
    n_live = tl.minimum(BM, v_act - qb * BM)
    row_id = tl.load(Ord + kv_h.to(tl.int64) * S_TOTAL + pos, mask=active, other=0)
    q_raw = tl.load(
        Q8 + h.to(tl.int64) * stride_q8_h + row_id[:, None].to(tl.int64) * stride_q8_s + rd[None, :],
        mask=active[:, None],
        other=0.0,
    ).to(tl.float32)
    qs = tl.load(QScale + h.to(tl.int64) * NUM_Q_BLKS + (row_id >> 7), mask=active, other=0.0)
    q_cen = tl.sum(tl.where(active[:, None], q_raw * qs[:, None], 0.0), axis=0) / tl.maximum(n_live.to(tl.float32), 1.0)
    tl.store(QCen + (h.to(tl.int64) * NUM_Q_BLKS + qb) * D + rd, q_cen)


@triton.jit
def _spark_stats_kernel(
    QCen,
    KCen,
    Anchor,
    KCMean,
    KCVar,
    V_ACT_PTR,
    STEP_TAU_PTR,
    NUM_Q_BLKS,
    NUM_K_BLKS,
    H: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    BN: tl.constexpr,
):
    """Compute per-Q-head anchor `Anchor[H, D]` and per-KV-head `KCMean[G, D], KCVar[G, D]`."""
    if tl.load(STEP_TAU_PTR) <= 0.0:
        return
    pid = tl.program_id(0)
    v_act = tl.load(V_ACT_PTR).to(tl.int32)
    n_vid_blks = (v_act + BN - 1) // BN
    if n_vid_blks <= 0:
        return
    rd = tl.arange(0, D)

    if pid < H:
        h = pid
        acc = tl.zeros((D,), dtype=tl.float32)
        base = QCen + h.to(tl.int64) * NUM_Q_BLKS * D
        for nb in range(0, n_vid_blks):
            w = tl.minimum(BN, v_act - nb * BN).to(tl.float32)
            acc += tl.load(base + nb.to(tl.int64) * D + rd) * w
        tl.store(Anchor + h.to(tl.int64) * D + rd, acc / tl.maximum(v_act.to(tl.float32), 1.0))
    else:
        g = pid - H
        if g >= G:
            return
        sm = tl.zeros((D,), dtype=tl.float32)
        ss = tl.zeros((D,), dtype=tl.float32)
        base = KCen + g.to(tl.int64) * NUM_K_BLKS * D
        for nb in range(0, n_vid_blks):
            x = tl.load(base + nb.to(tl.int64) * D + rd)
            sm += x
            ss += x * x
        inv = 1.0 / tl.maximum(n_vid_blks.to(tl.float32), 1.0)
        mean = sm * inv
        var = tl.maximum(ss * inv - mean * mean, 0.0)
        tl.store(KCMean + g.to(tl.int64) * D + rd, mean)
        tl.store(KCVar + g.to(tl.int64) * D + rd, var)


@triton.jit
def _spark_build_summary_kernel(
    K8Ord,
    KScaleOrd,
    V8_T,
    Anchor,
    SumK8,
    SumKScale,
    SumBias,
    SumV8_T,
    V_ACT_PTR,
    STEP_TAU_PTR,
    S_TOTAL,
    NUM_K_BLKS,
    NUM_SUM_TILES,
    SUM_PAD,
    SM_SCALE: tl.constexpr,
    PER_KV: tl.constexpr,
    D: tl.constexpr,
    BN: tl.constexpr,
):
    """Per-Q-head anchor-weighted summary key, value, and exact log2 mass bias for each key block `nb`."""
    if tl.load(STEP_TAU_PTR) <= 0.0:
        return
    nb = tl.program_id(0)
    h = tl.program_id(1)
    v_act = tl.load(V_ACT_PTR).to(tl.int32)
    n_vid_blks = (v_act + BN - 1) // BN
    rd = tl.arange(0, D)
    rbn = tl.arange(0, BN)

    sum_tile = nb // BN
    sum_slot = nb % BN
    sk_row_ptr = SumK8 + (h.to(tl.int64) * SUM_PAD + nb) * D + rd
    sv_col_ptr = SumV8_T + ((h.to(tl.int64) * NUM_SUM_TILES + sum_tile) * D) * BN + rd.to(tl.int64) * BN + sum_slot

    if nb >= n_vid_blks:
        tl.store(sk_row_ptr, tl.zeros((D,), dtype=tl.float8e4nv))
        tl.store(sv_col_ptr, tl.zeros((D,), dtype=tl.float8e4nv))
        tl.store(SumKScale + h.to(tl.int64) * SUM_PAD + nb, 0.0)
        tl.store(SumBias + h.to(tl.int64) * SUM_PAD + nb, -1.0e20)
        return

    kv_h = h // PER_KV
    pos = nb * BN + rbn
    active = pos < v_act
    log2s = SM_SCALE * 1.4426950408889634

    a = tl.load(Anchor + h.to(tl.int64) * D + rd)
    k_blk = tl.load(K8Ord + (kv_h.to(tl.int64) * S_TOTAL + pos[:, None].to(tl.int64)) * D + rd[None, :]).to(tl.float32)
    ks = tl.load(KScaleOrd + kv_h.to(tl.int64) * NUM_K_BLKS + nb)

    scores = tl.sum(k_blk * a[None, :], axis=1) * (ks * log2s)
    scores = tl.where(active, scores, float("-inf"))
    m = tl.max(scores, axis=0)
    w = tl.where(active, tl.math.exp2(scores - m), 0.0)
    den = tl.maximum(tl.sum(w, axis=0), 1e-30)
    w_norm = w / den

    sk = tl.sum(k_blk * w_norm[:, None], axis=0) * ks
    sc = tl.maximum(tl.max(tl.abs(sk), axis=0) / 448.0, 1e-12)
    sk8 = tl.clamp(sk / sc, -448.0, 448.0).to(tl.float8e4nv)
    adot = tl.sum(a * sk, axis=0) * log2s
    sbias = m + tl.math.log2(den) - adot

    v_t = tl.load(
        V8_T + ((kv_h.to(tl.int64) * NUM_K_BLKS + nb) * D) * BN + rd[:, None].to(tl.int64) * BN + rbn[None, :]
    ).to(tl.float32)
    sv = tl.sum(v_t * w_norm[None, :], axis=1)
    sv8 = tl.clamp(sv, -448.0, 448.0).to(tl.float8e4nv)

    tl.store(sk_row_ptr, sk8)
    tl.store(sv_col_ptr, sv8)
    tl.store(SumKScale + h.to(tl.int64) * SUM_PAD + nb, sc)
    tl.store(SumBias + h.to(tl.int64) * SUM_PAD + nb, sbias)


@triton.jit
def _spark_route_kernel(
    QCen,
    KCen,
    KCMean,
    KCVar,
    BlkIdx,
    BlkCnt,
    UnroutedBits,
    V_ACT_PTR,
    STEP_TAU_PTR,
    NUM_Q_BLKS,
    NUM_K_BLKS,
    BITS_WORDS,
    SM_SCALE: tl.constexpr,
    PER_KV: tl.constexpr,
    D: tl.constexpr,
    BN: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
):
    """Sol-Attn adaptive `tau` routing emitting compact `BlkIdx [H, NQ, NK]` uint16 + `UnroutedBits` uint32."""
    step_tau = tl.load(STEP_TAU_PTR)
    if step_tau <= 0.0:
        return
    pid_q = tl.program_id(0)
    h = tl.program_id(1)
    v_act = tl.load(V_ACT_PTR).to(tl.int32)
    n_vid_blks = (v_act + BN - 1) // BN
    q0 = pid_q * BQ
    if q0 >= n_vid_blks:
        return

    kv_h = h // PER_KV
    rq = q0 + tl.arange(0, BQ)
    q_mask = rq < n_vid_blks
    rd = tl.arange(0, D)
    rk = tl.arange(0, BK)
    log2s = SM_SCALE * 1.4426950408889634

    qc = tl.load(
        QCen + (h.to(tl.int64) * NUM_Q_BLKS + rq[:, None].to(tl.int64)) * D + rd[None, :],
        mask=q_mask[:, None],
        other=0.0,
    )
    kcm = tl.load(KCMean + kv_h.to(tl.int64) * D + rd)
    kcv = tl.load(KCVar + kv_h.to(tl.int64) * D + rd)

    q_var = tl.sum(qc * qc * kcv[None, :], axis=1)
    thr = step_tau * tl.sqrt(q_var * (log2s * log2s) + 1e-6)

    cnt = tl.zeros((BQ,), dtype=tl.int32)
    blk_row_base = BlkIdx + (h.to(tl.int64) * NUM_Q_BLKS + rq[:, None].to(tl.int64)) * NUM_K_BLKS
    bits_row_base = UnroutedBits + (h.to(tl.int64) * NUM_Q_BLKS + rq.to(tl.int64)) * BITS_WORDS
    k_cen_base = KCen + kv_h.to(tl.int64) * NUM_K_BLKS * D

    bit_lo_mask = (rk < 32)[None, :]
    bit_hi_mask = (rk >= 32)[None, :]
    bit_shift = (1 << (rk & 31)).to(tl.uint32)[None, :]

    for k0 in range(0, n_vid_blks, BK):
        kb = k0 + rk
        k_valid = kb < n_vid_blks
        kc = tl.load(k_cen_base + kb[:, None].to(tl.int64) * D + rd[None, :], mask=k_valid[:, None], other=0.0)
        kc = kc - kcm[None, :]
        scores = tl.dot(qc, tl.trans(kc), input_precision="tf32") * log2s

        is_exact = k_valid[None, :] & ((scores >= thr[:, None]) | (kb[None, :] == rq[:, None]))
        pos = cnt[:, None] + tl.cumsum(is_exact.to(tl.int32), axis=1) - 1
        tl.store(blk_row_base + pos, kb[None, :].to(tl.uint16), mask=q_mask[:, None] & is_exact)
        cnt += tl.sum(is_exact.to(tl.int32), axis=1)

        is_unr = k_valid[None, :] & (~is_exact)
        w0 = tl.sum(tl.where(is_unr & bit_lo_mask, bit_shift, 0), axis=1).to(tl.uint32)
        w1 = tl.sum(tl.where(is_unr & bit_hi_mask, bit_shift, 0), axis=1).to(tl.uint32)
        wd = k0 >> 5
        tl.store(bits_row_base + wd, w0, mask=q_mask & (wd < BITS_WORDS))
        if wd + 1 < BITS_WORDS:
            tl.store(bits_row_base + wd + 1, w1, mask=q_mask)

    tail_wd_start = ((n_vid_blks + BK - 1) // BK) * 2
    tail_wd_end = ((n_vid_blks + BN - 1) // BN) * 4
    zeros_u32 = tl.zeros((BQ,), dtype=tl.uint32)
    for wd in range(tail_wd_start, tail_wd_end):
        if wd < BITS_WORDS:
            tl.store(bits_row_base + wd, zeros_u32, mask=q_mask)

    tl.store(BlkCnt + h.to(tl.int64) * NUM_Q_BLKS + rq, cnt, mask=q_mask)


@triton.jit
def _sage_fp8_spark_vid_kernel(
    Q8,
    K8,
    K8Ord,
    V8_T,
    QScale,
    KScale,
    KScaleOrd,
    VScale,
    KMean,
    Sinks,
    Ord,
    BlkIdx,
    BlkCnt,
    UnroutedBits,
    SumK8,
    SumKScale,
    SumBias,
    SumV8_T,
    Out,
    V_ACT_PTR,
    REF_ACT_PTR,
    TEXT_LEN_PTR,
    STEP_TAU_PTR,
    HEAD_OFFSET,
    S_TOTAL,
    V_MAX,
    REF_END,
    VA_LEN,
    NUM_Q_BLKS,
    NUM_K_BLKS,
    NUM_SUM_TILES,
    SUM_PAD,
    BITS_WORDS,
    stride_q8_h,
    stride_q8_s,
    stride_k8_g,
    stride_k8_s,
    stride_os,
    stride_oh,
    SM_SCALE: tl.constexpr,
    PER_KV: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    OUT_FP8_PACKED: tl.constexpr = False,
):
    """Zero-spill Spark-Attn-Adaptive video-query kernel (routed exact + summary + exact ref/audio/text + sinks).

    Processes ONLY query rows `< v_act` and scatters exclusively to `[0 : v_act)` via `Ord` (never touches `>= v_act`).
    """
    if tl.load(STEP_TAU_PTR) <= 0.0:
        return
    pid_m = tl.program_id(0)
    v_act = tl.load(V_ACT_PTR).to(tl.int32)
    if pid_m * BM >= v_act:
        return

    h_local = tl.program_id(1)
    h = HEAD_OFFSET + h_local
    kv_h = h // PER_KV

    rm = pid_m * BM + tl.arange(0, BM)
    m_mask = rm < S_TOTAL
    q_active = m_mask & (rm < v_act)
    rd = tl.arange(0, D)
    rbn = tl.arange(0, BN)
    log2s = SM_SCALE * 1.4426950408889634

    ref_act = tl.load(REF_ACT_PTR).to(tl.int32)
    text_len = tl.load(TEXT_LEN_PTR).to(tl.int32)
    ref_valid_end = V_MAX + ref_act
    valid_end = VA_LEN + text_len

    q_base = Q8 + h.to(tl.int64) * stride_q8_h
    k_head_raster = K8 + kv_h.to(tl.int64) * stride_k8_g
    ks_head_raster = KScale + kv_h.to(tl.int64) * NUM_K_BLKS
    k_head_ord = K8Ord + kv_h.to(tl.int64) * S_TOTAL * D
    ks_head_ord = KScaleOrd + kv_h.to(tl.int64) * NUM_K_BLKS
    v_head = V8_T + kv_h.to(tl.int64) * NUM_K_BLKS * D * BN

    n_full = v_act // BN
    n_vid_blks = (v_act + BN - 1) // BN

    r_ord_raw = tl.load(Ord + kv_h.to(tl.int64) * S_TOTAL + rm, mask=q_active, other=0)
    r_ord = tl.where(q_active, r_ord_raw, 0)
    q = tl.load(q_base + r_ord[:, None].to(tl.int64) * stride_q8_s + rd[None, :], mask=q_active[:, None], other=0.0)
    qs_row = tl.load(QScale + h.to(tl.int64) * NUM_Q_BLKS + (r_ord >> 7), mask=q_active, other=0.0) * log2s

    m_i = tl.full((BM,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BM,), dtype=tl.float32)
    acc = tl.zeros((BM, D), dtype=tl.float32)

    n_routed = tl.load(BlkCnt + h.to(tl.int64) * NUM_Q_BLKS + pid_m)
    my_idx = BlkIdx + (h.to(tl.int64) * NUM_Q_BLKS + pid_m) * NUM_K_BLKS
    for i in range(0, n_routed):
        nb = tl.load(my_idx + i).to(tl.int32)
        k_blk = tl.load(k_head_ord + (nb * BN + rbn[:, None]).to(tl.int64) * D + rd[None, :])
        s_k = qs_row * tl.load(ks_head_ord + nb)
        qk_raw = tl.dot(q, tl.trans(k_blk))
        if nb < n_full:
            qk = qk_raw * s_k[:, None]
        else:
            ok = (nb * BN + rbn) < v_act
            qk = tl.where(ok[None, :], qk_raw * s_k[:, None], float("-inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.math.exp2(m_i - m_ij)
        p256 = tl.math.exp2(qk + (8.0 - m_ij)[:, None])
        acc = acc * alpha[:, None]
        v_t = tl.load(v_head + nb.to(tl.int64) * (D * BN) + rd[:, None].to(tl.int64) * BN + rbn[None, :])
        acc = tl.dot(p256.to(tl.float8e4nv), tl.trans(v_t), acc)
        l_i = tl.fma(l_i, alpha, tl.sum(p256, axis=1))
        m_i = m_ij

    n_sum_tiles = (n_vid_blks + BN - 1) // BN
    my_bits = UnroutedBits + (h.to(tl.int64) * NUM_Q_BLKS + pid_m) * BITS_WORDS
    sk_head = SumK8 + h.to(tl.int64) * SUM_PAD * D
    sks_head = SumKScale + h.to(tl.int64) * SUM_PAD
    sb_head = SumBias + h.to(tl.int64) * SUM_PAD
    sv_head = SumV8_T + h.to(tl.int64) * NUM_SUM_TILES * D * BN
    word_lane = rbn >> 5
    bit_lane = (1 << (rbn & 31)).to(tl.uint32)
    for st in range(0, n_sum_tiles):
        wd0 = st * 4
        w0 = tl.load(my_bits + wd0, mask=wd0 < BITS_WORDS, other=0).to(tl.uint32)
        w1 = tl.load(my_bits + wd0 + 1, mask=(wd0 + 1) < BITS_WORDS, other=0).to(tl.uint32)
        w2 = tl.load(my_bits + wd0 + 2, mask=(wd0 + 2) < BITS_WORDS, other=0).to(tl.uint32)
        w3 = tl.load(my_bits + wd0 + 3, mask=(wd0 + 3) < BITS_WORDS, other=0).to(tl.uint32)
        if (w0 | w1 | w2 | w3) != 0:
            word_v = tl.where(
                word_lane == 0,
                w0,
                tl.where(word_lane == 1, w1, tl.where(word_lane == 2, w2, w3)),
            )
            is_unr = (word_v & bit_lane) != 0
            sb_idx = st * BN + rbn
            sk_blk = tl.load(sk_head + sb_idx[:, None].to(tl.int64) * D + rd[None, :])
            sk_sc = tl.load(sks_head + sb_idx)
            sbias = tl.load(sb_head + sb_idx)
            qk = tl.dot(q, tl.trans(sk_blk)) * (qs_row[:, None] * sk_sc[None, :]) + sbias[None, :]
            qk = tl.where(is_unr[None, :], qk, float("-inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            alpha = tl.math.exp2(m_i - m_ij)
            p256 = tl.math.exp2(qk + (8.0 - m_ij)[:, None])
            acc = acc * alpha[:, None]
            sv_t = tl.load(sv_head + st.to(tl.int64) * (D * BN) + rd[:, None].to(tl.int64) * BN + rbn[None, :])
            acc = tl.dot(p256.to(tl.float8e4nv), tl.trans(sv_t), acc)
            l_i = tl.fma(l_i, alpha, tl.sum(p256, axis=1))
            m_i = m_ij

    # Unified exact tail key pass over [V_MAX : ref_valid_end) and [REF_END : valid_end) (1 loop instead of 2 -> lower reg pressure!).
    for seg in range(0, 2):
        seg_lo = V_MAX if seg == 0 else REF_END
        seg_hi = ref_valid_end if seg == 0 else valid_end
        if seg_hi > seg_lo:
            s_blk = seg_lo // BN
            e_blk = (seg_hi + BN - 1) // BN
            for nb in range(s_blk, e_blk):
                rn = nb * BN + rbn
                ok = (rn >= seg_lo) & (rn < seg_hi)
                k_blk = tl.load(k_head_raster + rn[:, None].to(tl.int64) * stride_k8_s + rd[None, :])
                s_k = qs_row * tl.load(ks_head_raster + nb)
                qk = tl.dot(q, tl.trans(k_blk)) * s_k[:, None]
                qk = tl.where(ok[None, :], qk, float("-inf"))
                m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
                alpha = tl.math.exp2(m_i - m_ij)
                p256 = tl.math.exp2(qk + (8.0 - m_ij)[:, None])
                acc = acc * alpha[:, None]
                v_t = tl.load(v_head + nb.to(tl.int64) * (D * BN) + rd[:, None].to(tl.int64) * BN + rbn[None, :])
                acc = tl.dot(p256.to(tl.float8e4nv), tl.trans(v_t), acc)
                l_i = tl.fma(l_i, alpha, tl.sum(p256, axis=1))
                m_i = m_ij

    vs = tl.load(VScale + kv_h.to(tl.int64) * D + rd)
    km = tl.load(KMean + kv_h.to(tl.int64) * D + rd).to(tl.float32)
    q_shift_log2 = tl.sum(q.to(tl.float32) * km[None, :], axis=1) * qs_row
    sv = tl.load(Sinks + h).to(tl.float32) * 1.4426950408889634 - q_shift_log2
    m_f = tl.maximum(m_i, sv)
    alpha_f = tl.math.exp2(m_i - m_f)
    w_sink256 = tl.math.exp2(sv - m_f + 8.0)
    out = (acc * (alpha_f[:, None] * vs[None, :])) / (l_i * alpha_f + w_sink256)[:, None]
    if OUT_FP8_PACKED:
        row_sc = tl.maximum(tl.max(tl.abs(out), axis=1) / 448.0, 1e-12)
        out_q8 = tl.clamp(out / row_sc[:, None], -448.0, 448.0).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
        o_row_base = Out + r_ord.to(tl.int64) * stride_os + h_local.to(tl.int64) * stride_oh
        tl.store(o_row_base[:, None] + rd[None, :], out_q8, mask=q_active[:, None])
        tl.store((o_row_base + D).to(tl.pointer_type(tl.float32)), row_sc, mask=q_active)
    else:
        o_ptrs = Out + r_ord[:, None].to(tl.int64) * stride_os + h_local.to(tl.int64) * stride_oh + rd[None, :]
        tl.store(o_ptrs, out.to(tl.bfloat16), mask=q_active[:, None])


@triton.jit
def _sage_fp8_spark_tail_kernel(
    Q8,
    K8,
    K8Ord,
    V8_T,
    QScale,
    KScale,
    KScaleOrd,
    VScale,
    KMean,
    Sinks,
    Out,
    V_ACT_PTR,
    REF_ACT_PTR,
    TEXT_LEN_PTR,
    STEP_TAU_PTR,
    HEAD_OFFSET,
    S_TOTAL,
    V_MAX,
    REF_END,
    VA_LEN,
    NUM_Q_BLKS,
    NUM_K_BLKS,
    stride_q8_h,
    stride_q8_s,
    stride_k8_g,
    stride_k8_s,
    stride_os,
    stride_oh,
    SM_SCALE: tl.constexpr,
    PER_KV: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    OUT_FP8_PACKED: tl.constexpr = False,
):
    """Zero-spill Spark-Attn-Adaptive tail-query kernel (exact dense for ref/audio/text rows `>= v_act` + zero inactive)."""
    if tl.load(STEP_TAU_PTR) <= 0.0:
        return
    pid_m = tl.program_id(0)
    v_act = tl.load(V_ACT_PTR).to(tl.int32)
    tile_start = pid_m * BM
    tile_end = tile_start + BM
    if tile_end <= v_act:
        return

    h_local = tl.program_id(1)
    h = HEAD_OFFSET + h_local
    kv_h = h // PER_KV

    rm = tile_start + tl.arange(0, BM)
    m_mask = rm < S_TOTAL
    tail_mask = m_mask & (rm >= v_act)
    rd = tl.arange(0, D)
    rbn = tl.arange(0, BN)
    log2s = SM_SCALE * 1.4426950408889634

    ref_act = tl.load(REF_ACT_PTR).to(tl.int32)
    text_len = tl.load(TEXT_LEN_PTR).to(tl.int32)
    ref_valid_end = V_MAX + ref_act
    valid_end = VA_LEN + text_len

    tile_has_tail_active = (
        ((ref_act > 0) & (tile_end > V_MAX) & (tile_start < ref_valid_end))
        | ((tile_end > REF_END) & (tile_start < valid_end))
    )
    if not tile_has_tail_active:
        if OUT_FP8_PACKED:
            o_row_base = Out + rm.to(tl.int64) * stride_os + h_local.to(tl.int64) * stride_oh
            tl.store(o_row_base[:, None] + rd[None, :], tl.zeros((BM, D), dtype=tl.uint8), mask=tail_mask[:, None])
            tl.store((o_row_base + D).to(tl.pointer_type(tl.float32)), tl.zeros((BM,), dtype=tl.float32), mask=tail_mask)
        else:
            o_ptrs = Out + rm[:, None].to(tl.int64) * stride_os + h_local.to(tl.int64) * stride_oh + rd[None, :]
            tl.store(o_ptrs, tl.zeros((BM, D), dtype=tl.bfloat16), mask=tail_mask[:, None])
        return

    q_base = Q8 + h.to(tl.int64) * stride_q8_h
    k_head_raster = K8 + kv_h.to(tl.int64) * stride_k8_g
    ks_head_raster = KScale + kv_h.to(tl.int64) * NUM_K_BLKS
    k_head_ord = K8Ord + kv_h.to(tl.int64) * S_TOTAL * D
    ks_head_ord = KScaleOrd + kv_h.to(tl.int64) * NUM_K_BLKS
    v_head = V8_T + kv_h.to(tl.int64) * NUM_K_BLKS * D * BN

    q = tl.load(q_base + rm[:, None].to(tl.int64) * stride_q8_s + rd[None, :], mask=tail_mask[:, None], other=0.0)
    qs_scaled = tl.load(QScale + h.to(tl.int64) * NUM_Q_BLKS + pid_m) * log2s

    m_i = tl.full((BM,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BM,), dtype=tl.float32)
    acc = tl.zeros((BM, D), dtype=tl.float32)

    n_full = v_act // BN
    for nb in range(0, n_full):
        k_blk = tl.load(k_head_ord + (nb * BN + rbn[:, None]).to(tl.int64) * D + rd[None, :])
        s_k = qs_scaled * tl.load(ks_head_ord + nb)
        qk_raw = tl.dot(q, tl.trans(k_blk))
        m_ij = tl.maximum(m_i, tl.max(qk_raw, axis=1) * s_k)
        alpha = tl.math.exp2(m_i - m_ij)
        p256 = tl.math.exp2(tl.fma(qk_raw, s_k, (8.0 - m_ij)[:, None]))
        acc = acc * alpha[:, None]
        v_t = tl.load(v_head + nb.to(tl.int64) * (D * BN) + rd[:, None].to(tl.int64) * BN + rbn[None, :])
        acc = tl.dot(p256.to(tl.float8e4nv), tl.trans(v_t), acc)
        l_i = tl.fma(l_i, alpha, tl.sum(p256, axis=1))
        m_i = m_ij

    if n_full * BN < v_act:
        rn = n_full * BN + rbn
        ok = rn < v_act
        k_blk = tl.load(k_head_ord + rn[:, None].to(tl.int64) * D + rd[None, :])
        s_k = qs_scaled * tl.load(ks_head_ord + n_full)
        qk = tl.dot(q, tl.trans(k_blk)) * s_k
        qk = tl.where(ok[None, :], qk, float("-inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.math.exp2(m_i - m_ij)
        p256 = tl.math.exp2(qk + (8.0 - m_ij)[:, None])
        acc = acc * alpha[:, None]
        v_t = tl.load(v_head + n_full.to(tl.int64) * (D * BN) + rd[:, None].to(tl.int64) * BN + rbn[None, :])
        acc = tl.dot(p256.to(tl.float8e4nv), tl.trans(v_t), acc)
        l_i = tl.fma(l_i, alpha, tl.sum(p256, axis=1))
        m_i = m_ij

    for seg in range(0, 2):
        seg_lo = V_MAX if seg == 0 else REF_END
        seg_hi = ref_valid_end if seg == 0 else valid_end
        if seg_hi > seg_lo:
            s_blk = seg_lo // BN
            e_blk = (seg_hi + BN - 1) // BN
            for nb in range(s_blk, e_blk):
                rn = nb * BN + rbn
                ok = (rn >= seg_lo) & (rn < seg_hi)
                k_blk = tl.load(k_head_raster + rn[:, None].to(tl.int64) * stride_k8_s + rd[None, :])
                s_k = qs_scaled * tl.load(ks_head_raster + nb)
                qk = tl.dot(q, tl.trans(k_blk)) * s_k
                qk = tl.where(ok[None, :], qk, float("-inf"))
                m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
                alpha = tl.math.exp2(m_i - m_ij)
                p256 = tl.math.exp2(qk + (8.0 - m_ij)[:, None])
                acc = acc * alpha[:, None]
                v_t = tl.load(v_head + nb.to(tl.int64) * (D * BN) + rd[:, None].to(tl.int64) * BN + rbn[None, :])
                acc = tl.dot(p256.to(tl.float8e4nv), tl.trans(v_t), acc)
                l_i = tl.fma(l_i, alpha, tl.sum(p256, axis=1))
                m_i = m_ij

    vs = tl.load(VScale + kv_h.to(tl.int64) * D + rd)
    km = tl.load(KMean + kv_h.to(tl.int64) * D + rd).to(tl.float32)
    q_shift_log2 = tl.sum(q.to(tl.float32) * km[None, :], axis=1) * qs_scaled
    sv = tl.load(Sinks + h).to(tl.float32) * 1.4426950408889634 - q_shift_log2
    m_f = tl.maximum(m_i, sv)
    alpha_f = tl.math.exp2(m_i - m_f)
    w_sink256 = tl.math.exp2(sv - m_f + 8.0)
    out = (acc * (alpha_f[:, None] * vs[None, :])) / (l_i * alpha_f + w_sink256)[:, None]
    q_ok = tail_mask & (((rm >= V_MAX) & (rm < ref_valid_end)) | ((rm >= REF_END) & (rm < valid_end)))
    out = tl.where(q_ok[:, None], out, 0.0)
    if OUT_FP8_PACKED:
        row_sc = tl.maximum(tl.max(tl.abs(out), axis=1) / 448.0, 1e-12)
        out_q8 = tl.clamp(out / row_sc[:, None], -448.0, 448.0).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
        o_row_base = Out + rm.to(tl.int64) * stride_os + h_local.to(tl.int64) * stride_oh
        tl.store(o_row_base[:, None] + rd[None, :], out_q8, mask=tail_mask[:, None])
        tl.store((o_row_base + D).to(tl.pointer_type(tl.float32)), row_sc, mask=tail_mask)
    else:
        o_ptrs = Out + rm[:, None].to(tl.int64) * stride_os + h_local.to(tl.int64) * stride_oh + rd[None, :]
        tl.store(o_ptrs, out.to(tl.bfloat16), mask=tail_mask[:, None])


def prepare_attention_prequant_qk(
    q8: torch.Tensor,
    k8: torch.Tensor,
    v_head: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    k_mean: torch.Tensor,
    sinks: torch.Tensor,
    va_len: int,
    max_text_len: int,
    text_length: torch.Tensor,
    *,
    v_min: int | None = None,
    v_max: int | None = None,
    v_active: torch.Tensor | None = None,
    ref_max: int = 0,
    ref_active: torch.Tensor | None = None,
    v8_work_buf: torch.Tensor | None = None,
    spark_step_tau: torch.Tensor | None = None,
) -> dict[str, object]:
    """Prepare V FP8 quantization (and Spark key-grouping/summary/routing if enabled) once for multi-wave attention."""
    heads, rows, dim = q8.shape
    groups = k8.shape[0]
    per_kv = heads // groups
    scale = dim**-0.5
    device = q8.device
    bm, bn = 128, 128
    assert rows % bm == 0 and rows % bn == 0, f"total_rows ({rows}) must be divisible by 128"
    num_q_blks = rows // bm
    num_k_blks = rows // bn

    sv = sinks.float().contiguous()
    text_len_i64 = text_length.reshape(1).to(torch.int64)
    has_vid_tail = v_min is not None and v_max is not None and v_active is not None and v_min < v_max
    if v_max is not None and v_active is not None and (has_vid_tail or ref_max > 0):
        v_act_t = v_active.reshape(1).to(torch.int64)
        v_max_int = int(v_max)
        ref_end_int = v_max_int + int(ref_max)
    else:
        v_act_t = torch.full((1,), int(va_len), dtype=torch.int64, device=device)
        v_max_int = int(va_len)
        ref_end_int = int(va_len)

    if ref_max > 0 and ref_active is not None:
        ref_act_t = ref_active.reshape(1).to(torch.int64)
    else:
        ref_act_t = torch.zeros((1,), dtype=torch.int64, device=device)

    active_limit = min(rows, va_len + max_text_len)
    v_scale = compute_v_per_channel_scale(v_head, active_limit, head_first=True)
    q_scale_c = q_scale.contiguous()
    k_scale_c = k_scale.contiguous()
    k_mean_c = k_mean.contiguous()

    base_state: dict[str, object] = {
        "q8": q8,
        "k8": k8,
        "q_scale_c": q_scale_c,
        "k_scale_c": k_scale_c,
        "v_scale": v_scale,
        "k_mean_c": k_mean_c,
        "sv": sv,
        "v_act_t": v_act_t,
        "ref_act_t": ref_act_t,
        "text_len_i64": text_len_i64,
        "rows": rows,
        "heads": heads,
        "dim": dim,
        "per_kv": per_kv,
        "scale": scale,
        "bm": bm,
        "bn": bn,
        "v_max_int": v_max_int,
        "ref_end_int": ref_end_int,
        "va_len": int(va_len),
        "num_q_blks": num_q_blks,
        "num_k_blks": num_k_blks,
        "device": device,
        "has_spark": spark_step_tau is not None,
    }

    if spark_step_tau is None:
        v8_bytes = groups * num_k_blks * dim * bn
        if v8_work_buf is not None and v8_work_buf.numel() * v8_work_buf.element_size() >= v8_bytes:
            v8_t = v8_work_buf.view(torch.uint8)[:v8_bytes].view(torch.float8_e4m3fn).view(groups, num_k_blks, dim, bn)
        else:
            v8_t = torch.empty((groups, num_k_blks, dim, bn), dtype=torch.float8_e4m3fn, device=device)

        with torch.cuda.device(device):
            _quant_v_per_channel_fp8_t_kernel[(num_k_blks, groups)](
                v_head,
                v8_t,
                v_scale,
                rows,
                v_head.stride(1),
                v_head.stride(0),
                D=dim,
                BN=bn,
                num_warps=4,
            )
        base_state["v8_t"] = v8_t
        return base_state

    # Runtime-switchable Spark-Attn-Adaptive + exact-dense dual path carved inside `v8_work_buf`.
    tau_t = spark_step_tau.reshape(1).to(torch.float32)
    num_sum_tiles = triton.cdiv(num_k_blks, bn)
    sum_pad = num_sum_tiles * bn
    bits_words = triton.cdiv(num_k_blks, 32)
    max_vid_blks = max(1, triton.cdiv(v_max_int, bn))
    tree_levels = max(0, int(math.ceil(math.log2(max_vid_blks))))
    n_qsamp, n_ksamp = 4096, 1024

    specs = [
        ((groups, num_k_blks, dim, bn), torch.float8_e4m3fn),
        ((groups, rows, dim), torch.float8_e4m3fn),
        ((groups, rows), torch.int32),
        ((groups, num_k_blks), torch.float32),
        ((heads, sum_pad, dim), torch.float8_e4m3fn),
        ((heads, num_sum_tiles, dim, bn), torch.float8_e4m3fn),
        ((heads, sum_pad), torch.float32),
        ((heads, sum_pad), torch.float32),
        ((heads, num_q_blks), torch.int32),
        ((heads, num_q_blks, bits_words), torch.uint32),
        ((heads, num_q_blks, num_k_blks), torch.uint16),
        ((groups, n_qsamp, dim), torch.float32),
        ((groups, n_ksamp, dim), torch.float32),
        ((groups, dim, dim), torch.float32),
        ((groups, dim, dim), torch.float32),
        ((groups, dim, 16), torch.float32),
        ((groups, rows, 16), torch.float16),
        ((groups, rows), torch.int32),
        ((groups, rows), torch.int32),
        ((heads, num_q_blks, dim), torch.float32),
        ((groups, num_k_blks, dim), torch.float32),
        ((heads, dim), torch.float32),
        ((groups, dim), torch.float32),
        ((groups, dim), torch.float32),
    ]
    elem_sizes = {
        torch.float8_e4m3fn: 1,
        torch.float16: 2,
        torch.uint16: 2,
        torch.int32: 4,
        torch.uint32: 4,
        torch.float32: 4,
    }
    total_bytes = 0
    offsets: list[tuple[int, int, tuple[int, ...], torch.dtype]] = []
    for shape, dt in specs:
        n_el = 1
        for d_i in shape:
            n_el *= d_i
        start = ((total_bytes + 255) // 256) * 256
        end = start + n_el * elem_sizes[dt]
        offsets.append((start, end, shape, dt))
        total_bytes = end

    if v8_work_buf is not None and v8_work_buf.numel() * v8_work_buf.element_size() >= total_bytes:
        raw = v8_work_buf.view(torch.uint8)
    else:
        raw = torch.empty((total_bytes,), dtype=torch.uint8, device=device)

    views = [raw[s:e].view(dt).view(*sh) for s, e, sh, dt in offsets]
    (
        v8_t,
        k8_ord,
        ord_a,
        k_scale_ord,
        sum_k8,
        sum_v8_t,
        sum_kscale,
        sum_bias,
        blk_cnt,
        unrouted_bits,
        blk_idx,
        q_samp,
        k_samp,
        m_mat,
        s_mat,
        w_basis,
        feat,
        ord_b,
        sort_key,
        q_cen,
        k_cen,
        anchor,
        kc_mean,
        kc_var,
    ) = views

    with torch.cuda.device(device):
        _spark_sample_qk_kernel[(triton.cdiv(n_qsamp, 64), groups)](
            q8,
            k8,
            q_scale_c,
            k_scale_c,
            k_mean_c,
            q_samp,
            k_samp,
            v_act_t,
            tau_t,
            num_q_blks,
            num_k_blks,
            q8.stride(0),
            q8.stride(1),
            k8.stride(0),
            k8.stride(1),
            PER_KV=per_kv,
            D=dim,
            N_QSAMP=n_qsamp,
            N_KSAMP=n_ksamp,
            BLOCK_S=64,
            num_warps=4,
        )
        _spark_moments_kernel[(dim // 32, dim // 32, groups)](
            q_samp,
            k_samp,
            m_mat,
            s_mat,
            tau_t,
            D=dim,
            N_QSAMP=n_qsamp,
            N_KSAMP=n_ksamp,
            BT=32,
            num_warps=4,
        )
        _spark_basis_16_kernel[(groups,)](
            m_mat,
            s_mat,
            w_basis,
            tau_t,
            D=dim,
            R=16,
            num_warps=4,
        )
        _spark_project_keys_kernel[(num_k_blks, groups)](
            k8,
            k_scale_c,
            k_mean_c,
            w_basis,
            feat,
            ord_a,
            sort_key,
            v_act_t,
            tau_t,
            rows,
            num_k_blks,
            k8.stride(0),
            k8.stride(1),
            D=dim,
            R=16,
            BN=bn,
            num_warps=4,
        )
        ord_cur, ord_nxt = ord_a, ord_b
        for lvl in range(0, tree_levels, 4):
            _spark_morton_pca_score_kernel[(1 << lvl, groups)](
                feat,
                ord_cur,
                sort_key,
                v_act_t,
                tau_t,
                rows,
                lvl,
                R=16,
                BN=bn,
                BLOCK_T=256,
                num_warps=4,
            )
            perm = torch.argsort(sort_key, dim=1, stable=False)
            _spark_gather_ord_kernel[(triton.cdiv(rows, 256), groups)](
                ord_cur,
                perm,
                ord_nxt,
                v_act_t,
                tau_t,
                rows,
                BLOCK_T=256,
                num_warps=4,
            )
            del perm
            ord_cur, ord_nxt = ord_nxt, ord_cur

        _spark_reorder_kv_centroids_kernel[(num_k_blks, groups)](
            k8,
            k_scale_c,
            v_head,
            v_scale,
            ord_cur,
            k8_ord,
            k_scale_ord,
            v8_t,
            k_cen,
            v_act_t,
            tau_t,
            rows,
            num_k_blks,
            k8.stride(0),
            k8.stride(1),
            v_head.stride(1),
            v_head.stride(0),
            D=dim,
            BN=bn,
            num_warps=4,
        )
        _spark_q_centroids_kernel[(num_q_blks, heads)](
            q8,
            q_scale_c,
            ord_cur,
            q_cen,
            v_act_t,
            tau_t,
            rows,
            num_q_blks,
            q8.stride(0),
            q8.stride(1),
            PER_KV=per_kv,
            D=dim,
            BM=bm,
            num_warps=4,
        )
        _spark_stats_kernel[(heads + groups,)](
            q_cen,
            k_cen,
            anchor,
            kc_mean,
            kc_var,
            v_act_t,
            tau_t,
            num_q_blks,
            num_k_blks,
            H=heads,
            G=groups,
            D=dim,
            BN=bn,
            num_warps=4,
        )
        _spark_build_summary_kernel[(sum_pad, heads)](
            k8_ord,
            k_scale_ord,
            v8_t,
            anchor,
            sum_k8,
            sum_kscale,
            sum_bias,
            sum_v8_t,
            v_act_t,
            tau_t,
            rows,
            num_k_blks,
            num_sum_tiles,
            sum_pad,
            SM_SCALE=scale,
            PER_KV=per_kv,
            D=dim,
            BN=bn,
            num_warps=4,
        )
        _spark_route_kernel[(triton.cdiv(num_q_blks, 32), heads)](
            q_cen,
            k_cen,
            kc_mean,
            kc_var,
            blk_idx,
            blk_cnt,
            unrouted_bits,
            v_act_t,
            tau_t,
            num_q_blks,
            num_k_blks,
            bits_words,
            SM_SCALE=scale,
            PER_KV=per_kv,
            D=dim,
            BN=bn,
            BQ=32,
            BK=64,
            num_warps=4,
            num_stages=2,
        )

    base_state.update(
        {
            "v8_t": v8_t,
            "k8_ord": k8_ord,
            "ord_cur": ord_cur,
            "k_scale_ord": k_scale_ord,
            "sum_k8": sum_k8,
            "sum_v8_t": sum_v8_t,
            "sum_kscale": sum_kscale,
            "sum_bias": sum_bias,
            "blk_cnt": blk_cnt,
            "unrouted_bits": unrouted_bits,
            "blk_idx": blk_idx,
            "tau_t": tau_t,
            "num_sum_tiles": num_sum_tiles,
            "sum_pad": sum_pad,
            "bits_words": bits_words,
            "_raw": raw,
        }
    )
    return base_state


def launch_attention_wave_prequant(
    state: dict[str, object],
    *,
    head_offset: int,
    num_heads: int,
    out: torch.Tensor,
    out_fp8_packed: bool = False,
) -> torch.Tensor:
    """Launch one wave of `[head_offset : head_offset + num_heads)` dense/Spark attention into `out`."""
    q8: torch.Tensor = state["q8"]  # type: ignore[assignment]
    k8: torch.Tensor = state["k8"]  # type: ignore[assignment]
    v8_t: torch.Tensor = state["v8_t"]  # type: ignore[assignment]
    q_scale_c: torch.Tensor = state["q_scale_c"]  # type: ignore[assignment]
    k_scale_c: torch.Tensor = state["k_scale_c"]  # type: ignore[assignment]
    v_scale: torch.Tensor = state["v_scale"]  # type: ignore[assignment]
    k_mean_c: torch.Tensor = state["k_mean_c"]  # type: ignore[assignment]
    sv: torch.Tensor = state["sv"]  # type: ignore[assignment]
    v_act_t: torch.Tensor = state["v_act_t"]  # type: ignore[assignment]
    ref_act_t: torch.Tensor = state["ref_act_t"]  # type: ignore[assignment]
    text_len_i64: torch.Tensor = state["text_len_i64"]  # type: ignore[assignment]
    rows: int = state["rows"]  # type: ignore[assignment]
    dim: int = state["dim"]  # type: ignore[assignment]
    per_kv: int = state["per_kv"]  # type: ignore[assignment]
    scale: float = state["scale"]  # type: ignore[assignment]
    bm: int = state["bm"]  # type: ignore[assignment]
    bn: int = state["bn"]  # type: ignore[assignment]
    v_max_int: int = state["v_max_int"]  # type: ignore[assignment]
    ref_end_int: int = state["ref_end_int"]  # type: ignore[assignment]
    va_len: int = state["va_len"]  # type: ignore[assignment]
    num_q_blks: int = state["num_q_blks"]  # type: ignore[assignment]
    num_k_blks: int = state["num_k_blks"]  # type: ignore[assignment]
    device: torch.device = state["device"]  # type: ignore[assignment]
    has_spark: bool = state["has_spark"]  # type: ignore[assignment]

    if out_fp8_packed:
        packed_bf16 = int(out.shape[-1])
        assert out.shape == (num_heads, rows, packed_bf16) and packed_bf16 * 2 >= dim + 4
        out_ptr = out.view(torch.uint8)
        stride_os = out_ptr.stride(1)
        stride_oh = out_ptr.stride(0)
    else:
        out_ptr = out.view(num_heads, rows, dim)
        stride_os = out_ptr.stride(1)
        stride_oh = out_ptr.stride(0)

    tau_t: torch.Tensor = state["tau_t"] if has_spark else sv  # type: ignore[assignment]

    with torch.cuda.device(device):
        _sage_fp8_prequant_sinks_kernel[(num_q_blks, num_heads)](
            q8,
            k8,
            v8_t,
            q_scale_c,
            k_scale_c,
            v_scale,
            k_mean_c,
            sv,
            out_ptr,
            v_act_t,
            ref_act_t,
            text_len_i64,
            tau_t,
            int(head_offset),
            rows,
            v_max_int,
            ref_end_int,
            va_len,
            num_q_blks,
            num_k_blks,
            q8.stride(0),
            q8.stride(1),
            k8.stride(0),
            k8.stride(1),
            stride_os,
            stride_oh,
            SM_SCALE=scale,
            PER_KV=per_kv,
            D=dim,
            BM=bm,
            BN=bn,
            HAS_SPARK=has_spark,
            OUT_FP8_PACKED=out_fp8_packed,
            num_warps=8,
            num_stages=3,
        )
        if has_spark:
            _sage_fp8_spark_vid_kernel[(num_q_blks, num_heads)](
                q8,
                k8,
                state["k8_ord"],
                v8_t,
                q_scale_c,
                k_scale_c,
                state["k_scale_ord"],
                v_scale,
                k_mean_c,
                sv,
                state["ord_cur"],
                state["blk_idx"],
                state["blk_cnt"],
                state["unrouted_bits"],
                state["sum_k8"],
                state["sum_kscale"],
                state["sum_bias"],
                state["sum_v8_t"],
                out_ptr,
                v_act_t,
                ref_act_t,
                text_len_i64,
                tau_t,
                int(head_offset),
                rows,
                v_max_int,
                ref_end_int,
                va_len,
                num_q_blks,
                num_k_blks,
                state["num_sum_tiles"],
                state["sum_pad"],
                state["bits_words"],
                q8.stride(0),
                q8.stride(1),
                k8.stride(0),
                k8.stride(1),
                stride_os,
                stride_oh,
                SM_SCALE=scale,
                PER_KV=per_kv,
                D=dim,
                BM=bm,
                BN=bn,
                OUT_FP8_PACKED=out_fp8_packed,
                num_warps=8,
                num_stages=3,
            )
            _sage_fp8_spark_tail_kernel[(num_q_blks, num_heads)](
                q8,
                k8,
                state["k8_ord"],
                v8_t,
                q_scale_c,
                k_scale_c,
                state["k_scale_ord"],
                v_scale,
                k_mean_c,
                sv,
                out_ptr,
                v_act_t,
                ref_act_t,
                text_len_i64,
                tau_t,
                int(head_offset),
                rows,
                v_max_int,
                ref_end_int,
                va_len,
                num_q_blks,
                num_k_blks,
                q8.stride(0),
                q8.stride(1),
                k8.stride(0),
                k8.stride(1),
                stride_os,
                stride_oh,
                SM_SCALE=scale,
                PER_KV=per_kv,
                D=dim,
                BM=bm,
                BN=bn,
                OUT_FP8_PACKED=out_fp8_packed,
                num_warps=8,
                num_stages=3,
            )
    return out


def attention_with_sinks_prequant_qk(
    q8: torch.Tensor,
    k8: torch.Tensor,
    v_head: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    k_mean: torch.Tensor,
    sinks: torch.Tensor,
    va_len: int,
    max_text_len: int,
    text_length: torch.Tensor,
    *,
    v_min: int | None = None,
    v_max: int | None = None,
    v_active: torch.Tensor | None = None,
    ref_max: int = 0,
    ref_active: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    v8_work_buf: torch.Tensor | None = None,
    spark_step_tau: torch.Tensor | None = None,
) -> torch.Tensor:
    """SM120 SageFP8 GQA FlashAttention consuming pre-quantized head-first FP8 `q8 [H, S, D]` and `k8 [G, S, D]`."""
    heads, rows, dim = q8.shape
    dst = (
        out.view(heads, rows, dim)
        if out is not None
        else torch.empty((heads, rows, dim), dtype=torch.bfloat16, device=q8.device)
    )
    state = prepare_attention_prequant_qk(
        q8,
        k8,
        v_head,
        q_scale,
        k_scale,
        k_mean,
        sinks,
        va_len,
        max_text_len,
        text_length,
        v_min=v_min,
        v_max=v_max,
        v_active=v_active,
        ref_max=ref_max,
        ref_active=ref_active,
        v8_work_buf=v8_work_buf,
        spark_step_tau=spark_step_tau,
    )
    return launch_attention_wave_prequant(
        state,
        head_offset=0,
        num_heads=heads,
        out=dst,
        out_fp8_packed=False,
    )


def attention_with_sinks_graph_safe(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: torch.Tensor,
    va_len: int,
    max_text_len: int,
    text_length: torch.Tensor,
    *,
    v_min: int | None = None,
    v_max: int | None = None,
    v_active: torch.Tensor | None = None,
    ref_max: int = 0,
    ref_active: torch.Tensor | None = None,
    chunk_rows: int = 32768,
    key_chunk: int = 2048,
    inplace: bool = True,
    work_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """CUDA-graph-safe SM120 SageFP8 GQA FlashAttention with K-smoothing, learned sinks, and dynamic masking.

    Layout: `[gen_video 0..v_act..v_max] [ref_latents v_max..v_max+ref_act..ref_end] [audio ref_end..va_len] [text va_len..va_len+text_len]`.
    When `ref_active == 0`, reference K/V loops and inactive reference Q tiles are completely skipped.
    """
    del chunk_rows, key_chunk
    rows, heads, dim = q.shape
    groups = k.shape[1]
    per_kv = heads // groups
    scale = dim**-0.5
    device = q.device

    out = q if inplace else torch.zeros_like(q, memory_format=torch.contiguous_format)
    sv = sinks.float().contiguous()  # [H]
    text_len_i64 = text_length.reshape(1).to(torch.int64)
    has_vid_tail = v_min is not None and v_max is not None and v_active is not None and v_min < v_max
    if v_max is not None and v_active is not None and (has_vid_tail or ref_max > 0):
        v_act_t = v_active.reshape(1).to(torch.int64)
        v_max_int = int(v_max)
        ref_end_int = v_max_int + int(ref_max)
        prefix_for_mean = max(1, int(v_min if v_min is not None else v_max_int))
    else:
        v_act_t = torch.full((1,), int(va_len), dtype=torch.int64, device=device)
        v_max_int = int(va_len)
        ref_end_int = int(va_len)
        prefix_for_mean = max(1, int(va_len))

    if ref_max > 0 and ref_active is not None:
        ref_act_t = ref_active.reshape(1).to(torch.int64)
    else:
        ref_act_t = torch.zeros((1,), dtype=torch.int64, device=device)

    bm, bn = 128, 128
    num_q_blks = triton.cdiv(rows, bm)
    num_k_blks = triton.cdiv(rows, bn)
    q_spad = num_q_blks * bm
    k_spad = num_k_blks * bn

    q8_bytes = heads * q_spad * dim
    k8_bytes = groups * k_spad * dim
    v8_bytes = groups * num_k_blks * dim * bn
    align = 256
    off_k8 = ((q8_bytes + align - 1) // align) * align
    off_v8 = ((off_k8 + k8_bytes + align - 1) // align) * align
    total_fp8_bytes = off_v8 + v8_bytes

    if work_buf is not None and work_buf.numel() * work_buf.element_size() >= total_fp8_bytes:
        raw_u8 = work_buf.view(torch.uint8)
        q8 = raw_u8[:q8_bytes].view(torch.float8_e4m3fn).view(heads, q_spad, dim)
        k8 = raw_u8[off_k8 : off_k8 + k8_bytes].view(torch.float8_e4m3fn).view(groups, k_spad, dim)
        v8_t = raw_u8[off_v8 : off_v8 + v8_bytes].view(torch.float8_e4m3fn).view(groups, num_k_blks, dim, bn)
    else:
        q8 = torch.empty((heads, q_spad, dim), dtype=torch.float8_e4m3fn, device=device)
        k8 = torch.empty((groups, k_spad, dim), dtype=torch.float8_e4m3fn, device=device)
        v8_t = torch.empty((groups, num_k_blks, dim, bn), dtype=torch.float8_e4m3fn, device=device)

    q_scale = torch.empty((heads, num_q_blks), dtype=torch.float32, device=device)
    k_scale = torch.empty((groups, num_k_blks), dtype=torch.float32, device=device)
    q_shift = torch.empty((heads, q_spad), dtype=torch.float32, device=device)

    # Zero-copy K-smoothing channel mean & V per-channel scale over active tokens.
    k_mean = (k[:prefix_for_mean].sum(dim=0, dtype=torch.float32) / float(prefix_for_mean)).contiguous()  # [G, D] FP32
    active_limit = min(rows, va_len + max_text_len)
    v_scale = compute_v_per_channel_scale(v, active_limit, head_first=False)  # [G, D] FP32

    with torch.cuda.device(device):
        _quant_block_q_fp8_with_shift_kernel[(num_q_blks, heads)](
            q,
            k_mean,
            q8,
            q_scale,
            q_shift,
            rows,
            q.stride(0),
            q.stride(1),
            SM_SCALE=scale,
            PER_KV=per_kv,
            D=dim,
            BM=bm,
            num_warps=4,
        )
        _quant_block_k_smooth_fp8_kernel[(num_k_blks, groups)](
            k,
            k_mean,
            k8,
            k_scale,
            rows,
            k.stride(0),
            k.stride(1),
            D=dim,
            BN=bn,
            num_warps=4,
        )
        _quant_v_per_channel_fp8_t_kernel[(num_k_blks, groups)](
            v,
            v8_t,
            v_scale,
            rows,
            v.stride(0),
            v.stride(1),
            D=dim,
            BN=bn,
            num_warps=4,
        )
        _sage_fp8_flash_attn_sinks_kernel[(num_q_blks, heads)](
            q8,
            k8,
            v8_t,
            q_scale,
            k_scale,
            v_scale,
            q_shift,
            sv,
            out,
            v_act_t,
            ref_act_t,
            text_len_i64,
            rows,
            v_max_int,
            ref_end_int,
            int(va_len),
            q_spad,
            k_spad,
            num_q_blks,
            num_k_blks,
            out.stride(0),
            out.stride(1),
            SM_SCALE=scale,
            PER_KV=per_kv,
            D=dim,
            BM=bm,
            BN=bn,
            num_warps=8,
            num_stages=3,
        )
    return out


@triton.jit
def _turbo_rmsnorm_act_5d_kernel(
    X,
    Out,
    C,
    N,
    EPS,
    ACT_CODE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Fused channel-wise RMSNorm + optional ReLU/SiLU over `[1, C, T, H, W]` (flattened `[C, N]`).

    Eliminates per-frame Python loops and 5D FP32 intermediate buffers (1 graph node per norm+act).
    Safe when `Out == X` in-place.
    """
    n_idx = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    mask = n_idx < N
    n64 = N.to(tl.int64)

    sum_sq = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for c in range(C):
        v = tl.load(X + c.to(tl.int64) * n64 + n_idx, mask=mask, other=0.0).to(tl.float32)
        sum_sq += v * v
    inv_rms = tl.rsqrt(sum_sq / C.to(tl.float32) + EPS)

    for c in range(C):
        off = c.to(tl.int64) * n64 + n_idx
        v = tl.load(X + off, mask=mask, other=0.0).to(tl.float32)
        y = v * inv_rms
        if ACT_CODE == 1:
            y = tl.maximum(y, 0.0)
        elif ACT_CODE == 2:
            y = y * tl.sigmoid(y)
        tl.store(Out + off, y.to(Out.dtype.element_ty), mask=mask)


def turbo_rmsnorm_act_5d(
    x: torch.Tensor,
    *,
    eps: float = 1e-8,
    act_kind: str | None = None,
    inplace: bool = False,
) -> torch.Tensor:
    """Fused single-kernel channel RMSNorm (+ optional `'relu'` / `'silu'`) over `[B, C, T, H, W]`."""
    assert x.ndim == 5 and x.shape[0] == 1, f"expected [1, C, T, H, W], got {tuple(x.shape)}"
    x_c = x.contiguous()
    out = x_c if inplace else torch.empty_like(x_c)
    c = int(x_c.shape[1])
    n = int(x_c.shape[2] * x_c.shape[3] * x_c.shape[4])
    act_code = 1 if act_kind == "relu" else (2 if act_kind == "silu" else 0)
    block_n = 128
    with torch.cuda.device(x_c.device):
        _turbo_rmsnorm_act_5d_kernel[(triton.cdiv(n, block_n),)](
            x_c,
            out,
            c,
            n,
            float(eps),
            ACT_CODE=act_code,
            BLOCK_N=block_n,
            num_warps=4,
        )
    return out


@triton.jit
def _rgb_to_bt709_nv12_kernel(
    RGB,
    DstNV12,
    T,
    H,
    W,
    START_FRAME,
    stride_t,
    stride_c,
    stride_h,
    stride_w,
    dst_stride_t,
    dst_stride_h,
    BLOCK_X2: tl.constexpr,
    FRAME_REPEAT: tl.constexpr,
):
    """Fused single-kernel RGB `[-1, 1]` `[T, 3, H, W]` -> BT.709 limited-range NV12 `uint8`.

    When `FRAME_REPEAT == 2` (for 12.5 fps decoded video emitted into 25 fps NVENC NV12),
    each decoded frame `t` is written directly into consecutive output slots
    `(START_FRAME + t) * 2` and `(START_FRAME + t) * 2 + 1` with zero extra graph nodes.
    """
    t = tl.program_id(2).to(tl.int64)
    y2 = tl.program_id(1).to(tl.int64)
    x2 = tl.program_id(0).to(tl.int64) * BLOCK_X2 + tl.arange(0, BLOCK_X2).to(tl.int64)
    w2 = W // 2
    mask = x2 < w2

    y0 = y2 * 2
    y1 = y0 + 1
    x0 = x2 * 2
    x1 = x0 + 1

    base_t = RGB + t * stride_t
    p00 = base_t + y0 * stride_h + x0 * stride_w
    p01 = base_t + y0 * stride_h + x1 * stride_w
    p10 = base_t + y1 * stride_h + x0 * stride_w
    p11 = base_t + y1 * stride_h + x1 * stride_w

    r00 = tl.clamp(tl.load(p00, mask=mask, other=0.0).to(tl.float32) * 0.5 + 0.5, 0.0, 1.0)
    g00 = tl.clamp(tl.load(p00 + stride_c, mask=mask, other=0.0).to(tl.float32) * 0.5 + 0.5, 0.0, 1.0)
    b00 = tl.clamp(tl.load(p00 + 2 * stride_c, mask=mask, other=0.0).to(tl.float32) * 0.5 + 0.5, 0.0, 1.0)

    r01 = tl.clamp(tl.load(p01, mask=mask, other=0.0).to(tl.float32) * 0.5 + 0.5, 0.0, 1.0)
    g01 = tl.clamp(tl.load(p01 + stride_c, mask=mask, other=0.0).to(tl.float32) * 0.5 + 0.5, 0.0, 1.0)
    b01 = tl.clamp(tl.load(p01 + 2 * stride_c, mask=mask, other=0.0).to(tl.float32) * 0.5 + 0.5, 0.0, 1.0)

    r10 = tl.clamp(tl.load(p10, mask=mask, other=0.0).to(tl.float32) * 0.5 + 0.5, 0.0, 1.0)
    g10 = tl.clamp(tl.load(p10 + stride_c, mask=mask, other=0.0).to(tl.float32) * 0.5 + 0.5, 0.0, 1.0)
    b10 = tl.clamp(tl.load(p10 + 2 * stride_c, mask=mask, other=0.0).to(tl.float32) * 0.5 + 0.5, 0.0, 1.0)

    r11 = tl.clamp(tl.load(p11, mask=mask, other=0.0).to(tl.float32) * 0.5 + 0.5, 0.0, 1.0)
    g11 = tl.clamp(tl.load(p11 + stride_c, mask=mask, other=0.0).to(tl.float32) * 0.5 + 0.5, 0.0, 1.0)
    b11 = tl.clamp(tl.load(p11 + 2 * stride_c, mask=mask, other=0.0).to(tl.float32) * 0.5 + 0.5, 0.0, 1.0)

    l00 = tl.clamp(tl.floor(16.0 + 219.0 * (0.2126 * r00 + 0.7152 * g00 + 0.0722 * b00) + 0.5), 16.0, 235.0).to(tl.uint8)
    l01 = tl.clamp(tl.floor(16.0 + 219.0 * (0.2126 * r01 + 0.7152 * g01 + 0.0722 * b01) + 0.5), 16.0, 235.0).to(tl.uint8)
    l10 = tl.clamp(tl.floor(16.0 + 219.0 * (0.2126 * r10 + 0.7152 * g10 + 0.0722 * b10) + 0.5), 16.0, 235.0).to(tl.uint8)
    l11 = tl.clamp(tl.floor(16.0 + 219.0 * (0.2126 * r11 + 0.7152 * g11 + 0.0722 * b11) + 0.5), 16.0, 235.0).to(tl.uint8)

    r_avg = 0.25 * (r00 + r01 + r10 + r11)
    g_avg = 0.25 * (g00 + g01 + g10 + g11)
    b_avg = 0.25 * (b00 + b01 + b10 + b11)
    u = tl.clamp(tl.floor(128.0 + 224.0 * (-0.114572 * r_avg - 0.385428 * g_avg + 0.5 * b_avg) + 0.5), 16.0, 240.0).to(tl.uint8)
    v = tl.clamp(tl.floor(128.0 + 224.0 * (0.5 * r_avg - 0.454153 * g_avg - 0.045847 * b_avg) + 0.5), 16.0, 240.0).to(tl.uint8)

    base_out_frame = (START_FRAME + t) * FRAME_REPEAT
    for rep in tl.static_range(0, FRAME_REPEAT):
        dst_f = DstNV12 + (base_out_frame + rep) * dst_stride_t
        tl.store(dst_f + y0 * dst_stride_h + x0, l00, mask=mask)
        tl.store(dst_f + y0 * dst_stride_h + x1, l01, mask=mask)
        tl.store(dst_f + y1 * dst_stride_h + x0, l10, mask=mask)
        tl.store(dst_f + y1 * dst_stride_h + x1, l11, mask=mask)

        dst_uv = dst_f + (H + y2) * dst_stride_h
        tl.store(dst_uv + x0, u, mask=mask)
        tl.store(dst_uv + x1, v, mask=mask)


def rgb_f32_to_bt709_nv12_u8_into(
    frames_neg1_1: torch.Tensor,
    dst_nv12: torch.Tensor,
    start_frame: int,
    *,
    chunk_frames: int = 8,
    frame_repeat: int = 1,
) -> None:
    """Convert `[T, 3, H, W]` RGB in `[-1, 1]` directly into `dst_nv12[0, start_frame*R : (start_frame+T)*R]`."""
    del chunk_frames
    rep = int(frame_repeat)
    assert rep in (1, 2), f"frame_repeat must be 1 or 2, got {frame_repeat}"
    t, _, h, w = frames_neg1_1.shape
    block_x2 = 64
    grid = (triton.cdiv(w // 2, block_x2), h // 2, t)
    with torch.cuda.device(frames_neg1_1.device):
        _rgb_to_bt709_nv12_kernel[grid](
            frames_neg1_1,
            dst_nv12,
            t,
            h,
            w,
            int(start_frame),
            frames_neg1_1.stride(0),
            frames_neg1_1.stride(1),
            frames_neg1_1.stride(2),
            frames_neg1_1.stride(3),
            dst_nv12.stride(1),
            dst_nv12.stride(2),
            BLOCK_X2=block_x2,
            FRAME_REPEAT=rep,
            num_warps=4,
        )


def rgb_f32_to_bt709_nv12_u8(
    frames_neg1_1: torch.Tensor,
    *,
    chunk_frames: int = 16,
    frame_repeat: int = 1,
) -> torch.Tensor:
    """Convert `[T, 3, H, W]` RGB in `[-1, 1]` to BT.709 limited-range NV12 `uint8[1, T*R, H*3//2, W]`.

    Matches Helios's `OutputKind::VideoNv12U8` contract (`[B, T, H * 3 / 2, W]`, even H & W).
    Processes in temporal chunks to bound peak intermediate VRAM during CUDA-graph decode.
    """
    rep = int(frame_repeat)
    t, _, h, w = frames_neg1_1.shape
    out = torch.empty((1, t * rep, h * 3 // 2, w), dtype=torch.uint8, device=frames_neg1_1.device)
    rgb_f32_to_bt709_nv12_u8_into(frames_neg1_1, out, 0, chunk_frames=chunk_frames, frame_repeat=rep)
    return out


# ---------------------------------------------------------------------------
# Zero-Loss SM120 FP8 Dense Linear + Fused Activation/Norm/mHC/Router Kernels
# ---------------------------------------------------------------------------


@triton.jit
def _unpack_nvfp4_to_fp8_rowwise_kernel(
    Q,
    Scales,
    Extra,
    Out8,
    RowScale,
    K_HALF: tl.constexpr,
    BLOCK_K_HALF: tl.constexpr,
):
    """Unpack 2D NVFP4 `[N, K//2]` directly into rowwise FP8 E4M3 `[N, K]` + `[N]` FP32 scales."""
    row = tl.program_id(0).to(tl.int64)
    extra = tl.load(Extra)
    row_tile = row // 128
    row_intra = (row % 32) * 16 + ((row // 32) % 4) * 4
    k_tiles = K_HALF // 32

    amax = 0.0
    for kh0 in range(0, K_HALF, BLOCK_K_HALF):
        offs = kh0 + tl.arange(0, BLOCK_K_HALF)
        v = tl.load(Q + row * K_HALF + offs).to(tl.int32)
        col = offs // 8
        tile = row_tile * k_tiles + col // 4
        s_off = tile * 512 + row_intra + (col % 4)
        s = _e4m3(tl.load(Scales + s_off)) * extra
        f1 = tl.abs(_e2m1(v >> 4) * s)
        f2 = tl.abs(_e2m1(v & 15) * s)
        amax = tl.maximum(amax, tl.max(tl.maximum(f1, f2)))
    sc = tl.maximum(amax / 448.0, 1e-12)
    inv_sc = 1.0 / sc
    tl.store(RowScale + row, sc)

    for kh0 in range(0, K_HALF, BLOCK_K_HALF):
        offs = kh0 + tl.arange(0, BLOCK_K_HALF)
        v = tl.load(Q + row * K_HALF + offs).to(tl.int32)
        col = offs // 8
        tile = row_tile * k_tiles + col // 4
        s_off = tile * 512 + row_intra + (col % 4)
        s = _e4m3(tl.load(Scales + s_off)) * extra * inv_sc
        first = tl.clamp(_e2m1(v >> 4) * s, -448.0, 448.0).to(tl.float8e4nv)
        second = tl.clamp(_e2m1(v & 15) * s, -448.0, 448.0).to(tl.float8e4nv)
        out = tl.interleave(first, second)
        tl.store(Out8 + row * (K_HALF * 2) + kh0 * 2 + tl.arange(0, BLOCK_K_HALF * 2), out)


def unpack_nvfp4_to_fp8_rowwise(
    q: torch.Tensor,
    block_scales: torch.Tensor,
    global_scales: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack 2D NVFP4 `[N, K//2]` into rowwise FP8 E4M3 `[N, K]` + `[1, N]` FP32 scales."""
    n, k_half = q.shape
    k = k_half * 2
    w8 = torch.empty((n, k), dtype=torch.float8_e4m3fn, device=q.device)
    sw = torch.empty((1, n), dtype=torch.float32, device=q.device)
    block_kh = 512 if k_half % 512 == 0 else (256 if k_half % 256 == 0 else 128)
    with torch.cuda.device(q.device):
        _unpack_nvfp4_to_fp8_rowwise_kernel[(n,)](
            q.contiguous(),
            block_scales.contiguous().view(torch.uint8),
            global_scales.reshape(1),
            w8,
            sw.view(-1),
            K_HALF=k_half,
            BLOCK_K_HALF=block_kh,
            num_warps=4,
        )
    return w8, sw


@triton.jit
def _quant_bf16_to_fp8_rowwise_kernel(
    X,
    Out8,
    RowScale,
    stride_x,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Per-row dynamic FP8 E4M3 quantize `[M, K]` BF16 -> `[M, K]` FP8 + `[M]` FP32 scale."""
    row = tl.program_id(0).to(tl.int64)
    src = X + row * stride_x
    dst = Out8 + row * K
    amax = 0.0
    for k0 in range(0, K, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(src + rk).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(x)))
    sc = tl.maximum(amax / 448.0, 1e-12)
    inv_sc = 1.0 / sc
    tl.store(RowScale + row, sc)
    for k0 in range(0, K, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(src + rk).to(tl.float32)
        tl.store(dst + rk, tl.clamp(x * inv_sc, -448.0, 448.0).to(tl.float8e4nv))


def quant_bf16_to_fp8_rowwise(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D `[M, K]` BF16 to rowwise FP8 E4M3 `[M, K]` + `[M, 1]` FP32 scales."""
    m, k = x.shape
    x8 = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x.device)
    sx = torch.empty((m, 1), dtype=torch.float32, device=x.device)
    block_k = 1024 if k % 1024 == 0 else (512 if k % 512 == 0 else 256)
    with torch.cuda.device(x.device):
        _quant_bf16_to_fp8_rowwise_kernel[(m,)](
            x,
            x8,
            sx.view(-1),
            x.stride(0),
            K=k,
            BLOCK_K=block_k,
            num_warps=4,
        )
    return x8, sx


def fp8_scaled_mm(
    x8: torch.Tensor,
    sx: torch.Tensor,
    w8: torch.Tensor,
    sw: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """SM120 cuBLASLt rowwise FP8 GEMM (`x8 @ w8.T -> BF16`), transparently padding `M % 16 != 0`."""
    m, k = x8.shape
    rem = m % 16
    if rem != 0:
        pad = 16 - rem
        x8_p = torch.cat((x8, torch.zeros((pad, k), dtype=x8.dtype, device=x8.device)), dim=0)
        sx_p = torch.cat((sx, torch.ones((pad, 1), dtype=sx.dtype, device=sx.device)), dim=0)
        res = torch._scaled_mm(x8_p, w8.t(), scale_a=sx_p, scale_b=sw, out_dtype=torch.bfloat16)[:m]
        if out is not None:
            out.copy_(res)
            return out
        return res
    if out is not None:
        return torch._scaled_mm(x8, w8.t(), scale_a=sx, scale_b=sw, out_dtype=torch.bfloat16, out=out)
    return torch._scaled_mm(x8, w8.t(), scale_a=sx, scale_b=sw, out_dtype=torch.bfloat16)


@triton.jit
def _rms_norm_2d_fp8_kernel(
    X,
    W,
    Out8,
    RowScale,
    stride_x,
    K: tl.constexpr,
    EPS: tl.constexpr,
    HAS_W: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Fused RMSNorm + rowwise FP8 E4M3 quantization (`[M, K] BF16 -> [M, K] FP8 + [M] scale`)."""
    row = tl.program_id(0).to(tl.int64)
    src = X + row * stride_x
    dst = Out8 + row * K
    sum_sq = 0.0
    for k0 in range(0, K, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(src + rk).to(tl.float32)
        sum_sq += tl.sum(x * x, axis=0)
    inv_rms = tl.rsqrt(sum_sq / K + EPS)

    amax = 0.0
    for k0 in range(0, K, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        y = tl.load(src + rk).to(tl.float32) * inv_rms
        if HAS_W:
            y = y * tl.load(W + rk).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(y)))
    sc = tl.maximum(amax / 448.0, 1e-12)
    inv_sc = inv_rms / sc
    tl.store(RowScale + row, sc)

    for k0 in range(0, K, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        y = tl.load(src + rk).to(tl.float32) * inv_sc
        if HAS_W:
            y = y * tl.load(W + rk).to(tl.float32)
        tl.store(dst + rk, tl.clamp(y, -448.0, 448.0).to(tl.float8e4nv))


def rms_norm_2d_fp8_triton(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
    *,
    out8: torch.Tensor | None = None,
    out_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused RMSNorm + dynamic rowwise FP8 E4M3 quantize (`[M, K] -> ([M, K] FP8, [M, 1] FP32)`)."""
    m, k = x.shape
    x8 = out8 if out8 is not None else torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x.device)
    sx = out_scale if out_scale is not None else torch.empty((m, 1), dtype=torch.float32, device=x.device)
    has_w = weight is not None
    w_ptr = weight.contiguous() if has_w else x
    block_k = 1024 if k % 1024 == 0 else (512 if k % 512 == 0 else 256)
    with torch.cuda.device(x.device):
        _rms_norm_2d_fp8_kernel[(m,)](
            x,
            w_ptr,
            x8,
            sx.view(-1),
            x.stride(0),
            K=k,
            EPS=float(eps),
            HAS_W=has_w,
            BLOCK_K=block_k,
            num_warps=4,
        )
    return x8, sx


@triton.jit
def _swiglu7_fp8_kernel(Pairs, Out8, RowScale, D: tl.constexpr, BLOCK_D: tl.constexpr):
    """Fused clamped SwiGLU7 + rowwise FP8 E4M3 quantize (`[M, 2*D] -> [M, D] FP8 + [M] scale`)."""
    row = tl.program_id(0).to(tl.int64)
    src_base = row * (2 * D)
    dst_base = row * D
    amax = 0.0
    for d0 in range(0, D, BLOCK_D):
        rd = d0 + tl.arange(0, BLOCK_D)
        g = tl.minimum(tl.load(Pairs + src_base + rd).to(tl.float32), 7.0)
        u = tl.clamp(tl.load(Pairs + src_base + D + rd).to(tl.float32), -7.0, 7.0)
        v = g * tl.sigmoid(1.702 * g) * (u + 1.0)
        amax = tl.maximum(amax, tl.max(tl.abs(v)))
    sc = tl.maximum(amax / 448.0, 1e-12)
    inv_sc = 1.0 / sc
    tl.store(RowScale + row, sc)
    for d0 in range(0, D, BLOCK_D):
        rd = d0 + tl.arange(0, BLOCK_D)
        g = tl.minimum(tl.load(Pairs + src_base + rd).to(tl.float32), 7.0)
        u = tl.clamp(tl.load(Pairs + src_base + D + rd).to(tl.float32), -7.0, 7.0)
        v = g * tl.sigmoid(1.702 * g) * (u + 1.0)
        tl.store(Out8 + dst_base + rd, tl.clamp(v * inv_sc, -448.0, 448.0).to(tl.float8e4nv))


def swiglu7_fp8_triton(pairs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused SwiGLU7 + rowwise FP8 E4M3 quantize (`[M, 2*D] -> ([M, D] FP8, [M, 1] FP32)`)."""
    m, two_d = pairs.shape
    d = two_d // 2
    out8 = torch.empty((m, d), dtype=torch.float8_e4m3fn, device=pairs.device)
    sc = torch.empty((m, 1), dtype=torch.float32, device=pairs.device)
    block_d = 1024 if d % 1024 == 0 else (512 if d % 512 == 0 else 256)
    with torch.cuda.device(pairs.device):
        _swiglu7_fp8_kernel[(m,)](pairs.contiguous(), out8, sc.view(-1), D=d, BLOCK_D=block_d, num_warps=4)
    return out8, sc


@triton.jit
def _attn_sigmoid_gate_fp8_kernel(Out, G, Dst8, RowScale, H: tl.constexpr, D: tl.constexpr):
    """Fused `out * sigmoid(g)` + rowwise FP8 E4M3 quantize (`[M, H, D]` x `[M, H]` -> `[M, H*D]` FP8)."""
    row = tl.program_id(0).to(tl.int64)
    amax = 0.0
    for h0 in range(0, H, 8):
        rh = h0 + tl.arange(0, 8)
        g = tl.sigmoid(tl.load(G + row * H + rh).to(tl.float32))[:, None]
        x = tl.load(Out + row * (H * D) + rh[:, None] * D + tl.arange(0, D)[None, :]).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(x * g)))
    sc = tl.maximum(amax / 448.0, 1e-12)
    inv_sc = 1.0 / sc
    tl.store(RowScale + row, sc)
    for h0 in range(0, H, 8):
        rh = h0 + tl.arange(0, 8)
        g = tl.sigmoid(tl.load(G + row * H + rh).to(tl.float32))[:, None] * inv_sc
        x = tl.load(Out + row * (H * D) + rh[:, None] * D + tl.arange(0, D)[None, :]).to(tl.float32)
        q = tl.clamp(x * g, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(Dst8 + row * (H * D) + rh[:, None] * D + tl.arange(0, D)[None, :], q)


def attn_sigmoid_gate_fp8_triton(out_3d: torch.Tensor, g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused attention output gating + rowwise FP8 E4M3 quantize (`[M, H, D]` -> `([M, H*D] FP8, [M, 1] FP32)`)."""
    m, h, d = out_3d.shape
    dst8 = torch.empty((m, h * d), dtype=torch.float8_e4m3fn, device=out_3d.device)
    sc = torch.empty((m, 1), dtype=torch.float32, device=out_3d.device)
    with torch.cuda.device(out_3d.device):
        _attn_sigmoid_gate_fp8_kernel[(m,)](out_3d.contiguous(), g.contiguous(), dst8, sc.view(-1), H=h, D=d, num_warps=4)
    return dst8, sc


@triton.jit
def _mhc_pre_proj_fused_kernel(
    S,
    W,
    Bias,
    Out,
    T,
    D: tl.constexpr,
    OUT_D: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    EPS: tl.constexpr,
):
    """Fused `RMSNorm(BF16[T, D]) @ FP32[OUT_D, D].T + Bias` in one HBM read pass (TF32 TC dot)."""
    pid_m = tl.program_id(0)
    rm = pid_m * BM + tl.arange(0, BM)
    m_mask = rm < T
    ro = tl.arange(0, 32)
    o_mask = ro < OUT_D

    sum_sq = tl.zeros((BM,), dtype=tl.float32)
    acc = tl.zeros((BM, 32), dtype=tl.float32)
    for k0 in range(0, D, BK):
        rk = k0 + tl.arange(0, BK)
        x_f = tl.load(S + rm[:, None].to(tl.int64) * D + rk[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
        sum_sq += tl.sum(x_f * x_f, axis=1)
        w = tl.load(W + ro[:, None].to(tl.int64) * D + rk[None, :], mask=o_mask[:, None], other=0.0).to(tl.float32)
        acc = tl.dot(x_f, tl.trans(w), acc, input_precision="tf32")

    inv_rms = tl.rsqrt(sum_sq / D + EPS)
    bias = tl.load(Bias + ro, mask=o_mask, other=0.0).to(tl.float32)
    res = acc * inv_rms[:, None] + bias[None, :]
    tl.store(Out + rm[:, None].to(tl.int64) * OUT_D + ro[None, :], res, mask=m_mask[:, None] & o_mask[None, :])


def mhc_pre_proj_fused(
    s_flat: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    *,
    eps: float = 1e-6,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-pass fused `RMSNorm(s_flat) @ weight.T + bias` (`[T, 24576] BF16 -> [T, 24] FP32`)."""
    t, d = s_flat.shape
    out_d = int(weight.shape[0])
    dst = out if out is not None else torch.empty((t, out_d), dtype=torch.float32, device=s_flat.device)
    bm = 128
    with torch.cuda.device(s_flat.device):
        _mhc_pre_proj_fused_kernel[(triton.cdiv(t, bm),)](
            s_flat.contiguous(),
            weight.contiguous(),
            bias.contiguous(),
            dst,
            t,
            D=d,
            OUT_D=out_d,
            BM=bm,
            BK=64,
            EPS=float(eps),
            num_warps=4,
        )
    return dst


@triton.jit
def _bf16_f32_linear_kernel(
    X,
    W,
    Out,
    M,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    """Fused `BF16[M, K] @ FP32[N, K].T -> FP32[M, N]` without materializing `[M, K]` FP32 (for `linear_g`)."""
    pid_m = tl.program_id(0)
    rm = pid_m * BM + tl.arange(0, BM)
    m_mask = rm < M
    rn = tl.arange(0, N)
    acc = tl.zeros((BM, N), dtype=tl.float32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        x_f = tl.load(X + rm[:, None].to(tl.int64) * K + rk[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
        w_f = tl.load(W + rn[:, None].to(tl.int64) * K + rk[None, :]).to(tl.float32)
        acc = tl.dot(x_f, tl.trans(w_f), acc, input_precision="tf32")
    tl.store(Out + rm[:, None].to(tl.int64) * N + rn[None, :], acc, mask=m_mask[:, None])


def bf16_f32_linear_triton(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute `x.float() @ weight.T` (`[M, K] BF16 x [N, K] FP32 -> [M, N] FP32`) with zero FP32 input copy."""
    m, k = x.shape
    n = int(weight.shape[0])
    dst = out if out is not None else torch.empty((m, n), dtype=torch.float32, device=x.device)
    bm = 64
    with torch.cuda.device(x.device):
        _bf16_f32_linear_kernel[(triton.cdiv(m, bm),)](
            x.contiguous(),
            weight.contiguous(),
            dst,
            m,
            K=k,
            N=n,
            BM=bm,
            BK=64,
            num_warps=4,
            num_stages=2,
        )
    return dst


@triton.jit
def _fused_moe_router_topk8_kernel(
    X,
    W,
    Bias,
    OutIds,
    OutProbs,
    V_ACT_PTR,
    REF_ACT_PTR,
    TEXT_LEN_PTR,
    M,
    ROW_OFFSET,
    V_MAX,
    REF_END,
    VA_LEN,
    HAS_MASK: tl.constexpr,
    ROUTE_SCALE: tl.constexpr,
    K: tl.constexpr,
    E: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    """Fused zero-HBM-logits MoE router with active-row skipping (`ids=-1, probs=0.0` for inactive padding rows)."""
    pid_m = tl.program_id(0)
    rm = pid_m * BM + tl.arange(0, BM)
    m_mask = rm < M
    out_ids_base = OutIds + rm.to(tl.int64) * 8
    out_probs_base = OutProbs + rm.to(tl.int64) * 8

    if HAS_MASK:
        v_act = tl.load(V_ACT_PTR).to(tl.int32)
        ref_act = tl.load(REF_ACT_PTR).to(tl.int32)
        text_len = tl.load(TEXT_LEN_PTR).to(tl.int32)
        ref_valid_end = V_MAX + ref_act
        valid_end = VA_LEN + text_len
        tile_start = ROW_OFFSET + pid_m * BM
        tile_end = tile_start + BM
        tile_has_active = (
            (tile_start < v_act)
            | ((ref_act > 0) & (tile_end > V_MAX) & (tile_start < ref_valid_end))
            | ((tile_end > REF_END) & (tile_start < valid_end))
        )
        if not tile_has_active:
            neg1 = tl.full((BM,), -1, dtype=tl.int32)
            zeros = tl.zeros((BM,), dtype=tl.float32)
            for k in tl.static_range(8):
                tl.store(out_ids_base + k, neg1, mask=m_mask)
                tl.store(out_probs_base + k, zeros, mask=m_mask)
            return
        gr = ROW_OFFSET + rm
        row_active = (
            (gr < v_act)
            | ((gr >= V_MAX) & (gr < ref_valid_end))
            | ((gr >= REF_END) & (gr < valid_end))
        )

    re = tl.arange(0, E)

    acc = tl.zeros((BM, E), dtype=tl.float32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        x = tl.load(X + rm[:, None].to(tl.int64) * K + rk[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
        w = tl.load(W + re[:, None].to(tl.int64) * K + rk[None, :]).to(tl.float32)
        acc = tl.dot(x, tl.trans(w), acc, input_precision="tf32")

    scores = tl.sigmoid(acc)
    bias = tl.load(Bias + re).to(tl.float32)
    cur = scores + bias[None, :]

    sum_p = tl.zeros((BM,), dtype=tl.float32)
    p0 = tl.zeros((BM,), dtype=tl.float32)
    p1 = tl.zeros((BM,), dtype=tl.float32)
    p2 = tl.zeros((BM,), dtype=tl.float32)
    p3 = tl.zeros((BM,), dtype=tl.float32)
    p4 = tl.zeros((BM,), dtype=tl.float32)
    p5 = tl.zeros((BM,), dtype=tl.float32)
    p6 = tl.zeros((BM,), dtype=tl.float32)
    p7 = tl.zeros((BM,), dtype=tl.float32)
    for k in tl.static_range(8):
        idx = tl.argmax(cur, axis=1)
        idx_i32 = tl.where(row_active, idx.to(tl.int32), -1) if HAS_MASK else idx.to(tl.int32)
        tl.store(out_ids_base + k, idx_i32, mask=m_mask)
        hit = re[None, :] == idx[:, None]
        sc_k = tl.sum(tl.where(hit, scores, 0.0), axis=1)
        sum_p += sc_k
        if k == 0:
            p0 = sc_k
        elif k == 1:
            p1 = sc_k
        elif k == 2:
            p2 = sc_k
        elif k == 3:
            p3 = sc_k
        elif k == 4:
            p4 = sc_k
        elif k == 5:
            p5 = sc_k
        elif k == 6:
            p6 = sc_k
        else:
            p7 = sc_k
        cur = tl.where(hit, float("-inf"), cur)

    inv_norm = ROUTE_SCALE / tl.maximum(sum_p, 1e-12)
    if HAS_MASK:
        inv_norm = tl.where(row_active, inv_norm, 0.0)
    tl.store(out_probs_base + 0, p0 * inv_norm, mask=m_mask)
    tl.store(out_probs_base + 1, p1 * inv_norm, mask=m_mask)
    tl.store(out_probs_base + 2, p2 * inv_norm, mask=m_mask)
    tl.store(out_probs_base + 3, p3 * inv_norm, mask=m_mask)
    tl.store(out_probs_base + 4, p4 * inv_norm, mask=m_mask)
    tl.store(out_probs_base + 5, p5 * inv_norm, mask=m_mask)
    tl.store(out_probs_base + 6, p6 * inv_norm, mask=m_mask)
    tl.store(out_probs_base + 7, p7 * inv_norm, mask=m_mask)


def fused_moe_router_topk8(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    expert_bias: torch.Tensor,
    *,
    route_scale: float = 5.16,
    active_bounds: tuple[int, torch.Tensor, int, torch.Tensor, int, int, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused zero-HBM-logits MoE routing with optional active-row masking (`ids=-1, probs=0.0` on padding rows)."""
    m, k = x.shape
    e = int(gate_weight.shape[0])
    ids = torch.empty((m, 8), dtype=torch.int32, device=x.device)
    probs = torch.empty((m, 8), dtype=torch.float32, device=x.device)
    has_mask = active_bounds is not None
    if has_mask:
        assert active_bounds is not None
        row_offset, v_act_t, v_max_i, ref_act_t, ref_end_i, va_len_i, text_len_t = active_bounds
        v_act_ptr = v_act_t.reshape(1).to(torch.int64)
        ref_act_ptr = ref_act_t.reshape(1).to(torch.int64)
        text_len_ptr = text_len_t.reshape(1).to(torch.int64)
    else:
        row_offset = 0
        v_max_i = 0
        ref_end_i = 0
        va_len_i = 0
        v_act_ptr = ids
        ref_act_ptr = ids
        text_len_ptr = ids
    bm = 32
    with torch.cuda.device(x.device):
        _fused_moe_router_topk8_kernel[(triton.cdiv(m, bm),)](
            x.contiguous(),
            gate_weight.contiguous(),
            expert_bias.contiguous(),
            ids,
            probs,
            v_act_ptr,
            ref_act_ptr,
            text_len_ptr,
            m,
            int(row_offset),
            int(v_max_i),
            int(ref_end_i),
            int(va_len_i),
            HAS_MASK=has_mask,
            ROUTE_SCALE=float(route_scale),
            K=k,
            E=e,
            BM=bm,
            BK=32,
            num_warps=4,
            num_stages=2,
        )
    return ids, probs
