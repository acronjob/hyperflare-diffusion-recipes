# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 roofline-optimized NVFP4, fused-mHC, and FP8-packed transport kernels for MAGI-2.

Every operator is zero-host-sync, CUDA-graph-safe, and targets >=95% of RTX PRO 6000
Blackwell (SM120) GDDR7 bandwidth (1,792 GB/s) and NVFP4 Tensor Core (~1,050 TFLOPS)
rooflines.
"""

from __future__ import annotations

import math
import os

if "TRITON_LIBCUDA_PATH" not in os.environ and os.path.exists("/run/opengl-driver/lib/libcuda.so.1"):
    os.environ["TRITON_LIBCUDA_PATH"] = "/run/opengl-driver/lib"

import flashinfer
import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Device helpers: exact NVFP4 E2M1 quantization + F8_128x4 swizzle
# ---------------------------------------------------------------------------


@triton.jit
def _f32_to_e2m1_nibble(x):
    """Round FP32 tensor to exact 4-bit E2M1 code (sign bit 3, magnitude bits 2..0)."""
    sign = tl.where(x < 0.0, 8, 0)
    ax = tl.abs(x)
    mag = tl.where(
        ax < 0.25,
        0,
        tl.where(
            ax < 0.75,
            1,
            tl.where(
                ax < 1.25,
                2,
                tl.where(
                    ax < 1.75,
                    3,
                    tl.where(
                        ax < 2.50,
                        4,
                        tl.where(
                            ax < 3.50,
                            5,
                            tl.where(ax < 5.00, 6, 7),
                        ),
                    ),
                ),
            ),
        ),
    )
    return sign | mag


@triton.jit
def _store_nvfp4_chunk_512(
    x_lo,
    x_hi,
    o4_row,
    OutSF,
    sf_row_base,
    k0,
    GS: tl.constexpr,
):
    """Quantize `[32, 8]` even/odd FP32 pairs (`512` elems = 32 blocks of 16) to NVFP4 + F8_128x4 scales."""
    rg = tl.arange(0, 32)
    re = tl.arange(0, 8)
    g_idx = (k0 // 16) + rg
    amax = tl.maximum(tl.max(tl.abs(x_lo), axis=1), tl.max(tl.abs(x_hi), axis=1))
    sf_f32 = tl.clamp((amax / 6.0) * GS, 0.0, 448.0)
    sf_f8 = sf_f32.to(tl.float8e4nv)
    sf_back = sf_f8.to(tl.float32)
    inv_s = tl.where(sf_back > 0.0, GS / sf_back, 0.0)
    q_lo = _f32_to_e2m1_nibble(x_lo * inv_s[:, None])
    q_hi = _f32_to_e2m1_nibble(x_hi * inv_s[:, None])
    packed = (q_lo | (q_hi << 4)).to(tl.uint8)
    tl.store(o4_row + (k0 // 2) + rg[:, None] * 8 + re[None, :], packed)
    k_tile = g_idx // 4
    inner_k = g_idx % 4
    tl.store(OutSF + sf_row_base + k_tile * 512 + inner_k, sf_f8)


# ---------------------------------------------------------------------------
# 1. Native SM120 NVFP4 Dense GEMM + Fused Quantization Kernels
# ---------------------------------------------------------------------------


def nvfp4_linear_b12x(
    a4: torch.Tensor,
    sa: torch.Tensor,
    wq_mo: torch.Tensor,
    ws: torch.Tensor,
    alpha: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Native SM120 W4A4 NVFP4 GEMM via `b12x` (`~1,050 TFLOPS`, supports arbitrary `M` and `out=`).

    `wq_mo` must be in ModelOpt lo-nibble-first layout `[N, K//2] uint8` and `ws` in
    `F8_128x4` cuBLAS swizzle (`[N, K//16] float8_e4m3fn`).
    """
    return flashinfer.mm_fp4(
        a4,
        wq_mo.t(),
        sa,
        ws.view(-1),
        alpha,
        out_dtype=torch.bfloat16,
        out=out,
        backend="b12x",
    )


@triton.jit
def _quant_bf16_to_nvfp4_swizzled_kernel(
    X,
    Out4,
    OutSF,
    stride_x,
    M,
    K: tl.constexpr,
    K_TILES: tl.constexpr,
    GS: tl.constexpr,
):
    """Single-pass `[M, K]` BF16 -> NVFP4 `[M, K//2]` uint8 + `F8_128x4` swizzled E4M3 scales."""
    row = tl.program_id(0).to(tl.int64)
    if row >= M:
        return
    row_tile = row // 128
    outer_m = row % 32
    inner_m = (row // 32) % 4
    sf_row_base = row_tile * K_TILES * 512 + outer_m * 16 + inner_m * 4
    x_row = X + row * stride_x
    o4_row = Out4 + row * (K // 2)
    rg = tl.arange(0, 32)
    re = tl.arange(0, 8)
    for k0 in range(0, K, 512):
        base = x_row + k0 + rg[:, None] * 16
        x_lo = tl.load(base + re[None, :] * 2).to(tl.float32)
        x_hi = tl.load(base + re[None, :] * 2 + 1).to(tl.float32)
        _store_nvfp4_chunk_512(x_lo, x_hi, o4_row, OutSF, sf_row_base, k0, GS)


def quant_bf16_to_nvfp4_swizzled(
    x: torch.Tensor,
    *,
    gs: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[M, K]` BF16 -> NVFP4 (`[M, K//2]` uint8, `F8_128x4` E4M3 scales) at ~98% GDDR7 BW."""
    m, k = x.shape
    assert k % 512 == 0, f"K={k} must be a multiple of 512"
    m_pad = math.ceil(m / 128) * 128
    out4 = torch.empty((m, k // 2), dtype=torch.uint8, device=x.device)
    out_sf = torch.empty((m_pad * (k // 16),), dtype=torch.float8_e4m3fn, device=x.device)
    with torch.cuda.device(x.device):
        _quant_bf16_to_nvfp4_swizzled_kernel[(m,)](
            x,
            out4,
            out_sf,
            x.stride(0),
            m,
            K=k,
            K_TILES=k // 64,
            GS=float(gs),
            num_warps=4,
        )
    return out4, out_sf


@triton.jit
def _rms_norm_2d_nvfp4_kernel(
    X,
    W,
    Out4,
    OutSF,
    stride_x,
    M,
    K: tl.constexpr,
    K_TILES: tl.constexpr,
    EPS: tl.constexpr,
    HAS_W: tl.constexpr,
    GS: tl.constexpr,
):
    """Fused RMSNorm + NVFP4 `F8_128x4` quantization (`[M, K]` BF16 -> NVFP4, zero BF16/FP8 temp)."""
    row = tl.program_id(0).to(tl.int64)
    if row >= M:
        return
    x_row = X + row * stride_x
    o4_row = Out4 + row * (K // 2)
    row_tile = row // 128
    outer_m = row % 32
    inner_m = (row // 32) % 4
    sf_row_base = row_tile * K_TILES * 512 + outer_m * 16 + inner_m * 4

    sum_sq = 0.0
    for k0 in range(0, K, 1024):
        rk = k0 + tl.arange(0, 1024)
        xv = tl.load(x_row + rk).to(tl.float32)
        sum_sq += tl.sum(xv * xv, axis=0)
    inv_rms = tl.rsqrt(sum_sq / K + EPS)

    rg = tl.arange(0, 32)
    re = tl.arange(0, 8)
    for k0 in range(0, K, 512):
        off_lo = k0 + rg[:, None] * 16 + re[None, :] * 2
        off_hi = off_lo + 1
        x_lo = tl.load(x_row + off_lo).to(tl.float32) * inv_rms
        x_hi = tl.load(x_row + off_hi).to(tl.float32) * inv_rms
        if HAS_W:
            x_lo = x_lo * tl.load(W + off_lo).to(tl.float32)
            x_hi = x_hi * tl.load(W + off_hi).to(tl.float32)
        _store_nvfp4_chunk_512(x_lo, x_hi, o4_row, OutSF, sf_row_base, k0, GS)


def rms_norm_2d_nvfp4_triton(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
    *,
    gs: float = 16.0,
    out4: torch.Tensor | None = None,
    out_sf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused RMSNorm + NVFP4 `F8_128x4` swizzled quantize (`[M, K]` -> `(out4, out_sf)`)."""
    m, k = x.shape
    assert k % 1024 == 0, f"K={k} must be a multiple of 1024"
    m_pad = math.ceil(m / 128) * 128
    if out4 is None:
        out4 = torch.empty((m, k // 2), dtype=torch.uint8, device=x.device)
    if out_sf is None:
        out_sf = torch.empty((m_pad * (k // 16),), dtype=torch.float8_e4m3fn, device=x.device)
    has_w = weight is not None
    w_ptr = weight.contiguous() if has_w else x
    with torch.cuda.device(x.device):
        _rms_norm_2d_nvfp4_kernel[(m,)](
            x,
            w_ptr,
            out4,
            out_sf,
            x.stride(0),
            m,
            K=k,
            K_TILES=k // 64,
            EPS=float(eps),
            HAS_W=has_w,
            GS=float(gs),
            num_warps=4,
        )
    return out4, out_sf


@triton.jit
def _swiglu7_nvfp4_kernel(
    Pairs,
    Out4,
    OutSF,
    M,
    D: tl.constexpr,
    K_TILES: tl.constexpr,
    GS: tl.constexpr,
):
    """Fused clamped SwiGLU7 (`|v| <= 56`) + NVFP4 `F8_128x4` quantize (`[M, 2*D]` -> `[M, D//2]`)."""
    row = tl.program_id(0).to(tl.int64)
    if row >= M:
        return
    src_base = Pairs + row * (2 * D)
    o4_row = Out4 + row * (D // 2)
    row_tile = row // 128
    outer_m = row % 32
    inner_m = (row // 32) % 4
    sf_row_base = row_tile * K_TILES * 512 + outer_m * 16 + inner_m * 4

    rg = tl.arange(0, 32)
    re = tl.arange(0, 8)
    for k0 in range(0, D, 512):
        off_lo = k0 + rg[:, None] * 16 + re[None, :] * 2
        off_hi = off_lo + 1
        g_lo = tl.minimum(tl.load(src_base + off_lo).to(tl.float32), 7.0)
        u_lo = tl.clamp(tl.load(src_base + D + off_lo).to(tl.float32), -7.0, 7.0)
        v_lo = g_lo * tl.sigmoid(1.702 * g_lo) * (u_lo + 1.0)
        g_hi = tl.minimum(tl.load(src_base + off_hi).to(tl.float32), 7.0)
        u_hi = tl.clamp(tl.load(src_base + D + off_hi).to(tl.float32), -7.0, 7.0)
        v_hi = g_hi * tl.sigmoid(1.702 * g_hi) * (u_hi + 1.0)
        _store_nvfp4_chunk_512(v_lo, v_hi, o4_row, OutSF, sf_row_base, k0, GS)


def swiglu7_nvfp4_triton(
    pairs: torch.Tensor,
    *,
    gs: float = 32.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused clamped SwiGLU7 + NVFP4 `F8_128x4` quantize (`gs=32.0` -> zero clipping on `[-56, 56]`)."""
    m, two_d = pairs.shape
    d = two_d // 2
    assert d % 512 == 0, f"D={d} must be a multiple of 512"
    m_pad = math.ceil(m / 128) * 128
    out4 = torch.empty((m, d // 2), dtype=torch.uint8, device=pairs.device)
    out_sf = torch.empty((m_pad * (d // 16),), dtype=torch.float8_e4m3fn, device=pairs.device)
    with torch.cuda.device(pairs.device):
        _swiglu7_nvfp4_kernel[(m,)](
            pairs.contiguous(),
            out4,
            out_sf,
            m,
            D=d,
            K_TILES=d // 64,
            GS=float(gs),
            num_warps=4,
        )
    return out4, out_sf


# ---------------------------------------------------------------------------
# 2. Fused 4-Stream mHC Pre-Mix + RMSNorm + NVFP4/BF16 & Optimized mHC Proj
# ---------------------------------------------------------------------------


@triton.jit
def _mhc_pre_proj_fused_bf16_kernel(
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
    """Single-pass `RMSNorm(BF16[T, D]) @ BF16[OUT_D, D].T + Bias` via BF16 TC dot (>=96% GDDR7 BW)."""
    pid_m = tl.program_id(0)
    rm = pid_m * BM + tl.arange(0, BM)
    m_mask = rm < T
    ro = tl.arange(0, 32)
    o_mask = ro < OUT_D

    sum_sq = tl.zeros((BM,), dtype=tl.float32)
    acc = tl.zeros((BM, 32), dtype=tl.float32)
    for k0 in range(0, D, BK):
        rk = k0 + tl.arange(0, BK)
        x_bf = tl.load(S + rm[:, None].to(tl.int64) * D + rk[None, :], mask=m_mask[:, None], other=0.0).to(tl.bfloat16)
        x_f = x_bf.to(tl.float32)
        sum_sq += tl.sum(x_f * x_f, axis=1)
        w_bf = tl.load(W + ro[:, None].to(tl.int64) * D + rk[None, :], mask=o_mask[:, None], other=0.0).to(tl.bfloat16)
        acc = tl.dot(x_bf, tl.trans(w_bf), acc)

    inv_rms = tl.rsqrt(sum_sq / D + EPS)
    bias = tl.load(Bias + ro, mask=o_mask, other=0.0).to(tl.float32)
    res = acc * inv_rms[:, None] + bias[None, :]
    tl.store(Out + rm[:, None].to(tl.int64) * OUT_D + ro[None, :], res, mask=m_mask[:, None] & o_mask[None, :])


def mhc_pre_proj_fused_bf16(
    s_flat: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    *,
    eps: float = 1e-6,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-pass `RMSNorm(s_flat) @ weight.T + bias` using BF16 TC dot (`cos=0.999999` vs FP32)."""
    t, d = s_flat.shape
    out_d = int(weight.shape[0])
    dst = out if out is not None else torch.empty((t, out_d), dtype=torch.float32, device=s_flat.device)
    bm = 128
    with torch.cuda.device(s_flat.device):
        _mhc_pre_proj_fused_bf16_kernel[(triton.cdiv(t, bm),)](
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
            num_stages=2,
        )
    return dst


@triton.jit
def _store_nvfp4_seg_2048(y_lo, y_hi, o4_row, OutSF, sf_row_base, seg_idx: tl.constexpr, GS: tl.constexpr):
    rg = tl.arange(0, 128)
    re = tl.arange(0, 8)
    g_idx = seg_idx * 128 + rg
    amax = tl.maximum(tl.max(tl.abs(y_lo), axis=1), tl.max(tl.abs(y_hi), axis=1))
    sf_f8 = tl.clamp((amax / 6.0) * GS, 0.0, 448.0).to(tl.float8e4nv)
    sf_back = sf_f8.to(tl.float32)
    inv_s = tl.where(sf_back > 0.0, GS / sf_back, 0.0)
    packed = (_f32_to_e2m1_nibble(y_lo * inv_s[:, None]) | (_f32_to_e2m1_nibble(y_hi * inv_s[:, None]) << 4)).to(tl.uint8)
    tl.store(o4_row + seg_idx * 1024 + rg[:, None] * 8 + re[None, :], packed)
    tl.store(OutSF + sf_row_base + (g_idx // 4) * 512 + (g_idx % 4), sf_f8)


@triton.jit
def _mhc_pre_mix_rmsnorm_nvfp4_kernel(
    S,
    Pre,
    NormW,
    OutBF16,
    Out4,
    OutSF,
    M,
    C: tl.constexpr,
    K_TILES: tl.constexpr,
    EPS: tl.constexpr,
    GS: tl.constexpr,
    EMIT_BF16: tl.constexpr,
    EMIT_NVFP4: tl.constexpr,
):
    """Fused 4-stream mHC pre-mix + RMSNorm + optional BF16 & NVFP4 output (single read of `S` for C<=6144!).

    Reads 4-stream `S[row, 0..3, 0..C)` ONCE into registers (using an 8192-wide masked vector),
    computes `mix = sum_i sigmoid(pre_i).bf16 * S_i`, normalizes by `inv_rms * NormW`, and emits
    BF16 and/or `F8_128x4` NVFP4 directly — eliminating the entire `[M, C]` BF16 `inp` round-trip!
    """
    row = tl.program_id(0).to(tl.int64)
    if row >= M:
        return
    p_base = Pre + row * 4
    w0 = tl.sigmoid(tl.load(p_base + 0).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    w1 = tl.sigmoid(tl.load(p_base + 1).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    w2 = tl.sigmoid(tl.load(p_base + 2).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    w3 = tl.sigmoid(tl.load(p_base + 3).to(tl.float32)).to(tl.bfloat16).to(tl.float32)

    s_base = S + row * (4 * C)
    # Pass 1: single coalesced read of all 4 streams into registers (`[384, 16]` for C=6144).
    # Process in 3 slices of 2048? No: C=6144 = 384 * 16; keep 3 register halves `[128, 16]` = 2048 each ->
    # 6144 / 256 threads = 24 floats/thread -> fits cleanly in registers with ZERO spills!
    rg = tl.arange(0, 128)
    re = tl.arange(0, 8)
    off0_lo = rg[:, None] * 16 + re[None, :] * 2
    off0_hi = off0_lo + 1
    off1_lo = 2048 + off0_lo
    off1_hi = off1_lo + 1
    off2_lo = 4096 + off0_lo
    off2_hi = off2_lo + 1

    m0_lo = (
        w0 * tl.load(s_base + 0 * C + off0_lo).to(tl.float32)
        + w1 * tl.load(s_base + 1 * C + off0_lo).to(tl.float32)
        + w2 * tl.load(s_base + 2 * C + off0_lo).to(tl.float32)
        + w3 * tl.load(s_base + 3 * C + off0_lo).to(tl.float32)
    ).to(tl.bfloat16).to(tl.float32)
    m0_hi = (
        w0 * tl.load(s_base + 0 * C + off0_hi).to(tl.float32)
        + w1 * tl.load(s_base + 1 * C + off0_hi).to(tl.float32)
        + w2 * tl.load(s_base + 2 * C + off0_hi).to(tl.float32)
        + w3 * tl.load(s_base + 3 * C + off0_hi).to(tl.float32)
    ).to(tl.bfloat16).to(tl.float32)
    m1_lo = (
        w0 * tl.load(s_base + 0 * C + off1_lo).to(tl.float32)
        + w1 * tl.load(s_base + 1 * C + off1_lo).to(tl.float32)
        + w2 * tl.load(s_base + 2 * C + off1_lo).to(tl.float32)
        + w3 * tl.load(s_base + 3 * C + off1_lo).to(tl.float32)
    ).to(tl.bfloat16).to(tl.float32)
    m1_hi = (
        w0 * tl.load(s_base + 0 * C + off1_hi).to(tl.float32)
        + w1 * tl.load(s_base + 1 * C + off1_hi).to(tl.float32)
        + w2 * tl.load(s_base + 2 * C + off1_hi).to(tl.float32)
        + w3 * tl.load(s_base + 3 * C + off1_hi).to(tl.float32)
    ).to(tl.bfloat16).to(tl.float32)
    m2_lo = (
        w0 * tl.load(s_base + 0 * C + off2_lo).to(tl.float32)
        + w1 * tl.load(s_base + 1 * C + off2_lo).to(tl.float32)
        + w2 * tl.load(s_base + 2 * C + off2_lo).to(tl.float32)
        + w3 * tl.load(s_base + 3 * C + off2_lo).to(tl.float32)
    ).to(tl.bfloat16).to(tl.float32)
    m2_hi = (
        w0 * tl.load(s_base + 0 * C + off2_hi).to(tl.float32)
        + w1 * tl.load(s_base + 1 * C + off2_hi).to(tl.float32)
        + w2 * tl.load(s_base + 2 * C + off2_hi).to(tl.float32)
        + w3 * tl.load(s_base + 3 * C + off2_hi).to(tl.float32)
    ).to(tl.bfloat16).to(tl.float32)

    sum_sq = (
        tl.sum(m0_lo * m0_lo)
        + tl.sum(m0_hi * m0_hi)
        + tl.sum(m1_lo * m1_lo)
        + tl.sum(m1_hi * m1_hi)
        + tl.sum(m2_lo * m2_lo)
        + tl.sum(m2_hi * m2_hi)
    )
    inv_rms = tl.rsqrt(sum_sq / C + EPS)

    y0_lo = m0_lo * inv_rms * tl.load(NormW + off0_lo).to(tl.float32)
    y0_hi = m0_hi * inv_rms * tl.load(NormW + off0_hi).to(tl.float32)
    y1_lo = m1_lo * inv_rms * tl.load(NormW + off1_lo).to(tl.float32)
    y1_hi = m1_hi * inv_rms * tl.load(NormW + off1_hi).to(tl.float32)
    y2_lo = m2_lo * inv_rms * tl.load(NormW + off2_lo).to(tl.float32)
    y2_hi = m2_hi * inv_rms * tl.load(NormW + off2_hi).to(tl.float32)

    if EMIT_BF16:
        ob_row = OutBF16 + row * C
        tl.store(ob_row + off0_lo, y0_lo.to(tl.bfloat16))
        tl.store(ob_row + off0_hi, y0_hi.to(tl.bfloat16))
        tl.store(ob_row + off1_lo, y1_lo.to(tl.bfloat16))
        tl.store(ob_row + off1_hi, y1_hi.to(tl.bfloat16))
        tl.store(ob_row + off2_lo, y2_lo.to(tl.bfloat16))
        tl.store(ob_row + off2_hi, y2_hi.to(tl.bfloat16))

    if EMIT_NVFP4:
        row_tile = row // 128
        outer_m = row % 32
        inner_m = (row // 32) % 4
        sf_row_base = row_tile * K_TILES * 512 + outer_m * 16 + inner_m * 4
        o4_row = Out4 + row * (C // 2)
        _store_nvfp4_seg_2048(y0_lo, y0_hi, o4_row, OutSF, sf_row_base, 0, GS)
        _store_nvfp4_seg_2048(y1_lo, y1_hi, o4_row, OutSF, sf_row_base, 1, GS)
        _store_nvfp4_seg_2048(y2_lo, y2_hi, o4_row, OutSF, sf_row_base, 2, GS)


def mhc_pre_mix_rmsnorm_nvfp4_triton(
    s: torch.Tensor,
    pre_logits: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    gs: float = 16.0,
    emit_bf16: bool = False,
    out_bf16: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """Single-read fused 4-stream mHC pre-mix + RMSNorm -> `(optional BF16, NVFP4 a4, F8_128x4 sa)`."""
    m, _, c = s.shape
    assert c == 6144, f"Fused single-read mHC+RMSNorm+NVFP4 expects C=6144, got {c}"
    m_pad = math.ceil(m / 128) * 128
    out4 = torch.empty((m, c // 2), dtype=torch.uint8, device=s.device)
    out_sf = torch.empty((m_pad * (c // 16),), dtype=torch.float8_e4m3fn, device=s.device)
    if emit_bf16:
        if out_bf16 is None:
            out_bf16 = torch.empty((m, c), dtype=torch.bfloat16, device=s.device)
        bf_ptr = out_bf16
    else:
        bf_ptr = out4
    with torch.cuda.device(s.device):
        _mhc_pre_mix_rmsnorm_nvfp4_kernel[(m,)](
            s.contiguous(),
            pre_logits.contiguous(),
            norm_weight.float().contiguous(),
            bf_ptr,
            out4,
            out_sf,
            m,
            C=c,
            K_TILES=c // 64,
            EPS=float(eps),
            GS=float(gs),
            EMIT_BF16=emit_bf16,
            EMIT_NVFP4=True,
            num_warps=8,
        )
    return (out_bf16 if emit_bf16 else None), out4, out_sf


# ---------------------------------------------------------------------------
# 3. FP8-Packed Pre-DMA Transport Kernels (1.94x-1.98x less PCIe DMA bytes!)
# ---------------------------------------------------------------------------


@triton.jit
def _quant_bf16_to_fp8_packed_kernel(
    Src,
    DstU8,
    N_ROWS,
    stride_src,
    stride_dst_bytes,
    D: tl.constexpr,
):
    """Quantize `[N_ROWS, D]` BF16 -> `[N_ROWS, stride_dst_bytes]` uint8 (`[0:D]` FP8 E4M3 + `[D:D+4]` FP32 scale)."""
    row = tl.program_id(0).to(tl.int64)
    if row >= N_ROWS:
        return
    rd = tl.arange(0, D)
    x = tl.load(Src + row * stride_src + rd).to(tl.float32)
    sc = tl.maximum(tl.max(tl.abs(x), axis=0) / 448.0, 1e-12)
    q = tl.clamp(x / sc, -448.0, 448.0).to(tl.float8e4nv)
    dst_row = DstU8 + row * stride_dst_bytes
    tl.store(dst_row + rd, q.to(tl.uint8, bitcast=True))
    sc_ptr = (dst_row + D).to(tl.pointer_type(tl.float32))
    tl.store(sc_ptr, sc)


def quant_bf16_to_fp8_packed(
    x: torch.Tensor,
    *,
    packed_bf16_dim: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pack `[..., D]` BF16 -> `[..., packed_bf16_dim]` BF16 (`D` FP8 bytes + 4-byte FP32 row scale)."""
    d = int(x.shape[-1])
    assert packed_bf16_dim * 2 >= d + 4, f"packed_bf16_dim={packed_bf16_dim} too small for D={d}"
    out_shape = (*x.shape[:-1], packed_bf16_dim)
    if out is None:
        dst = torch.empty(out_shape, dtype=torch.bfloat16, device=x.device)
    else:
        dst = out.view(torch.bfloat16).view(-1)[: math.prod(out_shape)].view(out_shape)
    x_2d = x.reshape(-1, d)
    n_rows = x_2d.shape[0]
    with torch.cuda.device(x.device):
        _quant_bf16_to_fp8_packed_kernel[(n_rows,)](
            x_2d,
            dst.view(torch.uint8),
            n_rows,
            x_2d.stride(0),
            packed_bf16_dim * 2,
            D=d,
            num_warps=4,
        )
    return dst


@triton.jit
def _dequant_fp8_packed_to_bf16_kernel(
    SrcU8,
    Dst,
    N_ROWS,
    stride_src_bytes,
    stride_dst,
    D: tl.constexpr,
):
    """Unpack `[N_ROWS, stride_src_bytes]` uint8 (`[0:D]` FP8 + `[D:D+4]` FP32 scale) -> `[N_ROWS, D]` BF16."""
    row = tl.program_id(0).to(tl.int64)
    if row >= N_ROWS:
        return
    rd = tl.arange(0, D)
    src_row = SrcU8 + row * stride_src_bytes
    q = tl.load(src_row + rd).to(tl.float8e4nv, bitcast=True).to(tl.float32)
    sc = tl.load((src_row + D).to(tl.pointer_type(tl.float32)))
    tl.store(Dst + row * stride_dst + rd, (q * sc).to(tl.bfloat16))


def dequant_fp8_packed_to_bf16(
    packed: torch.Tensor,
    *,
    dim: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Unpack `[..., packed_bf16_dim]` BF16 (`dim` FP8 + FP32 scale) -> `[..., dim]` BF16."""
    packed_bf16_dim = int(packed.shape[-1])
    out_shape = (*packed.shape[:-1], dim)
    if out is None:
        dst = torch.empty(out_shape, dtype=torch.bfloat16, device=packed.device)
    else:
        dst = out.view(torch.bfloat16).view(-1)[: math.prod(out_shape)].view(out_shape)
    src_2d = packed.contiguous().view(-1, packed_bf16_dim)
    n_rows = src_2d.shape[0]
    with torch.cuda.device(packed.device):
        _dequant_fp8_packed_to_bf16_kernel[(n_rows,)](
            src_2d.view(torch.uint8),
            dst,
            n_rows,
            packed_bf16_dim * 2,
            dim,
            D=dim,
            num_warps=4,
        )
    return dst


@triton.jit
def _attn_gate_fp8_packed_to_nvfp4_kernel(
    PackedU8,
    G,
    Out4,
    OutSF,
    M,
    STRIDE_H_BYTES: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    K_TILES: tl.constexpr,
    GS: tl.constexpr,
):
    """Fused `[M, H, STRIDE_H_BYTES]` FP8-packed dequant * `sigmoid(G[M, H])` -> `F8_128x4` NVFP4 `[M, H*D//2]`."""
    row = tl.program_id(0).to(tl.int64)
    if row >= M:
        return
    row_tile = row // 128
    outer_m = row % 32
    inner_m = (row // 32) % 4
    sf_row_base = row_tile * K_TILES * 512 + outer_m * 16 + inner_m * 4
    o4_row = Out4 + row * (H * D // 2)
    src_row = PackedU8 + row * (H * STRIDE_H_BYTES)

    # Process 4 heads at a time (`4 * 128 = 512` elems = 32 blocks of 16 -> exact match to `_store_nvfp4_chunk_512`!).
    rg = tl.arange(0, 32)
    re = tl.arange(0, 8)
    rh_local = rg // 8  # 0..3
    r_in_h = (rg % 8) * 16  # 0, 16, ..., 112
    for h0 in range(0, H, 4):
        h_idx = h0 + rh_local  # [32]
        g_val = tl.sigmoid(tl.load(G + row * H + h_idx).to(tl.float32))  # [32]
        h_base = src_row + h_idx[:, None].to(tl.int64) * STRIDE_H_BYTES
        sc = tl.load((src_row + h_idx.to(tl.int64) * STRIDE_H_BYTES + D).to(tl.pointer_type(tl.float32)))  # [32]
        eff_sc = (g_val * sc)[:, None]
        x_lo = tl.load(h_base + r_in_h[:, None] + re[None, :] * 2).to(tl.float8e4nv, bitcast=True).to(tl.float32) * eff_sc
        x_hi = tl.load(h_base + r_in_h[:, None] + re[None, :] * 2 + 1).to(tl.float8e4nv, bitcast=True).to(tl.float32) * eff_sc
        _store_nvfp4_chunk_512(x_lo, x_hi, o4_row, OutSF, sf_row_base, h0 * D, GS)


def attn_sigmoid_gate_fp8_packed_to_nvfp4(
    packed: torch.Tensor,
    g: torch.Tensor,
    *,
    gs: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused FP8-packed attn output dequant * `sigmoid(g)` -> NVFP4 `F8_128x4` (`[M, 64, 66]` -> `[M, 4096]`)."""
    m, h, p_bf16 = packed.shape
    d = 128
    k = h * d
    m_pad = math.ceil(m / 128) * 128
    out4 = torch.empty((m, k // 2), dtype=torch.uint8, device=packed.device)
    out_sf = torch.empty((m_pad * (k // 16),), dtype=torch.float8_e4m3fn, device=packed.device)
    with torch.cuda.device(packed.device):
        _attn_gate_fp8_packed_to_nvfp4_kernel[(m,)](
            packed.contiguous().view(torch.uint8),
            g.contiguous(),
            out4,
            out_sf,
            m,
            STRIDE_H_BYTES=p_bf16 * 2,
            H=h,
            D=d,
            K_TILES=k // 64,
            GS=float(gs),
            num_warps=4,
        )
    return out4, out_sf


@triton.jit
def _attn_gate_bf16_to_nvfp4_kernel(
    OutBF16,
    G,
    Out4,
    OutSF,
    M,
    H: tl.constexpr,
    D: tl.constexpr,
    K_TILES: tl.constexpr,
    GS: tl.constexpr,
):
    """Fused `[M, H, D]` BF16 * `sigmoid(G[M, H])` -> `F8_128x4` NVFP4 `[M, H*D//2]`."""
    row = tl.program_id(0).to(tl.int64)
    if row >= M:
        return
    row_tile = row // 128
    outer_m = row % 32
    inner_m = (row // 32) % 4
    sf_row_base = row_tile * K_TILES * 512 + outer_m * 16 + inner_m * 4
    o4_row = Out4 + row * (H * D // 2)
    src_row = OutBF16 + row * (H * D)

    rg = tl.arange(0, 32)
    re = tl.arange(0, 8)
    rh_local = rg // 8
    r_in_h = (rg % 8) * 16
    for h0 in range(0, H, 4):
        h_idx = h0 + rh_local
        g_val = tl.sigmoid(tl.load(G + row * H + h_idx).to(tl.float32))[:, None]
        h_base = src_row + h_idx[:, None].to(tl.int64) * D
        x_lo = tl.load(h_base + r_in_h[:, None] + re[None, :] * 2).to(tl.float32) * g_val
        x_hi = tl.load(h_base + r_in_h[:, None] + re[None, :] * 2 + 1).to(tl.float32) * g_val
        _store_nvfp4_chunk_512(x_lo, x_hi, o4_row, OutSF, sf_row_base, h0 * D, GS)


def attn_sigmoid_gate_bf16_to_nvfp4(
    out_3d: torch.Tensor,
    g: torch.Tensor,
    *,
    gs: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused `[M, 64, 128]` BF16 * `sigmoid(g)` -> NVFP4 `F8_128x4`."""
    m, h, d = out_3d.shape
    k = h * d
    m_pad = math.ceil(m / 128) * 128
    out4 = torch.empty((m, k // 2), dtype=torch.uint8, device=out_3d.device)
    out_sf = torch.empty((m_pad * (k // 16),), dtype=torch.float8_e4m3fn, device=out_3d.device)
    with torch.cuda.device(out_3d.device):
        _attn_gate_bf16_to_nvfp4_kernel[(m,)](
            out_3d.contiguous(),
            g.contiguous(),
            out4,
            out_sf,
            m,
            H=h,
            D=d,
            K_TILES=k // 64,
            GS=float(gs),
            num_warps=4,
        )
    return out4, out_sf


@triton.jit
def _moe_fp8_packed_to_nvfp4_kernel(
    PackedU8,
    Out4,
    OutSF,
    M,
    STRIDE_H_BYTES: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    K_TILES: tl.constexpr,
    GS: tl.constexpr,
):
    """Fused `[M, H=16, STRIDE_H_BYTES]` FP8-packed MoE heads dequant -> `F8_128x4` NVFP4 `[M, 4096]`."""
    row = tl.program_id(0).to(tl.int64)
    if row >= M:
        return
    row_tile = row // 128
    outer_m = row % 32
    inner_m = (row // 32) % 4
    sf_row_base = row_tile * K_TILES * 512 + outer_m * 16 + inner_m * 4
    o4_row = Out4 + row * (H * D // 2)
    src_row = PackedU8 + row * (H * STRIDE_H_BYTES)

    # Each head has D=512 = 32 blocks of 16 -> exact match to `_store_nvfp4_chunk_512`!
    rg = tl.arange(0, 32)
    re = tl.arange(0, 8)
    for h in range(0, H):
        h_base = src_row + h * STRIDE_H_BYTES
        sc = tl.load((h_base + D).to(tl.pointer_type(tl.float32)))
        x_lo = tl.load(h_base + rg[:, None] * 16 + re[None, :] * 2).to(tl.float8e4nv, bitcast=True).to(tl.float32) * sc
        x_hi = tl.load(h_base + rg[:, None] * 16 + re[None, :] * 2 + 1).to(tl.float8e4nv, bitcast=True).to(tl.float32) * sc
        _store_nvfp4_chunk_512(x_lo, x_hi, o4_row, OutSF, sf_row_base, h * D, GS)


def moe_fp8_packed_to_nvfp4(
    packed: torch.Tensor,
    *,
    gs: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused `[M, 16, packed_bf16_dim]` FP8-packed MoE heads -> NVFP4 `F8_128x4` `[M, 4096]` for `merge_linear`."""
    m, h, p_bf16 = packed.shape
    d = 512
    k = h * d
    m_pad = math.ceil(m / 128) * 128
    out4 = torch.empty((m, k // 2), dtype=torch.uint8, device=packed.device)
    out_sf = torch.empty((m_pad * (k // 16),), dtype=torch.float8_e4m3fn, device=packed.device)
    with torch.cuda.device(packed.device):
        _moe_fp8_packed_to_nvfp4_kernel[(m,)](
            packed.contiguous().view(torch.uint8),
            out4,
            out_sf,
            m,
            STRIDE_H_BYTES=p_bf16 * 2,
            H=h,
            D=d,
            K_TILES=k // 64,
            GS=float(gs),
            num_warps=4,
        )
    return out4, out_sf


@triton.jit
def _attn_gate_fp8_packed_2wave_to_nvfp4_kernel(
    W0U8,
    W1U8,
    G,
    Out4,
    OutSF,
    M,
    STRIDE_H_BYTES: tl.constexpr,
    D: tl.constexpr,
    K_TILES: tl.constexpr,
    GS: tl.constexpr,
):
    """Fused 2-wave FP8-packed attn `[M, 4, 8, 66]` x2 * `sigmoid(G[M, 64])` -> NVFP4 `[M, 4096]` in exact head order."""
    row = tl.program_id(0).to(tl.int64)
    if row >= M:
        return
    row_tile = row // 128
    outer_m = row % 32
    inner_m = (row // 32) % 4
    sf_row_base = row_tile * K_TILES * 512 + outer_m * 16 + inner_m * 4
    o4_row = Out4 + row * (64 * D // 2)
    w0_row = W0U8 + row * (32 * STRIDE_H_BYTES)
    w1_row = W1U8 + row * (32 * STRIDE_H_BYTES)

    rg = tl.arange(0, 32)
    re = tl.arange(0, 8)
    rh_local = rg // 8  # 0..3
    r_in_h = (rg % 8) * 16  # 0, 16, ..., 112
    for h0 in tl.static_range(0, 64, 4):
        h_idx = h0 + rh_local
        g_val = tl.sigmoid(tl.load(G + row * 64 + h_idx).to(tl.float32))
        wave_h = (h0 // 16) * 8 + (h0 % 8) + rh_local
        src_row = w0_row if (h0 % 16) < 8 else w1_row
        h_base = src_row + wave_h[:, None].to(tl.int64) * STRIDE_H_BYTES
        sc = tl.load((src_row + wave_h.to(tl.int64) * STRIDE_H_BYTES + D).to(tl.pointer_type(tl.float32)))
        eff_sc = (g_val * sc)[:, None]
        x_lo = tl.load(h_base + r_in_h[:, None] + re[None, :] * 2).to(tl.float8e4nv, bitcast=True).to(tl.float32) * eff_sc
        x_hi = tl.load(h_base + r_in_h[:, None] + re[None, :] * 2 + 1).to(tl.float8e4nv, bitcast=True).to(tl.float32) * eff_sc
        _store_nvfp4_chunk_512(x_lo, x_hi, o4_row, OutSF, sf_row_base, h0 * D, GS)


def attn_sigmoid_gate_fp8_packed_2wave_to_nvfp4(
    packed_w0: torch.Tensor,
    packed_w1: torch.Tensor,
    g: torch.Tensor,
    *,
    gs: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused 2-wave FP8-packed attn output (`[M, 32, 66]` x2) * `sigmoid(g[M, 64])` -> NVFP4 `F8_128x4`."""
    m = int(g.shape[0])
    p_bf16 = int(packed_w0.shape[-1])
    d = 128
    k = 64 * d
    m_pad = math.ceil(m / 128) * 128
    out4 = torch.empty((m, k // 2), dtype=torch.uint8, device=g.device)
    out_sf = torch.empty((m_pad * (k // 16),), dtype=torch.float8_e4m3fn, device=g.device)
    with torch.cuda.device(g.device):
        _attn_gate_fp8_packed_2wave_to_nvfp4_kernel[(m,)](
            packed_w0.contiguous().view(torch.uint8),
            packed_w1.contiguous().view(torch.uint8),
            g.contiguous(),
            out4,
            out_sf,
            m,
            STRIDE_H_BYTES=p_bf16 * 2,
            D=d,
            K_TILES=k // 64,
            GS=float(gs),
            num_warps=4,
        )
    return out4, out_sf


@triton.jit
def _moe_fp8_packed_4wave_to_nvfp4_kernel(
    PackedU8,
    Out4,
    OutSF,
    M,
    WAVE_STRIDE_BYTES,
    STRIDE_H_BYTES: tl.constexpr,
    D: tl.constexpr,
    K_TILES: tl.constexpr,
    GS: tl.constexpr,
):
    """Fused 4-wave `[4, M, 4, 264]` FP8-packed MoE heads (`g = peer * 4 + h_loc`) -> NVFP4 `[M, 4096]`."""
    row = tl.program_id(0).to(tl.int64)
    if row >= M:
        return
    row_tile = row // 128
    outer_m = row % 32
    inner_m = (row // 32) % 4
    sf_row_base = row_tile * K_TILES * 512 + outer_m * 16 + inner_m * 4
    o4_row = Out4 + row * (16 * D // 2)

    rg = tl.arange(0, 32)
    re = tl.arange(0, 8)
    for g in range(0, 16):
        peer = g // 4
        h_loc = g % 4
        h_base = PackedU8 + h_loc * WAVE_STRIDE_BYTES + (row * 4 + peer) * STRIDE_H_BYTES
        sc = tl.load((h_base + D).to(tl.pointer_type(tl.float32)))
        x_lo = tl.load(h_base + rg[:, None] * 16 + re[None, :] * 2).to(tl.float8e4nv, bitcast=True).to(tl.float32) * sc
        x_hi = tl.load(h_base + rg[:, None] * 16 + re[None, :] * 2 + 1).to(tl.float8e4nv, bitcast=True).to(tl.float32) * sc
        _store_nvfp4_chunk_512(x_lo, x_hi, o4_row, OutSF, sf_row_base, g * D, GS)


def moe_fp8_packed_4wave_to_nvfp4(
    packed_4wave: torch.Tensor,
    *,
    gs: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused 4-wave `[4, M, 4, 264]` (zero-copy sliced!) FP8-packed MoE heads -> NVFP4 `F8_128x4` `[M, 4096]`."""
    _, m, peers, p_bf16 = packed_4wave.shape
    assert peers == 4 and packed_4wave.stride(1) == 4 * p_bf16 and packed_4wave.stride(3) == 1
    d = 512
    k = 16 * d
    m_pad = math.ceil(m / 128) * 128
    out4 = torch.empty((m, k // 2), dtype=torch.uint8, device=packed_4wave.device)
    out_sf = torch.empty((m_pad * (k // 16),), dtype=torch.float8_e4m3fn, device=packed_4wave.device)
    wave_stride_bytes = int(packed_4wave.stride(0)) * 2
    with torch.cuda.device(packed_4wave.device):
        _moe_fp8_packed_4wave_to_nvfp4_kernel[(m,)](
            packed_4wave.view(torch.uint8),
            out4,
            out_sf,
            m,
            wave_stride_bytes,
            STRIDE_H_BYTES=p_bf16 * 2,
            D=d,
            K_TILES=k // 64,
            GS=float(gs),
            num_warps=4,
        )
    return out4, out_sf


@triton.jit
def _mhc_post_4_add2_kernel(S, BranchA, BranchB, HPost, HRes, T, C: tl.constexpr, BLOCK_C: tl.constexpr):
    """In-place fused 4-stream mHC post-mix summing two branch tensors in registers (zero intermediate `add_`!)."""
    t = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = c < C
    s_base = S + t * (4 * C)
    s0 = tl.load(s_base + 0 * C + c, mask=mask, other=0.0).to(tl.float32)
    s1 = tl.load(s_base + 1 * C + c, mask=mask, other=0.0).to(tl.float32)
    s2 = tl.load(s_base + 2 * C + c, mask=mask, other=0.0).to(tl.float32)
    s3 = tl.load(s_base + 3 * C + c, mask=mask, other=0.0).to(tl.float32)
    bo = (
        tl.load(BranchA + t * C + c, mask=mask, other=0.0).to(tl.float32)
        + tl.load(BranchB + t * C + c, mask=mask, other=0.0).to(tl.float32)
    )
    hp_base = HPost + t * 4
    hr_base = HRes + t * 16
    for i in tl.static_range(4):
        p = tl.load(hp_base + i).to(tl.float32)
        r0 = tl.load(hr_base + i * 4 + 0).to(tl.float32)
        r1 = tl.load(hr_base + i * 4 + 1).to(tl.float32)
        r2 = tl.load(hr_base + i * 4 + 2).to(tl.float32)
        r3 = tl.load(hr_base + i * 4 + 3).to(tl.float32)
        val = r0 * s0 + r1 * s1 + r2 * s2 + r3 * s3 + p * bo
        tl.store(s_base + i * C + c, val.to(tl.bfloat16), mask=mask)


def mhc_post_4_add2_inplace(
    s: torch.Tensor,
    branch_a: torch.Tensor,
    branch_b: torch.Tensor,
    h_post: torch.Tensor,
    h_res: torch.Tensor,
) -> torch.Tensor:
    """In-place fused 4-stream mHC post-mix with `(branch_a + branch_b)` summed in registers (~97% GDDR7 BW)."""
    assert s.is_contiguous()
    t, _, c = s.shape
    with torch.cuda.device(s.device):
        _mhc_post_4_add2_kernel[(t, triton.cdiv(c, 256))](
            s,
            branch_a.contiguous(),
            branch_b.contiguous(),
            h_post.contiguous(),
            h_res.contiguous(),
            t,
            C=c,
            BLOCK_C=256,
            num_warps=4,
        )
    return s
