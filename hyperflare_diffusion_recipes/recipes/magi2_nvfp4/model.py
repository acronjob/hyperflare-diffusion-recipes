# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""4-GPU CUDA-graph-safe MAGI-2 NVFP4 DiT, denoiser, and video+audio decoder.

Every operator in the denoising and decoding stages performs zero host-device
synchronization, keeps static shapes and fixed kernel grids for CUDA graph
capture, and communicates across 4 GPUs exclusively through `b12x` PCIe DMA
collectives (`DmaAllReduce`).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Optional

from ignition.preparation.persistent import persistent_empty
from ignition.preparation.rebuild_manifest import declare_module_buffers
from safetensors import safe_open
import torch
import torch.nn as nn
import torch.nn.functional as F

from .kernels import (
    attention_with_sinks_graph_safe,
    attention_with_sinks_prequant_qk,
    attn_sigmoid_gate_fp8_triton,
    bf16_f32_linear_triton,
    build_moe_tile_table,
    compute_magi2_local_rope,
    count_experts,
    expand_magi2_ref_rope_coords,
    fp8_scaled_mm,
    fused_moe_router_topk8,
    launch_attention_wave_prequant,
    mhc_add_post_4_inplace,
    mhc_post_4,
    mhc_post_4_inplace,
    mhc_pre_mix_4,
    mhc_pre_proj_fused,
    nvfp4_grouped_mm,
    prepare_attention_prequant_qk,
    qk_norm_rope_into,
    quant_bf16_to_fp8_rowwise,
    quant_k_smooth_fp8_local_for_a2a,
    quant_q_fp8_local_for_a2a,
    rgb_f32_to_bt709_nv12_u8,
    rms_norm_2d_fp8_triton,
    rms_norm_2d_triton,
    sinkhorn_4x4,
    swiglu7_fast,
    swiglu7_fp8_triton,
    unpack_nvfp4,
    unpack_nvfp4_to_fp8_rowwise,
)
from .kernels_roofline import (
    attn_sigmoid_gate_bf16_to_nvfp4,
    attn_sigmoid_gate_fp8_packed_2wave_to_nvfp4,
    dequant_fp8_packed_to_bf16,
    mhc_post_4_add2_inplace,
    mhc_pre_mix_rmsnorm_nvfp4_triton,
    moe_fp8_packed_4wave_to_nvfp4,
    nvfp4_linear_b12x,
    quant_bf16_to_fp8_packed,
    quant_bf16_to_nvfp4_swizzled,
    swiglu7_nvfp4_triton,
)
from .moe_sm120_gated import install_sm120_gated_moe_n2048
from .recipe import (
    AUDIO_LATENT_CHANNELS,
    MAX_UNIPC_STEPS,
    UNIVERSAL_AUDIO_MAX,
    VAE_STRIDE_T,
    VIDEO_LATENT_CHANNELS,
    magi2_video_geometry,
)

VIDEO, AUDIO, TEXT = 0, 1, 2
NUM_MODALITY = 3

# Exact MAGI-2 482B NVFP4 architecture constants (configs/magi2.json).
NUM_LAYERS = 40
HIDDEN_SIZE = 6144
HEAD_DIM = 128
NUM_HEADS_Q = 64
NUM_HEADS_KV = 8
TEXT_IN_CHANNELS = 5120
INTERMEDIATE_SIZE = 16384
MM_LAYERS = frozenset((0, 1, 38, 39))
MOE_LAYERS = frozenset(range(2, 38))
MHC_NUM_STREAM = 4
MOE_NUM_EXPERTS = 256
MOE_TOP_K = 8
MOE_ROUTE_SCALE = 5.16
MOE_NUM_HEADS = 16
MOE_EXPERT_INTERMEDIATE = 2048
MOE_SHARED_INTERMEDIATE = 2048
MOE_MODALITY_INTERMEDIATE = 2048
MOE_SPLIT_MERGE_INTERMEDIATE = 8192

TIME_CHANNEL_DIM = 64
AUDIO_LATENT_FPS = 43.066
TIME_POS_FPS = 5.0
VIDEO_SHIFT = 7.0
AUDIO_SHIFT = 3.0


def _persistent_like(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    src = tensor.detach().contiguous()
    dst = persistent_empty(src.shape, src.dtype, device)
    dst.copy_(src)
    return dst


def _plan_key(op: str, shape: tuple[int, ...], dtype: torch.dtype) -> tuple[str, tuple[int, ...], torch.dtype]:
    return (op, tuple(int(d) for d in shape), dtype)


class Magi2CommTP4:
    """4-GPU PCIe DMA collective dispatcher with pre-planned `b12x` plans.

    Splits large `all_to_all` tensors along the local row dimension so every
    DMA collective stays within `max_bytes` (default 128 MiB) while preserving
    exact Ulysses / expert-parallel layouts inside CUDA graphs.
    """

    def __init__(
        self,
        runtime: Any,
        *,
        rank: int,
        world_size: int = 4,
        max_bytes: int = 128 << 20,
    ) -> None:
        self.runtime = runtime
        self.rank = rank
        self.world_size = world_size
        self.max_bytes = max_bytes
        self.plans: dict[tuple[str, tuple[int, ...], torch.dtype], Any] = {}
        self.comm_stream: Optional[torch.cuda.Stream] = None
        self._ev_a: Optional[torch.cuda.Event] = None
        self._ev_b: Optional[torch.cuda.Event] = None
        self._dma_scratch: Optional[torch.Tensor] = None

    def register_plans(
        self,
        *,
        device: torch.device,
        text_buckets: tuple[int, ...],
        local_rows_list: tuple[int, ...],
        vision_patch_caps: tuple[int, ...] = (),
    ) -> None:
        """Build and prepare all `b12x` PCIe DMA plans needed for vision, encode, and denoise graphs."""
        import b12x
        import b12x.comm.pcie as pcie

        self.comm_stream = torch.cuda.Stream(device=device)
        self._ev_a = torch.cuda.Event()
        self._ev_b = torch.cuda.Event()

        requests: list[Any] = []
        seen: set[tuple[str, tuple[int, ...], torch.dtype]] = set()

        def add_plan(op: str, shape: tuple[int, ...], dtype: torch.dtype) -> None:
            key = _plan_key(op, shape, dtype)
            if key in seen:
                return
            seen.add(key)
            query = pcie.dma_query_from_metadata(self.runtime, shape=shape, dtype=dtype)
            plan = pcie.plan(query, runtime=self.runtime)
            self.plans[key] = plan
            req_name = f"{op}_{'x'.join(str(d) for d in shape)}_{str(dtype).split('.')[-1]}"
            requests.append(
                b12x.PreparationRequest(
                    name=req_name,
                    plan=plan,
                    prepare_call=lambda _s: b12x.preparation.PreparedCall(run=lambda: None, capture_safe=False),
                )
            )

        for bucket in text_buckets:
            b = int(bucket)
            while b * TEXT_IN_CHANNELS * 2 > self.max_bytes and b % 2 == 0:
                b //= 2
            add_plan("ar", (1, b, TEXT_IN_CHANNELS), torch.bfloat16)

        for cap in vision_patch_caps:
            add_plan("ar", (int(cap), 1152), torch.bfloat16)
            add_plan("ar", (int(cap) // 4, TEXT_IN_CHANNELS), torch.bfloat16)
            add_plan("ar", (int(cap), VIDEO_LATENT_CHANNELS), torch.bfloat16)

        if local_rows_list:
            # Global K-mean reduction across 4 ranks for pre-DMA K-smoothed FP8 transport (4 KiB).
            add_plan("ar", (NUM_HEADS_KV, HEAD_DIM), torch.float32)

        for local_rows in local_rows_list:
            ws = self.world_size
            # BF16 Attention output head_to_seq: [16, total_rows, 128] -> [ws, chunk, 16, 128] BF16
            q_chunks = self._a2a_chunks(local_rows, (NUM_HEADS_Q // ws) * HEAD_DIM, 2)
            add_plan("a2a", (ws, local_rows // q_chunks, NUM_HEADS_Q // ws, HEAD_DIM), torch.bfloat16)
            # 2-wave FP8-packed Attention output head_to_seq: [8, total_rows, 66] -> [ws, chunk, 8, 66] BF16 (1.94x less traffic + 50% overlapped!)
            aw_chunks = self._a2a_chunks(local_rows, (NUM_HEADS_Q // (2 * ws)) * 66, 2)
            add_plan("a2a", (ws, local_rows // aw_chunks, NUM_HEADS_Q // (2 * ws), 66), torch.bfloat16)
            # Pre-quantized FP8 Q seq_to_head packed as BF16: [local_rows, 64, 64] -> [ws, chunk, 16, 64] BF16 (50% traffic!)
            q8_chunks = self._a2a_chunks(local_rows, (NUM_HEADS_Q // ws) * (HEAD_DIM // 2), 2)
            add_plan("a2a", (ws, local_rows // q8_chunks, NUM_HEADS_Q // ws, HEAD_DIM // 2), torch.bfloat16)
            # Packed FP8 K + BF16 V seq_to_head: [local_rows, 8, 192] -> [ws, chunk, 2, 192] BF16 (25% less KV traffic!)
            kv_pack_dim = HEAD_DIM // 2 + HEAD_DIM
            kv_chunks = self._a2a_chunks(local_rows, (NUM_HEADS_KV // ws) * kv_pack_dim, 2)
            add_plan("a2a", (ws, local_rows // kv_chunks, NUM_HEADS_KV // ws, kv_pack_dim), torch.bfloat16)
            # Combined Q/K block-128 FP8 scales all_gather: [local_rows // 128, 72] FP32
            if local_rows % 128 == 0:
                add_plan("ag", (ws, local_rows // 128, NUM_HEADS_Q + NUM_HEADS_KV), torch.float32)
            # MoE heads: [local_rows, 16, 512] -> [ws, chunk, 4, 512] BF16 (fallback)
            moe_d = MOE_SPLIT_MERGE_INTERMEDIATE // MOE_NUM_HEADS
            moe_chunks = self._a2a_chunks(local_rows, (MOE_NUM_HEADS // ws) * moe_d, 2)
            add_plan("a2a", (ws, local_rows // moe_chunks, MOE_NUM_HEADS // ws, moe_d), torch.bfloat16)
            # FP8-packed MoE split_x seq_to_head: [local_rows, 16, 258] -> [ws, chunk, 4, 258] BF16 (1.98x less traffic, 100% hidden!)
            ms_chunks = self._a2a_chunks(local_rows, (MOE_NUM_HEADS // ws) * 258, 2)
            add_plan("a2a", (ws, local_rows // ms_chunks, MOE_NUM_HEADS // ws, 258), torch.bfloat16)
            # 4-wave per-head FP8-packed MoE head_to_seq: [1, total_rows, 264] -> [ws, chunk, 1, 264] BF16 (1.94x less traffic + 75% hidden!)
            mo_chunks = self._a2a_chunks(local_rows, 1 * 264, 2)
            add_plan("a2a", (ws, local_rows // mo_chunks, 1, 264), torch.bfloat16)
            # Post-adapter row all_gather: [local_rows, 64] FP32 -> [ws, local_rows, 64]
            add_plan("ag", (ws, local_rows, AUDIO_LATENT_CHANNELS), torch.float32)

        session = b12x.PreparationSession(device=device, autotune=False, prime=False)
        session.prepare(requests)

    def _a2a_chunks(self, local_rows: int, elems_per_row_per_peer: int, itemsize: int) -> int:
        total_bytes = self.world_size * local_rows * elems_per_row_per_peer * itemsize
        chunks = 1
        while total_bytes // chunks > self.max_bytes or (local_rows // chunks) % 8 != 0 or local_rows % chunks != 0:
            chunks *= 2
            if chunks > local_rows:
                raise ValueError(
                    f"Cannot shard local_rows={local_rows} cleanly within max_bytes={self.max_bytes}"
                )
        return chunks

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        key = _plan_key("ar", tuple(x.shape), x.dtype)
        plan = self.plans.get(key)
        if plan is not None:
            return self.runtime.all_reduce(x.contiguous(), plan=plan)
        if x.ndim == 3 and x.shape[0] == 1:
            chunks = 2
            while x.shape[1] % chunks == 0:
                c_len = x.shape[1] // chunks
                c_plan = self.plans.get(_plan_key("ar", (1, c_len, x.shape[2]), x.dtype))
                if c_plan is not None:
                    out = torch.empty_like(x)
                    for i in range(chunks):
                        s0, s1 = i * c_len, (i + 1) * c_len
                        out[:, s0:s1].copy_(self.runtime.all_reduce(x[:, s0:s1].contiguous(), plan=c_plan))
                    return out
                chunks *= 2
        raise KeyError(f"No registered b12x all_reduce plan for {key}")

    def seq_to_head(
        self, x: torch.Tensor, *, out: Optional[torch.Tensor] = None, head_first: bool = False
    ) -> torch.Tensor:
        """`[local_rows, H, D]` -> `[ws * local_rows, H // ws, D]` (or `[H // ws, ws * local_rows, D]` if `head_first`)."""
        ws = self.world_size
        local_rows, heads, dim = x.shape
        local_heads = heads // ws
        chunks = self._a2a_chunks(local_rows, local_heads * dim, x.element_size())
        chunk_rows = local_rows // chunks
        plan = self.plans[_plan_key("a2a", (ws, chunk_rows, local_heads, dim), x.dtype)]
        nbytes = ws * chunk_rows * local_heads * dim * x.element_size()
        scratch = (
            self._dma_scratch[:nbytes].view(x.dtype).view(ws, chunk_rows, local_heads, dim)
            if (self._dma_scratch is not None and nbytes <= self._dma_scratch.numel())
            else None
        )
        if chunks == 1:
            if scratch is not None:
                scratch.copy_(x.view(local_rows, ws, local_heads, dim).transpose(0, 1))
                recv = self.runtime.all_to_all(scratch, out=scratch, plan=plan)
            else:
                send = x.view(local_rows, ws, local_heads, dim).transpose(0, 1).contiguous()
                recv = self.runtime.all_to_all(send, plan=plan)  # [ws, local_rows, local_heads, dim]
            if head_first:
                arranged = recv.permute(2, 0, 1, 3)
                if out is not None:
                    dst = out.view(local_heads, ws, local_rows, dim)
                    dst.copy_(arranged)
                    return dst.view(local_heads, ws * local_rows, dim)
                return arranged.reshape(local_heads, ws * local_rows, dim).contiguous()
            if out is not None:
                dst = out.view(ws * local_rows, local_heads, dim)
                dst.copy_(recv.reshape(ws * local_rows, local_heads, dim))
                return dst
            return recv.reshape(ws * local_rows, local_heads, dim).clone() if scratch is not None else recv.reshape(ws * local_rows, local_heads, dim)
        if head_first:
            dst_4d = (
                out.view(local_heads, ws, local_rows, dim)
                if out is not None
                else x.new_empty((local_heads, ws, local_rows, dim))
            )
            for c in range(chunks):
                s0 = c * chunk_rows
                s1 = s0 + chunk_rows
                if scratch is not None:
                    scratch.copy_(x[s0:s1].view(chunk_rows, ws, local_heads, dim).transpose(0, 1))
                    recv = self.runtime.all_to_all(scratch, out=scratch, plan=plan)
                else:
                    send = x[s0:s1].view(chunk_rows, ws, local_heads, dim).transpose(0, 1).contiguous()
                    recv = self.runtime.all_to_all(send, plan=plan)
                dst_4d[:, :, s0:s1].copy_(recv.permute(2, 0, 1, 3))
            return dst_4d.view(local_heads, ws * local_rows, dim)
        dst_4d = (
            out.view(ws, local_rows, local_heads, dim)
            if out is not None
            else x.new_empty((ws, local_rows, local_heads, dim))
        )
        for c in range(chunks):
            s0 = c * chunk_rows
            s1 = s0 + chunk_rows
            if scratch is not None:
                scratch.copy_(x[s0:s1].view(chunk_rows, ws, local_heads, dim).transpose(0, 1))
                recv = self.runtime.all_to_all(scratch, out=scratch, plan=plan)
            else:
                send = x[s0:s1].view(chunk_rows, ws, local_heads, dim).transpose(0, 1).contiguous()
                recv = self.runtime.all_to_all(send, plan=plan)
            dst_4d[:, s0:s1].copy_(recv)
        return dst_4d.view(ws * local_rows, local_heads, dim)

    def head_to_seq(
        self, x: torch.Tensor, *, out: Optional[torch.Tensor] = None, head_first: bool = False
    ) -> torch.Tensor:
        """`[ws * local_rows, H_local, D]` (or `[H_local, ws * local_rows, D]` if `head_first`) -> `[local_rows, H, D]`."""
        ws = self.world_size
        if head_first:
            local_heads, total_rows, dim = x.shape
            local_rows = total_rows // ws
            chunks = self._a2a_chunks(local_rows, local_heads * dim, x.element_size())
            chunk_rows = local_rows // chunks
            plan = self.plans[_plan_key("a2a", (ws, chunk_rows, local_heads, dim), x.dtype)]
            nbytes = ws * chunk_rows * local_heads * dim * x.element_size()
            scratch = (
                self._dma_scratch[:nbytes].view(x.dtype).view(ws, chunk_rows, local_heads, dim)
                if (self._dma_scratch is not None and nbytes <= self._dma_scratch.numel())
                else None
            )
            xv = x.view(local_heads, ws, local_rows, dim)
            if chunks == 1:
                if scratch is not None:
                    scratch.copy_(xv.permute(1, 2, 0, 3))
                    recv = self.runtime.all_to_all(scratch, out=scratch, plan=plan)
                else:
                    recv = self.runtime.all_to_all(xv.permute(1, 2, 0, 3).contiguous(), plan=plan)
                if out is not None:
                    dst = out.view(local_rows, ws, local_heads, dim)
                    dst.copy_(recv.transpose(0, 1))
                    return dst.view(local_rows, ws * local_heads, dim)
                return recv.transpose(0, 1).reshape(local_rows, ws * local_heads, dim).contiguous()
            dst = (
                out.view(local_rows, ws, local_heads, dim)
                if out is not None
                else x.new_empty((local_rows, ws, local_heads, dim))
            )
            for c in range(chunks):
                s0 = c * chunk_rows
                s1 = s0 + chunk_rows
                if scratch is not None:
                    scratch.copy_(xv[:, :, s0:s1].permute(1, 2, 0, 3))
                    recv = self.runtime.all_to_all(scratch, out=scratch, plan=plan)
                else:
                    recv = self.runtime.all_to_all(xv[:, :, s0:s1].permute(1, 2, 0, 3).contiguous(), plan=plan)
                dst[s0:s1].copy_(recv.transpose(0, 1))
            return dst.view(local_rows, ws * local_heads, dim)

        total_rows, local_heads, dim = x.shape
        local_rows = total_rows // ws
        chunks = self._a2a_chunks(local_rows, local_heads * dim, x.element_size())
        chunk_rows = local_rows // chunks
        plan = self.plans[_plan_key("a2a", (ws, chunk_rows, local_heads, dim), x.dtype)]
        nbytes = ws * chunk_rows * local_heads * dim * x.element_size()
        scratch = (
            self._dma_scratch[:nbytes].view(x.dtype).view(ws, chunk_rows, local_heads, dim)
            if (self._dma_scratch is not None and nbytes <= self._dma_scratch.numel())
            else None
        )
        xv = x.view(ws, local_rows, local_heads, dim)
        if chunks == 1:
            if scratch is not None:
                scratch.copy_(xv)
                recv = self.runtime.all_to_all(scratch, out=scratch, plan=plan)
            else:
                recv = self.runtime.all_to_all(xv.contiguous(), plan=plan)
            if out is not None:
                dst = out.view(local_rows, ws, local_heads, dim)
                dst.copy_(recv.transpose(0, 1))
                return dst.view(local_rows, ws * local_heads, dim)
            return recv.transpose(0, 1).reshape(local_rows, ws * local_heads, dim).contiguous()
        dst = (
            out.view(local_rows, ws, local_heads, dim)
            if out is not None
            else x.new_empty((local_rows, ws, local_heads, dim))
        )
        for c in range(chunks):
            s0 = c * chunk_rows
            s1 = s0 + chunk_rows
            if scratch is not None:
                scratch.copy_(xv[:, s0:s1])
                recv = self.runtime.all_to_all(scratch, out=scratch, plan=plan)
            else:
                recv = self.runtime.all_to_all(xv[:, s0:s1].contiguous(), plan=plan)
            dst[s0:s1].copy_(recv.transpose(0, 1))
        return dst.view(local_rows, ws * local_heads, dim)

    def all_gather_rows(self, x: torch.Tensor) -> torch.Tensor:
        """`[local_rows, C]` -> `[world_size * local_rows, C]`."""
        ws = self.world_size
        local_rows, cols = x.shape
        plan = self.plans[_plan_key("ag", (ws, local_rows, cols), x.dtype)]
        return self.runtime.all_gather(x.contiguous(), plan=plan).reshape(ws * local_rows, cols)


# ---------------------------------------------------------------------------
# Static sequence context and modality-aware building blocks
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StaticRankContext:
    """Compile-time static modality slice geometry for one rank's contiguous row range.

    Because the global T2V sequence `[video(V_max), audio(A), text(L_max), pad(P)]`
    is already sorted in `(VIDEO, AUDIO, TEXT)` modality order, each rank's
    slice `[local_start : local_end)` is natively modality-sorted (`perm = id`).
    """

    local_start: int
    local_end: int
    sizes: tuple[int, int, int]  # (n_video_plus_ref, n_audio, n_text_plus_pad)
    va_len: int  # V_max + R_max + A
    max_text_len: int  # L_max
    total_rows: int  # 4 * local_rows
    v_min: int = 0
    v_max: int = 0
    ref_max: int = 0

    @property
    def local_rows(self) -> int:
        return self.local_end - self.local_start


def rms_norm_static(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    sizes: tuple[int, int, int],
    eps: float,
    out_dtype: torch.dtype,
    *,
    chunk_rows: int = 16384,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """CUDA-graph-safe RMSNorm with static per-modality slice weights (fused single-launch Triton on CUDA)."""
    rows = x.shape[0]
    w = weight.float().view(-1, x.shape[-1]) if weight is not None else None
    if x.ndim == 2 and x.is_cuda:
        if out is None:
            out = torch.empty((rows, x.shape[-1]), dtype=out_dtype, device=x.device)
        if w is None or w.shape[0] == 1:
            w0 = None if w is None else w[0]
            return rms_norm_2d_triton(x, w0, eps, out_dtype, out=out)
        off = 0
        for m, n in enumerate(sizes):
            if n > 0:
                rms_norm_2d_triton(x[off : off + n], w[m], eps, out_dtype, out=out[off : off + n])
                off += n
        return out

    if rows <= chunk_rows and out is None:
        t = x.float()
        t = t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + eps)
        if w is None:
            return t.to(out_dtype)
        if w.shape[0] == 1:
            return (t * w).to(out_dtype)
        out = torch.empty_like(x, dtype=out_dtype)
        view_shape = (1, *([1] * (x.dim() - 2)), x.shape[-1])
        off = 0
        for m, n in enumerate(sizes):
            if n > 0:
                out[off : off + n].copy_((t[off : off + n] * w[m].view(view_shape)).to(out_dtype))
                off += n
        return out

    if out is None:
        out = torch.empty_like(x, dtype=out_dtype)
    if w is None or w.shape[0] == 1:
        for i0 in range(0, rows, chunk_rows):
            i1 = min(rows, i0 + chunk_rows)
            t = x[i0:i1].float()
            t = t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + eps)
            if w is not None:
                t = t * w
            out[i0:i1].copy_(t.to(out_dtype))
        return out

    view_shape = (1, *([1] * (x.dim() - 2)), x.shape[-1])
    off = 0
    for m, n in enumerate(sizes):
        if n > 0:
            wm = w[m].view(view_shape)
            for c0 in range(0, n, chunk_rows):
                i0 = off + c0
                i1 = off + min(n, c0 + chunk_rows)
                t = x[i0:i1].float()
                t = t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + eps)
                out[i0:i1].copy_((t * wm).to(out_dtype))
            off += n
    return out


class Magi2RMSNorm(nn.Module):
    def __init__(self, dim: int, num_modality: int = 1, out_dtype: Optional[torch.dtype] = None, eps: float = 1e-6) -> None:
        super().__init__()
        self.num_modality = num_modality
        self.out_dtype = out_dtype
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_modality * dim, dtype=torch.float32))

    def forward(
        self, x: torch.Tensor, sizes: tuple[int, int, int], *, out: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        return rms_norm_static(x, self.weight, sizes, self.eps, self.out_dtype or x.dtype, out=out)

    def forward_fp8(
        self,
        x: torch.Tensor,
        sizes: tuple[int, int, int],
        *,
        out8: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused RMSNorm + dynamic rowwise FP8 E4M3 quantize (`[rows, D] BF16 -> ([rows, D] FP8, [rows, 1] FP32)`)."""
        rows, dim = x.shape
        x8 = out8 if out8 is not None else torch.empty((rows, dim), dtype=torch.float8_e4m3fn, device=x.device)
        sx = torch.empty((rows, 1), dtype=torch.float32, device=x.device)
        w = self.weight.float().view(-1, dim)
        if w.shape[0] == 1:
            return rms_norm_2d_fp8_triton(x, w[0], self.eps, out8=x8, out_scale=sx)
        off = 0
        for m, n in enumerate(sizes):
            if n > 0:
                rms_norm_2d_fp8_triton(x[off : off + n], w[m], self.eps, out8=x8[off : off + n], out_scale=sx[off : off + n])
                off += n
        return x8, sx


def _slice_nvfp4_sa(sa: torch.Tensor, c0: int, c1: int, k: int) -> torch.Tensor:
    """Zero-copy slice of `F8_128x4` swizzled activation scales for `a4[c0:c1]` (`c0 % 128 == 0`)."""
    assert c0 % 128 == 0, f"c0={c0} must be divisible by 128 for F8_128x4 scale slicing"
    tile_elems = (k // 64) * 512
    t0 = c0 // 128
    t1 = (c1 + 127) // 128
    return sa[t0 * tile_elems : t1 * tile_elems]


class Magi2GroupedLinear(nn.Module):
    """Bias-free linear (NVFP4 or FP32) over static modality-sorted slices."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_modality: int = 1,
        dtype: torch.dtype = torch.bfloat16,
        nvfp4: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_modality = num_modality
        self.nvfp4 = nvfp4 and dtype == torch.bfloat16
        self.nibble_swapped = False
        if self.nvfp4:
            rows = num_modality * out_features
            self.register_buffer("weight", torch.empty(rows, in_features // 2, dtype=torch.uint8))
            self.register_buffer("weight_scale", torch.empty(rows, in_features // 16, dtype=torch.float8_e4m3fn))
            self.register_buffer("weight_scale_2", torch.empty((), dtype=torch.float32))
        else:
            self.weight = nn.Parameter(torch.empty(num_modality * out_features, in_features, dtype=dtype))

    def numeric_tensors(self) -> tuple[torch.Tensor, ...]:
        if self.nvfp4:
            return (self.weight, self.weight_scale)
        return ()

    def nvfp4_params(self, modality: Optional[int] = None, *, act_gs: float = 1.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(wq_mo, ws, alpha[1])` for native SM120 `nvfp4_linear_b12x`."""
        alpha = (self.weight_scale_2 * (1.0 / float(act_gs))).reshape(1)
        if self.num_modality == 1 or modality is None:
            return self.weight, self.weight_scale, alpha
        s0 = modality * self.out_features
        s1 = s0 + self.out_features
        return self.weight[s0:s1], self.weight_scale[s0:s1], alpha

    def forward(self, x: torch.Tensor, sizes: Optional[tuple[int, int, int]] = None) -> torch.Tensor:
        if self.nvfp4:
            if self.nibble_swapped and x.is_cuda:
                if self.num_modality == 1:
                    a4, sa = quant_bf16_to_nvfp4_swizzled(x, gs=1.0)
                    wq, ws, alpha = self.nvfp4_params(act_gs=1.0)
                    return nvfp4_linear_b12x(a4, sa, wq, ws, alpha)
                assert sizes is not None
                out = x.new_empty(x.shape[0], self.out_features)
                off = 0
                for m, n in enumerate(sizes):
                    if n > 0:
                        a4, sa = quant_bf16_to_nvfp4_swizzled(x[off : off + n], gs=1.0)
                        wq, ws, alpha = self.nvfp4_params(m, act_gs=1.0)
                        nvfp4_linear_b12x(a4, sa, wq, ws, alpha, out=out[off : off + n])
                        off += n
                return out
            if self.num_modality == 1:
                w = unpack_nvfp4(self.weight, self.weight_scale, self.weight_scale_2)
                return F.linear(x, w)
            assert sizes is not None
            out = x.new_empty(x.shape[0], self.out_features)
            step = self.out_features
            off = 0
            for m, n in enumerate(sizes):
                if n > 0:
                    s0, s1 = m * step, (m + 1) * step
                    w = unpack_nvfp4(self.weight[s0:s1], self.weight_scale[s0:s1], self.weight_scale_2)
                    torch.mm(x[off : off + n], w.t(), out=out[off : off + n])
                    off += n
            return out
        if self.num_modality == 1:
            return F.linear(x, self.weight)
        assert sizes is not None
        weight = self.weight.view(self.num_modality, self.out_features, self.in_features)
        out = x.new_empty(x.shape[0], self.out_features)
        off = 0
        for m, n in enumerate(sizes):
            if n > 0:
                torch.mm(x[off : off + n], weight[m].t(), out=out[off : off + n])
                off += n
        return out


declare_module_buffers(
    f"{Magi2GroupedLinear.__module__}.{Magi2GroupedLinear.__qualname__}",
    ("weight", "weight_scale", "weight_scale_2"),
)


def apply_rope(x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    half = rope.shape[-1] // 2
    sin, cos = rope.float()[:, None].tensor_split(2, -1)
    x1, x2, rest = x[..., :half], x[..., half : 2 * half], x[..., 2 * half :]
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest), dim=-1).bfloat16()


class Magi2AttentionTP4(nn.Module):
    def __init__(self, num_modality: int, *, rank: int, world_size: int) -> None:
        super().__init__()
        self.rank = rank
        self.world_size = world_size
        self.num_heads_q = NUM_HEADS_Q
        self.num_heads_kv = NUM_HEADS_KV
        self.head_dim = HEAD_DIM
        self.q_size = NUM_HEADS_Q * HEAD_DIM
        self.kv_size = NUM_HEADS_KV * HEAD_DIM
        self.local_q = NUM_HEADS_Q // world_size

        self.pre_norm = Magi2RMSNorm(HIDDEN_SIZE, num_modality)
        self.linear_g = Magi2GroupedLinear(HIDDEN_SIZE, NUM_HEADS_Q, num_modality, dtype=torch.float32)
        self.linear_qkv = Magi2GroupedLinear(HIDDEN_SIZE, self.q_size + 2 * self.kv_size, num_modality, nvfp4=True)
        self.linear_proj = Magi2GroupedLinear(self.q_size, HIDDEN_SIZE, num_modality, nvfp4=True)
        self.sinks = nn.Parameter(torch.empty(NUM_HEADS_Q, dtype=torch.float32))
        self.q_norm = Magi2RMSNorm(HEAD_DIM, num_modality, out_dtype=torch.float32)
        self.k_norm = Magi2RMSNorm(HEAD_DIM, num_modality, out_dtype=torch.float32)

    def forward_normed(
        self,
        x_box: list[torch.Tensor],
        rope: torch.Tensor,
        ctx: StaticRankContext,
        text_length: torch.Tensor,
        comm: Magi2CommTP4,
        *,
        v_active: Optional[torch.Tensor] = None,
        ref_active: Optional[torch.Tensor] = None,
        mhc_target: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        work_bufs: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        spark_step_tau: Optional[torch.Tensor] = None,
        x4_slices: Optional[list[tuple[int, int, int, torch.Tensor, torch.Tensor]]] = None,
        act_gs: float = 16.0,
    ) -> Optional[torch.Tensor]:
        x = x_box.pop()
        rows = x.shape[0]
        chunk = 16384
        use_nvfp4 = self.linear_qkv.nibble_swapped and self.linear_proj.nibble_swapped and x.is_cuda

        # 1. Compute sigmoid gate logits `g [rows, H_q]` FP32 directly from BF16 `x` (zero 730 MiB `x.float()` copy).
        g = torch.empty((rows, self.num_heads_q), dtype=torch.float32, device=x.device)
        if self.linear_g.num_modality == 1:
            bf16_f32_linear_triton(x, self.linear_g.weight, out=g)
        else:
            wg = self.linear_g.weight.view(self.linear_g.num_modality, self.num_heads_q, HIDDEN_SIZE)
            off = 0
            for m, n in enumerate(ctx.sizes):
                if n > 0:
                    bf16_f32_linear_triton(x[off : off + n], wg[m], out=g[off : off + n])
                    off += n

        # 2. Compute Q, K, V with native SM120 NVFP4 `b12x` (or rowwise FP8 fallback) + chunked QK-RMSNorm + RoPE.
        q = (
            work_bufs[0][: rows * self.q_size].view(rows, self.num_heads_q, self.head_dim)
            if work_bufs is not None
            else torch.empty((rows, self.num_heads_q, self.head_dim), dtype=x.dtype, device=x.device)
        )
        k = torch.empty((rows, self.num_heads_kv, self.head_dim), dtype=x.dtype, device=x.device)
        v = torch.empty((rows, self.num_heads_kv, self.head_dim), dtype=x.dtype, device=x.device)
        q_w = self.q_norm.weight.float().view(-1, self.head_dim)
        k_w = self.k_norm.weight.float().view(-1, self.head_dim)

        def _qkv_post_slice(
            qkv: torch.Tensor,
            rope_sl: torch.Tensor,
            qw_m: torch.Tensor,
            kw_m: torch.Tensor,
            dst_s: int,
            dst_e: int,
        ) -> None:
            c = dst_e - dst_s
            qc, kc, vc = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=1)
            qk_norm_rope_into(
                qc.reshape(c, self.num_heads_q, self.head_dim),
                qw_m.reshape(self.head_dim),
                rope_sl,
                q[dst_s:dst_e],
                eps=self.q_norm.eps,
            )
            qk_norm_rope_into(
                kc.reshape(c, self.num_heads_kv, self.head_dim),
                kw_m.reshape(self.head_dim),
                rope_sl,
                k[dst_s:dst_e],
                eps=self.k_norm.eps,
            )
            v[dst_s:dst_e].copy_(vc.reshape(c, self.num_heads_kv, self.head_dim))

        if use_nvfp4:
            qkv_chunk = 16384
            if x4_slices is not None:
                del x
                for m, off, n, a4_m, sa_m in x4_slices:
                    mod_idx = None if self.linear_qkv.num_modality == 1 else m
                    wq_qkv, ws_qkv, alpha_qkv = self.linear_qkv.nvfp4_params(mod_idx, act_gs=act_gs)
                    qwm = q_w[0 if self.q_norm.num_modality == 1 else m].view(1, 1, self.head_dim)
                    kwm = k_w[0 if self.k_norm.num_modality == 1 else m].view(1, 1, self.head_dim)
                    for c0 in range(0, n, qkv_chunk):
                        c1 = min(n, c0 + qkv_chunk)
                        sa_c = _slice_nvfp4_sa(sa_m, c0, c1, HIDDEN_SIZE)
                        qkv = nvfp4_linear_b12x(a4_m[c0:c1], sa_c, wq_qkv, ws_qkv, alpha_qkv)
                        _qkv_post_slice(qkv, rope[off + c0 : off + c1], qwm, kwm, off + c0, off + c1)
                        del qkv
                x4_slices.clear()
            else:
                if self.linear_qkv.num_modality == 1:
                    wq_qkv, ws_qkv, alpha_qkv = self.linear_qkv.nvfp4_params(act_gs=act_gs)
                    qw0 = q_w[0].view(1, 1, self.head_dim)
                    kw0 = k_w[0].view(1, 1, self.head_dim)
                    for c0 in range(0, rows, qkv_chunk):
                        c1 = min(rows, c0 + qkv_chunk)
                        a4_c, sa_c = quant_bf16_to_nvfp4_swizzled(x[c0:c1], gs=act_gs)
                        qkv = nvfp4_linear_b12x(a4_c, sa_c, wq_qkv, ws_qkv, alpha_qkv)
                        del a4_c, sa_c
                        _qkv_post_slice(qkv, rope[c0:c1], qw0, kw0, c0, c1)
                        del qkv
                else:
                    off = 0
                    for m, n in enumerate(ctx.sizes):
                        if n > 0:
                            wq_qkv, ws_qkv, alpha_qkv = self.linear_qkv.nvfp4_params(m, act_gs=act_gs)
                            qwm = q_w[m].view(1, 1, self.head_dim)
                            kwm = k_w[m].view(1, 1, self.head_dim)
                            for c0 in range(0, n, qkv_chunk):
                                i0, i1 = off + c0, off + min(n, c0 + qkv_chunk)
                                a4_c, sa_c = quant_bf16_to_nvfp4_swizzled(x[i0:i1], gs=act_gs)
                                qkv = nvfp4_linear_b12x(a4_c, sa_c, wq_qkv, ws_qkv, alpha_qkv)
                                del a4_c, sa_c
                                _qkv_post_slice(qkv, rope[i0:i1], qwm, kwm, i0, i1)
                                del qkv
                            off += n
                del x
        else:
            qkv_chunk = 8192
            if self.linear_qkv.num_modality == 1:
                w8_qkv, sw_qkv = unpack_nvfp4_to_fp8_rowwise(
                    self.linear_qkv.weight, self.linear_qkv.weight_scale, self.linear_qkv.weight_scale_2
                )
                qw0 = q_w[0].view(1, 1, self.head_dim)
                kw0 = k_w[0].view(1, 1, self.head_dim)
                for c0 in range(0, rows, qkv_chunk):
                    c1 = min(rows, c0 + qkv_chunk)
                    x8_c, sx_c = quant_bf16_to_fp8_rowwise(x[c0:c1])
                    qkv = fp8_scaled_mm(x8_c, sx_c, w8_qkv, sw_qkv)
                    del x8_c, sx_c
                    _qkv_post_slice(qkv, rope[c0:c1], qw0, kw0, c0, c1)
                    del qkv
                del w8_qkv, sw_qkv
            else:
                step = self.linear_qkv.out_features
                off = 0
                for m, n in enumerate(ctx.sizes):
                    if n > 0:
                        s0, s1 = m * step, (m + 1) * step
                        w8_qkv, sw_qkv = unpack_nvfp4_to_fp8_rowwise(
                            self.linear_qkv.weight[s0:s1],
                            self.linear_qkv.weight_scale[s0:s1],
                            self.linear_qkv.weight_scale_2,
                        )
                        qwm = q_w[m].view(1, 1, self.head_dim)
                        kwm = k_w[m].view(1, 1, self.head_dim)
                        for c0 in range(0, n, qkv_chunk):
                            i0, i1 = off + c0, off + min(n, c0 + qkv_chunk)
                            x8_c, sx_c = quant_bf16_to_fp8_rowwise(x[i0:i1])
                            qkv = fp8_scaled_mm(x8_c, sx_c, w8_qkv, sw_qkv)
                            del x8_c, sx_c
                            _qkv_post_slice(qkv, rope[i0:i1], qwm, kwm, i0, i1)
                            del qkv
                        del w8_qkv, sw_qkv
                        off += n
            del x

        # 3. Pre-DMA FP8 Q & K quantization + overlapped PCIe DMA all-to-all + 2-wave FP8-packed SM120 SageFP8/Spark.
        ws = self.world_size
        local_kv = self.num_heads_kv // ws
        hs0 = self.rank * self.local_q
        kv0 = self.rank * local_kv
        sinks = self.sinks[hs0 : hs0 + self.local_q]
        use_prequant_fp8 = (
            rows % 128 == 0
            and work_bufs is not None
            and _plan_key("ar", (self.num_heads_kv, self.head_dim), torch.float32) in comm.plans
            and _plan_key("ag", (ws, rows // 128, self.num_heads_q + self.num_heads_kv), torch.float32) in comm.plans
        )
        aw_chunks = comm._a2a_chunks(rows, (self.local_q // 2) * 66, 2) if use_prequant_fp8 else 1
        use_2wave_fp8_out = (
            use_prequant_fp8
            and use_nvfp4
            and self.local_q == 16
            and _plan_key("a2a", (ws, rows // aw_chunks, 8, 66), torch.bfloat16) in comm.plans
        )
        seq_w0: Optional[torch.Tensor] = None
        seq_w1: Optional[torch.Tensor] = None
        out: Optional[torch.Tensor] = None

        if use_prequant_fp8:
            assert work_bufs is not None
            if ctx.v_min > 0:
                prefix_for_mean = min(int(ctx.v_min), int(ctx.total_rows))
            else:
                prefix_for_mean = max(1, min(16384, int(ctx.v_max if ctx.v_max > 0 else ctx.va_len)))
            p0 = max(ctx.local_start, 0)
            p1 = min(ctx.local_end, prefix_for_mean)
            if p1 > p0:
                k_sum_local = k[p0 - ctx.local_start : p1 - ctx.local_start].sum(dim=0, dtype=torch.float32).contiguous()
            else:
                k_sum_local = torch.zeros((self.num_heads_kv, self.head_dim), dtype=torch.float32, device=k.device)
            k_mean_all = comm.all_reduce(k_sum_local) / float(prefix_for_mean)  # [8, 128] FP32
            k_mean_local = k_mean_all[kv0 : kv0 + local_kv].contiguous()  # [2, 128] FP32
            del k_sum_local

            half_elems = rows * (self.q_size // 2)
            q8_local_dst = (
                work_bufs[1][:half_elems]
                .view(torch.float8_e4m3fn)
                .view(rows, self.num_heads_q, self.head_dim)
            )
            q8_head_dst = work_bufs[1][half_elems : 2 * half_elems]
            q8_local, q_scale_local = quant_q_fp8_local_for_a2a(q, out_q8=q8_local_dst)
            del q  # `work_bufs[0]` is now 100% free!

            q8_send_bf16 = q8_local.view(torch.bfloat16).view(rows, self.num_heads_q, self.head_dim // 2)
            if comm.comm_stream is not None and comm._ev_a is not None and comm._ev_b is not None:
                main_stream = torch.cuda.current_stream(k.device)
                comm._ev_a.record(main_stream)
                with torch.cuda.stream(comm.comm_stream):
                    comm.comm_stream.wait_event(comm._ev_a)
                    q8_head_bf16 = comm.seq_to_head(q8_send_bf16, out=q8_head_dst, head_first=True)
                    comm._ev_b.record(comm.comm_stream)
                k8_local, k_scale_local = quant_k_smooth_fp8_local_for_a2a(k, k_mean_all)
                kv_pack_elems = rows * self.num_heads_kv * (self.head_dim // 2 + self.head_dim)
                kv_pack = work_bufs[0][:kv_pack_elems].view(rows, self.num_heads_kv, self.head_dim // 2 + self.head_dim)
                kv_pack[:, :, : self.head_dim // 2].copy_(k8_local.view(torch.bfloat16))
                kv_pack[:, :, self.head_dim // 2 :].copy_(v)
                qk_scales_local = torch.cat((q_scale_local, k_scale_local), dim=-1).contiguous()
                del k, v, k8_local, q_scale_local, k_scale_local, k_mean_all
                main_stream.wait_event(comm._ev_b)
            else:
                q8_head_bf16 = comm.seq_to_head(q8_send_bf16, out=q8_head_dst, head_first=True)
                k8_local, k_scale_local = quant_k_smooth_fp8_local_for_a2a(k, k_mean_all)
                kv_pack_elems = rows * self.num_heads_kv * (self.head_dim // 2 + self.head_dim)
                kv_pack = work_bufs[0][:kv_pack_elems].view(rows, self.num_heads_kv, self.head_dim // 2 + self.head_dim)
                kv_pack[:, :, : self.head_dim // 2].copy_(k8_local.view(torch.bfloat16))
                kv_pack[:, :, self.head_dim // 2 :].copy_(v)
                qk_scales_local = torch.cat((q_scale_local, k_scale_local), dim=-1).contiguous()
                del k, v, k8_local, q_scale_local, k_scale_local, k_mean_all
            del q8_local, q8_send_bf16  # `work_bufs[1][:half_elems]` is now free for `v8_t` / Spark workspace!

            kv_head = comm.seq_to_head(kv_pack, head_first=True)  # [2, total_rows, 192] BF16
            del kv_pack
            scales_all = comm.all_gather_rows(qk_scales_local)  # [total_blks, 72] FP32
            del qk_scales_local
            q_scale_h = scales_all[:, hs0 : hs0 + self.local_q].t().contiguous()
            k_scale_h = scales_all[:, self.num_heads_q + kv0 : self.num_heads_q + kv0 + local_kv].t().contiguous()
            del scales_all

            q8_h = q8_head_bf16.view(torch.float8_e4m3fn).view(self.local_q, ctx.total_rows, self.head_dim)
            k8_h = kv_head.view(torch.float8_e4m3fn)[:, :, : self.head_dim]
            v_h = kv_head[:, :, self.head_dim // 2 :]

            if use_2wave_fp8_out:
                attn_state = prepare_attention_prequant_qk(
                    q8_h,
                    k8_h,
                    v_h,
                    q_scale_h,
                    k_scale_h,
                    k_mean_local,
                    sinks,
                    va_len=ctx.va_len,
                    max_text_len=ctx.max_text_len,
                    text_length=text_length,
                    v_min=ctx.v_min if (ctx.v_max > ctx.v_min or ctx.ref_max > 0) else None,
                    v_max=ctx.v_max if (ctx.v_max > ctx.v_min or ctx.ref_max > 0) else None,
                    v_active=v_active,
                    ref_max=ctx.ref_max,
                    ref_active=ref_active,
                    v8_work_buf=work_bufs[1][:half_elems],
                    spark_step_tau=spark_step_tau,
                )
                # 2-wave FP8-packed attention overlapping Wave 0 DMA (`comm_stream`) with Wave 1 compute (`main_stream`).
                wave_elems = 8 * ctx.total_rows * 66  # = rows * 2112 BF16 (25.8% of work_bufs[0])
                attn_w0 = work_bufs[0][0:wave_elems].view(8, ctx.total_rows, 66)
                attn_w1 = work_bufs[0][wave_elems : 2 * wave_elems].view(8, ctx.total_rows, 66)
                seq_w0_dst = work_bufs[0][2 * wave_elems : 3 * wave_elems]
                launch_attention_wave_prequant(attn_state, head_offset=0, num_heads=8, out=attn_w0, out_fp8_packed=True)
                if comm.comm_stream is not None and comm._ev_a is not None and comm._ev_b is not None:
                    main_stream = torch.cuda.current_stream(q8_h.device)
                    comm._ev_a.record(main_stream)
                    with torch.cuda.stream(comm.comm_stream):
                        comm.comm_stream.wait_event(comm._ev_a)
                        seq_w0 = comm.head_to_seq(attn_w0, out=seq_w0_dst, head_first=True)
                        comm._ev_b.record(comm.comm_stream)
                    launch_attention_wave_prequant(attn_state, head_offset=8, num_heads=8, out=attn_w1, out_fp8_packed=True)
                    main_stream.wait_event(comm._ev_b)
                else:
                    seq_w0 = comm.head_to_seq(attn_w0, out=seq_w0_dst, head_first=True)
                    launch_attention_wave_prequant(attn_state, head_offset=8, num_heads=8, out=attn_w1, out_fp8_packed=True)
                del attn_state, attn_w0, q8_h, k8_h, v_h, kv_head, q8_head_bf16, q_scale_h, k_scale_h, k_mean_local
                # `work_bufs[1]` is now 100% free!
                seq_w1 = comm.head_to_seq(attn_w1, out=work_bufs[1][:wave_elems], head_first=True)
                del attn_w1
            else:
                attn_out = attention_with_sinks_prequant_qk(
                    q8_h,
                    k8_h,
                    v_h,
                    q_scale_h,
                    k_scale_h,
                    k_mean_local,
                    sinks,
                    va_len=ctx.va_len,
                    max_text_len=ctx.max_text_len,
                    text_length=text_length,
                    v_min=ctx.v_min if (ctx.v_max > ctx.v_min or ctx.ref_max > 0) else None,
                    v_max=ctx.v_max if (ctx.v_max > ctx.v_min or ctx.ref_max > 0) else None,
                    v_active=v_active,
                    ref_max=ctx.ref_max,
                    ref_active=ref_active,
                    out=work_bufs[0][: rows * self.q_size],
                    v8_work_buf=work_bufs[1][:half_elems],
                    spark_step_tau=spark_step_tau,
                )
                del q8_h, k8_h, v_h, kv_head, q8_head_bf16, q_scale_h, k_scale_h, k_mean_local
                out = comm.head_to_seq(attn_out, out=work_bufs[1][: rows * self.q_size], head_first=True)
                del attn_out
        else:
            q_dst = None if work_bufs is None else work_bufs[1][: rows * self.q_size]
            out_dst = None if work_bufs is None else work_bufs[0][: rows * self.q_size]
            q = comm.seq_to_head(q, out=q_dst)
            kv_pack = torch.cat(
                (k.view(rows, ws, local_kv, self.head_dim), v.view(rows, ws, local_kv, self.head_dim)), dim=2
            ).reshape(rows, 2 * self.num_heads_kv, self.head_dim)
            del k, v
            kv_head = comm.seq_to_head(kv_pack)  # [total_rows, 2 * local_kv, head_dim]
            del kv_pack
            k_head = kv_head[:, :local_kv]
            v_head = kv_head[:, local_kv:]
            q = attention_with_sinks_graph_safe(
                q,
                k_head,
                v_head,
                sinks,
                va_len=ctx.va_len,
                max_text_len=ctx.max_text_len,
                text_length=text_length,
                v_min=ctx.v_min if (ctx.v_max > ctx.v_min or ctx.ref_max > 0) else None,
                v_max=ctx.v_max if (ctx.v_max > ctx.v_min or ctx.ref_max > 0) else None,
                v_active=v_active,
                ref_max=ctx.ref_max,
                ref_active=ref_active,
                chunk_rows=32768,
                inplace=True,
                work_buf=out_dst,
            )
            del k_head, v_head, kv_head
            out = comm.head_to_seq(q, out=out_dst)
            del q

        # 4. Fused sigmoid-gate -> NVFP4 (or FP8 fallback) + SM120 output projection directly into mHC residual stream.
        proj_out = None if mhc_target is not None else torch.empty((rows, HIDDEN_SIZE), dtype=torch.bfloat16, device=g.device)

        if use_nvfp4:
            def _emit_proj_nvfp4(i0: int, i1: int, wq_p: torch.Tensor, ws_p: torch.Tensor, alpha_p: torch.Tensor) -> None:
                if seq_w0 is not None and seq_w1 is not None:
                    g4, sg = attn_sigmoid_gate_fp8_packed_2wave_to_nvfp4(seq_w0[i0:i1], seq_w1[i0:i1], g[i0:i1], gs=8.0)
                else:
                    assert out is not None
                    g4, sg = attn_sigmoid_gate_bf16_to_nvfp4(out[i0:i1], g[i0:i1], gs=8.0)
                if mhc_target is not None:
                    s_t, hp_t, hr_t = mhc_target
                    mhc_post_4_inplace(s_t[i0:i1], nvfp4_linear_b12x(g4, sg, wq_p, ws_p, alpha_p), hp_t[i0:i1], hr_t[i0:i1])
                else:
                    assert proj_out is not None
                    nvfp4_linear_b12x(g4, sg, wq_p, ws_p, alpha_p, out=proj_out[i0:i1])
                del g4, sg

            if self.linear_proj.num_modality == 1:
                wq_p, ws_p, alpha_p = self.linear_proj.nvfp4_params(act_gs=8.0)
                for c0 in range(0, rows, chunk):
                    _emit_proj_nvfp4(c0, min(rows, c0 + chunk), wq_p, ws_p, alpha_p)
            else:
                off = 0
                for m, n in enumerate(ctx.sizes):
                    if n > 0:
                        wq_p, ws_p, alpha_p = self.linear_proj.nvfp4_params(m, act_gs=8.0)
                        for c0 in range(0, n, chunk):
                            _emit_proj_nvfp4(off + c0, off + min(n, c0 + chunk), wq_p, ws_p, alpha_p)
                        off += n
        else:
            assert out is not None
            def _emit_proj(i0: int, i1: int, w8_proj: torch.Tensor, sw_proj: torch.Tensor) -> None:
                g8, sg = attn_sigmoid_gate_fp8_triton(out[i0:i1], g[i0:i1])
                if mhc_target is not None:
                    s_t, hp_t, hr_t = mhc_target
                    mhc_post_4_inplace(s_t[i0:i1], fp8_scaled_mm(g8, sg, w8_proj, sw_proj), hp_t[i0:i1], hr_t[i0:i1])
                else:
                    assert proj_out is not None
                    fp8_scaled_mm(g8, sg, w8_proj, sw_proj, out=proj_out[i0:i1])

            if self.linear_proj.num_modality == 1:
                w8_proj, sw_proj = unpack_nvfp4_to_fp8_rowwise(
                    self.linear_proj.weight, self.linear_proj.weight_scale, self.linear_proj.weight_scale_2
                )
                for c0 in range(0, rows, chunk):
                    _emit_proj(c0, min(rows, c0 + chunk), w8_proj, sw_proj)
                del w8_proj, sw_proj
            else:
                step = self.linear_proj.out_features
                off = 0
                for m, n in enumerate(ctx.sizes):
                    if n > 0:
                        s0, s1 = m * step, (m + 1) * step
                        w8_proj, sw_proj = unpack_nvfp4_to_fp8_rowwise(
                            self.linear_proj.weight[s0:s1],
                            self.linear_proj.weight_scale[s0:s1],
                            self.linear_proj.weight_scale_2,
                        )
                        for c0 in range(0, n, chunk):
                            _emit_proj(off + c0, off + min(n, c0 + chunk), w8_proj, sw_proj)
                        del w8_proj, sw_proj
                        off += n
        del out, seq_w0, seq_w1, g
        return proj_out

    def forward(
        self,
        x: torch.Tensor,
        rope: torch.Tensor,
        ctx: StaticRankContext,
        text_length: torch.Tensor,
        comm: Magi2CommTP4,
        v_active: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        out = self.forward_normed([self.pre_norm(x, ctx.sizes)], rope, ctx, text_length, comm, v_active=v_active)
        assert out is not None
        return out


class Magi2DenseMLP(nn.Module):
    def __init__(self, num_modality: int) -> None:
        super().__init__()
        self.pre_norm = Magi2RMSNorm(HIDDEN_SIZE, num_modality)
        self.gate_up_proj = Magi2GroupedLinear(HIDDEN_SIZE, 2 * INTERMEDIATE_SIZE, num_modality, nvfp4=True)
        self.down_proj = Magi2GroupedLinear(INTERMEDIATE_SIZE, HIDDEN_SIZE, num_modality, nvfp4=True)

    def forward_normed_fp8(
        self,
        x8: torch.Tensor,
        sx: torch.Tensor,
        ctx: StaticRankContext,
        *,
        mhc_target: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> Optional[torch.Tensor]:
        rows = x8.shape[0]
        out = None if mhc_target is not None else torch.empty((rows, HIDDEN_SIZE), dtype=torch.bfloat16, device=x8.device)
        chunk = 4096

        def _emit_mlp(
            i0: int,
            i1: int,
            w8_gu: torch.Tensor,
            sw_gu: torch.Tensor,
            w8_dn: torch.Tensor,
            sw_dn: torch.Tensor,
        ) -> None:
            pairs = fp8_scaled_mm(x8[i0:i1], sx[i0:i1], w8_gu, sw_gu)
            h8, sh = swiglu7_fp8_triton(pairs)
            del pairs
            if mhc_target is not None:
                s_t, hp_t, hr_t = mhc_target
                mhc_post_4_inplace(s_t[i0:i1], fp8_scaled_mm(h8, sh, w8_dn, sw_dn), hp_t[i0:i1], hr_t[i0:i1])
            else:
                assert out is not None
                fp8_scaled_mm(h8, sh, w8_dn, sw_dn, out=out[i0:i1])

        if self.gate_up_proj.num_modality == 1:
            w8_gu, sw_gu = unpack_nvfp4_to_fp8_rowwise(
                self.gate_up_proj.weight, self.gate_up_proj.weight_scale, self.gate_up_proj.weight_scale_2
            )
            w8_dn, sw_dn = unpack_nvfp4_to_fp8_rowwise(
                self.down_proj.weight, self.down_proj.weight_scale, self.down_proj.weight_scale_2
            )
            for c0 in range(0, rows, chunk):
                _emit_mlp(c0, min(rows, c0 + chunk), w8_gu, sw_gu, w8_dn, sw_dn)
            del w8_gu, sw_gu, w8_dn, sw_dn
        else:
            gu_step = self.gate_up_proj.out_features
            dn_step = self.down_proj.out_features
            off = 0
            for m, n in enumerate(ctx.sizes):
                if n > 0:
                    w8_gu, sw_gu = unpack_nvfp4_to_fp8_rowwise(
                        self.gate_up_proj.weight[m * gu_step : (m + 1) * gu_step],
                        self.gate_up_proj.weight_scale[m * gu_step : (m + 1) * gu_step],
                        self.gate_up_proj.weight_scale_2,
                    )
                    w8_dn, sw_dn = unpack_nvfp4_to_fp8_rowwise(
                        self.down_proj.weight[m * dn_step : (m + 1) * dn_step],
                        self.down_proj.weight_scale[m * dn_step : (m + 1) * dn_step],
                        self.down_proj.weight_scale_2,
                    )
                    for c0 in range(0, n, chunk):
                        _emit_mlp(off + c0, off + min(n, c0 + chunk), w8_gu, sw_gu, w8_dn, sw_dn)
                    del w8_gu, sw_gu, w8_dn, sw_dn
                    off += n
        return out

    def forward_normed_nvfp4(
        self,
        x4_slices: list[tuple[int, int, int, torch.Tensor, torch.Tensor]],
        ctx: StaticRankContext,
        *,
        act_gs: float = 16.0,
        mhc_target: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> Optional[torch.Tensor]:
        """Native SM120 NVFP4 DenseMLP (`~1,050 TFLOPS`) consuming pre-quantized per-modality NVFP4 slices."""
        rows = ctx.local_rows
        dev = x4_slices[0][3].device if x4_slices else self.gate_up_proj.weight.device
        out = None if mhc_target is not None else torch.empty((rows, HIDDEN_SIZE), dtype=torch.bfloat16, device=dev)
        chunk = 8192
        for m, off, n, a4_m, sa_m in x4_slices:
            mod_idx = None if self.gate_up_proj.num_modality == 1 else m
            wq_gu, ws_gu, alpha_gu = self.gate_up_proj.nvfp4_params(mod_idx, act_gs=act_gs)
            wq_dn, ws_dn, alpha_dn = self.down_proj.nvfp4_params(mod_idx, act_gs=32.0)
            for c0 in range(0, n, chunk):
                c1 = min(n, c0 + chunk)
                i0, i1 = off + c0, off + c1
                sa_c = _slice_nvfp4_sa(sa_m, c0, c1, HIDDEN_SIZE)
                pairs = nvfp4_linear_b12x(a4_m[c0:c1], sa_c, wq_gu, ws_gu, alpha_gu)
                h4, sh = swiglu7_nvfp4_triton(pairs, gs=32.0)
                del pairs
                if mhc_target is not None:
                    s_t, hp_t, hr_t = mhc_target
                    mhc_post_4_inplace(s_t[i0:i1], nvfp4_linear_b12x(h4, sh, wq_dn, ws_dn, alpha_dn), hp_t[i0:i1], hr_t[i0:i1])
                else:
                    assert out is not None
                    nvfp4_linear_b12x(h4, sh, wq_dn, ws_dn, alpha_dn, out=out[i0:i1])
                del h4, sh
        x4_slices.clear()
        return out

    def forward(self, x: torch.Tensor, ctx: StaticRankContext) -> torch.Tensor:
        x8, sx = self.pre_norm.forward_fp8(x, ctx.sizes)
        out = self.forward_normed_fp8(x8, sx, ctx)
        assert out is not None
        return out


_CSF_PAIR_PROGRAMS: dict[tuple[tuple[int, ...], tuple[int, ...]], Any] = {}


def _encode_nvfp4_scales_to_csf(scale_f8_3d: torch.Tensor) -> Any:
    """Losslessly compress `F8_128x4`-swizzled `[E, R, C]` NVFP4 scales into a `b12x` `Nvfp4CsfBatch`."""
    from b12x._lib.quant._nvfp4_csf_prepare import convert_nvfp4_csf_storage
    from b12x._lib.quant.csf_encode import encode_csf_source

    e, r, c = scale_f8_3d.shape
    unswizzled = (
        scale_f8_3d.contiguous()
        .view(torch.uint8)
        .view(e, r // 128, c // 4, 32, 4, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .contiguous()
        .view(e, r, c)
    )
    src = encode_csf_source(unswizzled, quantization="nvfp4")
    fixed, exceptions = src.components
    return convert_nvfp4_csf_storage(
        fixed,
        exceptions.view(torch.uint8),
        src.starts.to(torch.int64),
        rows=r,
        columns=c,
    )


def _get_csf_pair_program(first: Any, second: Any) -> Any:
    from b12x._lib.quant.nvfp4_csf import compile_nvfp4_csf_pair

    key = (first.geometry, second.geometry)
    prog = _CSF_PAIR_PROGRAMS.get(key)
    if prog is None:
        prog = compile_nvfp4_csf_pair(first.geometry, second.geometry, False)
        _CSF_PAIR_PROGRAMS[key] = prog
    return prog


class Magi2NVFP4ExpertBank(nn.Module):
    """VRAM-resident 3D NVFP4 expert bank `[lE, out, in]` with 100% lossless per-head NVFP4-CSF scales."""

    def __init__(self, local_heads: int, experts_per_head: int, out_features: int, in_features: int) -> None:
        super().__init__()
        self.local_heads = int(local_heads)
        self.experts_per_head = int(experts_per_head)
        self.out_features = int(out_features)
        self.in_features = int(in_features)
        num_experts = self.local_heads * self.experts_per_head
        cols = in_features // 16
        self.register_buffer("weight", torch.empty(num_experts, out_features, in_features // 2, dtype=torch.uint8))
        self.register_buffer("weight_scale_2", torch.empty(num_experts, dtype=torch.float32))
        for h in range(self.local_heads):
            self.register_buffer(
                f"csf_fixed_{h}",
                torch.empty(self.experts_per_head, out_features // 128, 128 * (1 + cols // 2), dtype=torch.uint8),
            )
            self.register_buffer(f"csf_exceptions_{h}", torch.empty(4, dtype=torch.uint8))
            self.register_buffer(
                f"csf_task_offsets_{h}",
                torch.empty(self.experts_per_head, out_features // 128 + 1, dtype=torch.int64),
            )

    def csf_batch(self, h: int) -> Any:
        from b12x._lib.quant.nvfp4_csf import Nvfp4CsfBatch

        return Nvfp4CsfBatch(
            fixed=getattr(self, f"csf_fixed_{h}"),
            exceptions=getattr(self, f"csf_exceptions_{h}"),
            task_offsets=getattr(self, f"csf_task_offsets_{h}"),
            rows=self.out_features,
            columns=self.in_features // 16,
        )

    def numeric_tensors(self) -> tuple[torch.Tensor, ...]:
        out: list[torch.Tensor] = [self.weight]
        for h in range(self.local_heads):
            out.append(getattr(self, f"csf_fixed_{h}"))
            out.append(getattr(self, f"csf_exceptions_{h}"))
            out.append(getattr(self, f"csf_task_offsets_{h}"))
        return tuple(out)


declare_module_buffers(
    f"{Magi2NVFP4ExpertBank.__module__}.{Magi2NVFP4ExpertBank.__qualname__}",
    (
        "weight",
        "weight_scale_2",
        *(
            name
            for h in range(MOE_NUM_HEADS // 4)
            for name in (f"csf_fixed_{h}", f"csf_exceptions_{h}", f"csf_task_offsets_{h}")
        ),
    ),
)


class Magi2MultiHeadMoETP4(nn.Module):
    """4-GPU expert-parallel multi-head MoE using persistent W4A4 NVFP4 grouped GEMM + lossless CSF scales."""

    def __init__(self, *, rank: int, world_size: int) -> None:
        super().__init__()
        self.rank = rank
        self.world_size = world_size
        self.num_heads = MOE_NUM_HEADS
        self.num_experts = MOE_NUM_EXPERTS
        self.top_k = MOE_TOP_K
        self.route_scale = MOE_ROUTE_SCALE
        self.d_head = MOE_SPLIT_MERGE_INTERMEDIATE // MOE_NUM_HEADS
        self.d_expert = MOE_EXPERT_INTERMEDIATE
        self.local_heads = MOE_NUM_HEADS // world_size
        self.head_start = rank * self.local_heads

        e = self.num_experts
        self.router = nn.Module()
        self.router.weight = nn.Parameter(torch.empty(self.num_heads * e, self.d_head, dtype=torch.float32))
        self.router.register_buffer("expert_bias", torch.zeros(self.num_heads * e, dtype=torch.float32))
        self.W_gate_up = Magi2NVFP4ExpertBank(self.local_heads, e, 2 * self.d_expert, self.d_head)
        self.W_down = Magi2NVFP4ExpertBank(self.local_heads, e, self.d_head, self.d_expert)

    def _build_b12x_view(self, h: int, csf_s1: torch.Tensor, csf_s2: torch.Tensor) -> Any:
        """Build zero-copy SM120 CuTe-DSL `_WeightViews` over rank-local FP4 weights + active CSF scratch scales."""
        import cutlass.cute as cute
        from cutlass.cute.runtime import make_ptr
        from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_dispatch import _WeightViews

        e = self.num_experts
        d = self.d_head
        d_exp = self.d_expert
        e0, e1 = h * e, (h + 1) * e
        w1_fp4 = self.W_gate_up.weight[e0:e1]
        w1_alpha = self.W_gate_up.weight_scale_2[e0:e1]
        w2_fp4 = self.W_down.weight[e0:e1]
        w2_alpha = self.W_down.weight_scale_2[e0:e1]

        w13_sf = csf_s1.view(e * 2 * d_exp, d // 16)
        down_sf = csf_s2.view(e * d, d_exp // 16)
        w13 = w1_fp4.permute(1, 2, 0).view(torch.float4_e2m1fn_x2)
        down = w2_fp4.permute(1, 2, 0).view(torch.float4_e2m1fn_x2)
        bm_w13 = w1_fp4.reshape(e * 2, d_exp, d // 2).permute(1, 2, 0).view(torch.float4_e2m1fn_x2)
        tma_w13 = w1_fp4.permute(1, 2, 0).view(torch.float4_e2m1fn_x2)
        sf_dtype = cute.Float8E4M3FN
        return _WeightViews(
            w13_fp4=w13,
            down_fp4=down,
            _legacy_builder=None,
            static_w13_fp4=bm_w13,
            static_down_fp4=down,
            intermediate_size=d_exp,
            static_intermediate_size=d_exp,
            static_w13_sf_storage=None,
            static_down_sf_storage=None,
            branch_major_w13_fp4=bm_w13,
            branch_major_down_fp4=down,
            tma_w13_fp4=tma_w13,
            tma_down_fp4=down,
            static_family_w1_storage=None,
            static_family_w2_storage=None,
            sfb_w13_ptr=make_ptr(sf_dtype, w13_sf.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
            sfb_down_ptr=make_ptr(sf_dtype, down_sf.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
            w1_alpha=w1_alpha,
            w2_alpha=w2_alpha,
            w1_storage=w1_fp4,
            w1_scale_storage=w13_sf,
            w2_storage=w2_fp4,
            w2_scale_storage=down_sf,
            _w13_sf_storage=w13_sf,
            _down_sf_storage=down_sf,
            source_scales=False,
            _padded_scale_builder=None,
        )

    def _route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        lh, e = self.local_heads, self.num_experts
        rows = slice(self.head_start * e, (self.head_start + lh) * e)
        gate = self.router.weight[rows].view(lh, e, self.d_head).float()
        scores = torch.sigmoid(torch.einsum("shd,hed->hse", x.float(), gate))
        biased = scores + self.router.expert_bias[rows].view(lh, 1, e)
        ids = biased.topk(self.top_k, dim=-1).indices
        probs = F.normalize(scores.gather(-1, ids), p=1, dim=-1, eps=1e-12) * self.route_scale
        return probs, ids

    def _route_head_chunk(self, x_hc: torch.Tensor, h: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Route one head's `[C, d_head]` chunk (avoids materializing `[total_s, lh, d_head]` FP32)."""
        e = self.num_experts
        g_idx = self.head_start + h
        rows = slice(g_idx * e, (g_idx + 1) * e)
        gate = self.router.weight[rows].float()  # [e, d_head]
        scores = torch.sigmoid(torch.mm(x_hc.float(), gate.t()))  # [C, e]
        biased = scores + self.router.expert_bias[rows].unsqueeze(0)
        ids = biased.topk(self.top_k, dim=-1).indices  # [C, top_k]
        probs = F.normalize(scores.gather(-1, ids), p=1, dim=-1, eps=1e-12) * self.route_scale
        return probs, ids

    def forward_heads_fp8_pipelined(
        self,
        heads_fp8: torch.Tensor,
        comm: Magi2CommTP4,
        local_rows: int,
        *,
        buf_a: torch.Tensor,
        buf_b: torch.Tensor,
        moe_runtime: tuple[Any, ...],
        active_mask_info: Optional[tuple[torch.Tensor, int, torch.Tensor, int, int, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Per-head pipelined SM120 gated NVFP4 MoE + overlapped FP8-packed `head_to_seq` (`[4, M, 4, 264]`).

        Expects `heads_fp8 [4, total_s, 258]` in `buf_b[4128*M : 8256*M]` and keeps `buf_a[2048*M : 8192*M]`
        (shared + modality output) completely untouched for zero-VRAM single-pass `mhc_post_4_inplace`.
        """
        install_sm120_gated_moe_n2048()
        from b12x._lib.quant.nvfp4_csf import decode_nvfp4_csf_pair
        from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_dispatch import launch_sm120_moe

        moe_ws, unit_scale, max_chunk, csf_s1, csf_s2, csf_dummy_ids = moe_runtime
        lh, total_s, _ = heads_fp8.shape
        d = self.d_head
        e = self.num_experts
        assert lh == 4 and d == 512
        row_chunk = min(total_s, max_chunk)
        out_head_bf16 = buf_a[: total_s * d].view(total_s, d)
        use_comm_stream = (
            comm.comm_stream is not None
            and comm._ev_a is not None
            and comm._ev_b is not None
        )
        main_stream = torch.cuda.current_stream(heads_fp8.device)
        dma_pending = False

        for h in range(lh):
            e0, e1 = h * e, (h + 1) * e
            b1 = self.W_gate_up.csf_batch(h)
            b2 = self.W_down.csf_batch(h)
            decode_nvfp4_csf_pair(
                b1,
                b2,
                csf_dummy_ids,
                csf_s1,
                csf_s2,
                mode=3,
                program=_get_csf_pair_program(b1, b2),
            )
            w_gu_q = self.W_gate_up.weight[e0:e1]
            w_gu_s2 = self.W_gate_up.weight_scale_2[e0:e1]
            w_dn_q = self.W_down.weight[e0:e1]
            w_dn_s2 = self.W_down.weight_scale_2[e0:e1]
            wv = self._build_b12x_view(h, csf_s1, csf_s2)
            g_idx = self.head_start + h
            r_slice = slice(g_idx * e, (g_idx + 1) * e)
            gate_h = self.router.weight[r_slice]
            ebias_h = self.router.expert_bias[r_slice]
            for s0 in range(0, total_s, row_chunk):
                s1 = min(total_s, s0 + row_chunk)
                x_c = dequant_fp8_packed_to_bf16(heads_fp8[h, s0:s1], dim=d)
                bounds = (s0, *active_mask_info) if active_mask_info is not None else None
                ids_i32, probs_f32 = fused_moe_router_topk8(
                    x_c,
                    gate_h,
                    ebias_h,
                    route_scale=self.route_scale,
                    active_bounds=bounds,
                )
                launch_sm120_moe(
                    a=x_c,
                    topk_ids=ids_i32,
                    topk_weights=probs_f32,
                    w1_weight=w_gu_q,
                    w1_weight_sf=csf_s1,
                    w1_alpha=w_gu_s2,
                    fc2_input_scale=unit_scale,
                    input_global_scale=unit_scale,
                    w2_weight=w_dn_q,
                    w2_weight_sf=csf_s2,
                    w2_alpha=w_dn_s2,
                    num_experts=e,
                    top_k=self.top_k,
                    num_local_experts=e,
                    scatter_output=out_head_bf16[s0:s1],
                    activation="swigluoai_uninterleave",
                    swiglu_alpha=1.702,
                    swiglu_beta=1.0,
                    swiglu_limit=7.0,
                    quant_mode="nvfp4",
                    fast_math=True,
                    _workspace=moe_ws,
                    _weight_views=wv,
                )
                del x_c, ids_i32, probs_f32

            if dma_pending:
                assert comm._ev_b is not None
                main_stream.wait_event(comm._ev_b)
                dma_pending = False

            send_slice = (
                buf_b[4096 * local_rows : 5152 * local_rows]
                if h < lh - 1
                else buf_b[4224 * local_rows : 5280 * local_rows]
            )
            fp8_send = quant_bf16_to_fp8_packed(out_head_bf16.unsqueeze(0), packed_bf16_dim=264, out=send_slice)
            seq_h_dst = buf_b[h * 1056 * local_rows : (h + 1) * 1056 * local_rows]
            if h < lh - 1 and use_comm_stream:
                assert comm.comm_stream is not None and comm._ev_a is not None and comm._ev_b is not None
                comm._ev_a.record(main_stream)
                with torch.cuda.stream(comm.comm_stream):
                    comm.comm_stream.wait_event(comm._ev_a)
                    comm.head_to_seq(fp8_send, out=seq_h_dst, head_first=True)
                    comm._ev_b.record(comm.comm_stream)
                dma_pending = True
            else:
                comm.head_to_seq(fp8_send, out=seq_h_dst, head_first=True)

        return buf_b[: 4224 * local_rows].view(lh, local_rows, self.world_size, 264)

    def forward_heads(
        self,
        heads: torch.Tensor,
        comm: Magi2CommTP4,
        tile_table: torch.Tensor,
        total_tiles: torch.Tensor,
        offsets_buf: torch.Tensor,
        local_rows: int,
        *,
        out_buf: Optional[torch.Tensor] = None,
        moe_runtime: Optional[tuple[Any, torch.Tensor, int]] = None,
        head_first: bool = False,
        seq_out_buf: Optional[torch.Tensor] = None,
        active_mask_info: Optional[tuple[torch.Tensor, int, torch.Tensor, int, int, torch.Tensor]] = None,
    ) -> torch.Tensor:
        e = self.num_experts
        if moe_runtime is not None:
            install_sm120_gated_moe_n2048()
            from b12x._lib.quant.nvfp4_csf import decode_nvfp4_csf_pair
            from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_dispatch import launch_sm120_moe

            moe_ws, unit_scale, max_chunk, csf_s1, csf_s2, csf_dummy_ids = moe_runtime
            if head_first:
                lh, total_s, d = heads.shape
                row_chunk = min(total_s, max_chunk)
                # Write directly into contiguous `[lh, total_s, d]` in `out_buf` (zero input/output copies!).
                out_heads = (
                    out_buf[: lh * total_s * d].view(lh, total_s, d)
                    if (out_buf is not None and lh * total_s * d <= out_buf.numel())
                    else torch.empty((lh, total_s, d), dtype=heads.dtype, device=heads.device)
                )
                for h in range(lh):
                    e0, e1 = h * e, (h + 1) * e
                    b1 = self.W_gate_up.csf_batch(h)
                    b2 = self.W_down.csf_batch(h)
                    decode_nvfp4_csf_pair(
                        b1,
                        b2,
                        csf_dummy_ids,
                        csf_s1,
                        csf_s2,
                        mode=3,
                        program=_get_csf_pair_program(b1, b2),
                    )
                    w_gu_q = self.W_gate_up.weight[e0:e1]
                    w_gu_s2 = self.W_gate_up.weight_scale_2[e0:e1]
                    w_dn_q = self.W_down.weight[e0:e1]
                    w_dn_s2 = self.W_down.weight_scale_2[e0:e1]
                    wv = self._build_b12x_view(h, csf_s1, csf_s2)
                    g_idx = self.head_start + h
                    r_slice = slice(g_idx * e, (g_idx + 1) * e)
                    gate_h = self.router.weight[r_slice]
                    ebias_h = self.router.expert_bias[r_slice]
                    for s0 in range(0, total_s, row_chunk):
                        s1 = min(total_s, s0 + row_chunk)
                        x_c = heads[h, s0:s1]
                        bounds = (s0, *active_mask_info) if active_mask_info is not None else None
                        ids_i32, probs_f32 = fused_moe_router_topk8(
                            x_c,
                            gate_h,
                            ebias_h,
                            route_scale=self.route_scale,
                            active_bounds=bounds,
                        )
                        launch_sm120_moe(
                            a=x_c,
                            topk_ids=ids_i32,
                            topk_weights=probs_f32,
                            w1_weight=w_gu_q,
                            w1_weight_sf=csf_s1,
                            w1_alpha=w_gu_s2,
                            fc2_input_scale=unit_scale,
                            input_global_scale=unit_scale,
                            w2_weight=w_dn_q,
                            w2_weight_sf=csf_s2,
                            w2_alpha=w_dn_s2,
                            num_experts=e,
                            top_k=self.top_k,
                            num_local_experts=e,
                            scatter_output=out_heads[h, s0:s1],
                            activation="swigluoai_uninterleave",
                            swiglu_alpha=1.702,
                            swiglu_beta=1.0,
                            swiglu_limit=7.0,
                            quant_mode="nvfp4",
                            _workspace=moe_ws,
                            _weight_views=wv,
                        )
                        del ids_i32, probs_f32
                return comm.head_to_seq(out_heads, out=seq_out_buf, head_first=True).reshape(local_rows, -1)

            total_s, lh, d = heads.shape
            row_chunk = min(total_s, max_chunk)
            for h in range(lh):
                e0, e1 = h * e, (h + 1) * e
                b1 = self.W_gate_up.csf_batch(h)
                b2 = self.W_down.csf_batch(h)
                decode_nvfp4_csf_pair(
                    b1,
                    b2,
                    csf_dummy_ids,
                    csf_s1,
                    csf_s2,
                    mode=3,
                    program=_get_csf_pair_program(b1, b2),
                )
                w_gu_q = self.W_gate_up.weight[e0:e1]
                w_gu_s2 = self.W_gate_up.weight_scale_2[e0:e1]
                w_dn_q = self.W_down.weight[e0:e1]
                w_dn_s2 = self.W_down.weight_scale_2[e0:e1]
                wv = self._build_b12x_view(h, csf_s1, csf_s2)
                g_idx = self.head_start + h
                r_slice = slice(g_idx * e, (g_idx + 1) * e)
                gate_h = self.router.weight[r_slice]
                ebias_h = self.router.expert_bias[r_slice]
                for s0 in range(0, total_s, row_chunk):
                    s1 = min(total_s, s0 + row_chunk)
                    c = s1 - s0
                    chunk_h = heads[s0:s1, h]
                    x_c = chunk_h.contiguous()
                    ids_i32, probs_f32 = fused_moe_router_topk8(
                        x_c, gate_h, ebias_h, route_scale=self.route_scale
                    )
                    scatter_out = (
                        out_buf[: c * d].view(c, d)
                        if (out_buf is not None and c * d <= out_buf.numel())
                        else torch.empty((c, d), dtype=heads.dtype, device=heads.device)
                    )
                    launch_sm120_moe(
                        a=x_c,
                        topk_ids=ids_i32,
                        topk_weights=probs_f32,
                        w1_weight=w_gu_q,
                        w1_weight_sf=csf_s1,
                        w1_alpha=w_gu_s2,
                        fc2_input_scale=unit_scale,
                        input_global_scale=unit_scale,
                        w2_weight=w_dn_q,
                        w2_weight_sf=csf_s2,
                        w2_alpha=w_dn_s2,
                        num_experts=e,
                        top_k=self.top_k,
                        num_local_experts=e,
                        scatter_output=scatter_out,
                        activation="swigluoai_uninterleave",
                        swiglu_alpha=1.702,
                        swiglu_beta=1.0,
                        swiglu_limit=7.0,
                        quant_mode="nvfp4",
                        _workspace=moe_ws,
                        _weight_views=wv,
                    )
                    chunk_h.copy_(scatter_out)
                    del x_c, ids_i32, probs_f32
            return comm.head_to_seq(heads, out=out_buf).reshape(local_rows, -1)

        # Fallback Triton W4A16 path (used when `moe_runtime` is not provided).
        from b12x._lib.quant.nvfp4_csf import decode_nvfp4_csf_pair

        total_s, lh, d = heads.shape
        row_chunk = min(total_s, 20480)
        csf_s1 = torch.empty((e, 2 * self.d_expert, self.d_head // 16), dtype=torch.float8_e4m3fn, device=heads.device)
        csf_s2 = torch.empty((e, self.d_head, self.d_expert // 16), dtype=torch.float8_e4m3fn, device=heads.device)
        csf_dummy_ids = torch.zeros((1,), dtype=torch.int32, device=heads.device)
        for h in range(lh):
            e0, e1 = h * e, (h + 1) * e
            b1 = self.W_gate_up.csf_batch(h)
            b2 = self.W_down.csf_batch(h)
            decode_nvfp4_csf_pair(b1, b2, csf_dummy_ids, csf_s1, csf_s2, mode=3, program=_get_csf_pair_program(b1, b2))
            w_gu_q = self.W_gate_up.weight[e0:e1]
            w_gu_s = csf_s1
            w_gu_s2 = self.W_gate_up.weight_scale_2[e0:e1]
            w_dn_q = self.W_down.weight[e0:e1]
            w_dn_s = csf_s2
            w_dn_s2 = self.W_down.weight_scale_2[e0:e1]
            for s0 in range(0, total_s, row_chunk):
                s1 = min(total_s, s0 + row_chunk)
                chunk_h = heads[s0:s1, h]
                probs, ids = self._route_head_chunk(chunk_h, h)
                flat = ids.reshape(-1)
                order = torch.argsort(flat, stable=True)
                tokens = order // self.top_k
                weights = probs.reshape(-1).index_select(0, order)
                inputs = chunk_h.index_select(0, tokens).contiguous()
                del probs, ids

                counts = torch.empty((e,), dtype=torch.int32, device=heads.device)
                count_experts(flat, counts)
                offsets_buf[0].zero_()
                torch.cumsum(counts, dim=0, out=offsets_buf[1:])
                build_moe_tile_table(offsets_buf, tile_table, total_tiles, num_experts=e, bm=64)

                pair_elems = inputs.shape[0] * (2 * self.d_expert)
                pair_dst = (
                    out_buf[:pair_elems].view(inputs.shape[0], 2 * self.d_expert)
                    if (out_buf is not None and pair_elems <= out_buf.numel())
                    else None
                )
                pair = nvfp4_grouped_mm(inputs, w_gu_q, w_gu_s, w_gu_s2, tile_table, total_tiles, out=pair_dst)
                del inputs
                hidden = swiglu7_fast(pair)
                del pair
                outputs = nvfp4_grouped_mm(hidden, w_dn_q, w_dn_s, w_dn_s2, tile_table, total_tiles)
                del hidden
                out_chunk = torch.zeros((s1 - s0, d), dtype=torch.float32, device=heads.device)
                out_chunk.index_add_(0, tokens, outputs.float() * weights[:, None])
                chunk_h.copy_(out_chunk.to(heads.dtype))
                del outputs, out_chunk

        return comm.head_to_seq(heads, out=out_buf).reshape(local_rows, -1)

    def forward(
        self,
        x: torch.Tensor,
        comm: Magi2CommTP4,
        tile_table: torch.Tensor,
        total_tiles: torch.Tensor,
        offsets_buf: torch.Tensor,
    ) -> torch.Tensor:
        s = x.shape[0]
        heads = comm.seq_to_head(x.view(s, self.num_heads, self.d_head))
        return self.forward_heads(heads, comm, tile_table, total_tiles, offsets_buf, s)


class Magi2MoELayerTP4(nn.Module):
    def __init__(self, *, rank: int, world_size: int) -> None:
        super().__init__()
        mid = MOE_SPLIT_MERGE_INTERMEDIATE
        self.pre_norm = Magi2RMSNorm(HIDDEN_SIZE, NUM_MODALITY)
        self.split_linear = Magi2GroupedLinear(HIDDEN_SIZE, mid, nvfp4=True)
        self.merge_linear = Magi2GroupedLinear(mid, HIDDEN_SIZE, nvfp4=True)
        self.moe_mlp = Magi2MultiHeadMoETP4(rank=rank, world_size=world_size)
        self.shared_gate_up_proj = Magi2GroupedLinear(HIDDEN_SIZE, 2 * MOE_SHARED_INTERMEDIATE, nvfp4=True)
        self.shared_down_proj = Magi2GroupedLinear(MOE_SHARED_INTERMEDIATE, HIDDEN_SIZE, nvfp4=True)
        self.modality_gate_up_proj = Magi2GroupedLinear(HIDDEN_SIZE, 2 * MOE_MODALITY_INTERMEDIATE, NUM_MODALITY, nvfp4=True)
        self.modality_down_proj = Magi2GroupedLinear(MOE_MODALITY_INTERMEDIATE, HIDDEN_SIZE, NUM_MODALITY, nvfp4=True)

    def forward_normed_nvfp4(
        self,
        x4_slices: list[tuple[int, int, int, torch.Tensor, torch.Tensor]],
        ctx: StaticRankContext,
        comm: Magi2CommTP4,
        tile_table: torch.Tensor,
        total_tiles: torch.Tensor,
        offsets_buf: torch.Tensor,
        *,
        act_gs: float = 16.0,
        mhc_target: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        work_bufs: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        moe_runtime: Optional[tuple[Any, ...]] = None,
        v_active: Optional[torch.Tensor] = None,
        ref_active: Optional[torch.Tensor] = None,
        text_length: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """SM120 roofline MoE layer: native NVFP4 linears + FP8-packed overlapped DMA + gated N=2048 MoE + 1-pass mHC."""
        rows = ctx.local_rows
        dev = x4_slices[0][3].device if x4_slices else self.split_linear.weight.device
        ws = comm.world_size
        chunk = 16384
        ms_chunks = comm._a2a_chunks(rows, (MOE_NUM_HEADS // ws) * 258, 2) if rows % 8 == 0 else 1
        mo_chunks = comm._a2a_chunks(rows, 1 * 264, 2) if rows % 8 == 0 else 1
        can_fp8_pipe = (
            moe_runtime is not None
            and work_bufs is not None
            and work_bufs[1].numel() >= rows * 8256
            and _plan_key("a2a", (ws, rows // ms_chunks, MOE_NUM_HEADS // ws, 258), torch.bfloat16) in comm.plans
            and _plan_key("a2a", (ws, rows // mo_chunks, 1, 264), torch.bfloat16) in comm.plans
        )
        assert can_fp8_pipe and work_bufs is not None and moe_runtime is not None
        buf_a, buf_b = work_bufs

        # 1. Native NVFP4 `split_linear` -> pack directly to FP8-packed `[rows, 16, 258]` in `buf_b[:4128*rows]`.
        wq_sp, ws_sp, alpha_sp = self.split_linear.nvfp4_params(act_gs=act_gs)
        split_fp8_send = buf_b[: rows * 4128].view(rows, MOE_NUM_HEADS, 258)
        for _m, off, n, a4_m, sa_m in x4_slices:
            for c0 in range(0, n, chunk):
                c1 = min(n, c0 + chunk)
                sa_c = _slice_nvfp4_sa(sa_m, c0, c1, HIDDEN_SIZE)
                sp_c = nvfp4_linear_b12x(a4_m[c0:c1], sa_c, wq_sp, ws_sp, alpha_sp)
                quant_bf16_to_fp8_packed(
                    sp_c.view(c1 - c0, MOE_NUM_HEADS, 512),
                    packed_bf16_dim=258,
                    out=split_fp8_send[off + c0 : off + c1],
                )
                del sp_c

        # 2. Fire FP8-packed `split_x` `seq_to_head` on `comm_stream` into `buf_b[4128*rows : 8256*rows]`
        #    concurrently with native NVFP4 `shared + modality` on `main_stream`!
        heads_fp8_dst = buf_b[rows * 4128 : rows * 8256]
        use_comm_stream = comm.comm_stream is not None and comm._ev_a is not None and comm._ev_b is not None
        if use_comm_stream:
            assert comm.comm_stream is not None and comm._ev_a is not None and comm._ev_b is not None
            main_stream = torch.cuda.current_stream(dev)
            comm._ev_a.record(main_stream)
            with torch.cuda.stream(comm.comm_stream):
                comm.comm_stream.wait_event(comm._ev_a)
                heads_fp8 = comm.seq_to_head(split_fp8_send, out=heads_fp8_dst, head_first=True)
                comm._ev_b.record(comm.comm_stream)
        else:
            heads_fp8 = comm.seq_to_head(split_fp8_send, out=heads_fp8_dst, head_first=True)

        # 3. Compute native NVFP4 `shared + modality` into `buf_a[2048*rows : 8192*rows]` (NO mHC write yet!).
        shared_mod = buf_a[rows * 2048 : rows * 8192].view(rows, HIDDEN_SIZE)
        wq_sgu, ws_sgu, alpha_sgu = self.shared_gate_up_proj.nvfp4_params(act_gs=act_gs)
        wq_sdn, ws_sdn, alpha_sdn = self.shared_down_proj.nvfp4_params(act_gs=32.0)
        for m, off, n, a4_m, sa_m in x4_slices:
            wq_mgu, ws_mgu, alpha_mgu = self.modality_gate_up_proj.nvfp4_params(m, act_gs=act_gs)
            wq_mdn, ws_mdn, alpha_mdn = self.modality_down_proj.nvfp4_params(m, act_gs=32.0)
            for c0 in range(0, n, chunk):
                c1 = min(n, c0 + chunk)
                i0, i1 = off + c0, off + c1
                sa_c = _slice_nvfp4_sa(sa_m, c0, c1, HIDDEN_SIZE)
                h4_s, sh_s = swiglu7_nvfp4_triton(nvfp4_linear_b12x(a4_m[c0:c1], sa_c, wq_sgu, ws_sgu, alpha_sgu), gs=32.0)
                nvfp4_linear_b12x(h4_s, sh_s, wq_sdn, ws_sdn, alpha_sdn, out=shared_mod[i0:i1])
                del h4_s, sh_s
                h4_m, sh_m = swiglu7_nvfp4_triton(nvfp4_linear_b12x(a4_m[c0:c1], sa_c, wq_mgu, ws_mgu, alpha_mgu), gs=32.0)
                shared_mod[i0:i1].add_(nvfp4_linear_b12x(h4_m, sh_m, wq_mdn, ws_mdn, alpha_mdn))
                del h4_m, sh_m
        x4_slices.clear()

        if use_comm_stream:
            assert comm._ev_b is not None
            torch.cuda.current_stream(dev).wait_event(comm._ev_b)
        del split_fp8_send

        active_mask_info: Optional[tuple[torch.Tensor, int, torch.Tensor, int, int, torch.Tensor]] = None
        if text_length is not None:
            v_max_i = ctx.v_max if ctx.v_max > 0 else ctx.va_len
            v_act_t = (
                v_active
                if v_active is not None
                else torch.full((1,), v_max_i, dtype=torch.int64, device=dev)
            )
            ref_act_t = (
                ref_active
                if (ctx.ref_max > 0 and ref_active is not None)
                else torch.zeros((1,), dtype=torch.int64, device=dev)
            )
            active_mask_info = (v_act_t, v_max_i, ref_act_t, v_max_i + ctx.ref_max, ctx.va_len, text_length)

        # 4. 4-head pipelined gated NVFP4 MoE + overlapped FP8-packed `head_to_seq` into `buf_b[:4224*rows]`.
        seq_4wave = self.moe_mlp.forward_heads_fp8_pipelined(
            heads_fp8,
            comm,
            rows,
            buf_a=buf_a,
            buf_b=buf_b,
            moe_runtime=moe_runtime,
            active_mask_info=active_mask_info,
        )
        del heads_fp8

        # 5. Native NVFP4 `merge_linear` + fused `mhc_post_4_add2_inplace(s, r_c, shared_mod)` (zero `add_` round-trip!).
        acc = None if mhc_target is not None else torch.empty((rows, HIDDEN_SIZE), dtype=torch.bfloat16, device=dev)
        wq_mg, ws_mg, alpha_mg = self.merge_linear.nvfp4_params(act_gs=8.0)
        for c0 in range(0, rows, chunk):
            c1 = min(rows, c0 + chunk)
            m4, sm = moe_fp8_packed_4wave_to_nvfp4(seq_4wave[:, c0:c1], gs=8.0)
            r_c = nvfp4_linear_b12x(m4, sm, wq_mg, ws_mg, alpha_mg)
            del m4, sm
            if mhc_target is not None:
                s_t, hp_t, hr_t = mhc_target
                mhc_post_4_add2_inplace(s_t[c0:c1], r_c, shared_mod[c0:c1], hp_t[c0:c1], hr_t[c0:c1])
            else:
                assert acc is not None
                r_c.add_(shared_mod[c0:c1])
                acc[c0:c1].copy_(r_c)
            del r_c
        del seq_4wave, shared_mod
        return acc

    def forward_normed_fp8(
        self,
        x8_box: list[tuple[torch.Tensor, torch.Tensor]],
        ctx: StaticRankContext,
        comm: Magi2CommTP4,
        tile_table: torch.Tensor,
        total_tiles: torch.Tensor,
        offsets_buf: torch.Tensor,
        *,
        mhc_target: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        work_bufs: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        moe_runtime: Optional[tuple[Any, torch.Tensor, int]] = None,
        v_active: Optional[torch.Tensor] = None,
        ref_active: Optional[torch.Tensor] = None,
        text_length: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        x8, sx = x8_box.pop()
        rows = x8.shape[0]
        chunk = 16384
        use_head_first = moe_runtime is not None
        heads_dst = None if work_bufs is None else work_bufs[1][: rows * MOE_SPLIT_MERGE_INTERMEDIATE]
        out_dst = None if work_bufs is None else work_bufs[0][: rows * MOE_SPLIT_MERGE_INTERMEDIATE]
        can_overlap = (
            use_head_first
            and work_bufs is not None
            and comm.comm_stream is not None
            and comm._ev_a is not None
            and comm._ev_b is not None
            and x8.data_ptr() != work_bufs[1].data_ptr()
        )

        # 1. When 2-stream overlap is enabled (`x8` is disjoint from `work_bufs[1]`), compute
        #    `split_linear` first (`x8 -> buf_a`) and fire `comm.seq_to_head(buf_a -> buf_b)` on
        #    `comm.comm_stream` concurrently with `shared + modality + mhc_post_4_inplace` on `main_stream`!
        split_x: Optional[torch.Tensor] = None
        heads: Optional[torch.Tensor] = None
        if can_overlap:
            assert work_bufs is not None and comm.comm_stream is not None and comm._ev_a is not None and comm._ev_b is not None
            w8_split, sw_split = unpack_nvfp4_to_fp8_rowwise(
                self.split_linear.weight, self.split_linear.weight_scale, self.split_linear.weight_scale_2
            )
            split_x = work_bufs[0].view(rows, self.split_linear.out_features)
            for c0 in range(0, rows, chunk):
                c1 = min(rows, c0 + chunk)
                fp8_scaled_mm(x8[c0:c1], sx[c0:c1], w8_split, sw_split, out=split_x[c0:c1])
            del w8_split, sw_split
            main_stream = torch.cuda.current_stream(x8.device)
            comm._ev_a.record(main_stream)
            with torch.cuda.stream(comm.comm_stream):
                comm.comm_stream.wait_event(comm._ev_a)
                heads = comm.seq_to_head(
                    split_x.view(rows, self.moe_mlp.num_heads, self.moe_mlp.d_head),
                    out=heads_dst,
                    head_first=True,
                )
                comm._ev_b.record(comm.comm_stream)

        # 2. Compute shared + modality-specific expert outputs in a SINGLE chunked loop using
        #    `(x8, sx)` and fold `shared + modality` into `mhc_post_4_inplace` ONCE
        #    (runs 100% concurrently with `split_x` PCIe DMA on `comm_stream`!).
        acc = None if mhc_target is not None else torch.empty((rows, HIDDEN_SIZE), dtype=torch.bfloat16, device=x8.device)
        w8_sgu, sw_sgu = unpack_nvfp4_to_fp8_rowwise(
            self.shared_gate_up_proj.weight,
            self.shared_gate_up_proj.weight_scale,
            self.shared_gate_up_proj.weight_scale_2,
        )
        w8_sdn, sw_sdn = unpack_nvfp4_to_fp8_rowwise(
            self.shared_down_proj.weight,
            self.shared_down_proj.weight_scale,
            self.shared_down_proj.weight_scale_2,
        )
        gu_step = self.modality_gate_up_proj.out_features
        dn_step = self.modality_down_proj.out_features
        off = 0
        for m, n in enumerate(ctx.sizes):
            if n > 0:
                w8_mgu, sw_mgu = unpack_nvfp4_to_fp8_rowwise(
                    self.modality_gate_up_proj.weight[m * gu_step : (m + 1) * gu_step],
                    self.modality_gate_up_proj.weight_scale[m * gu_step : (m + 1) * gu_step],
                    self.modality_gate_up_proj.weight_scale_2,
                )
                w8_mdn, sw_mdn = unpack_nvfp4_to_fp8_rowwise(
                    self.modality_down_proj.weight[m * dn_step : (m + 1) * dn_step],
                    self.modality_down_proj.weight_scale[m * dn_step : (m + 1) * dn_step],
                    self.modality_down_proj.weight_scale_2,
                )
                for c0 in range(0, n, chunk):
                    i0, i1 = off + c0, off + min(n, c0 + chunk)
                    x8_c, sx_c = x8[i0:i1], sx[i0:i1]
                    h8_s, sh_s = swiglu7_fp8_triton(fp8_scaled_mm(x8_c, sx_c, w8_sgu, sw_sgu))
                    branch = fp8_scaled_mm(h8_s, sh_s, w8_sdn, sw_sdn)
                    del h8_s, sh_s
                    h8_m, sh_m = swiglu7_fp8_triton(fp8_scaled_mm(x8_c, sx_c, w8_mgu, sw_mgu))
                    branch.add_(fp8_scaled_mm(h8_m, sh_m, w8_mdn, sw_mdn))
                    del h8_m, sh_m
                    if mhc_target is not None:
                        s_t, hp_t, hr_t = mhc_target
                        mhc_post_4_inplace(s_t[i0:i1], branch, hp_t[i0:i1], hr_t[i0:i1])
                    else:
                        assert acc is not None
                        acc[i0:i1].copy_(branch)
                    del branch
                del w8_mgu, sw_mgu, w8_mdn, sw_mdn
                off += n
        del w8_sgu, sw_sgu, w8_sdn, sw_sdn

        if can_overlap:
            assert comm._ev_b is not None and heads is not None
            del x8, sx
            torch.cuda.current_stream(heads.device).wait_event(comm._ev_b)
            del split_x
        else:
            w8_split, sw_split = unpack_nvfp4_to_fp8_rowwise(
                self.split_linear.weight, self.split_linear.weight_scale, self.split_linear.weight_scale_2
            )
            split_x = (
                work_bufs[0].view(rows, self.split_linear.out_features)
                if work_bufs is not None
                else torch.empty((rows, self.split_linear.out_features), dtype=torch.bfloat16, device=x8.device)
            )
            for c0 in range(0, rows, chunk):
                c1 = min(rows, c0 + chunk)
                fp8_scaled_mm(x8[c0:c1], sx[c0:c1], w8_split, sw_split, out=split_x[c0:c1])
            del w8_split, sw_split, x8, sx
            heads = comm.seq_to_head(
                split_x.view(rows, self.moe_mlp.num_heads, self.moe_mlp.d_head),
                out=heads_dst,
                head_first=use_head_first,
            )
            del split_x

        active_mask_info: Optional[tuple[torch.Tensor, int, torch.Tensor, int, int, torch.Tensor]] = None
        if text_length is not None and use_head_first:
            v_max_i = ctx.v_max if ctx.v_max > 0 else ctx.va_len
            v_act_t = (
                v_active
                if v_active is not None
                else torch.full((1,), v_max_i, dtype=torch.int64, device=heads.device)
            )
            ref_act_t = (
                ref_active
                if (ctx.ref_max > 0 and ref_active is not None)
                else torch.zeros((1,), dtype=torch.int64, device=heads.device)
            )
            active_mask_info = (v_act_t, v_max_i, ref_act_t, v_max_i + ctx.ref_max, ctx.va_len, text_length)

        routed_mid = self.moe_mlp.forward_heads(
            heads,
            comm,
            tile_table,
            total_tiles,
            offsets_buf,
            rows,
            out_buf=out_dst,
            moe_runtime=moe_runtime,
            head_first=use_head_first,
            seq_out_buf=heads_dst if use_head_first else out_dst,
            active_mask_info=active_mask_info,
        )
        del heads
        w8_merge, sw_merge = unpack_nvfp4_to_fp8_rowwise(
            self.merge_linear.weight, self.merge_linear.weight_scale, self.merge_linear.weight_scale_2
        )
        for c0 in range(0, rows, chunk):
            c1 = min(rows, c0 + chunk)
            r8, sr = quant_bf16_to_fp8_rowwise(routed_mid[c0:c1])
            r_c = fp8_scaled_mm(r8, sr, w8_merge, sw_merge)
            del r8, sr
            if mhc_target is not None:
                s_t, hp_t, _ = mhc_target
                mhc_add_post_4_inplace(s_t[c0:c1], r_c, hp_t[c0:c1])
            else:
                assert acc is not None
                acc[c0:c1].add_(r_c)
            del r_c
        del w8_merge, sw_merge, routed_mid
        return acc

    def forward(
        self,
        x: torch.Tensor,
        ctx: StaticRankContext,
        comm: Magi2CommTP4,
        tile_table: torch.Tensor,
        total_tiles: torch.Tensor,
        offsets_buf: torch.Tensor,
    ) -> torch.Tensor:
        out = self.forward_normed_fp8(
            [self.pre_norm.forward_fp8(x, ctx.sizes)], ctx, comm, tile_table, total_tiles, offsets_buf
        )
        assert out is not None
        return out


class Magi2HyperConnection(nn.Module):
    SINKHORN_ITERS = 20
    EPS = 1e-12

    def __init__(self, n: int, c: int, num_modality: int) -> None:
        super().__init__()
        self.n = n
        self.proj = Magi2GroupedLinear(n * c, 2 * n + n * n, num_modality, dtype=torch.float32)
        self.bias = nn.Parameter(torch.empty(2 * n + n * n, dtype=torch.float32))

    def pre_logits_only(
        self, s: torch.Tensor, ctx: StaticRankContext
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute `(h_post, h_res, pre_l)` without materializing `[T, C]` BF16 `mixed` (for fused pre-mix+RMSNorm+NVFP4)."""
        t, n, _ = s.shape
        if self.proj.num_modality == 1:
            h = mhc_pre_proj_fused(s.flatten(1), self.proj.weight, self.bias, eps=1e-6)
        else:
            h = torch.empty((t, 2 * n + n * n), dtype=torch.float32, device=s.device)
            weight = self.proj.weight.view(self.proj.num_modality, self.proj.out_features, self.proj.in_features)
            off = 0
            for m_idx, m_len in enumerate(ctx.sizes):
                if m_len == 0:
                    continue
                mhc_pre_proj_fused(
                    s[off : off + m_len].flatten(1),
                    weight[m_idx],
                    self.bias,
                    eps=1e-6,
                    out=h[off : off + m_len],
                )
                off += m_len
        pre_l, post_l, res_l = h.split([n, n, n * n], dim=-1)
        h_post = (2.0 * torch.sigmoid(post_l)).to(s.dtype)
        h_res = sinkhorn_4x4(res_l.view(t, n, n))
        return h_post, h_res, pre_l

    def pre(
        self, s: torch.Tensor, ctx: StaticRankContext, *, out: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h_post, h_res, pre_l = self.pre_logits_only(s, ctx)
        mixed = mhc_pre_mix_4(s, pre_l, out=out)
        return h_post, h_res, mixed

    @staticmethod
    def post(s: torch.Tensor, out: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor) -> torch.Tensor:
        return mhc_post_4(s, out, h_post, h_res)

    @staticmethod
    def post_inplace(s: torch.Tensor, out: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor) -> torch.Tensor:
        return mhc_post_4_inplace(s, out, h_post, h_res)


class Magi2TransformerLayerTP4(nn.Module):
    def __init__(self, layer_idx: int, *, rank: int, world_size: int) -> None:
        super().__init__()
        num_modality = NUM_MODALITY if layer_idx in MM_LAYERS else 1
        self.n = MHC_NUM_STREAM
        self.is_moe = layer_idx in MOE_LAYERS
        self.attention = Magi2AttentionTP4(num_modality, rank=rank, world_size=world_size)
        if self.is_moe:
            self.mlp: nn.Module = Magi2MoELayerTP4(rank=rank, world_size=world_size)
        else:
            self.mlp = Magi2DenseMLP(num_modality)
        self.mhc_attn = Magi2HyperConnection(self.n, HIDDEN_SIZE, num_modality)
        self.mhc_mlp = Magi2HyperConnection(self.n, HIDDEN_SIZE, num_modality)

    def forward(
        self,
        x: torch.Tensor,
        rope: torch.Tensor,
        ctx: StaticRankContext,
        text_length: torch.Tensor,
        comm: Magi2CommTP4,
        tile_table: torch.Tensor,
        total_tiles: torch.Tensor,
        offsets_buf: torch.Tensor,
        v_active: Optional[torch.Tensor] = None,
        ref_active: Optional[torch.Tensor] = None,
        work_bufs: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        moe_runtime: Optional[tuple[Any, torch.Tensor, int]] = None,
        spark_step_tau: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        rows = x.shape[0]
        s = x.view(rows, self.n, -1)
        inp_dst = None if work_bufs is None else work_bufs[0][: rows * HIDDEN_SIZE].view(rows, HIDDEN_SIZE)
        xn_dst = None if work_bufs is None else work_bufs[1][: rows * HIDDEN_SIZE].view(rows, HIDDEN_SIZE)
        use_nvfp4_attn = self.attention.linear_qkv.nibble_swapped and self.attention.linear_proj.nibble_swapped and x.is_cuda

        if use_nvfp4_attn:
            h_post, h_res, pre_l = self.mhc_attn.pre_logits_only(s, ctx)
            xn = xn_dst if xn_dst is not None else torch.empty((rows, HIDDEN_SIZE), dtype=s.dtype, device=s.device)
            w_an = self.attention.pre_norm.weight.float().view(-1, HIDDEN_SIZE)
            attn_x4_slices: list[tuple[int, int, int, torch.Tensor, torch.Tensor]] = []
            if w_an.shape[0] == 1:
                _, a4, sa = mhc_pre_mix_rmsnorm_nvfp4_triton(
                    s, pre_l, w_an[0], self.attention.pre_norm.eps, gs=16.0, emit_bf16=True, out_bf16=xn
                )
                attn_x4_slices.append((0, 0, rows, a4, sa))
            else:
                off = 0
                for m, n in enumerate(ctx.sizes):
                    if n > 0:
                        _, a4_m, sa_m = mhc_pre_mix_rmsnorm_nvfp4_triton(
                            s[off : off + n],
                            pre_l[off : off + n],
                            w_an[m],
                            self.attention.pre_norm.eps,
                            gs=16.0,
                            emit_bf16=True,
                            out_bf16=xn[off : off + n],
                        )
                        attn_x4_slices.append((m, off, n, a4_m, sa_m))
                        off += n
            del pre_l
            xn_box = [xn]
            del xn
            self.attention.forward_normed(
                xn_box,
                rope,
                ctx,
                text_length,
                comm,
                v_active=v_active,
                ref_active=ref_active,
                mhc_target=(s, h_post, h_res),
                work_bufs=work_bufs,
                spark_step_tau=spark_step_tau if self.is_moe else None,
                x4_slices=attn_x4_slices,
                act_gs=16.0,
            )
            del xn_box, attn_x4_slices, h_post, h_res
        else:
            h_post, h_res, inp = self.mhc_attn.pre(s, ctx, out=inp_dst)
            xn_box = [self.attention.pre_norm(inp, ctx.sizes, out=xn_dst)]
            del inp
            self.attention.forward_normed(
                xn_box,
                rope,
                ctx,
                text_length,
                comm,
                v_active=v_active,
                ref_active=ref_active,
                mhc_target=(s, h_post, h_res),
                work_bufs=work_bufs,
                spark_step_tau=spark_step_tau if self.is_moe else None,
            )
            del xn_box, h_post, h_res

        use_nvfp4_mlp = (
            x.is_cuda
            and (
                (self.is_moe and self.mlp.split_linear.nibble_swapped and moe_runtime is not None and work_bufs is not None and work_bufs[1].numel() >= rows * 8256)
                or ((not self.is_moe) and self.mlp.gate_up_proj.nibble_swapped)
            )
        )
        if use_nvfp4_mlp:
            h_post, h_res, pre_l = self.mhc_mlp.pre_logits_only(s, ctx)
            w_mn = self.mlp.pre_norm.weight.float().view(-1, HIDDEN_SIZE)
            mlp_x4_slices: list[tuple[int, int, int, torch.Tensor, torch.Tensor]] = []
            if w_mn.shape[0] == 1:
                _, a4, sa = mhc_pre_mix_rmsnorm_nvfp4_triton(
                    s, pre_l, w_mn[0], self.mlp.pre_norm.eps, gs=16.0, emit_bf16=False
                )
                mlp_x4_slices.append((0, 0, rows, a4, sa))
            else:
                off = 0
                for m, n in enumerate(ctx.sizes):
                    if n > 0:
                        _, a4_m, sa_m = mhc_pre_mix_rmsnorm_nvfp4_triton(
                            s[off : off + n],
                            pre_l[off : off + n],
                            w_mn[m],
                            self.mlp.pre_norm.eps,
                            gs=16.0,
                            emit_bf16=False,
                        )
                        mlp_x4_slices.append((m, off, n, a4_m, sa_m))
                        off += n
            del pre_l
            if self.is_moe:
                self.mlp.forward_normed_nvfp4(
                    mlp_x4_slices,
                    ctx,
                    comm,
                    tile_table,
                    total_tiles,
                    offsets_buf,
                    act_gs=16.0,
                    mhc_target=(s, h_post, h_res),
                    work_bufs=work_bufs,
                    moe_runtime=moe_runtime,
                    v_active=v_active,
                    ref_active=ref_active,
                    text_length=text_length,
                )
            else:
                self.mlp.forward_normed_nvfp4(
                    mlp_x4_slices,
                    ctx,
                    act_gs=16.0,
                    mhc_target=(s, h_post, h_res),
                )
            del mlp_x4_slices, h_post, h_res
        else:
            h_post, h_res, inp = self.mhc_mlp.pre(s, ctx, out=inp_dst)
            x8_dst = (
                None
                if (work_bufs is None or (self.is_moe and comm.comm_stream is not None))
                else work_bufs[1].view(torch.uint8)[: rows * HIDDEN_SIZE].view(torch.float8_e4m3fn).view(rows, HIDDEN_SIZE)
            )
            x8_sx = self.mlp.pre_norm.forward_fp8(inp, ctx.sizes, out8=x8_dst)
            del inp
            if self.is_moe:
                x8_box = [x8_sx]
                del x8_sx
                self.mlp.forward_normed_fp8(
                    x8_box,
                    ctx,
                    comm,
                    tile_table,
                    total_tiles,
                    offsets_buf,
                    mhc_target=(s, h_post, h_res),
                    work_bufs=work_bufs,
                    moe_runtime=moe_runtime,
                    v_active=v_active,
                    ref_active=ref_active,
                    text_length=text_length,
                )
                del x8_box
            else:
                x8, sx = x8_sx
                del x8_sx
                self.mlp.forward_normed_fp8(x8, sx, ctx, mhc_target=(s, h_post, h_res))
                del x8, sx
            del h_post, h_res
        return s.reshape(rows, -1)


class Magi2PreAdapter(nn.Module):
    def __init__(self, *, has_text_embedder: bool = True) -> None:
        super().__init__()
        self.width = HIDDEN_SIZE * MHC_NUM_STREAM
        self.video_embedder = nn.Linear(VIDEO_LATENT_CHANNELS, self.width, dtype=torch.float32)
        self.text_embedder: Optional[nn.Linear] = (
            nn.Linear(TEXT_IN_CHANNELS, self.width, dtype=torch.float32) if has_text_embedder else None
        )
        self.audio_embedder = nn.Linear(AUDIO_LATENT_CHANNELS, self.width, dtype=torch.float32)

    def forward(
        self,
        local_x: torch.Tensor,
        local_text: Optional[torch.Tensor],
        sizes: tuple[int, int, int],
    ) -> torch.Tensor:
        n_v, n_a, n_t = sizes
        out = torch.zeros((local_x.shape[0], self.width), dtype=torch.bfloat16, device=local_x.device)
        if n_v > 0:
            for c0 in range(0, n_v, 4096):
                c1 = min(n_v, c0 + 4096)
                out[c0:c1].copy_(self.video_embedder(local_x[c0:c1, :VIDEO_LATENT_CHANNELS].float()).to(torch.bfloat16))
        if n_a > 0:
            out[n_v : n_v + n_a].copy_(self.audio_embedder(local_x[n_v : n_v + n_a, :AUDIO_LATENT_CHANNELS].float()).to(torch.bfloat16))
        if n_t > 0 and local_text is not None:
            assert self.text_embedder is not None, "text tokens require Rank-3 text_embedder"
            out[n_v + n_a : n_v + n_a + n_t].copy_(self.text_embedder(local_text.float()).to(torch.bfloat16))
        return out


class Magi2PostAdapter(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        width = HIDDEN_SIZE * MHC_NUM_STREAM
        self.out_dim = AUDIO_LATENT_CHANNELS
        self.final_linear_video = nn.Linear(width, VIDEO_LATENT_CHANNELS, bias=False, dtype=torch.float32)
        self.final_linear_audio = nn.Linear(width, AUDIO_LATENT_CHANNELS, bias=False, dtype=torch.float32)

    def forward(self, x: torch.Tensor, sizes: tuple[int, int, int]) -> torch.Tensor:
        n_v, n_a, _ = sizes
        out = torch.zeros((x.shape[0], self.out_dim), dtype=torch.float32, device=x.device)
        chunk = 4096
        if n_v > 0:
            wv_t = self.final_linear_video.weight.float().t()
            for c0 in range(0, n_v, chunk):
                c1 = min(n_v, c0 + chunk)
                xn = rms_norm_static(x[c0:c1], None, (c1 - c0, 0, 0), 1e-6, torch.float32)
                torch.mm(xn, wv_t, out=out[c0:c1, :VIDEO_LATENT_CHANNELS])
        if n_a > 0:
            wa_t = self.final_linear_audio.weight.float().t()
            for c0 in range(0, n_a, chunk):
                i0, i1 = n_v + c0, n_v + min(n_a, c0 + chunk)
                xn = rms_norm_static(x[i0:i1], None, (0, i1 - i0, 0), 1e-6, torch.float32)
                torch.mm(xn, wa_t, out=out[i0:i1, :AUDIO_LATENT_CHANNELS])
        return out


class _Magi2Block(nn.Module):
    def __init__(self, *, rank: int, world_size: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [Magi2TransformerLayerTP4(i, rank=rank, world_size=world_size) for i in range(NUM_LAYERS)]
        )


class Magi2TransformerTP4(nn.Module):
    """4-GPU VRAM-resident NVFP4 MAGI-2 DiT loaded directly from `ckpt/base`."""

    def __init__(self, *, rank: int, world_size: int = 4) -> None:
        super().__init__()
        self.rank = rank
        self.world_size = world_size
        # Text tokens live strictly in the tail slice owned by the final rank (Rank 3);
        # omitting the 480 MiB FP32 `text_embedder` on Ranks 0..2 is 100% lossless.
        self.pre_adapter = Magi2PreAdapter(has_text_embedder=(rank == world_size - 1))
        self.post_adapter = Magi2PostAdapter()
        self.block = _Magi2Block(rank=rank, world_size=world_size)

    @classmethod
    @torch.no_grad()
    def from_checkpoint(
        cls,
        ckpt_dir: str | Path,
        *,
        rank: int,
        world_size: int,
        device: torch.device,
    ) -> Magi2TransformerTP4:
        root = Path(ckpt_dir)
        index_path = root / "model.safetensors.index.json"
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]

        with torch.device("meta"):
            model = cls(rank=rank, world_size=world_size)

        # Build exact target map of (owner_module, attr_name, is_param, expected_shape, expected_dtype).
        # Expert CSF buffers (`csf_*`) are populated from checkpoint `W_gate_up.weight_scale` / `W_down.weight_scale`.
        target_specs: dict[str, tuple[nn.Module, str, bool, torch.Size, torch.dtype]] = {}
        for full_name, param in model.named_parameters():
            mod_path, _, attr = full_name.rpartition(".")
            owner = model.get_submodule(mod_path) if mod_path else model
            target_specs[full_name] = (owner, attr, True, param.shape, param.dtype)
        for full_name, buf in model.named_buffers():
            mod_path, _, attr = full_name.rpartition(".")
            if attr.startswith("csf_"):
                continue
            owner = model.get_submodule(mod_path) if mod_path else model
            target_specs[full_name] = (owner, attr, False, buf.shape, buf.dtype)

        local_heads = MOE_NUM_HEADS // world_size
        head_start = rank * local_heads
        e = MOE_NUM_EXPERTS
        le = local_heads * e
        for layer_idx in sorted(MOE_LAYERS):
            moe = model.block.layers[layer_idx].mlp.moe_mlp
            gu_key = f"block.layers.{layer_idx}.mlp.moe_mlp.W_gate_up.weight_scale"
            dn_key = f"block.layers.{layer_idx}.mlp.moe_mlp.W_down.weight_scale"
            target_specs[gu_key] = (
                moe.W_gate_up,
                "weight_scale",
                False,
                torch.Size((le, 2 * MOE_EXPERT_INTERMEDIATE, (MOE_SPLIT_MERGE_INTERMEDIATE // MOE_NUM_HEADS) // 16)),
                torch.float8_e4m3fn,
            )
            target_specs[dn_key] = (
                moe.W_down,
                "weight_scale",
                False,
                torch.Size((le, MOE_SPLIT_MERGE_INTERMEDIATE // MOE_NUM_HEADS, MOE_EXPERT_INTERMEDIATE // 16)),
                torch.float8_e4m3fn,
            )

        missing = sorted(set(target_specs) - set(weight_map))
        if missing:
            raise KeyError(f"{len(missing)} tensors missing from {root}, e.g. {missing[:5]}")

        expert_local_names = frozenset({
            "W_gate_up.weight",
            "W_gate_up.weight_scale",
            "W_gate_up.weight_scale_2",
            "W_down.weight",
            "W_down.weight_scale",
            "W_down.weight_scale_2",
        })
        by_shard: dict[str, list[str]] = defaultdict(list)
        for name in target_specs:
            by_shard[weight_map[name]].append(name)

        for shard_name in sorted(by_shard):
            shard_path = root / shard_name
            with safe_open(str(shard_path), framework="pt", device="cpu") as reader:
                for name in by_shard[shard_name]:
                    owner, attr, is_param, exp_shape, exp_dtype = target_specs[name]
                    prefix, sep, local = name.partition(".moe_mlp.")
                    if sep and local in expert_local_names:
                        cpu_tensor = reader.get_slice(name)[head_start * e : (head_start + local_heads) * e]
                    else:
                        cpu_tensor = reader.get_tensor(name)
                    if cpu_tensor.shape != exp_shape or cpu_tensor.dtype != exp_dtype:
                        raise ValueError(
                            f"{name}: checkpoint {tuple(cpu_tensor.shape)} {cpu_tensor.dtype}, "
                            f"model expects {tuple(exp_shape)} {exp_dtype}"
                        )
                    # Convert MAGI-2 MoE NVFP4 weights ONCE at load time to SM120 CuTe-DSL ModelOpt layout:
                    # - swap low/high E2M1 nibbles (MAGI-2 packs hi-nibble first, SM120 MMA expects lo-nibble first)
                    # - reorder W_gate_up rows from [gate, up] to [up, gate] (matches `swigluoai_uninterleave`)
                    # - compress F8_128x4 scales per-head via 100% lossless NVFP4-CSF (~3.15 GiB/GPU freed)
                    if sep and local in ("W_gate_up.weight_scale", "W_down.weight_scale"):
                        for h in range(local_heads):
                            head_s = cpu_tensor[h * e : (h + 1) * e].to(device=device, non_blocking=False)
                            if local == "W_gate_up.weight_scale":
                                head_s = torch.cat(
                                    (head_s[:, MOE_EXPERT_INTERMEDIATE:], head_s[:, :MOE_EXPERT_INTERMEDIATE]),
                                    dim=1,
                                ).contiguous()
                            batch = _encode_nvfp4_scales_to_csf(head_s)
                            del head_s
                            owner._buffers[f"csf_fixed_{h}"] = _persistent_like(batch.fixed, device)
                            owner._buffers[f"csf_exceptions_{h}"] = _persistent_like(batch.exceptions, device)
                            owner._buffers[f"csf_task_offsets_{h}"] = _persistent_like(batch.task_offsets, device)
                            del batch
                        del cpu_tensor
                        continue
                    if sep and local in ("W_gate_up.weight", "W_down.weight"):
                        tmp = cpu_tensor.to(device=device, non_blocking=False)
                        del cpu_tensor
                        if local == "W_gate_up.weight":
                            tmp = ((tmp & 0x0F) << 4) | ((tmp >> 4) & 0x0F)
                            tmp = torch.cat((tmp[:, MOE_EXPERT_INTERMEDIATE:], tmp[:, :MOE_EXPERT_INTERMEDIATE]), dim=1)
                        else:
                            tmp = ((tmp & 0x0F) << 4) | ((tmp >> 4) & 0x0F)
                        dst = _persistent_like(tmp, device)
                        del tmp
                    elif isinstance(owner, Magi2GroupedLinear) and owner.nvfp4 and attr == "weight":
                        # Convert MAGI-2 dense NVFP4 weights ONCE at load time to SM120 ModelOpt lo-nibble-first layout
                        # for native ~1,050 TFLOPS `flashinfer.mm_fp4(..., backend="b12x")` (+0 B VRAM!).
                        tmp = cpu_tensor.to(device=device, non_blocking=False)
                        del cpu_tensor
                        tmp = ((tmp & 0x0F) << 4) | ((tmp >> 4) & 0x0F)
                        dst = _persistent_like(tmp, device)
                        del tmp
                        owner.nibble_swapped = True
                    else:
                        dst = _persistent_like(cpu_tensor, device)
                        del cpu_tensor
                    if is_param:
                        owner._parameters[attr] = nn.Parameter(dst, requires_grad=False)
                    else:
                        owner._buffers[attr] = dst

        return model.eval().requires_grad_(False)


# ---------------------------------------------------------------------------
# Coordinate / RoPE / Sinusoidal Time Precomputation (exact MAGI-2 match)
# ---------------------------------------------------------------------------


def _freq_bands(num_bands: int) -> torch.Tensor:
    exponent = torch.arange(0, num_bands, dtype=torch.int64).to(torch.float32) / num_bands
    return 1.0 / (10000.0**exponent)


ROPE_DIM = HIDDEN_SIZE // NUM_HEADS_Q  # 6144 // 64 = 96 (12 bands x 4 axes x 2 [sin|cos]; last 32 head dims unrotated)


def _compute_fourier_rope(coords: torch.Tensor, rope_dim: int = ROPE_DIM) -> torch.Tensor:
    bands = _freq_bands(rope_dim // 8).to(coords.device)
    thw, sizes, refs = coords[:, 1:4], coords[:, 4:7], coords[:, 7:10]
    scales = (refs - 1.0) / (sizes - 1.0)
    scales[(refs == 1.0) & (sizes == 1.0)] = 1.0
    centers = (sizes - 1.0) / 2.0
    centers[:, 0] = 0.0
    pos = torch.cat((coords[:, :1], (thw - centers) * scales), dim=-1)
    proj = pos.unsqueeze(-1) * bands
    return torch.cat((proj.sin(), proj.cos()), dim=1).flatten(1)


def _get_coords(shape: tuple[int, int, int], ref_shape: tuple[int, int, int], time_positions: Optional[torch.Tensor] = None) -> torch.Tensor:
    t_len, h_len, w_len = shape
    t = torch.arange(t_len, dtype=torch.float32) if time_positions is None else time_positions.float()
    grid = torch.meshgrid(
        t,
        torch.arange(h_len, dtype=torch.float32),
        torch.arange(w_len, dtype=torch.float32),
        indexing="ij",
    )
    flat = torch.stack(grid, dim=-1).reshape(-1, 3)
    meta = torch.tensor([t_len, h_len, w_len, *ref_shape], dtype=torch.float32)
    return torch.cat((flat, meta.expand(flat.shape[0], -1)), dim=-1)


def _to_4axis(coords: torch.Tensor, text_pos: torch.Tensor, zero_thw: bool = False) -> torch.Tensor:
    thw = torch.zeros_like(coords[:, :3]) if zero_thw else coords[:, :3]
    return torch.cat((text_pos[:, None].float(), thw, coords[:, 3:]), dim=-1)


def build_magi2_static_rope(
    *,
    video_latents: int,
    lat_h: int,
    lat_w: int,
    fps: float,
    audio_latents: int,
    max_text_tokens: int,
    world_size: int = 4,
) -> tuple[torch.Tensor, int]:
    """Compute exact full-sequence Fourier RoPE `[total_rows, 96]` FP32 and aligned `total_rows`."""
    t_len, h_len, w_len = video_latents, lat_h, lat_w
    video_sec = (1.0 + (t_len - 1) * VAE_STRIDE_T) / float(fps) if t_len > 0 else 0.0
    audio_sec = audio_latents / AUDIO_LATENT_FPS if audio_latents > 0 else 0.0
    seconds = max(video_sec, audio_sec)

    # Video positions
    zero = torch.zeros(1, dtype=torch.float32)
    if t_len == 1:
        vid_t = zero
    else:
        chunk = (seconds - 1.0 / float(fps)) / (t_len - 1)
        idx = torch.arange(t_len - 1, dtype=torch.float32)
        vid_t = torch.cat((zero, 1.0 / float(fps) + chunk * (idx + 0.5))) * TIME_POS_FPS
    vid_c = _to_4axis(_get_coords((t_len, h_len, w_len), (t_len, h_len, w_len), vid_t), torch.full((t_len * h_len * w_len,), 0.0))

    # Audio positions
    aud_idx = torch.arange(audio_latents, dtype=torch.float32)
    aud_t = (aud_idx + 0.5) * (seconds / audio_latents) * TIME_POS_FPS
    aud_c = _to_4axis(_get_coords((audio_latents, 1, 1), (audio_latents, 1, 1), aud_t), torch.full((audio_latents,), 1.0))

    # Text positions (start at cursor = 2)
    txt_axis = torch.arange(2, 2 + max_text_tokens, dtype=torch.float32)
    txt_c = _to_4axis(_get_coords((max_text_tokens, 1, 1), (1, 1, 1)), txt_axis, zero_thw=True)

    valid_max = t_len * h_len * w_len + audio_latents + max_text_tokens
    # Align total_rows to multiple of 512 so local_rows = total_rows // 4 is divisible by 128
    # (supporting up to 16 PCIe DMA all-to-all chunks with chunk_rows % 8 == 0 up through 720p 15s).
    align = world_size * 128
    total_rows = math.ceil(valid_max / align) * align
    pad = total_rows - valid_max

    parts = [vid_c, aud_c, txt_c]
    if pad > 0:
        pad_c = _to_4axis(_get_coords((pad, 1, 1), (1, 1, 1)), torch.zeros(pad, dtype=torch.float32), zero_thw=True)
        parts.append(pad_c)
    full_coords = torch.cat(parts, dim=0)
    return _compute_fourier_rope(full_coords, ROPE_DIM).contiguous(), total_rows


def _magi2_time_positions(video_latents: int, fps: float, audio_latents: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact 1D MAGI-2 video `[T_lat]` and audio `[A]` RoPE time positions."""
    t_len = int(video_latents)
    video_sec = (1.0 + (t_len - 1) * VAE_STRIDE_T) / float(fps) if t_len > 0 else 0.0
    audio_sec = audio_latents / AUDIO_LATENT_FPS if audio_latents > 0 else 0.0
    seconds = max(video_sec, audio_sec)
    zero = torch.zeros(1, dtype=torch.float32)
    if t_len == 1:
        vid_t = zero
    else:
        chunk = (seconds - 1.0 / float(fps)) / (t_len - 1)
        idx = torch.arange(t_len - 1, dtype=torch.float32)
        vid_t = torch.cat((zero, 1.0 / float(fps) + chunk * (idx + 0.5))) * TIME_POS_FPS
    aud_idx = torch.arange(audio_latents, dtype=torch.float32)
    aud_t = (aud_idx + 0.5) * (seconds / audio_latents) * TIME_POS_FPS
    return vid_t.contiguous(), aud_t.contiguous()


def sinusoidal_embedding_1d(dim: int, position: torch.Tensor) -> torch.Tensor:
    pos = position.float() * 1000.0
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=pos.device) / half)
    args = pos[:, None] * freqs[None]
    return torch.cat((torch.cos(args), torch.sin(args)), dim=-1)


def _shift_schedule(steps: int, shift: float) -> torch.Tensor:
    t = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32)
    return shift * t / (1.0 + (shift - 1.0) * t)


@dataclass(frozen=True)
class Magi2UniPCBH2Tables:
    """Precomputed FP32 UniPC-BH2 (order=2) 2-buffer lookup tables indexed by `[total_steps, step_index]`.

    Uses an exact algebraic 2-buffer state reduction (`corr_base` + `prev_m`) that is numerically
    identical (< 1e-6 FP32) to 3-buffer `diffusers.UniPCMultistepScheduler(prediction_type="flow_prediction",
    use_flow_sigmas=True, solver_order=2, solver_type="bh2", lower_order_final=True, final_sigmas_type="zero")`
    while cutting per-request state_pool memory by 33%.
    """

    model_ts: torch.Tensor
    sigmas: torch.Tensor
    use_corr: torch.Tensor
    corr_m0: torch.Tensor
    pred_x: torch.Tensor
    pred_m1: torch.Tensor
    pred_m0: torch.Tensor
    next_corr_x: torch.Tensor
    next_corr_m2: torch.Tensor
    next_corr_m1: torch.Tensor


def build_magi2_unipc_bh2_tables(
    *,
    max_steps: int = MAX_UNIPC_STEPS,
    shift: float,
    eps: float = 1e-6,
) -> Magi2UniPCBH2Tables:
    """Precompute exact UniPC-BH2 order-2 flow-prediction tables for MAGI-2 shifted schedules (`1..=max_steps`)."""
    if max_steps < 1:
        raise ValueError(f"max_steps must be positive, got {max_steps}")
    shape = (max_steps + 1, max_steps)
    model_ts = torch.zeros(shape, dtype=torch.float32)
    sigmas_tbl = torch.zeros(shape, dtype=torch.float32)
    use_corr = torch.zeros(shape, dtype=torch.bool)
    corr_x = torch.zeros(shape, dtype=torch.float32)
    corr_m2 = torch.zeros(shape, dtype=torch.float32)
    corr_m1 = torch.zeros(shape, dtype=torch.float32)
    corr_m0 = torch.zeros(shape, dtype=torch.float32)
    pred_x = torch.zeros(shape, dtype=torch.float32)
    pred_m1 = torch.zeros(shape, dtype=torch.float32)
    pred_m0 = torch.zeros(shape, dtype=torch.float32)
    next_corr_x = torch.zeros(shape, dtype=torch.float32)
    next_corr_m2 = torch.zeros(shape, dtype=torch.float32)
    next_corr_m1 = torch.zeros(shape, dtype=torch.float32)

    for n in range(1, max_steps + 1):
        raw_sigs = _shift_schedule(n, shift).to(torch.float64)
        sigs = raw_sigs.clone()
        if abs(float(sigs[0].item()) - 1.0) < eps:
            # Match diffusers.UniPCMultistepScheduler: keep log(1 - sigma_0) finite on step 0/1.
            sigs[0] = 1.0 - eps

        prev_order = 0
        lower_order_nums = 0
        for i in range(n):
            model_ts[n, i] = float(raw_sigs[i].item())
            sigmas_tbl[n, i] = float(sigs[i].item())

            if i > 0:
                use_corr[n, i] = True
                sigma_t = sigs[i]
                sigma_s0 = sigs[i - 1]
                alpha_t = 1.0 - sigma_t
                alpha_s0 = 1.0 - sigma_s0
                lam_t = torch.log(alpha_t) - torch.log(sigma_t)
                lam_s0 = torch.log(alpha_s0) - torch.log(sigma_s0)
                h = lam_t - lam_s0
                hh = -h
                h_phi_1 = torch.expm1(hh)
                b_h = torch.expm1(hh)

                if prev_order == 1:
                    rho_last = 0.5
                    corr_x[n, i] = float((sigma_t / sigma_s0).item())
                    corr_m2[n, i] = 0.0
                    corr_m1[n, i] = float((-alpha_t * h_phi_1 + alpha_t * b_h * rho_last).item())
                    corr_m0[n, i] = float((-alpha_t * b_h * rho_last).item())
                else:
                    sigma_s1 = sigs[i - 2]
                    alpha_s1 = 1.0 - sigma_s1
                    lam_s1 = torch.log(alpha_s1) - torch.log(sigma_s1)
                    r1 = (lam_s1 - lam_s0) / h
                    rks = torch.stack((r1, torch.ones((), dtype=torch.float64)))
                    r_rows = []
                    b_vals = []
                    h_phi_k = h_phi_1 / hh - 1.0
                    fact = 1
                    for k in range(1, prev_order + 1):
                        r_rows.append(torch.pow(rks, k - 1))
                        b_vals.append(h_phi_k * fact / b_h)
                        fact *= k + 1
                        h_phi_k = h_phi_k / hh - 1.0 / fact
                    rhos_c = torch.linalg.solve(torch.stack(r_rows), torch.stack(b_vals))
                    rho0, rho1 = rhos_c[0], rhos_c[1]
                    c_m2_val = -alpha_t * b_h * (rho0 / r1)
                    c_m0_val = -alpha_t * b_h * rho1
                    c_m1_val = -alpha_t * h_phi_1 - c_m2_val - c_m0_val
                    corr_x[n, i] = float((sigma_t / sigma_s0).item())
                    corr_m2[n, i] = float(c_m2_val.item())
                    corr_m1[n, i] = float(c_m1_val.item())
                    corr_m0[n, i] = float(c_m0_val.item())

            this_order = min(2, n - i)
            this_order = min(this_order, lower_order_nums + 1)
            prev_order = this_order

            sigma_next = sigs[i + 1]
            sigma_cur = sigs[i]
            alpha_next = 1.0 - sigma_next
            alpha_cur = 1.0 - sigma_cur
            if float(sigma_next.item()) == 0.0:
                pred_x[n, i] = 0.0
                pred_m1[n, i] = 1.0
                pred_m0[n, i] = 0.0
            else:
                lam_next = torch.log(alpha_next) - torch.log(sigma_next)
                lam_cur = torch.log(alpha_cur) - torch.log(sigma_cur)
                h = lam_next - lam_cur
                hh = -h
                h_phi_1 = torch.expm1(hh)
                b_h = torch.expm1(hh)
                if this_order == 1:
                    pred_x[n, i] = float((sigma_next / sigma_cur).item())
                    pred_m1[n, i] = float((-alpha_next * h_phi_1).item())
                    pred_m0[n, i] = 0.0
                else:
                    sigma_prev = sigs[i - 1]
                    alpha_prev = 1.0 - sigma_prev
                    lam_prev = torch.log(alpha_prev) - torch.log(sigma_prev)
                    r1 = (lam_prev - lam_cur) / h
                    p_m0_val = -alpha_next * b_h * (0.5 / r1)
                    p_m1_val = -alpha_next * h_phi_1 - p_m0_val
                    pred_x[n, i] = float((sigma_next / sigma_cur).item())
                    pred_m1[n, i] = float(p_m1_val.item())
                    pred_m0[n, i] = float(p_m0_val.item())

            if lower_order_nums < 2:
                lower_order_nums += 1

        for i in range(n - 1):
            next_corr_x[n, i] = corr_x[n, i + 1]
            next_corr_m2[n, i] = corr_m2[n, i + 1]
            next_corr_m1[n, i] = corr_m1[n, i + 1]

    return Magi2UniPCBH2Tables(
        model_ts=model_ts.contiguous(),
        sigmas=sigmas_tbl.contiguous(),
        use_corr=use_corr.contiguous(),
        corr_m0=corr_m0.contiguous(),
        pred_x=pred_x.contiguous(),
        pred_m1=pred_m1.contiguous(),
        pred_m0=pred_m0.contiguous(),
        next_corr_x=next_corr_x.contiguous(),
        next_corr_m2=next_corr_m2.contiguous(),
        next_corr_m1=next_corr_m1.contiguous(),
    )


def _register_unipc_tables(
    module: nn.Module,
    prefix: str,
    tables: Magi2UniPCBH2Tables,
    device: torch.device,
) -> None:
    module.register_buffer(f"{prefix}_model_ts", _persistent_like(tables.model_ts.reshape(-1), device), persistent=False)
    module.register_buffer(f"{prefix}_sigmas", _persistent_like(tables.sigmas.reshape(-1), device), persistent=False)
    module.register_buffer(f"{prefix}_use_corr", _persistent_like(tables.use_corr.reshape(-1), device), persistent=False)
    module.register_buffer(f"{prefix}_corr_m0", _persistent_like(tables.corr_m0.reshape(-1), device), persistent=False)
    module.register_buffer(f"{prefix}_pred_x", _persistent_like(tables.pred_x.reshape(-1), device), persistent=False)
    module.register_buffer(f"{prefix}_pred_m1", _persistent_like(tables.pred_m1.reshape(-1), device), persistent=False)
    module.register_buffer(f"{prefix}_pred_m0", _persistent_like(tables.pred_m0.reshape(-1), device), persistent=False)
    module.register_buffer(f"{prefix}_next_corr_x", _persistent_like(tables.next_corr_x.reshape(-1), device), persistent=False)
    module.register_buffer(f"{prefix}_next_corr_m2", _persistent_like(tables.next_corr_m2.reshape(-1), device), persistent=False)
    module.register_buffer(f"{prefix}_next_corr_m1", _persistent_like(tables.next_corr_m1.reshape(-1), device), persistent=False)


def _unipc_bh2_step_2buf(
    x: torch.Tensor,
    vel: torch.Tensor,
    corr_base: torch.Tensor,
    prev_m: torch.Tensor,
    *,
    module: nn.Module,
    prefix: str,
    flat_idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One CUDA-graph-safe FP32 2-buffer UniPC-BH2 step -> `(x_next, new_corr_base, new_prev_m)`."""
    sigma = getattr(module, f"{prefix}_sigmas").index_select(0, flat_idx)
    use_corr = getattr(module, f"{prefix}_use_corr").index_select(0, flat_idx)
    corr_m0 = getattr(module, f"{prefix}_corr_m0").index_select(0, flat_idx)
    pred_x = getattr(module, f"{prefix}_pred_x").index_select(0, flat_idx)
    pred_m1 = getattr(module, f"{prefix}_pred_m1").index_select(0, flat_idx)
    pred_m0 = getattr(module, f"{prefix}_pred_m0").index_select(0, flat_idx)
    next_corr_x = getattr(module, f"{prefix}_next_corr_x").index_select(0, flat_idx)
    next_corr_m2 = getattr(module, f"{prefix}_next_corr_m2").index_select(0, flat_idx)
    next_corr_m1 = getattr(module, f"{prefix}_next_corr_m1").index_select(0, flat_idx)

    x_f = x.float()
    v_f = vel.float()
    cb_f = corr_base.float()
    pm_f = prev_m.float()

    m_cur = x_f - sigma * v_f
    x_corr = torch.where(use_corr.unsqueeze(-1), cb_f + corr_m0 * m_cur, x_f)
    x_next = pred_x * x_corr + pred_m1 * m_cur + pred_m0 * pm_f
    new_cb = next_corr_x * x_corr + next_corr_m2 * pm_f + next_corr_m1 * m_cur
    return x_next, new_cb, m_cur


# ---------------------------------------------------------------------------
# Stage Modules: Denoiser and Video+Audio Decoder
# ---------------------------------------------------------------------------


def _compute_spark_step_tau(
    step_index: torch.Tensor,
    steps: int,
    sparse_tau: Optional[torch.Tensor],
    sparse_tau_min: Optional[torch.Tensor],
    sparse_start_percent: Optional[torch.Tensor],
    *,
    step_count: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Compute per-step Spark-Attn-Adaptive tau on GPU with high-noise `t^4` taper (zero host sync).

    Returns `-1.0` (exact dense fast-path) when disabled (`sparse_tau <= 0`) or during early warmup
    steps (`step_index / steps < sparse_start_percent`).
    """
    if sparse_tau is None:
        return None
    tau = sparse_tau.reshape(1).to(torch.float32)
    tau_min = (
        sparse_tau_min.reshape(1).to(torch.float32)
        if sparse_tau_min is not None
        else torch.zeros_like(tau)
    )
    start_pct = (
        sparse_start_percent.reshape(1).to(torch.float32)
        if sparse_start_percent is not None
        else torch.zeros_like(tau)
    )
    step_f = step_index.reshape(1).to(torch.float32)
    denom_steps = (
        step_count.reshape(1).to(torch.float32).clamp(min=1.0)
        if step_count is not None
        else torch.full((1,), float(max(steps, 1)), dtype=torch.float32, device=tau.device)
    )
    frac = step_f / denom_steps
    t_unshifted = (1.0 - step_f / (denom_steps - 1.0).clamp(min=1.0)).clamp(0.0, 1.0)
    use_taper = (tau_min > 0.0) & (tau_min < tau)
    t4 = t_unshifted * t_unshifted * t_unshifted * t_unshifted
    tapered = tau - (tau - tau_min) * t4
    active_tau = torch.where(use_taper, tapered, tau)
    is_sparse = (tau > 0.0) & (frac >= start_pct)
    return torch.where(is_sparse, active_tau, torch.full_like(active_tau, -1.0))


class Magi2VideoAudioDenoiser(nn.Module):
    """Single UniPC-BH2 (order=2) denoising step over packed `[1, V_max + A, 64]` video+audio latents.

    A single denoiser graph serves all aspect ratios sharing one `(tier, seconds, fps)` bucket:
    runtime `(image_width, image_height)` drives dynamic GPU Fourier RoPE computation and
    video-tail masking over `[v_active : V_max)` with zero host sync.
    """

    def __init__(
        self,
        transformer: Magi2TransformerTP4,
        comm: Magi2CommTP4,
        *,
        width: int,
        height: int,
        seconds: int,
        fps: float,
        steps: int,
        max_text_tokens: int,
        device: torch.device,
        v_min: Optional[int] = None,
        v_max: Optional[int] = None,
        max_ref_tokens: int = 0,
        max_steps: int = MAX_UNIPC_STEPS,
    ) -> None:
        super().__init__()
        self.transformer = transformer
        self.comm = comm
        self.geom = magi2_video_geometry(width, height, seconds, fps)
        self.steps = int(steps)
        self.max_steps = max(int(max_steps), self.steps)
        self.max_text_tokens = int(max_text_tokens)
        self.video_latents = self.geom["video_latents"]
        self.default_width = int(width)
        self.default_height = int(height)
        self.v_min = int(self.geom["video_tokens"] if v_min is None else v_min)
        self.v_max = int(self.geom["video_tokens"] if v_max is None else v_max)
        self.ref_max = int(max_ref_tokens)
        self.ref_end = self.v_max + self.ref_max
        self.video_tokens = self.v_max
        self.audio_tokens = self.geom["audio_latents"]
        self.va_len = self.ref_end + self.audio_tokens

        video_sec = (1.0 + (self.video_latents - 1) * VAE_STRIDE_T) / float(fps) if self.video_latents > 0 else 0.0
        audio_sec = self.audio_tokens / AUDIO_LATENT_FPS if self.audio_tokens > 0 else 0.0
        self.clip_seconds = float(max(video_sec, audio_sec))

        valid_max = self.va_len + self.max_text_tokens
        align = transformer.world_size * 128
        total_rows = math.ceil(valid_max / align) * align
        local_rows = total_rows // transformer.world_size
        local_start = transformer.rank * local_rows
        local_end = local_start + local_rows

        # Compute exact contiguous modality counts on this rank's row range:
        # [0 : ref_end) is 100% contiguous VIDEO modality (generated video + clean ref images/videos),
        # [ref_end : va_len) is AUDIO modality, [va_len : total_rows) is TEXT modality + pad.
        v_end = self.ref_end
        a_end = self.va_len
        n_v = max(0, min(local_end, v_end) - max(local_start, 0))
        n_a = max(0, min(local_end, a_end) - max(local_start, v_end))
        n_t = local_rows - n_v - n_a
        self.ctx = StaticRankContext(
            local_start=local_start,
            local_end=local_end,
            sizes=(n_v, n_a, n_t),
            va_len=self.va_len,
            max_text_len=self.max_text_tokens,
            total_rows=total_rows,
            v_min=self.v_min,
            v_max=self.v_max,
            ref_max=self.ref_max,
        )
        # Global row range inside `prompt_embeds` [max_text_tokens, 5120] owned by this rank.
        self.text_global_start = max(0, local_start - self.va_len)
        self.text_global_end = max(0, min(local_end, self.va_len + self.max_text_tokens) - self.va_len)
        self.text_pad_rows = n_t - (self.text_global_end - self.text_global_start)
        assert (
            self.text_global_end == self.text_global_start
            or transformer.pre_adapter.text_embedder is not None
        ), f"rank {transformer.rank} owns text rows [{self.text_global_start}:{self.text_global_end}) without text_embedder"

        vid_t, aud_t = _magi2_time_positions(self.video_latents, fps, self.audio_tokens)
        bands = _freq_bands(ROPE_DIM // 8)
        self.register_buffer("vid_t", _persistent_like(vid_t, device), persistent=False)
        self.register_buffer("aud_t", _persistent_like(aud_t, device), persistent=False)
        self.register_buffer("rope_bands", _persistent_like(bands, device), persistent=False)
        self.register_buffer(
            "local_row_ids",
            _persistent_like(torch.arange(local_start, local_end, dtype=torch.int64), device),
            persistent=False,
        )
        self.register_buffer(
            "v_arange",
            _persistent_like(torch.arange(self.v_max, dtype=torch.int64), device),
            persistent=False,
        )
        _register_unipc_tables(
            self,
            "video_unipc",
            build_magi2_unipc_bh2_tables(max_steps=self.max_steps, shift=VIDEO_SHIFT),
            device,
        )
        _register_unipc_tables(
            self,
            "audio_unipc",
            build_magi2_unipc_bh2_tables(max_steps=self.max_steps, shift=AUDIO_SHIFT),
            device,
        )

        # Persistent unit activation global scales for SM120 b12x NVFP4 MoE (`[256]` FP32 = 1 KiB).
        self.register_buffer(
            "moe_unit_scale",
            _persistent_like(torch.ones((MOE_NUM_EXPERTS,), dtype=torch.float32), device),
            persistent=False,
        )
        # Keep small fallback tile-table buffers for legacy/CPU test callers.
        max_tiles = (min(total_rows, 20480) * MOE_TOP_K) // 64 + MOE_NUM_EXPERTS + 2
        self.register_buffer("moe_tile_table", torch.zeros((max_tiles * 3,), dtype=torch.int32, device=device), persistent=False)
        self.register_buffer("moe_total_tiles", torch.zeros((1,), dtype=torch.int32, device=device), persistent=False)
        self.register_buffer("moe_offsets_buf", torch.zeros((MOE_NUM_EXPERTS + 1,), dtype=torch.int32, device=device), persistent=False)

    def numeric_tensors(self) -> tuple[torch.Tensor, ...]:
        return (
            self.local_row_ids,
            self.v_arange,
            self.video_unipc_use_corr,
            self.audio_unipc_use_corr,
            self.moe_tile_table,
            self.moe_total_tiles,
            self.moe_offsets_buf,
        )

    @property
    def local_rows(self) -> int:
        return self.ctx.local_rows

    def predict_velocity(
        self,
        latents: torch.Tensor,
        prompt_embeds: torch.Tensor,
        step_index: torch.Tensor,
        *,
        text_length: torch.Tensor,
        image_width: Optional[torch.Tensor] = None,
        image_height: Optional[torch.Tensor] = None,
        seed: Optional[torch.Tensor] = None,
        ref_latents: Optional[torch.Tensor] = None,
        ref_items: Optional[torch.Tensor] = None,
        ref_item_count: Optional[torch.Tensor] = None,
        ref_active: Optional[torch.Tensor] = None,
        first_frame_latent: Optional[torch.Tensor] = None,
        first_frame_hw: Optional[torch.Tensor] = None,
        has_first_frame: Optional[torch.Tensor] = None,
        sparse_tau: Optional[torch.Tensor] = None,
        sparse_tau_min: Optional[torch.Tensor] = None,
        sparse_start_percent: Optional[torch.Tensor] = None,
        step_count: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, tuple[Any, ...]]:
        """Run 40-layer DiT velocity prediction and free all layer workspaces before UniPC-BH2 state gather."""
        del seed
        ctx = self.ctx
        device = latents.device
        step = step_index.reshape(1).clamp(0, self.max_steps - 1).to(torch.long)
        total_idx = (
            step_count.reshape(1).clamp(1, self.max_steps).to(torch.long)
            if step_count is not None
            else torch.full((1,), self.steps, dtype=torch.long, device=device)
        )
        flat_idx = total_idx * self.max_steps + step
        vt = self.video_unipc_model_ts.index_select(0, flat_idx)
        at = self.audio_unipc_model_ts.index_select(0, flat_idx)
        text_len_clamped = text_length.reshape(1).clamp(1, self.max_text_tokens).to(torch.int64)
        valid_text_end = self.va_len + text_len_clamped

        if image_width is not None and image_height is not None:
            lat_w = (image_width.reshape(1).to(torch.int64) // 16).clamp(min=1)
            lat_h = (image_height.reshape(1).to(torch.int64) // 16).clamp(min=1)
        else:
            lat_w = torch.full((1,), self.default_width // 16, dtype=torch.int64, device=device)
            lat_h = torch.full((1,), self.default_height // 16, dtype=torch.int64, device=device)
        hw = lat_h * lat_w
        v_active = (hw * self.video_latents).clamp(max=self.v_max)

        has_ref_slot = self.ref_max > 0 and ref_latents is not None and ref_active is not None
        if has_ref_slot:
            assert ref_active is not None
            ref_act = ref_active.reshape(1).clamp(0, self.ref_max).to(torch.int64)
            assert ref_items is not None and ref_item_count is not None
            ref_coords = expand_magi2_ref_rope_coords(
                ref_items[0],
                ref_item_count,
                text_len_clamped,
                seconds=self.clip_seconds,
                max_ref_tokens=self.ref_max,
            )
        else:
            ref_act = torch.zeros((1,), dtype=torch.int64, device=device)
            ref_coords = None

        has_ff = (
            first_frame_latent is not None
            and first_frame_hw is not None
            and has_first_frame is not None
        )
        ff_flag = (has_first_frame.reshape(1)[0] != 0) if has_ff else torch.zeros((), dtype=torch.bool, device=device)
        ff_w = (
            first_frame_hw.reshape(2)[1].to(torch.int64).clamp(min=1)
            if has_ff
            else lat_w[0]
        )

        # Compute exact `[local_rows, 96]` Fourier RoPE on GPU for this request's `(lat_h, lat_w)` + references.
        local_rope = compute_magi2_local_rope(
            self.vid_t,
            self.aud_t,
            self.rope_bands,
            lat_h,
            lat_w,
            local_start=ctx.local_start,
            local_rows=ctx.local_rows,
            video_latents=self.video_latents,
            v_max=self.v_max,
            audio_len=self.audio_tokens,
            max_text_len=self.max_text_tokens,
            ref_max=self.ref_max if has_ref_slot else 0,
            ref_coords=ref_coords,
            ref_active=ref_act if has_ref_slot else None,
        )
        del ref_coords

        # Build this rank's local latent slice `[local_rows, 64]` FP32 and raw_t `[local_rows]`.
        n_v, n_a, n_t = ctx.sizes
        local_x = torch.zeros((ctx.local_rows, AUDIO_LATENT_CHANNELS), dtype=torch.float32, device=device)
        raw_t = torch.zeros((ctx.local_rows,), dtype=torch.float32, device=device)
        if n_v > 0:
            r_v = self.local_row_ids[:n_v]
            is_gen_active = r_v < v_active
            gen_idx = r_v.clamp(0, self.v_max - 1)
            gen_vals = latents[0, :, :VIDEO_LATENT_CHANNELS].index_select(0, gen_idx)

            if has_ff:
                assert first_frame_latent is not None
                is_ff_row = ff_flag & (r_v < hw)
                ff_y = (r_v // lat_w).clamp(min=0)
                ff_x = (r_v % lat_w).clamp(min=0)
                ff_idx = (ff_y * ff_w + ff_x).clamp(0, first_frame_latent.shape[1] - 1)
                ff_vals = first_frame_latent[0].index_select(0, ff_idx).float()
                gen_vals = torch.where(is_ff_row.unsqueeze(-1), ff_vals, gen_vals)
                gen_t = torch.where(is_ff_row, torch.zeros_like(vt.expand(n_v)), vt.expand(n_v))
            else:
                gen_t = vt.expand(n_v)

            if has_ref_slot:
                assert ref_latents is not None
                is_ref_active = (r_v >= self.v_max) & (r_v < self.v_max + ref_act)
                ri = (r_v - self.v_max).clamp(0, self.ref_max - 1)
                ref_vals = ref_latents[0].index_select(0, ri).float()
                v_out = torch.where(
                    is_gen_active.unsqueeze(-1),
                    gen_vals,
                    torch.where(is_ref_active.unsqueeze(-1), ref_vals, torch.zeros_like(gen_vals)),
                )
                local_x[:n_v, :VIDEO_LATENT_CHANNELS].copy_(v_out)
                raw_t[:n_v].copy_(torch.where(is_gen_active, gen_t, torch.zeros_like(gen_t)))
            else:
                if self.v_max > self.v_min:
                    local_x[:n_v, :VIDEO_LATENT_CHANNELS].copy_(
                        torch.where(is_gen_active.unsqueeze(-1), gen_vals, torch.zeros_like(gen_vals))
                    )
                else:
                    local_x[:n_v, :VIDEO_LATENT_CHANNELS].copy_(gen_vals)
                raw_t[:n_v].copy_(gen_t)

        if n_a > 0:
            # Compact `latents` stores audio at `[v_max : v_max + audio_tokens]`.
            a_src0 = max(ctx.local_start, self.ref_end) - self.ref_max
            local_x[n_v : n_v + n_a, :AUDIO_LATENT_CHANNELS].copy_(
                latents[0, a_src0 : a_src0 + n_a, :AUDIO_LATENT_CHANNELS]
            )
            raw_t[n_v : n_v + n_a].copy_(at.expand(n_a))

        # Build this rank's local text slice if any text rows fall in `[local_start : local_end)`.
        local_text: Optional[torch.Tensor] = None
        if n_t > 0:
            parts = []
            if self.text_global_end > self.text_global_start:
                parts.append(prompt_embeds[0, self.text_global_start : self.text_global_end])
            if self.text_pad_rows > 0:
                parts.append(
                    torch.zeros(
                        (self.text_pad_rows, TEXT_IN_CHANNELS),
                        dtype=prompt_embeds.dtype,
                        device=prompt_embeds.device,
                    )
                )
            local_text = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)

        time_features = sinusoidal_embedding_1d(TIME_CHANNEL_DIM, raw_t)
        is_valid_row = (
            (self.local_row_ids < v_active)
            | ((self.local_row_ids >= self.v_max) & (self.local_row_ids < self.v_max + ref_act))
            | ((self.local_row_ids >= self.ref_end) & (self.local_row_ids < valid_text_end))
        ).unsqueeze(-1)
        time_features = torch.where(is_valid_row, time_features, torch.zeros_like(time_features))

        hidden = self.transformer.pre_adapter(local_x, local_text, ctx.sizes)
        hidden[:, :TIME_CHANNEL_DIM].copy_(time_features.to(hidden.dtype))
        del local_x, local_text, raw_t, time_features

        # Allocate two reusable ping-pong workspace buffers (`buf_a`: `local_rows * 8192`, `buf_b`: `local_rows * 8256`
        # so FP8-packed `split_x` send + recv fit side-by-side with zero extra allocations) plus ONE reusable 128 MiB DMA scratch.
        install_sm120_gated_moe_n2048()
        work_elems = ctx.local_rows * (NUM_HEADS_Q * HEAD_DIM)
        buf_a = torch.empty((work_elems,), dtype=hidden.dtype, device=device)
        buf_b = torch.empty((ctx.local_rows * 8256,), dtype=hidden.dtype, device=device)
        work_bufs = (buf_a, buf_b)
        dma_scratch = torch.empty((self.comm.max_bytes,), dtype=torch.uint8, device=device)
        self.comm._dma_scratch = dma_scratch

        from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_dispatch import allocate_sm120_moe_workspace

        d_head = MOE_SPLIT_MERGE_INTERMEDIATE // MOE_NUM_HEADS
        moe_row_chunk = min(ctx.total_rows, 65536)
        moe_ws = allocate_sm120_moe_workspace(
            state_E=MOE_NUM_EXPERTS,
            weight_E=MOE_NUM_EXPERTS,
            routed_rows=moe_row_chunk * MOE_TOP_K,
            k=d_head,
            n=MOE_EXPERT_INTERMEDIATE,
            num_topk=MOE_TOP_K,
            device=device,
            quant_mode="nvfp4",
            backend="dynamic",
            activation="swigluoai_uninterleave",
        )
        # Shared 48 MiB graph-pool scratch for lossless NVFP4-CSF scale expansion (reused across 36 layers x 4 heads).
        csf_s1 = torch.empty(
            (MOE_NUM_EXPERTS, 2 * MOE_EXPERT_INTERMEDIATE, d_head // 16),
            dtype=torch.float8_e4m3fn,
            device=device,
        )
        csf_s2 = torch.empty(
            (MOE_NUM_EXPERTS, d_head, MOE_EXPERT_INTERMEDIATE // 16),
            dtype=torch.float8_e4m3fn,
            device=device,
        )
        csf_dummy_ids = torch.zeros((1,), dtype=torch.int32, device=device)
        moe_runtime = (moe_ws, self.moe_unit_scale, moe_row_chunk, csf_s1, csf_s2, csf_dummy_ids)

        v_act_arg = v_active if (self.v_max > self.v_min or self.ref_max > 0) else None
        ref_act_arg = ref_act if has_ref_slot else None
        spark_step_tau = _compute_spark_step_tau(
            step,
            self.steps,
            sparse_tau,
            sparse_tau_min,
            sparse_start_percent,
            step_count=step_count,
        )
        for layer in self.transformer.block.layers:
            hidden = layer(
                hidden,
                local_rope,
                ctx,
                text_len_clamped,
                self.comm,
                self.moe_tile_table,
                self.moe_total_tiles,
                self.moe_offsets_buf,
                v_active=v_act_arg,
                ref_active=ref_act_arg,
                work_bufs=work_bufs,
                moe_runtime=moe_runtime,
                spark_step_tau=spark_step_tau if layer.is_moe else None,
            )
        self.comm._dma_scratch = None
        del local_rope, work_bufs, buf_a, buf_b, dma_scratch, moe_runtime, moe_ws, csf_s1, csf_s2, csf_dummy_ids

        local_out = self.transformer.post_adapter(hidden, ctx.sizes)
        del hidden
        full_vel = self.comm.all_gather_rows(local_out)  # [total_rows, 64] FP32
        del local_out
        return full_vel, (flat_idx, hw, lat_w, has_ff, ff_flag, ff_w)

    def unipc_step(
        self,
        latents: torch.Tensor,
        full_vel: torch.Tensor,
        step_ctx: tuple[Any, ...],
        unipc_corr_base_v: torch.Tensor,
        unipc_prev_m_v: torch.Tensor,
        unipc_corr_base_a: torch.Tensor,
        unipc_prev_m_a: torch.Tensor,
        *,
        first_frame_latent: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact 2-buffer UniPC-BH2 (order=2) step over video `[0:V_max, :48]` and audio `[V_max:V_max+A, :64]`."""
        flat_idx, hw, lat_w, has_ff, ff_flag, ff_w = step_ctx
        next_latents = torch.zeros_like(latents)

        v_cur = latents[0, : self.v_max, :VIDEO_LATENT_CHANNELS]
        v_vel = full_vel[: self.v_max, :VIDEO_LATENT_CHANNELS]
        v_next, new_cb_v, new_pm_v = _unipc_bh2_step_2buf(
            v_cur,
            v_vel,
            unipc_corr_base_v[0, : self.v_max],
            unipc_prev_m_v[0, : self.v_max],
            module=self,
            prefix="video_unipc",
            flat_idx=flat_idx,
        )
        if has_ff:
            assert first_frame_latent is not None
            is_ff_full = ff_flag & (self.v_arange < hw)
            ff_y_full = (self.v_arange // lat_w).clamp(min=0)
            ff_x_full = (self.v_arange % lat_w).clamp(min=0)
            ff_idx_full = (ff_y_full * ff_w + ff_x_full).clamp(0, first_frame_latent.shape[1] - 1)
            ff_vals_full = first_frame_latent[0].index_select(0, ff_idx_full).float()
            v_next = torch.where(is_ff_full.unsqueeze(-1), ff_vals_full, v_next)
        next_latents[0, : self.v_max, :VIDEO_LATENT_CHANNELS].copy_(v_next)

        a_cur = latents[0, self.v_max : self.v_max + self.audio_tokens, :AUDIO_LATENT_CHANNELS]
        a_vel = full_vel[self.ref_end : self.va_len, :AUDIO_LATENT_CHANNELS]
        a_next, new_cb_a_act, new_pm_a_act = _unipc_bh2_step_2buf(
            a_cur,
            a_vel,
            unipc_corr_base_a[0, : self.audio_tokens],
            unipc_prev_m_a[0, : self.audio_tokens],
            module=self,
            prefix="audio_unipc",
            flat_idx=flat_idx,
        )
        next_latents[0, self.v_max : self.v_max + self.audio_tokens, :AUDIO_LATENT_CHANNELS].copy_(a_next)

        new_cb_a = torch.zeros_like(unipc_corr_base_a)
        new_pm_a = torch.zeros_like(unipc_prev_m_a)
        new_cb_a[0, : self.audio_tokens].copy_(new_cb_a_act)
        new_pm_a[0, : self.audio_tokens].copy_(new_pm_a_act)
        return (
            next_latents,
            new_cb_v.to(unipc_corr_base_v.dtype).unsqueeze(0),
            new_pm_v.to(unipc_prev_m_v.dtype).unsqueeze(0),
            new_cb_a,
            new_pm_a,
        )

    def forward(
        self,
        latents: torch.Tensor,
        prompt_embeds: torch.Tensor,
        step_index: torch.Tensor,
        *,
        text_length: torch.Tensor,
        image_width: Optional[torch.Tensor] = None,
        image_height: Optional[torch.Tensor] = None,
        seed: Optional[torch.Tensor] = None,
        ref_latents: Optional[torch.Tensor] = None,
        ref_items: Optional[torch.Tensor] = None,
        ref_item_count: Optional[torch.Tensor] = None,
        ref_active: Optional[torch.Tensor] = None,
        first_frame_latent: Optional[torch.Tensor] = None,
        first_frame_hw: Optional[torch.Tensor] = None,
        has_first_frame: Optional[torch.Tensor] = None,
        sparse_tau: Optional[torch.Tensor] = None,
        sparse_tau_min: Optional[torch.Tensor] = None,
        sparse_start_percent: Optional[torch.Tensor] = None,
        step_count: Optional[torch.Tensor] = None,
        unipc_corr_base_v: Optional[torch.Tensor] = None,
        unipc_prev_m_v: Optional[torch.Tensor] = None,
        unipc_corr_base_a: Optional[torch.Tensor] = None,
        unipc_prev_m_a: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Single UniPC-BH2 step (convenience wrapper returning `next_latents`)."""
        device = latents.device
        full_vel, step_ctx = self.predict_velocity(
            latents,
            prompt_embeds,
            step_index,
            text_length=text_length,
            image_width=image_width,
            image_height=image_height,
            seed=seed,
            ref_latents=ref_latents,
            ref_items=ref_items,
            ref_item_count=ref_item_count,
            ref_active=ref_active,
            first_frame_latent=first_frame_latent,
            first_frame_hw=first_frame_hw,
            has_first_frame=has_first_frame,
            sparse_tau=sparse_tau,
            sparse_tau_min=sparse_tau_min,
            sparse_start_percent=sparse_start_percent,
            step_count=step_count,
        )
        cb_v = (
            unipc_corr_base_v
            if unipc_corr_base_v is not None
            else torch.zeros((1, self.v_max, VIDEO_LATENT_CHANNELS), dtype=torch.float16, device=device)
        )
        pm_v = (
            unipc_prev_m_v
            if unipc_prev_m_v is not None
            else torch.zeros((1, self.v_max, VIDEO_LATENT_CHANNELS), dtype=torch.float16, device=device)
        )
        cb_a = (
            unipc_corr_base_a
            if unipc_corr_base_a is not None
            else torch.zeros((1, max(UNIVERSAL_AUDIO_MAX, self.audio_tokens), AUDIO_LATENT_CHANNELS), dtype=torch.float32, device=device)
        )
        pm_a = (
            unipc_prev_m_a
            if unipc_prev_m_a is not None
            else torch.zeros((1, max(UNIVERSAL_AUDIO_MAX, self.audio_tokens), AUDIO_LATENT_CHANNELS), dtype=torch.float32, device=device)
        )
        next_latents, _, _, _, _ = self.unipc_step(
            latents,
            full_vel,
            step_ctx,
            cb_v,
            pm_v,
            cb_a,
            pm_a,
            first_frame_latent=first_frame_latent,
        )
        return next_latents


class Magi2UniversalVideoAudioDenoiser(nn.Module):
    """Universal FPS-shared long-reference denoiser serving ALL `(resolution, duration)` variants for one FPS.

    Packs active generated video `[0 : v_active)` and active reference latents `[v_active : v_active + ref_act)`
    contiguously inside `[0 : v_ref_end)` (both `VIDEO` modality), followed by `[v_ref_end : v_ref_end + 656)`
    (`AUDIO` modality, dynamically masked to `a_active`) and `[va_len : va_len + 512)` (`TEXT` modality).
    This replaces 16 separate 460k-token graphs (~5.8 GiB driver graph metadata) with just 2 graphs (~0.5 GiB)!
    """

    def __init__(
        self,
        transformer: Magi2TransformerTP4,
        comm: Magi2CommTP4,
        *,
        fps: float,
        total_rows: int,
        audio_max: int,
        max_text_tokens: int,
        max_patch_tokens: int,
        max_ref_alloc: int,
        steps: int,
        bucket_specs: list[tuple[int, int, int, int, int, float]],
        device: torch.device,
        max_steps: int = MAX_UNIPC_STEPS,
    ) -> None:
        """`bucket_specs`: list of `(is_720p, output_frames, video_latents, v_max, audio_latents, clip_seconds)`."""
        super().__init__()
        self.transformer = transformer
        self.comm = comm
        self.fps = float(fps)
        self.steps = int(steps)
        self.max_steps = max(int(max_steps), self.steps)
        self.max_text_tokens = int(max_text_tokens)
        self.max_patch_tokens = int(max_patch_tokens)
        self.audio_max = int(audio_max)
        self.total_rows = int(total_rows)
        # Keep 112 trailing pad rows so total_rows is divisible by 512 and Rank 3 owns all audio+text.
        self.v_ref_end = self.total_rows - self.audio_max - self.max_text_tokens - 112
        self.va_len = self.v_ref_end + self.audio_max
        self.max_ref_alloc = int(min(max_ref_alloc, self.v_ref_end))

        local_rows = self.total_rows // transformer.world_size
        local_start = transformer.rank * local_rows
        local_end = local_start + local_rows
        n_v = max(0, min(local_end, self.v_ref_end) - max(local_start, 0))
        n_a = max(0, min(local_end, self.va_len) - max(local_start, self.v_ref_end))
        n_t = local_rows - n_v - n_a

        # Note: in attention, `v_max=self.v_ref_end` and `ref_max=self.audio_max` map Loop 1 to
        # `[0 : v_active + ref_act)`, Loop 2 to `[v_ref_end : v_ref_end + a_active)`, and Loop 3 to text!
        self.ctx = StaticRankContext(
            local_start=local_start,
            local_end=local_end,
            sizes=(n_v, n_a, n_t),
            va_len=self.va_len,
            max_text_len=self.max_text_tokens,
            total_rows=self.total_rows,
            v_min=0,
            v_max=self.v_ref_end,
            ref_max=self.audio_max,
        )
        self.text_global_start = max(0, local_start - self.va_len)
        self.text_global_end = max(0, min(local_end, self.va_len + self.max_text_tokens) - self.va_len)
        self.text_pad_rows = n_t - (self.text_global_end - self.text_global_start)
        assert (
            self.text_global_end == self.text_global_start
            or transformer.pre_adapter.text_embedder is not None
        )

        # Build compact per-bucket lookup tables for zero-sync GPU dispatch by `(is_720p, video_frames)`.
        n_b = len(bucket_specs)
        max_t_lat = max(spec[2] for spec in bucket_specs)
        tbl_is_720 = torch.tensor([spec[0] for spec in bucket_specs], dtype=torch.int32)
        tbl_frames = torch.tensor([spec[1] for spec in bucket_specs], dtype=torch.int32)
        tbl_v_lat = torch.tensor([spec[2] for spec in bucket_specs], dtype=torch.int64)
        tbl_v_max = torch.tensor([spec[3] for spec in bucket_specs], dtype=torch.int64)
        tbl_a_tok = torch.tensor([spec[4] for spec in bucket_specs], dtype=torch.int64)
        tbl_clip_sec = torch.tensor([spec[5] for spec in bucket_specs], dtype=torch.float32)
        tbl_vid_t = torch.zeros((n_b, max_t_lat), dtype=torch.float32)
        tbl_aud_t = torch.zeros((n_b, self.audio_max), dtype=torch.float32)
        for i, (_, _, v_lat, _, a_tok, _) in enumerate(bucket_specs):
            vt_i, at_i = _magi2_time_positions(v_lat, self.fps, a_tok)
            tbl_vid_t[i, :v_lat].copy_(vt_i)
            tbl_aud_t[i, :a_tok].copy_(at_i)

        bands = _freq_bands(ROPE_DIM // 8)
        self.register_buffer("tbl_is_720", _persistent_like(tbl_is_720, device), persistent=False)
        self.register_buffer("tbl_frames", _persistent_like(tbl_frames, device), persistent=False)
        self.register_buffer("tbl_v_lat", _persistent_like(tbl_v_lat, device), persistent=False)
        self.register_buffer("tbl_v_max", _persistent_like(tbl_v_max, device), persistent=False)
        self.register_buffer("tbl_a_tok", _persistent_like(tbl_a_tok, device), persistent=False)
        self.register_buffer("tbl_clip_sec", _persistent_like(tbl_clip_sec, device), persistent=False)
        self.register_buffer("tbl_vid_t", _persistent_like(tbl_vid_t, device), persistent=False)
        self.register_buffer("tbl_aud_t", _persistent_like(tbl_aud_t, device), persistent=False)
        self.register_buffer("rope_bands", _persistent_like(bands, device), persistent=False)
        self.register_buffer(
            "local_row_ids",
            _persistent_like(torch.arange(local_start, local_end, dtype=torch.int64), device),
            persistent=False,
        )
        self.register_buffer(
            "patch_arange",
            _persistent_like(torch.arange(self.max_patch_tokens, dtype=torch.int64), device),
            persistent=False,
        )
        self.register_buffer(
            "audio_arange",
            _persistent_like(torch.arange(self.audio_max, dtype=torch.int64), device),
            persistent=False,
        )
        _register_unipc_tables(
            self,
            "video_unipc",
            build_magi2_unipc_bh2_tables(max_steps=self.max_steps, shift=VIDEO_SHIFT),
            device,
        )
        _register_unipc_tables(
            self,
            "audio_unipc",
            build_magi2_unipc_bh2_tables(max_steps=self.max_steps, shift=AUDIO_SHIFT),
            device,
        )
        self.register_buffer(
            "moe_unit_scale",
            _persistent_like(torch.ones((MOE_NUM_EXPERTS,), dtype=torch.float32), device),
            persistent=False,
        )
        max_tiles = (min(self.total_rows, 20480) * MOE_TOP_K) // 64 + MOE_NUM_EXPERTS + 2
        self.register_buffer("moe_tile_table", torch.zeros((max_tiles * 3,), dtype=torch.int32, device=device), persistent=False)
        self.register_buffer("moe_total_tiles", torch.zeros((1,), dtype=torch.int32, device=device), persistent=False)
        self.register_buffer("moe_offsets_buf", torch.zeros((MOE_NUM_EXPERTS + 1,), dtype=torch.int32, device=device), persistent=False)

    def numeric_tensors(self) -> tuple[torch.Tensor, ...]:
        return (
            self.tbl_is_720,
            self.tbl_frames,
            self.tbl_v_lat,
            self.tbl_v_max,
            self.tbl_a_tok,
            self.local_row_ids,
            self.patch_arange,
            self.audio_arange,
            self.video_unipc_use_corr,
            self.audio_unipc_use_corr,
            self.moe_tile_table,
            self.moe_total_tiles,
            self.moe_offsets_buf,
        )

    @property
    def local_rows(self) -> int:
        return self.ctx.local_rows

    def predict_velocity(
        self,
        latents: torch.Tensor,
        prompt_embeds: torch.Tensor,
        step_index: torch.Tensor,
        *,
        text_length: torch.Tensor,
        image_width: Optional[torch.Tensor] = None,
        image_height: Optional[torch.Tensor] = None,
        video_frames: Optional[torch.Tensor] = None,
        seed: Optional[torch.Tensor] = None,
        ref_latents: Optional[torch.Tensor] = None,
        ref_items: Optional[torch.Tensor] = None,
        ref_item_count: Optional[torch.Tensor] = None,
        ref_active: Optional[torch.Tensor] = None,
        first_frame_latent: Optional[torch.Tensor] = None,
        first_frame_hw: Optional[torch.Tensor] = None,
        has_first_frame: Optional[torch.Tensor] = None,
        sparse_tau: Optional[torch.Tensor] = None,
        sparse_tau_min: Optional[torch.Tensor] = None,
        sparse_start_percent: Optional[torch.Tensor] = None,
        step_count: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, tuple[Any, ...]]:
        """Run 40-layer DiT velocity prediction and free all layer workspaces before UniPC-BH2 state gather."""
        del seed
        ctx = self.ctx
        device = latents.device
        step = step_index.reshape(1).clamp(0, self.max_steps - 1).to(torch.long)
        total_idx = (
            step_count.reshape(1).clamp(1, self.max_steps).to(torch.long)
            if step_count is not None
            else torch.full((1,), self.steps, dtype=torch.long, device=device)
        )
        flat_idx = total_idx * self.max_steps + step
        vt = self.video_unipc_model_ts.index_select(0, flat_idx)
        at = self.audio_unipc_model_ts.index_select(0, flat_idx)
        text_len_clamped = text_length.reshape(1).clamp(1, self.max_text_tokens).to(torch.int64)
        valid_text_end = self.va_len + text_len_clamped

        assert image_width is not None and image_height is not None and video_frames is not None
        iw = image_width.reshape(1).to(torch.int64)
        ih = image_height.reshape(1).to(torch.int64)
        lat_w = (iw // 16).clamp(min=1)
        lat_h = (ih // 16).clamp(min=1)
        hw = lat_h * lat_w

        is_720 = ((iw * ih) > 650_000).to(torch.int32)
        vf = video_frames.reshape(1).to(torch.int32)
        b_idx = ((self.tbl_is_720 == is_720) & (self.tbl_frames == vf)).to(torch.int64).argmax().reshape(1)

        v_lat = self.tbl_v_lat.index_select(0, b_idx)
        audio_offset = self.tbl_v_max.index_select(0, b_idx)
        a_active = self.tbl_a_tok.index_select(0, b_idx)
        clip_sec = self.tbl_clip_sec.index_select(0, b_idx)
        vid_t_row = self.tbl_vid_t.index_select(0, b_idx).squeeze(0)
        aud_t_row = self.tbl_aud_t.index_select(0, b_idx).squeeze(0)

        v_active = (hw * v_lat).clamp(max=self.v_ref_end)
        ref_cap = (self.v_ref_end - v_active).clamp(min=0, max=self.max_ref_alloc)
        assert ref_latents is not None and ref_items is not None and ref_item_count is not None and ref_active is not None
        ref_act = ref_active.reshape(1).to(torch.int64).clamp(min=0).minimum(ref_cap)
        v_ref_active = v_active + ref_act

        ref_coords = expand_magi2_ref_rope_coords(
            ref_items[0],
            ref_item_count,
            text_len_clamped,
            seconds_tensor=clip_sec,
            max_ref_tokens=self.max_ref_alloc,
        )

        has_ff = (
            first_frame_latent is not None
            and first_frame_hw is not None
            and has_first_frame is not None
        )
        ff_flag = (has_first_frame.reshape(1)[0] != 0) if has_ff else torch.zeros((), dtype=torch.bool, device=device)
        ff_w = first_frame_hw.reshape(2)[1].to(torch.int64).clamp(min=1) if has_ff else lat_w[0]

        local_rope = compute_magi2_local_rope(
            vid_t_row,
            aud_t_row,
            self.rope_bands,
            lat_h,
            lat_w,
            local_start=ctx.local_start,
            local_rows=ctx.local_rows,
            video_latents=1,
            v_max=self.v_ref_end,
            audio_len=self.audio_max,
            max_text_len=self.max_text_tokens,
            ref_max=self.max_ref_alloc,
            ref_coords=ref_coords,
            ref_active=ref_act,
            packed_ref=True,
            t_lat_tensor=v_lat,
        )
        del ref_coords

        n_v, n_a, n_t = ctx.sizes
        local_x = torch.zeros((ctx.local_rows, AUDIO_LATENT_CHANNELS), dtype=torch.float32, device=device)
        raw_t = torch.zeros((ctx.local_rows,), dtype=torch.float32, device=device)
        if n_v > 0:
            r_v = self.local_row_ids[:n_v]
            is_gen_active = r_v < v_active
            gen_idx = r_v.clamp(0, self.max_patch_tokens - 1)
            gen_vals = latents[0, :, :VIDEO_LATENT_CHANNELS].index_select(0, gen_idx)
            if has_ff:
                assert first_frame_latent is not None
                is_ff_row = ff_flag & (r_v < hw)
                ff_y = (r_v // lat_w).clamp(min=0)
                ff_x = (r_v % lat_w).clamp(min=0)
                ff_idx = (ff_y * ff_w + ff_x).clamp(0, first_frame_latent.shape[1] - 1)
                ff_vals = first_frame_latent[0].index_select(0, ff_idx).float()
                gen_vals = torch.where(is_ff_row.unsqueeze(-1), ff_vals, gen_vals)
                gen_t = torch.where(is_ff_row, torch.zeros_like(vt.expand(n_v)), vt.expand(n_v))
            else:
                gen_t = vt.expand(n_v)

            is_ref_active = (r_v >= v_active) & (r_v < v_ref_active)
            ri = (r_v - v_active).clamp(0, ref_latents.shape[1] - 1)
            ref_vals = ref_latents[0].index_select(0, ri).float()
            v_out = torch.where(
                is_gen_active.unsqueeze(-1),
                gen_vals,
                torch.where(is_ref_active.unsqueeze(-1), ref_vals, torch.zeros_like(gen_vals)),
            )
            local_x[:n_v, :VIDEO_LATENT_CHANNELS].copy_(v_out)
            raw_t[:n_v].copy_(torch.where(is_gen_active, gen_t, torch.zeros_like(gen_t)))

        if n_a > 0:
            a_local = self.local_row_ids[n_v : n_v + n_a] - self.v_ref_end
            a_ok = a_local < a_active
            a_src_idx = (audio_offset + a_local).clamp(0, self.max_patch_tokens - 1)
            a_vals = latents[0, :, :AUDIO_LATENT_CHANNELS].index_select(0, a_src_idx)
            local_x[n_v : n_v + n_a, :AUDIO_LATENT_CHANNELS].copy_(
                torch.where(a_ok.unsqueeze(-1), a_vals, torch.zeros_like(a_vals))
            )
            raw_t[n_v : n_v + n_a].copy_(
                torch.where(a_ok, at.expand(n_a), torch.zeros((n_a,), dtype=torch.float32, device=device))
            )

        local_text: Optional[torch.Tensor] = None
        if n_t > 0:
            parts = []
            if self.text_global_end > self.text_global_start:
                parts.append(prompt_embeds[0, self.text_global_start : self.text_global_end])
            if self.text_pad_rows > 0:
                parts.append(
                    torch.zeros(
                        (self.text_pad_rows, TEXT_IN_CHANNELS),
                        dtype=prompt_embeds.dtype,
                        device=prompt_embeds.device,
                    )
                )
            local_text = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)

        time_features = sinusoidal_embedding_1d(TIME_CHANNEL_DIM, raw_t)
        is_valid_row = (
            (self.local_row_ids < v_ref_active)
            | ((self.local_row_ids >= self.v_ref_end) & (self.local_row_ids < self.v_ref_end + a_active))
            | ((self.local_row_ids >= self.va_len) & (self.local_row_ids < valid_text_end))
        ).unsqueeze(-1)
        time_features = torch.where(is_valid_row, time_features, torch.zeros_like(time_features))

        hidden = self.transformer.pre_adapter(local_x, local_text, ctx.sizes)
        hidden[:, :TIME_CHANNEL_DIM].copy_(time_features.to(hidden.dtype))
        del local_x, local_text, raw_t, time_features

        install_sm120_gated_moe_n2048()
        work_elems = ctx.local_rows * (NUM_HEADS_Q * HEAD_DIM)
        buf_a = torch.empty((work_elems,), dtype=hidden.dtype, device=device)
        buf_b = torch.empty((ctx.local_rows * 8256,), dtype=hidden.dtype, device=device)
        work_bufs = (buf_a, buf_b)
        dma_scratch = torch.empty((self.comm.max_bytes,), dtype=torch.uint8, device=device)
        self.comm._dma_scratch = dma_scratch

        from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_dispatch import allocate_sm120_moe_workspace

        d_head = MOE_SPLIT_MERGE_INTERMEDIATE // MOE_NUM_HEADS
        moe_row_chunk = min(ctx.total_rows, 65536)
        moe_ws = allocate_sm120_moe_workspace(
            state_E=MOE_NUM_EXPERTS,
            weight_E=MOE_NUM_EXPERTS,
            routed_rows=moe_row_chunk * MOE_TOP_K,
            k=d_head,
            n=MOE_EXPERT_INTERMEDIATE,
            num_topk=MOE_TOP_K,
            device=device,
            quant_mode="nvfp4",
            backend="dynamic",
            activation="swigluoai_uninterleave",
        )
        csf_s1 = torch.empty(
            (MOE_NUM_EXPERTS, 2 * MOE_EXPERT_INTERMEDIATE, d_head // 16),
            dtype=torch.float8_e4m3fn,
            device=device,
        )
        csf_s2 = torch.empty(
            (MOE_NUM_EXPERTS, d_head, MOE_EXPERT_INTERMEDIATE // 16),
            dtype=torch.float8_e4m3fn,
            device=device,
        )
        csf_dummy_ids = torch.zeros((1,), dtype=torch.int32, device=device)
        moe_runtime = (moe_ws, self.moe_unit_scale, moe_row_chunk, csf_s1, csf_s2, csf_dummy_ids)

        spark_step_tau = _compute_spark_step_tau(
            step,
            self.steps,
            sparse_tau,
            sparse_tau_min,
            sparse_start_percent,
            step_count=step_count,
        )
        for layer in self.transformer.block.layers:
            hidden = layer(
                hidden,
                local_rope,
                ctx,
                text_len_clamped,
                self.comm,
                self.moe_tile_table,
                self.moe_total_tiles,
                self.moe_offsets_buf,
                v_active=v_ref_active,
                ref_active=a_active,
                work_bufs=work_bufs,
                moe_runtime=moe_runtime,
                spark_step_tau=spark_step_tau if layer.is_moe else None,
            )
        self.comm._dma_scratch = None
        del local_rope, work_bufs, buf_a, buf_b, dma_scratch, moe_runtime, moe_ws, csf_s1, csf_s2, csf_dummy_ids

        local_out = self.transformer.post_adapter(hidden, ctx.sizes)
        del hidden
        full_vel = self.comm.all_gather_rows(local_out)  # [total_rows, 64] FP32
        del local_out
        return full_vel, (flat_idx, v_active, audio_offset, a_active, hw, lat_w, has_ff, ff_flag, ff_w)

    def unipc_step(
        self,
        latents: torch.Tensor,
        full_vel: torch.Tensor,
        step_ctx: tuple[Any, ...],
        unipc_corr_base_v: torch.Tensor,
        unipc_prev_m_v: torch.Tensor,
        unipc_corr_base_a: torch.Tensor,
        unipc_prev_m_a: torch.Tensor,
        *,
        first_frame_latent: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact 2-buffer UniPC-BH2 (order=2) step into `[1, max_patch_tokens, 64]` layout."""
        flat_idx, v_active, audio_offset, a_active, hw, lat_w, has_ff, ff_flag, ff_w = step_ctx
        next_latents = torch.zeros_like(latents)
        new_cb_v_full = torch.zeros_like(unipc_corr_base_v)
        new_pm_v_full = torch.zeros_like(unipc_prev_m_v)

        v_vel_n = min(self.max_patch_tokens, self.v_ref_end)
        v_pos = self.patch_arange[:v_vel_n]
        v_ok = (v_pos < v_active).unsqueeze(-1)
        v_cur = latents[0, :v_vel_n, :VIDEO_LATENT_CHANNELS]
        v_vel = full_vel[:v_vel_n, :VIDEO_LATENT_CHANNELS]
        v_next, new_cb_v, new_pm_v = _unipc_bh2_step_2buf(
            v_cur,
            v_vel,
            unipc_corr_base_v[0, :v_vel_n],
            unipc_prev_m_v[0, :v_vel_n],
            module=self,
            prefix="video_unipc",
            flat_idx=flat_idx,
        )
        if has_ff:
            assert first_frame_latent is not None
            is_ff_full = ff_flag & (v_pos < hw)
            ff_y_full = (v_pos // lat_w).clamp(min=0)
            ff_x_full = (v_pos % lat_w).clamp(min=0)
            ff_idx_full = (ff_y_full * ff_w + ff_x_full).clamp(0, first_frame_latent.shape[1] - 1)
            ff_vals_full = first_frame_latent[0].index_select(0, ff_idx_full).float()
            v_next = torch.where(is_ff_full.unsqueeze(-1), ff_vals_full, v_next)
        next_latents[0, :v_vel_n, :VIDEO_LATENT_CHANNELS].copy_(
            torch.where(v_ok, v_next, next_latents[0, :v_vel_n, :VIDEO_LATENT_CHANNELS])
        )
        new_cb_v_full[0, :v_vel_n].copy_(
            torch.where(v_ok, new_cb_v.to(unipc_corr_base_v.dtype), new_cb_v_full[0, :v_vel_n])
        )
        new_pm_v_full[0, :v_vel_n].copy_(
            torch.where(v_ok, new_pm_v.to(unipc_prev_m_v.dtype), new_pm_v_full[0, :v_vel_n])
        )

        # Compact FP32 audio UniPC-BH2 step over `[0 : audio_max, 64]`, then scatter into `[audio_offset : audio_offset + a_active)`.
        a_src_idx = (audio_offset + self.audio_arange).clamp(0, self.max_patch_tokens - 1)
        a_cur = latents[0, :, :AUDIO_LATENT_CHANNELS].index_select(0, a_src_idx)
        a_vel = full_vel[self.v_ref_end : self.va_len, :AUDIO_LATENT_CHANNELS]
        a_next, new_cb_a, new_pm_a = _unipc_bh2_step_2buf(
            a_cur,
            a_vel,
            unipc_corr_base_a[0, : self.audio_max],
            unipc_prev_m_a[0, : self.audio_max],
            module=self,
            prefix="audio_unipc",
            flat_idx=flat_idx,
        )
        a_ok = (self.audio_arange < a_active).unsqueeze(-1)
        a_next = torch.where(a_ok, a_next, torch.zeros_like(a_next))
        new_cb_a = torch.where(a_ok, new_cb_a, torch.zeros_like(new_cb_a)).unsqueeze(0)
        new_pm_a = torch.where(a_ok, new_pm_a, torch.zeros_like(new_pm_a)).unsqueeze(0)

        pos = self.patch_arange
        is_a = (pos >= audio_offset) & (pos < audio_offset + a_active)
        a_rel = (pos - audio_offset).clamp(0, self.audio_max - 1)
        next_latents[0, :, :AUDIO_LATENT_CHANNELS].copy_(
            torch.where(is_a.unsqueeze(-1), a_next.index_select(0, a_rel), next_latents[0, :, :AUDIO_LATENT_CHANNELS])
        )
        return next_latents, new_cb_v_full, new_pm_v_full, new_cb_a, new_pm_a

    def forward(
        self,
        latents: torch.Tensor,
        prompt_embeds: torch.Tensor,
        step_index: torch.Tensor,
        *,
        text_length: torch.Tensor,
        image_width: Optional[torch.Tensor] = None,
        image_height: Optional[torch.Tensor] = None,
        video_frames: Optional[torch.Tensor] = None,
        seed: Optional[torch.Tensor] = None,
        ref_latents: Optional[torch.Tensor] = None,
        ref_items: Optional[torch.Tensor] = None,
        ref_item_count: Optional[torch.Tensor] = None,
        ref_active: Optional[torch.Tensor] = None,
        first_frame_latent: Optional[torch.Tensor] = None,
        first_frame_hw: Optional[torch.Tensor] = None,
        has_first_frame: Optional[torch.Tensor] = None,
        sparse_tau: Optional[torch.Tensor] = None,
        sparse_tau_min: Optional[torch.Tensor] = None,
        sparse_start_percent: Optional[torch.Tensor] = None,
        step_count: Optional[torch.Tensor] = None,
        unipc_corr_base_v: Optional[torch.Tensor] = None,
        unipc_prev_m_v: Optional[torch.Tensor] = None,
        unipc_corr_base_a: Optional[torch.Tensor] = None,
        unipc_prev_m_a: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Single UniPC-BH2 step (convenience wrapper returning `next_latents`)."""
        device = latents.device
        full_vel, step_ctx = self.predict_velocity(
            latents,
            prompt_embeds,
            step_index,
            text_length=text_length,
            image_width=image_width,
            image_height=image_height,
            video_frames=video_frames,
            seed=seed,
            ref_latents=ref_latents,
            ref_items=ref_items,
            ref_item_count=ref_item_count,
            ref_active=ref_active,
            first_frame_latent=first_frame_latent,
            first_frame_hw=first_frame_hw,
            has_first_frame=has_first_frame,
            sparse_tau=sparse_tau,
            sparse_tau_min=sparse_tau_min,
            sparse_start_percent=sparse_start_percent,
            step_count=step_count,
        )
        cb_v = (
            unipc_corr_base_v
            if unipc_corr_base_v is not None
            else torch.zeros((1, self.max_patch_tokens, VIDEO_LATENT_CHANNELS), dtype=torch.float16, device=device)
        )
        pm_v = (
            unipc_prev_m_v
            if unipc_prev_m_v is not None
            else torch.zeros((1, self.max_patch_tokens, VIDEO_LATENT_CHANNELS), dtype=torch.float16, device=device)
        )
        cb_a = (
            unipc_corr_base_a
            if unipc_corr_base_a is not None
            else torch.zeros((1, self.audio_max, AUDIO_LATENT_CHANNELS), dtype=torch.float32, device=device)
        )
        pm_a = (
            unipc_prev_m_a
            if unipc_prev_m_a is not None
            else torch.zeros((1, self.audio_max, AUDIO_LATENT_CHANNELS), dtype=torch.float32, device=device)
        )
        next_latents, _, _, _, _ = self.unipc_step(
            latents,
            full_vel,
            step_ctx,
            cb_v,
            pm_v,
            cb_a,
            pm_a,
            first_frame_latent=first_frame_latent,
        )
        return next_latents


class Magi2VideoAudioDecoder(nn.Module):
    """Rank-0 TurboVAED + EAR-VAE decoder emitting BT.709 NV12 video + 44.1 kHz stereo PCM audio."""

    def __init__(
        self,
        turbo_vae: Optional[nn.Module],
        audio_vae: Optional[nn.Module],
        *,
        width: int,
        height: int,
        seconds: int,
        fps: float,
        rank: int,
        audio_offset: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.turbo_vae = turbo_vae
        self.audio_vae = audio_vae
        self.rank = rank
        self.geom = magi2_video_geometry(width, height, seconds, fps)
        self.audio_offset = int(self.geom["video_tokens"] if audio_offset is None else audio_offset)

    def forward(
        self,
        latents: torch.Tensor,
        *,
        dst_nv12: Optional[torch.Tensor] = None,
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Decode packed `[1, V_max + A, 64]` latents on rank 0; returns `(None, None)` on peer ranks."""
        if self.rank != 0 or self.turbo_vae is None or self.audio_vae is None:
            return None, None
        g = self.geom
        v_tok = g["video_tokens"]
        a_tok = g["audio_latents"]
        v_lat = (
            latents[0, :v_tok, :VIDEO_LATENT_CHANNELS]
            .reshape(g["video_latents"], g["lat_h"], g["lat_w"], VIDEO_LATENT_CHANNELS)
            .permute(3, 0, 1, 2)
            .unsqueeze(0)
            .to(torch.bfloat16)
        )
        if dst_nv12 is not None:
            nv12 = self.turbo_vae.decode_to_nv12(
                v_lat,
                dst_nv12,
                tail_frames=g["tail_frames"],
                frame_repeat=g["frame_repeat"],
            )
        else:
            video = self.turbo_vae.decode(v_lat)[0].permute(1, 0, 2, 3)
            if g["tail_frames"] > 0:
                video = torch.cat((video, video[-1:].repeat(g["tail_frames"], 1, 1, 1)), dim=0)
            nv12 = rgb_f32_to_bt709_nv12_u8(video, frame_repeat=g["frame_repeat"])

        a0 = self.audio_offset
        a_lat = latents[0, a0 : a0 + a_tok, :AUDIO_LATENT_CHANNELS]
        pcm = self.audio_vae.decode(a_lat)  # float32[1, 2, audio_samples]
        return nv12, pcm
