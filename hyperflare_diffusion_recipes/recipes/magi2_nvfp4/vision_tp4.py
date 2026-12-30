# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""TP=4 Qwen3.5-27B Vision Encoder + Rank-1 Wan2.2 VAE Reference Encoder for MAGI-2.

Handles arbitrary numbers of reference images (`figure_1..figure_N`), multi-frame
reference videos (`video_1..video_K` at 12.5 fps via exact 3D causal Wan2.2 VAE
streaming), and optional I2V `first_frame` conditioning inside static CUDA graphs
with zero host synchronization.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Callable, Optional

from ignition.preparation.persistent import persistent_empty
from ignition.preparation.rebuild_manifest import declare_module_buffers
from safetensors import safe_open
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from transformers import AutoConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5VisionRotaryEmbedding,
    apply_rotary_pos_emb_vision,
)

from hyperflare_diffusion_recipes.components.preparation import (
    STATUS_ERROR,
    STATUS_RUNNING,
    write_diffusion_completion,
)

from .recipe import (
    MAX_FIRST_FRAME_TOKENS,
    MAX_REF_ITEMS,
    MAX_REF_LATENT_TOKENS,
    TEXT_EMBED_DIM,
    VIDEO_LATENT_CHANNELS,
    VISION_CANVAS_SIDES,
    VISION_FEATURES_PER_REQUEST,
    VISION_PATCHES_PER_FEATURE,
    VISION_PIXEL_WIDTH,
)
from .text_encoder_tp4 import FP8Linear, _to_persistent
from .vaes import Magi2Wan22VAEEncoder


# ---------------------------------------------------------------------------
# Fused Triton Kernels for Qwen 16x16 Patch Unpatching & Latent Extraction
# ---------------------------------------------------------------------------


@triton.jit
def _unpatch_qwen_pair_to_canvas_kernel(
    Pixels,
    PosIds,
    NumPatchesPtr,
    DstFrames,
    CAP: tl.constexpr,
    H_C: tl.constexpr,
    W_C: tl.constexpr,
):
    """Unpatch Helios `ImageSettings::Qwen` `[CAP, 3*2*16*16]` -> `[3, 2, H_C, W_C]` BF16."""
    p = tl.program_id(0)
    num_p = tl.load(NumPatchesPtr)
    if p >= num_p:
        return
    row = tl.load(PosIds + p * 2).to(tl.int64)
    col = tl.load(PosIds + p * 2 + 1).to(tl.int64)
    y0 = row * 16
    x0 = col * 16
    if y0 + 16 > H_C or x0 + 16 > W_C:
        return

    src_base = Pixels + p.to(tl.int64) * 1536
    rx = tl.arange(0, 16).to(tl.int64)
    for c in tl.static_range(3):
        for t in tl.static_range(2):
            ct_src = src_base + (c * 2 + t) * 256
            ct_dst = DstFrames + ((c * 2 + t) * H_C) * W_C
            for dy in tl.static_range(16):
                vals = tl.load(ct_src + dy * 16 + rx).to(tl.bfloat16)
                tl.store(ct_dst + (y0 + dy) * W_C + (x0 + rx), vals)


def unpatch_qwen_pair_to_canvas(
    pixel_values: torch.Tensor,
    position_ids: torch.Tensor,
    num_patches: torch.Tensor,
    *,
    canvas_h: int,
    canvas_w: int,
) -> torch.Tensor:
    """Unpatch `[cap, 1536]` FP32 into `[1, 3, 2, canvas_h, canvas_w]` BF16 (zero-padded outside grid)."""
    cap = int(pixel_values.shape[0])
    dst = torch.zeros((1, 3, 2, canvas_h, canvas_w), dtype=torch.bfloat16, device=pixel_values.device)
    with torch.cuda.device(pixel_values.device):
        _unpatch_qwen_pair_to_canvas_kernel[(cap,)](
            pixel_values.contiguous(),
            position_ids.contiguous(),
            num_patches.reshape(1).to(torch.int32),
            dst,
            CAP=cap,
            H_C=int(canvas_h),
            W_C=int(canvas_w),
            num_warps=1,
        )
    return dst


@triton.jit
def _pack_canvas_latent_to_tokens_kernel(
    Latent,
    GridHPtr,
    GridWPtr,
    OutTokens,
    MAX_OUT: tl.constexpr,
    H_LAT_C: tl.constexpr,
    W_LAT_C: tl.constexpr,
    C: tl.constexpr,
):
    """Pack `[1, 48, 1, H_LAT_C, W_LAT_C]` valid `[0:grid_h, 0:grid_w]` -> `[MAX_OUT, 48]` row-major."""
    tok = tl.program_id(0).to(tl.int64)
    gh = tl.load(GridHPtr).to(tl.int64)
    gw = tl.load(GridWPtr).to(tl.int64)
    n_valid = gh * gw
    rc = tl.arange(0, 64)
    cm = rc < C
    if tok < n_valid:
        y = tok // gw
        x = tok % gw
        src_ptrs = Latent + (rc.to(tl.int64) * H_LAT_C + y) * W_LAT_C + x
        vals = tl.load(src_ptrs, mask=cm, other=0.0).to(tl.bfloat16)
    else:
        vals = tl.zeros((64,), dtype=tl.bfloat16)
    tl.store(OutTokens + tok * C + rc, vals, mask=cm)


def pack_canvas_latent_to_tokens(
    latent_5d: torch.Tensor,
    grid_h: torch.Tensor,
    grid_w: torch.Tensor,
    *,
    max_tokens: int,
) -> torch.Tensor:
    """Pack `[1, 48, 1, H_c//16, W_c//16]` BF16 valid `[0:gh, 0:gw]` into contiguous `[max_tokens, 48]` BF16."""
    _, c, _, h_c, w_c = latent_5d.shape
    out = torch.empty((max_tokens, c), dtype=torch.bfloat16, device=latent_5d.device)
    with torch.cuda.device(latent_5d.device):
        _pack_canvas_latent_to_tokens_kernel[(max_tokens,)](
            latent_5d.contiguous(),
            grid_h.reshape(1).to(torch.int64),
            grid_w.reshape(1).to(torch.int64),
            out,
            MAX_OUT=int(max_tokens),
            H_LAT_C=int(h_c),
            W_LAT_C=int(w_c),
            C=int(c),
            num_warps=2,
        )
    return out


@triton.jit
def _scatter_tokens_2d_kernel(
    Src,
    Dst,
    DstOffsetPtr,
    CountPtr,
    EnablePtr,
    MAX_SRC: tl.constexpr,
    MAX_DST: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Conditionally copy `Src[0:count, :D]` into `Dst[dst_offset : dst_offset + count, :D]`."""
    enable = tl.load(EnablePtr)
    if enable == 0:
        return
    tok = tl.program_id(0).to(tl.int64)
    count = tl.load(CountPtr).to(tl.int64)
    if tok >= count:
        return
    dst_off = tl.load(DstOffsetPtr).to(tl.int64) + tok
    if dst_off < 0 or dst_off >= MAX_DST:
        return
    src_row = Src + tok * D
    dst_row = Dst + dst_off * D
    for d0 in range(0, D, BLOCK_D):
        rd = d0 + tl.arange(0, BLOCK_D)
        m = rd < D
        vals = tl.load(src_row + rd, mask=m, other=0.0)
        tl.store(dst_row + rd, vals, mask=m)


def scatter_tokens_2d(
    src: torch.Tensor,
    dst: torch.Tensor,
    dst_offset: torch.Tensor,
    count: torch.Tensor,
    enable: torch.Tensor,
) -> None:
    """Zero-sync masked copy `src[:count] -> dst[dst_offset : dst_offset + count]` when `enable != 0`."""
    max_src, d = src.shape
    max_dst = dst.shape[0]
    block_d = 64 if d <= 64 else 512
    with torch.cuda.device(src.device):
        _scatter_tokens_2d_kernel[(max_src,)](
            src.contiguous(),
            dst,
            dst_offset.reshape(1).to(torch.int32),
            count.reshape(1).to(torch.int32),
            enable.reshape(1).to(torch.int32),
            MAX_SRC=int(max_src),
            MAX_DST=int(max_dst),
            D=int(d),
            BLOCK_D=block_d,
            num_warps=2 if block_d == 64 else 4,
        )


# ---------------------------------------------------------------------------
# TP=4 FP8 Qwen3.5-27B Vision Encoder (~130 MiB/GPU)
# ---------------------------------------------------------------------------


class _FP8LinearBias(nn.Module):
    """Exact BF16 TP-sharded linear with optional bias (~220 MiB/GPU total across 27 ViT layers, zero outlier loss)."""

    def __init__(self, out_features: int, in_features: int, *, has_bias: bool = True) -> None:
        super().__init__()
        self.out_features = out_features
        self.in_features = in_features
        self.weight = nn.Parameter(torch.zeros((out_features, in_features), dtype=torch.bfloat16))
        if has_bias:
            self.bias = nn.Parameter(torch.zeros((out_features,), dtype=torch.bfloat16))
        else:
            self.register_parameter("bias", None)

    def load_from_tensors(self, w: torch.Tensor, b: Optional[torch.Tensor]) -> None:
        self._parameters["weight"] = nn.Parameter(_to_persistent(w, w.device, torch.bfloat16), requires_grad=False)
        if self.bias is not None and b is not None:
            self._parameters["bias"] = nn.Parameter(_to_persistent(b, w.device, torch.bfloat16), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)


class _TP4VisionAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, *, rank: int, world_size: int) -> None:
        super().__init__()
        self.rank = rank
        self.world_size = world_size
        self.hidden_size = hidden_size
        self.local_heads = num_heads // world_size
        self.head_dim = hidden_size // num_heads
        self.qkv = _FP8LinearBias(3 * self.local_heads * self.head_dim, hidden_size, has_bias=True)
        self.proj = _FP8LinearBias(hidden_size, self.local_heads * self.head_dim, has_bias=(rank == 0))

    def forward(
        self,
        hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor,
        all_reduce_fn: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        seq_len = hidden.shape[0]
        qkv = self.qkv(hidden).reshape(seq_len, 3, self.local_heads, self.head_dim)
        q, k = apply_rotary_pos_emb_vision(qkv[:, 0], qkv[:, 1], cos, sin)
        v = qkv[:, 2]
        out = (
            F.scaled_dot_product_attention(
                q.transpose(0, 1).unsqueeze(0),
                k.transpose(0, 1).unsqueeze(0),
                v.transpose(0, 1).unsqueeze(0),
                attn_mask=attn_mask,
                is_causal=False,
            )
            .squeeze(0)
            .transpose(0, 1)
            .reshape(seq_len, self.local_heads * self.head_dim)
            .contiguous()
        )
        return all_reduce_fn(self.proj(out))


class _TP4VisionMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, *, rank: int, world_size: int) -> None:
        super().__init__()
        local_inter = intermediate_size // world_size
        self.linear_fc1 = _FP8LinearBias(local_inter, hidden_size, has_bias=True)
        self.linear_fc2 = _FP8LinearBias(hidden_size, local_inter, has_bias=(rank == 0))

    def forward(
        self,
        x: torch.Tensor,
        all_reduce_fn: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        h = F.gelu(self.linear_fc1(x), approximate="tanh")
        return all_reduce_fn(self.linear_fc2(h))


class _TP4VisionBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, intermediate_size: int, *, rank: int, world_size: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(hidden_size, eps=1e-6)
        self.attn = _TP4VisionAttention(hidden_size, num_heads, rank=rank, world_size=world_size)
        self.mlp = _TP4VisionMLP(hidden_size, intermediate_size, rank=rank, world_size=world_size)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor,
        all_reduce_fn: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin, attn_mask, all_reduce_fn)
        x = x + self.mlp(self.norm2(x), all_reduce_fn)
        return x


class Magi2Qwen35VisionTP4(nn.Module):
    """TP=4 FP8 Qwen3.5-27B Vision Transformer matching `Qwen3_5VisionModel` (~130 MiB/GPU)."""

    def __init__(
        self,
        vision_cfg,
        *,
        rank: int,
        world_size: int,
        all_reduce_fn: Callable[[torch.Tensor], torch.Tensor],
    ) -> None:
        super().__init__()
        self.rank = rank
        self.world_size = world_size
        self.all_reduce_fn = all_reduce_fn
        self.hidden_size = int(vision_cfg.hidden_size)  # 1152
        self.out_hidden_size = int(vision_cfg.out_hidden_size)  # 5120
        self.num_heads = int(vision_cfg.num_heads)  # 16
        self.head_dim = self.hidden_size // self.num_heads  # 72
        self.depth = int(vision_cfg.depth)  # 27
        self.intermediate_size = int(vision_cfg.intermediate_size)  # 4304
        self.spatial_merge_size = int(vision_cfg.spatial_merge_size)  # 2
        self.patches_per_feature = self.spatial_merge_size * self.spatial_merge_size  # 4
        self.num_position_embeddings = int(vision_cfg.num_position_embeddings)  # 2304
        self.merged_dim = self.hidden_size * self.patches_per_feature  # 4608

        self.patch_embed_proj = nn.Linear(VISION_PIXEL_WIDTH, self.hidden_size, bias=True)
        self.pos_embed = nn.Embedding(self.num_position_embeddings, self.hidden_size)
        self.rotary_pos_emb = Qwen3_5VisionRotaryEmbedding(vision_cfg)
        self.blocks = nn.ModuleList(
            [
                _TP4VisionBlock(
                    self.hidden_size,
                    self.num_heads,
                    self.intermediate_size,
                    rank=rank,
                    world_size=world_size,
                )
                for _ in range(self.depth)
            ]
        )
        self.merger_norm = nn.LayerNorm(self.hidden_size, eps=1e-6)
        local_merged = self.merged_dim // world_size
        self.merger_fc1 = _FP8LinearBias(local_merged, self.merged_dim, has_bias=True)
        self.merger_fc2 = _FP8LinearBias(self.out_hidden_size, local_merged, has_bias=(rank == 0))

    @classmethod
    def from_checkpoint(
        cls,
        model_dir: str | Path,
        *,
        rank: int,
        world_size: int,
        device: torch.device,
        all_reduce_fn: Callable[[torch.Tensor], torch.Tensor],
    ) -> Magi2Qwen35VisionTP4:
        root = Path(model_dir)
        cfg = AutoConfig.from_pretrained(root, local_files_only=True)
        vision_cfg = cfg.vision_config
        with torch.device("meta"):
            mod = cls(vision_cfg, rank=rank, world_size=world_size, all_reduce_fn=all_reduce_fn)
        mod.rotary_pos_emb = Qwen3_5VisionRotaryEmbedding(vision_cfg)
        for name, buf in list(mod.rotary_pos_emb._buffers.items()):
            if buf is not None:
                mod.rotary_pos_emb._buffers[name] = _to_persistent(buf, device, buf.dtype)

        index = json.loads((root / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        handles: dict[str, object] = {}

        def get_t(key: str) -> torch.Tensor:
            fname = index[key]
            f = handles.get(fname)
            if f is None:
                f = safe_open(root / fname, framework="pt", device="cpu")
                handles[fname] = f
            return f.get_tensor(key)

        try:
            with torch.no_grad():
                # Patch embed Conv3d [1152, 3, 2, 16, 16] flattened to Linear [1152, 1536].
                pw = get_t("model.visual.patch_embed.proj.weight").reshape(mod.hidden_size, VISION_PIXEL_WIDTH)
                pb = get_t("model.visual.patch_embed.proj.bias")
                mod.patch_embed_proj._parameters["weight"] = nn.Parameter(_to_persistent(pw, device, torch.bfloat16), requires_grad=False)
                mod.patch_embed_proj._parameters["bias"] = nn.Parameter(_to_persistent(pb, device, torch.bfloat16), requires_grad=False)
                mod.pos_embed._parameters["weight"] = nn.Parameter(
                    _to_persistent(get_t("model.visual.pos_embed.weight"), device, torch.bfloat16),
                    requires_grad=False,
                )

                r, ws = rank, world_size
                lh = mod.num_heads // ws
                hd = mod.head_dim
                full_q = mod.hidden_size
                local_q = lh * hd
                for i, blk in enumerate(mod.blocks):
                    p = f"model.visual.blocks.{i}."
                    blk.norm1._parameters["weight"] = nn.Parameter(_to_persistent(get_t(p + "norm1.weight"), device, torch.bfloat16), requires_grad=False)
                    blk.norm1._parameters["bias"] = nn.Parameter(_to_persistent(get_t(p + "norm1.bias"), device, torch.bfloat16), requires_grad=False)
                    blk.norm2._parameters["weight"] = nn.Parameter(_to_persistent(get_t(p + "norm2.weight"), device, torch.bfloat16), requires_grad=False)
                    blk.norm2._parameters["bias"] = nn.Parameter(_to_persistent(get_t(p + "norm2.bias"), device, torch.bfloat16), requires_grad=False)

                    # QKV is stored as [3 * hidden_size, hidden_size] -> split [Q, K, V] then shard heads across TP=4.
                    qkv_w = get_t(p + "attn.qkv.weight").view(3, full_q, full_q)
                    qkv_b = get_t(p + "attn.qkv.bias").view(3, full_q)
                    qkv_w_local = qkv_w[:, r * local_q : (r + 1) * local_q, :].reshape(3 * local_q, full_q).to(device)
                    qkv_b_local = qkv_b[:, r * local_q : (r + 1) * local_q].reshape(3 * local_q).to(device)
                    blk.attn.qkv.load_from_tensors(qkv_w_local, qkv_b_local)
                    del qkv_w, qkv_b, qkv_w_local, qkv_b_local

                    proj_w = get_t(p + "attn.proj.weight")[:, r * local_q : (r + 1) * local_q].to(device)
                    proj_b = get_t(p + "attn.proj.bias").to(device) if r == 0 else None
                    blk.attn.proj.load_from_tensors(proj_w, proj_b)
                    del proj_w, proj_b

                    li = mod.intermediate_size // ws
                    fc1_w = get_t(p + "mlp.linear_fc1.weight")[r * li : (r + 1) * li].to(device)
                    fc1_b = get_t(p + "mlp.linear_fc1.bias")[r * li : (r + 1) * li].to(device)
                    blk.mlp.linear_fc1.load_from_tensors(fc1_w, fc1_b)
                    del fc1_w, fc1_b

                    fc2_w = get_t(p + "mlp.linear_fc2.weight")[:, r * li : (r + 1) * li].to(device)
                    fc2_b = get_t(p + "mlp.linear_fc2.bias").to(device) if r == 0 else None
                    blk.mlp.linear_fc2.load_from_tensors(fc2_w, fc2_b)
                    del fc2_w, fc2_b

                mod.merger_norm._parameters["weight"] = nn.Parameter(_to_persistent(get_t("model.visual.merger.norm.weight"), device, torch.bfloat16), requires_grad=False)
                mod.merger_norm._parameters["bias"] = nn.Parameter(_to_persistent(get_t("model.visual.merger.norm.bias"), device, torch.bfloat16), requires_grad=False)
                lm = mod.merged_dim // ws
                m1_w = get_t("model.visual.merger.linear_fc1.weight")[r * lm : (r + 1) * lm].to(device)
                m1_b = get_t("model.visual.merger.linear_fc1.bias")[r * lm : (r + 1) * lm].to(device)
                mod.merger_fc1.load_from_tensors(m1_w, m1_b)
                m2_w = get_t("model.visual.merger.linear_fc2.weight")[:, r * lm : (r + 1) * lm].to(device)
                m2_b = get_t("model.visual.merger.linear_fc2.bias").to(device) if r == 0 else None
                mod.merger_fc2.load_from_tensors(m2_w, m2_b)
        finally:
            handles.clear()
        return mod.eval().requires_grad_(False)

    def forward(
        self,
        pixel_values: torch.Tensor,
        interp_indices: torch.Tensor,
        interp_weights: torch.Tensor,
        position_ids: torch.Tensor,
        num_patches: torch.Tensor,
    ) -> torch.Tensor:
        """Encode `[cap, 1536]` FP32 -> `[cap // 4, 5120]` BF16 merged ViT features."""
        cap = int(pixel_values.shape[0])
        device = pixel_values.device
        dtype = self.patch_embed_proj.weight.dtype

        hidden = self.patch_embed_proj(pixel_values.to(dtype=dtype))
        idx_safe = interp_indices.clamp(0, self.num_position_embeddings - 1).to(torch.long)
        pos_emb = (self.pos_embed(idx_safe) * interp_weights.to(dtype=dtype).unsqueeze(-1)).sum(dim=1)
        hidden = hidden + pos_emb

        inv_freq = self.rotary_pos_emb.inv_freq.to(device=device, dtype=torch.float32)
        freqs = torch.einsum("pi,j->pij", position_ids.to(torch.float32), inv_freq).flatten(1)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().to(dtype=dtype)
        sin = emb.sin().to(dtype=dtype)

        patch_arange = torch.arange(cap, device=device, dtype=torch.int64)
        valid = patch_arange < num_patches.reshape(1).to(torch.int64)
        eye = torch.eye(cap, dtype=torch.bool, device=device)
        attn_mask = ((valid[:, None] & valid[None, :]) | eye).view(1, 1, cap, cap)

        for blk in self.blocks:
            hidden = blk(hidden, cos, sin, attn_mask, self.all_reduce_fn)

        hidden = self.merger_norm(hidden)
        merged = hidden.reshape(cap // self.patches_per_feature, self.merged_dim)
        merged = self.all_reduce_fn(self.merger_fc2(F.gelu(self.merger_fc1(merged))))

        feat_arange = torch.arange(cap // self.patches_per_feature, device=device, dtype=torch.int64)
        live_feats = num_patches.reshape(1).to(torch.int64) // self.patches_per_feature
        return torch.where((feat_arange < live_feats).unsqueeze(-1), merged, torch.zeros_like(merged)).contiguous()


# ---------------------------------------------------------------------------
# Vision Inputs, Shared Vision State, and Graph Callable
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Magi2VisionInputs:
    """Device upload buffers matching Helios `ImageLayoutKind::Qwen` + `vision_media_meta`."""

    vision_pixel_values: torch.Tensor
    vision_interpolation_indices: torch.Tensor
    vision_interpolation_weights: torch.Tensor
    vision_position_ids: torch.Tensor
    vision_cu_seqlens: torch.Tensor
    vision_num_patches: torch.Tensor
    vision_slot: torch.Tensor
    vision_generation: torch.Tensor
    vision_feature_offset: torch.Tensor
    vision_media_meta: torch.Tensor

    @classmethod
    def allocate(cls, device: torch.device, *, max_patches: int = 4096) -> Magi2VisionInputs:
        def zeros(shape, dtype):
            return torch.zeros(shape, dtype=dtype, device=device)

        return cls(
            vision_pixel_values=zeros((max_patches, VISION_PIXEL_WIDTH), torch.float32),
            vision_interpolation_indices=zeros((max_patches, 4), torch.int64),
            vision_interpolation_weights=zeros((max_patches, 4), torch.float32),
            vision_position_ids=zeros((max_patches, 2), torch.int64),
            vision_cu_seqlens=zeros((2,), torch.int32),
            vision_num_patches=zeros((1,), torch.int32),
            vision_slot=torch.full((1,), -1, dtype=torch.int32, device=device),
            vision_generation=zeros((1,), torch.int64),
            vision_feature_offset=zeros((1,), torch.int32),
            vision_media_meta=zeros((4,), torch.int32),
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


@dataclass
class Magi2VisionState:
    """Per-slot ViT features + Wan2.2 VAE reference latents/metadata + Rank-1 causal video cache."""

    feature_slots: int
    request_slots: int
    generation: torch.Tensor         # int64[request_slots]
    count: torch.Tensor              # int32[request_slots]
    feature_slot: torch.Tensor       # int32[1] (bound to ValueSource::ImageFeatureSlot)
    vit_features: torch.Tensor       # bf16[feature_slots, VISION_FEATURES_PER_REQUEST, 5120]
    ref_latents: torch.Tensor        # bf16[feature_slots, MAX_REF_LATENT_TOKENS, 48]
    # Per reference item [media_kind (0=img,1=vid), slot_id, tok_offset, t_lat, h_lat, w_lat]
    ref_items: torch.Tensor          # int32[feature_slots, MAX_REF_ITEMS, 6]
    ref_item_count: torch.Tensor     # int32[feature_slots]
    ref_token_cursor: torch.Tensor   # int32[feature_slots]
    first_frame_latent: torch.Tensor # bf16[feature_slots, MAX_FIRST_FRAME_TOKENS, 48]
    first_frame_hw: torch.Tensor     # int32[feature_slots, 2]
    has_first_frame: torch.Tensor    # int32[feature_slots]
    # Rank-1-only streaming state for exact 1+4k causal 3D Wan2.2 VAE video encoding (canvas 896x896).
    video_ring_frames: Optional[torch.Tensor]  # bf16[1, 3, 3, 896, 896] on Rank 1, None elsewhere
    video_ring_count: Optional[torch.Tensor]   # int32[1] on Rank 1
    video_vae_cache: Optional[list[torch.Tensor]]  # 24 causal cache tensors on Rank 1

    @classmethod
    def allocate(
        cls,
        *,
        feature_slots: int,
        request_slots: int,
        rank: int,
        vae_encoder: Optional[Magi2Wan22VAEEncoder],
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> Magi2VisionState:
        video_ring_frames = None
        video_ring_count = None
        video_vae_cache = None
        if rank == 1 and vae_encoder is not None:
            vid_side = VISION_CANVAS_SIDES[2048]  # 896x896 covers full 896x512 & 512x896 video refs
            video_ring_frames = torch.zeros((1, 3, 3, vid_side, vid_side), dtype=dtype, device=device)
            video_ring_count = torch.zeros((1,), dtype=torch.int32, device=device)
            video_vae_cache = vae_encoder.allocate_video_cache(vid_side, vid_side, device=device, dtype=dtype)
        return cls(
            feature_slots=int(feature_slots),
            request_slots=int(request_slots),
            generation=torch.zeros((request_slots,), dtype=torch.int64, device=device),
            count=torch.zeros((request_slots,), dtype=torch.int32, device=device),
            feature_slot=torch.full((1,), -1, dtype=torch.int32, device=device),
            vit_features=torch.zeros((feature_slots, VISION_FEATURES_PER_REQUEST, TEXT_EMBED_DIM), dtype=dtype, device=device),
            ref_latents=torch.zeros((feature_slots, MAX_REF_LATENT_TOKENS, VIDEO_LATENT_CHANNELS), dtype=dtype, device=device),
            ref_items=torch.zeros((feature_slots, MAX_REF_ITEMS, 6), dtype=torch.int32, device=device),
            ref_item_count=torch.zeros((feature_slots,), dtype=torch.int32, device=device),
            ref_token_cursor=torch.zeros((feature_slots,), dtype=torch.int32, device=device),
            first_frame_latent=torch.zeros((feature_slots, MAX_FIRST_FRAME_TOKENS, VIDEO_LATENT_CHANNELS), dtype=dtype, device=device),
            first_frame_hw=torch.zeros((feature_slots, 2), dtype=torch.int32, device=device),
            has_first_frame=torch.zeros((feature_slots,), dtype=torch.int32, device=device),
            video_ring_frames=video_ring_frames,
            video_ring_count=video_ring_count,
            video_vae_cache=video_vae_cache,
        )

    def clear(self) -> None:
        self.generation.zero_()
        self.count.zero_()
        self.feature_slot.fill_(-1)
        self.vit_features.zero_()
        self.ref_latents.zero_()
        self.ref_items.zero_()
        self.ref_item_count.zero_()
        self.ref_token_cursor.zero_()
        self.first_frame_latent.zero_()
        self.first_frame_hw.zero_()
        self.has_first_frame.zero_()
        if self.video_ring_frames is not None:
            self.video_ring_frames.zero_()
        if self.video_ring_count is not None:
            self.video_ring_count.zero_()
        if self.video_vae_cache is not None:
            for t in self.video_vae_cache:
                t.zero_()

    def zero_tensors(self) -> tuple[torch.Tensor, ...]:
        out: list[torch.Tensor] = [
            self.generation,
            self.count,
            self.feature_slot,
            self.vit_features,
            self.ref_latents,
            self.ref_items,
            self.ref_item_count,
            self.ref_token_cursor,
            self.first_frame_latent,
            self.first_frame_hw,
            self.has_first_frame,
        ]
        if self.video_ring_frames is not None:
            out.append(self.video_ring_frames)
        if self.video_ring_count is not None:
            out.append(self.video_ring_count)
        if self.video_vae_cache is not None:
            out.extend(self.video_vae_cache)
        return tuple(out)

    def numeric_tensors(self) -> tuple[torch.Tensor, ...]:
        out: list[torch.Tensor] = [
            self.generation,
            self.count,
            self.feature_slot,
            self.ref_items,
            self.ref_item_count,
            self.ref_token_cursor,
            self.first_frame_hw,
            self.has_first_frame,
        ]
        if self.video_ring_count is not None:
            out.append(self.video_ring_count)
        return tuple(out)


class PreparedMagi2VisionForward(nn.Module):
    """CUDA-graph-capturable TP=4 `VISION` graph callable (`vision_p512`, `vision_p2048`, `vision_p4096`)."""

    def __init__(
        self,
        vision_tp4: Magi2Qwen35VisionTP4,
        vae_encoder: Optional[Magi2Wan22VAEEncoder],
        vision_inputs: Magi2VisionInputs,
        vision_state: Magi2VisionState,
        all_reduce_fn: Callable[[torch.Tensor], torch.Tensor],
        *,
        patch_capacity: int,
        rank: int,
        completion_records: torch.Tensor,
        frame_index: torch.Tensor,
        submission_sequence: torch.Tensor,
        slots: int,
    ) -> None:
        super().__init__()
        self.vision_tp4 = vision_tp4
        self.vae_encoder = vae_encoder
        self.vision_inputs = vision_inputs
        self.vision_state = vision_state
        self.all_reduce_fn = all_reduce_fn
        self.patch_capacity = int(patch_capacity)
        self.canvas_side = int(VISION_CANVAS_SIDES[self.patch_capacity])
        self.supports_video_causal = self.patch_capacity <= 2048
        self.rank = int(rank)
        self.completion_records = completion_records
        self.frame_index = frame_index
        self.submission_sequence = submission_sequence
        self.slots = int(slots)

        device = vision_inputs.vision_pixel_values.device
        self.register_buffer("row_indices", torch.arange(1, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("slot_indices", torch.arange(slots, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("live_one", torch.ones((1,), dtype=torch.int32, device=device), persistent=False)
        self.register_buffer("zero_i64", torch.zeros((1,), dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("zero_i32", torch.zeros((1,), dtype=torch.int32, device=device), persistent=False)
        self.register_buffer("patch_arange", torch.arange(self.patch_capacity, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("item_arange", torch.arange(MAX_REF_ITEMS, dtype=torch.int64, device=device), persistent=False)

    def _broadcast_from_rank1(self, tensor: torch.Tensor) -> torch.Tensor:
        """Broadcast a small BF16/FP32 tensor from Rank 1 to all 4 ranks via zero-peer all-reduce."""
        if self.rank != 1:
            tensor.zero_()
        return self.all_reduce_fn(tensor)

    def forward(self) -> None:
        vi = self.vision_inputs
        vs = self.vision_state
        cap = self.patch_capacity
        device = vi.vision_pixel_values.device

        req_slot = vi.vision_slot[:1].to(torch.long)
        safe_req_slot = req_slot.clamp(0, self.slots - 1)
        req_gen = vi.vision_generation[:1].to(torch.int64)
        feat_slot = vs.feature_slot[:1].to(torch.long)
        safe_feat_slot = feat_slot.clamp(0, vs.feature_slots - 1)
        feat_offset = vi.vision_feature_offset[:1].to(torch.int32)
        num_patches = vi.vision_num_patches[:1].to(torch.int32).clamp(0, cap)
        num_feats = (num_patches // VISION_PATCHES_PER_FEATURE).to(torch.int32)

        # media_meta = [media_kind, slot_id, chunk_idx, total_chunks]
        # media_kind:
        #   0 = ref_img (ViT + Wan2.2 VAE)
        #   1 = ref_vid (ViT + Wan2.2 VAE causal 1+4k)
        #   2 = first_frame (ViT + Wan2.2 VAE T=1 -> first_frame_latent)
        #   3 = ref_vid_vae_only (12.5 fps Wan2.2 VAE causal 1+4k only; does NOT write ViT features)
        #   4 = ref_vid_vit_only (2 fps Qwen3.5 ViT only; does NOT touch Wan2.2 VAE / ref_latents)
        media_kind = vi.vision_media_meta[0:1].to(torch.int32)
        media_slot_id = vi.vision_media_meta[1:2].to(torch.int32)
        chunk_idx = vi.vision_media_meta[2:3].to(torch.int32)

        # Validate slot/generation/capacity.
        valid_step = (
            (req_slot >= 0)
            & (req_slot < self.slots)
            & (feat_slot >= 0)
            & (feat_slot < vs.feature_slots)
            & (num_patches > 0)
            & (num_patches <= cap)
            & (feat_offset >= 0)
            & (feat_offset + num_feats <= VISION_FEATURES_PER_REQUEST)
        )
        writes_vit = valid_step & (media_kind != 3)

        # Reset per-slot accumulators strictly on a new request generation (never mid-request when
        # VAE-only chunks pass feat_offset == 0 or ViT-only chunks follow VAE-only chunks).
        prev_gen = vs.generation.index_select(0, safe_req_slot)
        is_reset = valid_step & (prev_gen != req_gen)
        reset_mask_slot = (torch.arange(vs.feature_slots, device=device) == safe_feat_slot[0]) & is_reset[0]
        vs.ref_item_count.copy_(torch.where(reset_mask_slot, torch.zeros_like(vs.ref_item_count), vs.ref_item_count))
        vs.ref_token_cursor.copy_(torch.where(reset_mask_slot, torch.zeros_like(vs.ref_token_cursor), vs.ref_token_cursor))
        vs.has_first_frame.copy_(torch.where(reset_mask_slot, torch.zeros_like(vs.has_first_frame), vs.has_first_frame))
        vs.ref_items.copy_(torch.where(reset_mask_slot.view(-1, 1, 1), torch.zeros_like(vs.ref_items), vs.ref_items))

        req_slot_mask = (torch.arange(self.slots, device=device) == safe_req_slot[0]) & valid_step[0]
        vs.generation.copy_(torch.where(req_slot_mask, req_gen.expand(self.slots), vs.generation))
        vit_delta = torch.where(writes_vit, num_feats, torch.zeros_like(num_feats))
        new_count = torch.where(is_reset, vit_delta, vs.count.index_select(0, safe_req_slot) + vit_delta)
        vs.count.copy_(torch.where(req_slot_mask, new_count.expand(self.slots), vs.count))

        # ------------------------------------------------------------------
        # Branch 1: TP=4 BF16 Qwen3.5-27B Vision Transformer (all 4 ranks)
        # ------------------------------------------------------------------
        pixels = vi.vision_pixel_values[:cap]
        interp_idx = vi.vision_interpolation_indices[:cap]
        interp_w = vi.vision_interpolation_weights[:cap]
        pos_ids = vi.vision_position_ids[:cap]

        vit_out = self.vision_tp4(pixels, interp_idx, interp_w, pos_ids, num_patches)  # [cap//4, 5120] BF16
        # Scatter into the active `feature_slot` row of `vs.vit_features` (skipped for media_kind == 3).
        for fs in range(vs.feature_slots):
            en_fs = (writes_vit & (safe_feat_slot == fs)).to(torch.int32)
            scatter_tokens_2d(vit_out, vs.vit_features[fs], feat_offset, num_feats, en_fs)
        del vit_out

        # ------------------------------------------------------------------
        # Branch 2: Wan2.2 VAE Encoder on Rank 1 -> broadcast [cap, 48] BF16
        # ------------------------------------------------------------------
        p_valid = self.patch_arange < num_patches.to(torch.int64)
        grid_h = (torch.where(p_valid, pos_ids[:, 0], torch.full_like(pos_ids[:, 0], -1)).amax() + 1).clamp(1, self.canvas_side // 16).reshape(1)
        grid_w = (torch.where(p_valid, pos_ids[:, 1], torch.full_like(pos_ids[:, 1], -1)).amax() + 1).clamp(1, self.canvas_side // 16).reshape(1)

        is_ref_img = valid_step & (media_kind == 0)
        is_ref_vid = valid_step & ((media_kind == 1) | (media_kind == 3))
        is_first_frame = valid_step & (media_kind == 2)
        is_vid_first_chunk = is_ref_vid & (chunk_idx == 0)
        is_vid_cont_emit = is_ref_vid & (chunk_idx > 0) & ((chunk_idx % 2) == 0)
        is_vid_cont_stash = is_ref_vid & (chunk_idx > 0) & ((chunk_idx % 2) == 1)
        emits_ref_latent = is_ref_img | is_vid_first_chunk | (is_vid_cont_emit if self.supports_video_causal else torch.zeros_like(is_ref_img))

        latent_tokens = torch.zeros((cap, VIDEO_LATENT_CHANNELS), dtype=torch.bfloat16, device=device)

        if self.rank == 1 and self.vae_encoder is not None:
            pair_frames = unpatch_qwen_pair_to_canvas(
                pixels, pos_ids, num_patches, canvas_h=self.canvas_side, canvas_w=self.canvas_side
            )  # [1, 3, 2, H_c, W_c] BF16
            frame0 = pair_frames[:, :, 0:1]
            frame1 = pair_frames[:, :, 1:2]

            if not self.supports_video_causal:
                # vision_p4096 (1280x1280): high-res reference images & 720p first_frame (T=1 stateless).
                lat_5d = self.vae_encoder.encode_frame_stateless(frame0, grid_h, grid_w)
                latent_tokens.copy_(pack_canvas_latent_to_tokens(lat_5d, grid_h, grid_w, max_tokens=cap))
            else:
                # vision_p512 (512x512) & vision_p2048 (896x896): supports BOTH images (T=1) AND
                # exact 1+4k causal 3D Wan2.2 VAE reference videos (chunk 0 -> T=1; even chunks >=2 -> T=4)!
                # Slice shared 896x896 ring/cache views to `self.canvas_side` so vision_p512 runs at 512x512 (3x smaller!).
                assert vs.video_ring_frames is not None and vs.video_vae_cache is not None
                vid_side = vs.video_ring_frames.shape[-1]
                s = self.canvas_side
                ring_view = vs.video_ring_frames[:, :, :, :s, :s]
                cache_views = (
                    [
                        c[:, :, :, : (c.shape[3] * s) // vid_side, : (c.shape[4] * s) // vid_side]
                        for c in vs.video_vae_cache
                    ]
                    if s < vid_side
                    else vs.video_vae_cache
                )

                c0_flag = is_vid_first_chunk[0]
                c4_flag = is_vid_cont_emit[0]

                # Path B FIRST (T=4 causal encode using [ring[0], ring[1], ring[2], frame0] + existing cache),
                # then commit & free immediately so Path A and Path B NEVER hold two caches simultaneously!
                four_frames = torch.cat((ring_view, frame0), dim=2)  # [1, 3, 4, s, s]
                lat_t4_5d, cache_after_t4 = self.vae_encoder.encode_video_chunk(
                    four_frames, grid_h, grid_w, cache_views, is_first_frame=False
                )
                tok_t4 = pack_canvas_latent_to_tokens(lat_t4_5d, grid_h, grid_w, max_tokens=cap)
                for c_buf, c_t4 in zip(cache_views, cache_after_t4):
                    c_buf.copy_(torch.where(c4_flag, c_t4, c_buf))
                del cache_after_t4, four_frames, lat_t4_5d

                # Path A SECOND (T=1 stateless/chunk-0 encode with zero_cache=None -> 0 B temp cache!).
                lat_t1_5d, cache_after_t1 = self.vae_encoder.encode_video_chunk(
                    frame0, grid_h, grid_w, None, is_first_frame=True
                )
                tok_t1 = pack_canvas_latent_to_tokens(lat_t1_5d, grid_h, grid_w, max_tokens=cap)
                for c_buf, c_t1 in zip(cache_views, cache_after_t1):
                    c_buf.copy_(torch.where(c0_flag, c_t1, c_buf))
                del cache_after_t1, lat_t1_5d

                # Select T=4 output on even continuation chunks, T=1 output otherwise.
                use_t4 = is_vid_cont_emit[0]
                latent_tokens.copy_(torch.where(use_t4, tok_t4, tok_t1))

                # Update 3-frame video ring buffer branchlessly:
                # - chunk 0 or even chunk >= 2: ring[0] = frame1 (stash 1 frame)
                # - odd chunk >= 1: ring[1] = frame0, ring[2] = frame1 (now holds 3 frames for next even chunk!)
                stash_0 = (is_vid_first_chunk | is_vid_cont_emit)[0]
                stash_12 = is_vid_cont_stash[0]
                r0_new = torch.where(stash_0, frame1, ring_view[:, :, 0:1])
                r1_new = torch.where(stash_12, frame0, ring_view[:, :, 1:2])
                r2_new = torch.where(stash_12, frame1, ring_view[:, :, 2:3])
                ring_view[:, :, 0:1].copy_(r0_new)
                ring_view[:, :, 1:2].copy_(r1_new)
                ring_view[:, :, 2:3].copy_(r2_new)

        # Broadcast `[cap, 48]` BF16 latent (~192–384 KiB) from Rank 1 to all 4 ranks (~0.04 ms).
        latent_tokens = self._broadcast_from_rank1(latent_tokens)

        # Commit latent tokens & item metadata into `vision_state` identically on all 4 ranks.
        cur_cursor = vs.ref_token_cursor.index_select(0, safe_feat_slot)
        for fs in range(vs.feature_slots):
            is_fs = safe_feat_slot == fs
            # (a) Reference image or reference video latent frame -> append to `ref_latents[fs]`.
            en_ref = (emits_ref_latent & is_fs).to(torch.int32)
            scatter_tokens_2d(latent_tokens, vs.ref_latents[fs], cur_cursor, num_patches, en_ref)
            # (b) First frame (I2V) -> write to `first_frame_latent[fs, 0:num_patches]`.
            en_ff = (is_first_frame & is_fs).to(torch.int32)
            scatter_tokens_2d(latent_tokens, vs.first_frame_latent[fs], self.zero_i32, num_patches, en_ff)

        # Advance `ref_token_cursor` and update `ref_items` table & `has_first_frame`.
        slot_mask = torch.arange(vs.feature_slots, device=device) == safe_feat_slot[0]
        next_cursor = torch.where(emits_ref_latent, (cur_cursor + num_patches).clamp(max=MAX_REF_LATENT_TOKENS), cur_cursor)
        vs.ref_token_cursor.copy_(torch.where(slot_mask, next_cursor.expand(vs.feature_slots), vs.ref_token_cursor))

        # Update `first_frame_hw` and `has_first_frame`.
        ff_flag = (is_first_frame & valid_step)[0]
        vs.has_first_frame.copy_(torch.where(slot_mask & ff_flag, torch.ones_like(vs.has_first_frame), vs.has_first_frame))
        new_ff_hw = torch.stack((grid_h[0].to(torch.int32), grid_w[0].to(torch.int32))).view(1, 2).expand(vs.feature_slots, 2)
        vs.first_frame_hw.copy_(torch.where((slot_mask & ff_flag).view(-1, 1), new_ff_hw, vs.first_frame_hw))

        # Update `ref_items[fs, item_idx]` = [media_kind, slot_id, tok_offset, t_lat, h_lat, w_lat]:
        # - New item (ref_image OR video chunk 0): write at `idx = ref_item_count`, increment `ref_item_count`.
        # - Video continuation emit (even chunk >= 2): increment `t_lat` (col 3) of `idx = ref_item_count - 1`.
        cur_item_cnt = vs.ref_item_count.index_select(0, safe_feat_slot).to(torch.int64)
        is_new_item = is_ref_img | is_vid_first_chunk
        is_cont_inc = is_vid_cont_emit if self.supports_video_causal else torch.zeros_like(is_new_item)
        new_idx = cur_item_cnt.clamp(0, MAX_REF_ITEMS - 1)
        prev_idx = (cur_item_cnt - 1).clamp(0, MAX_REF_ITEMS - 1)

        stored_kind = torch.where(is_ref_vid, torch.ones_like(media_kind), media_kind)
        new_row = torch.stack(
            (
                stored_kind[0],
                media_slot_id[0],
                cur_cursor[0].to(torch.int32),
                torch.ones((), dtype=torch.int32, device=device),
                grid_h[0].to(torch.int32),
                grid_w[0].to(torch.int32),
            )
        ).view(1, 1, 6)

        row_is_new = slot_mask.view(-1, 1, 1) & (self.item_arange.view(1, -1, 1) == new_idx[0]) & is_new_item[0]
        vs.ref_items.copy_(torch.where(row_is_new, new_row.expand_as(vs.ref_items), vs.ref_items))

        # Increment `t_lat` (column 3) of the active video item on continuation emit.
        row_is_cont = slot_mask.view(-1, 1) & (self.item_arange.view(1, -1) == prev_idx[0]) & is_cont_inc[0]
        vs.ref_items[:, :, 3].copy_(torch.where(row_is_cont, vs.ref_items[:, :, 3] + 1, vs.ref_items[:, :, 3]))

        next_item_cnt = torch.where(is_new_item, (cur_item_cnt + 1).clamp(max=MAX_REF_ITEMS), cur_item_cnt).to(torch.int32)
        vs.ref_item_count.copy_(torch.where(slot_mask, next_item_cnt.expand(vs.feature_slots), vs.ref_item_count))

        # Emit Helios 17-field completion record.
        status_code = torch.where(
            valid_step,
            torch.full((1,), STATUS_RUNNING, dtype=torch.int64, device=device),
            torch.full((1,), STATUS_ERROR, dtype=torch.int64, device=device),
        )
        write_diffusion_completion(
            completion_records=self.completion_records,
            frame_index=self.frame_index,
            submission_sequence=self.submission_sequence,
            row_slot_ids=vi.vision_slot[:1],
            row_generations=vi.vision_generation[:1],
            live_rows=self.live_one,
            consumed_tokens=num_feats,
            generated_tokens=self.zero_i64,
            status_value=status_code,
            batch_capacity=1,
            row_indices=self.row_indices,
            slot_indices=self.slot_indices,
        )
