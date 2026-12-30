# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""TP=4 FP8 Qwen3.5-27B text encoder (layers 0..61) for MAGI-2 CUDA-graph capture.

Shards the 62 needed decoder layers and vocabulary embedding across 4 ranks and
quantizes linear weights per-row to FP8 E4M3FN directly on GPU while streaming
from safetensors, keeping host RAM usage under 2 GiB and VRAM around 6.6 GiB
per GPU while remaining 100% CUDA-graph-capturable with zero host syncs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from flashinfer.gdn_prefill import chunk_gated_delta_rule as _flashinfer_chunk_gdn
from ignition.preparation.persistent import persistent_empty
from ignition.preparation.rebuild_manifest import declare_module_buffers
from safetensors import safe_open
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5RMSNorm,
    Qwen3_5RMSNormGated,
    Qwen3_5TextRotaryEmbedding,
    apply_rotary_pos_emb,
)

FEATURE_LAYER = 61  # Output of decoder layer 61 (hidden_states[-3] of 64 layers)


def _to_persistent(tensor: torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    src = tensor.detach().to(dtype=dtype).contiguous()
    dst = persistent_empty(src.shape, dtype, device)
    dst.copy_(src)
    return dst


def _quantize_fp8_per_row(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D weight [out, in] to per-row FP8 E4M3FN + FP32 scale [out, 1]."""
    w_f32 = w.float()
    amax = w_f32.abs().amax(dim=-1, keepdim=True).clamp_min_(1e-12)
    scale = amax / 448.0
    q = (w_f32 / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.contiguous(), scale.to(torch.float32).contiguous()


class FP8Linear(nn.Module):
    """Per-row FP8 E4M3FN linear layer with on-the-fly BF16 dequantization."""

    def __init__(self, out_features: int, in_features: int) -> None:
        super().__init__()
        self.out_features = out_features
        self.in_features = in_features
        self.register_buffer("weight_fp8", torch.empty((out_features, in_features), dtype=torch.float8_e4m3fn))
        self.register_buffer("weight_scale", torch.empty((out_features, 1), dtype=torch.float32))

    def load_from_tensor(self, w: torch.Tensor) -> None:
        q, s = _quantize_fp8_per_row(w)
        dst_q = persistent_empty(q.shape, torch.float8_e4m3fn, w.device)
        dst_q.copy_(q)
        dst_s = persistent_empty(s.shape, torch.float32, w.device)
        dst_s.copy_(s)
        self._buffers["weight_fp8"] = dst_q
        self._buffers["weight_scale"] = dst_s

    def numeric_tensors(self) -> tuple[torch.Tensor, ...]:
        return (self.weight_fp8,)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight_fp8.to(x.dtype) * self.weight_scale.to(x.dtype)
        return F.linear(x, w)


declare_module_buffers(
    f"{FP8Linear.__module__}.{FP8Linear.__qualname__}",
    ("weight_fp8", "weight_scale"),
)


class _TP4Attention(nn.Module):
    """TP=4 Qwen3.5 full-attention block with gated query output and QK-RMSNorm."""

    def __init__(self, text_cfg, rank: int, world_size: int) -> None:
        super().__init__()
        self.head_dim = int(text_cfg.head_dim)
        self.local_q_heads = int(text_cfg.num_attention_heads) // world_size
        self.local_kv_heads = int(text_cfg.num_key_value_heads) // world_size
        self.num_kv_groups = self.local_q_heads // self.local_kv_heads
        self.scaling = self.head_dim**-0.5
        hidden = int(text_cfg.hidden_size)
        self.q_proj = FP8Linear(self.local_q_heads * self.head_dim * 2, hidden)
        self.k_proj = FP8Linear(self.local_kv_heads * self.head_dim, hidden)
        self.v_proj = FP8Linear(self.local_kv_heads * self.head_dim, hidden)
        self.o_proj = FP8Linear(hidden, self.local_q_heads * self.head_dim)
        self.q_norm = Qwen3_5RMSNorm(self.head_dim, eps=text_cfg.rms_norm_eps)
        self.k_norm = Qwen3_5RMSNorm(self.head_dim, eps=text_cfg.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        causal_mask: torch.Tensor,
        all_reduce_fn: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        q_and_gate = self.q_proj(hidden_states).view(bsz, seq_len, self.local_q_heads, self.head_dim * 2)
        q, gate = torch.chunk(q_and_gate, 2, dim=-1)
        gate = gate.reshape(bsz, seq_len, self.local_q_heads * self.head_dim)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden_states).view(bsz, seq_len, self.local_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, seq_len, self.local_kv_heads, self.head_dim).transpose(1, 2)
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        if self.num_kv_groups > 1:
            k = k.repeat_interleave(self.num_kv_groups, dim=1)
            v = v.repeat_interleave(self.num_kv_groups, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=causal_mask, scale=self.scaling)
        out = out.transpose(1, 2).reshape(bsz, seq_len, -1).contiguous()
        out = out * torch.sigmoid(gate)
        return all_reduce_fn(self.o_proj(out))


class _TP4GatedDeltaNet(nn.Module):
    """TP=4 Qwen3.5 linear-attention Gated DeltaNet block (CUDA-graph-safe)."""

    def __init__(self, text_cfg, rank: int, world_size: int) -> None:
        super().__init__()
        hidden = int(text_cfg.hidden_size)
        self.local_k_heads = int(text_cfg.linear_num_key_heads) // world_size
        self.local_v_heads = int(text_cfg.linear_num_value_heads) // world_size
        self.head_k_dim = int(text_cfg.linear_key_head_dim)
        self.head_v_dim = int(text_cfg.linear_value_head_dim)
        self.local_key_dim = self.local_k_heads * self.head_k_dim
        self.local_value_dim = self.local_v_heads * self.head_v_dim
        self.conv_kernel_size = int(text_cfg.linear_conv_kernel_dim)
        self.conv_dim = self.local_key_dim * 2 + self.local_value_dim

        self.in_proj_qkv = FP8Linear(self.conv_dim, hidden)
        self.in_proj_z = FP8Linear(self.local_value_dim, hidden)
        self.in_proj_b = FP8Linear(self.local_v_heads, hidden)
        self.in_proj_a = FP8Linear(self.local_v_heads, hidden)
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=self.conv_kernel_size - 1,
        )
        self.dt_bias = nn.Parameter(torch.ones(self.local_v_heads, dtype=torch.bfloat16))
        self.A_log = nn.Parameter(torch.zeros(self.local_v_heads, dtype=torch.float32))
        self.norm = Qwen3_5RMSNormGated(self.head_v_dim, eps=text_cfg.rms_norm_eps)
        self.out_proj = FP8Linear(hidden, self.local_value_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        token_mask: torch.Tensor,
        cu_seqlens: torch.Tensor,
        all_reduce_fn: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        x = hidden_states * token_mask
        mixed_qkv = self.in_proj_qkv(x).transpose(1, 2)
        mixed_qkv = F.silu(self.conv1d(mixed_qkv)[:, :, :seq_len]).transpose(1, 2)
        z = self.in_proj_z(x).reshape(bsz, seq_len, self.local_v_heads, self.head_v_dim)
        b = self.in_proj_b(x)
        a = self.in_proj_a(x)

        query, key, value = torch.split(
            mixed_qkv, [self.local_key_dim, self.local_key_dim, self.local_value_dim], dim=-1
        )
        query = query.reshape(bsz, seq_len, self.local_k_heads, self.head_k_dim)
        key = key.reshape(bsz, seq_len, self.local_k_heads, self.head_k_dim)
        value = value.reshape(bsz, seq_len, self.local_v_heads, self.head_v_dim)

        beta = b.sigmoid().float()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias.float())
        core_out = _flashinfer_chunk_gdn(
            query[0].contiguous(),
            key[0].contiguous(),
            value[0].contiguous(),
            g=g[0].contiguous(),
            beta=beta[0].contiguous(),
            cu_seqlens=cu_seqlens,
            cu_seqlens_cpu=[0, int(seq_len)],
            use_qk_l2norm_in_kernel=True,
            output_final_state=False,
            gate_domain="log",
            backend="auto",
        ).unsqueeze(0)
        core_out = self.norm(
            core_out.reshape(-1, self.head_v_dim),
            z.reshape(-1, self.head_v_dim),
        ).reshape(bsz, seq_len, self.local_value_dim)
        return all_reduce_fn(self.out_proj(core_out))


class _TP4MLP(nn.Module):
    def __init__(self, text_cfg, world_size: int) -> None:
        super().__init__()
        hidden = int(text_cfg.hidden_size)
        local_inter = int(text_cfg.intermediate_size) // world_size
        self.gate_proj = FP8Linear(local_inter, hidden)
        self.up_proj = FP8Linear(local_inter, hidden)
        self.down_proj = FP8Linear(hidden, local_inter)

    def forward(
        self,
        x: torch.Tensor,
        all_reduce_fn: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        return all_reduce_fn(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


class _TP4DecoderLayer(nn.Module):
    def __init__(self, text_cfg, layer_idx: int, rank: int, world_size: int) -> None:
        super().__init__()
        self.layer_type = text_cfg.layer_types[layer_idx]
        self.input_layernorm = Qwen3_5RMSNorm(text_cfg.hidden_size, eps=text_cfg.rms_norm_eps)
        self.post_attention_layernorm = Qwen3_5RMSNorm(text_cfg.hidden_size, eps=text_cfg.rms_norm_eps)
        if self.layer_type == "full_attention":
            self.self_attn = _TP4Attention(text_cfg, rank, world_size)
            self.linear_attn = None
        else:
            self.linear_attn = _TP4GatedDeltaNet(text_cfg, rank, world_size)
            self.self_attn = None
        self.mlp = _TP4MLP(text_cfg, world_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        causal_mask: torch.Tensor,
        token_mask: torch.Tensor,
        cu_seqlens: torch.Tensor,
        all_reduce_fn: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        residual = hidden_states
        normed = self.input_layernorm(hidden_states)
        if self.self_attn is not None:
            attn_out = self.self_attn(normed, position_embeddings, causal_mask, all_reduce_fn)
        else:
            attn_out = self.linear_attn(normed, token_mask, cu_seqlens, all_reduce_fn)
        hidden_states = residual + attn_out
        residual = hidden_states
        hidden_states = residual + self.mlp(self.post_attention_layernorm(hidden_states), all_reduce_fn)
        return hidden_states


class Magi2Qwen35TP4Encoder(nn.Module):
    """TP=4 FP8 Qwen3.5-27B multimodal text+vision encoder stopping at layer 61.

    Supports both pure T2V prompts (1D positions, fixed `drop_idx`) and multimodal
    reference prompts (arbitrary reference images/videos spliced via `vision_token_indices`,
    3D mRoPE via `prefill_positions`, and dynamic suffix extraction after `User Prompt:\n`).
    """

    def __init__(
        self,
        text_cfg,
        *,
        rank: int,
        world_size: int,
        drop_idx: int,
        all_reduce_fn: Callable[[torch.Tensor], torch.Tensor],
        marker_ids: tuple[int, ...] = (),
        max_prompt_out: int = 512,
    ) -> None:
        super().__init__()
        self.rank = rank
        self.world_size = world_size
        self.drop_idx = int(drop_idx)
        self.max_prompt_out = int(max_prompt_out)
        self.all_reduce_fn = all_reduce_fn
        self.hidden_size = int(text_cfg.hidden_size)
        self.vocab_size = int(text_cfg.vocab_size)
        self.local_vocab = self.vocab_size // world_size
        self.vocab_start = rank * self.local_vocab
        self.vocab_end = self.vocab_start + self.local_vocab
        self.marker_len = len(marker_ids)

        self.embed_tokens = nn.Embedding(self.local_vocab, self.hidden_size)
        self.rotary_emb = Qwen3_5TextRotaryEmbedding(text_cfg)
        self.layers = nn.ModuleList(
            [_TP4DecoderLayer(text_cfg, i, rank, world_size) for i in range(FEATURE_LAYER + 1)]
        )
        self.register_buffer(
            "marker_ids_buf",
            torch.tensor(marker_ids if marker_ids else (0,), dtype=torch.int64),
            persistent=False,
        )

    @classmethod
    def from_checkpoint(
        cls,
        model_dir: str | Path,
        *,
        rank: int,
        world_size: int,
        drop_idx: int,
        device: torch.device,
        all_reduce_fn: Callable[[torch.Tensor], torch.Tensor],
        marker_ids: tuple[int, ...] = (),
        max_prompt_out: int = 512,
    ) -> Magi2Qwen35TP4Encoder:
        """Stream Qwen3.5-27B shard-by-shard onto `device`, sharding TP=4 and quantizing to FP8."""
        root = Path(model_dir)
        cfg = AutoConfig.from_pretrained(root, local_files_only=True)
        text_cfg = cfg.text_config
        with torch.device("meta"):
            encoder = cls(
                text_cfg,
                rank=rank,
                world_size=world_size,
                drop_idx=drop_idx,
                all_reduce_fn=all_reduce_fn,
                marker_ids=marker_ids,
                max_prompt_out=max_prompt_out,
            )
        encoder.rotary_emb = Qwen3_5TextRotaryEmbedding(text_cfg)
        for name, buf in list(encoder.rotary_emb._buffers.items()):
            if buf is not None:
                encoder.rotary_emb._buffers[name] = _to_persistent(buf, device, buf.dtype)
        encoder._buffers["marker_ids_buf"] = _to_persistent(
            torch.tensor(marker_ids if marker_ids else (0,), dtype=torch.int64),
            device,
            torch.int64,
        )

        index = json.loads((root / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        handles: dict[str, object] = {}

        def get_tensor(key: str) -> torch.Tensor:
            fname = index[key]
            f = handles.get(fname)
            if f is None:
                f = safe_open(root / fname, framework="pt", device="cpu")
                handles[fname] = f
            return f.get_tensor(key)

        try:
            with torch.no_grad():
                # Vocab-parallel embedding shard
                emb_key = "model.language_model.embed_tokens.weight"
                f_emb = safe_open(root / index[emb_key], framework="pt", device="cpu")
                emb_slice = f_emb.get_slice(emb_key)[encoder.vocab_start : encoder.vocab_end]
                encoder.embed_tokens._parameters["weight"] = nn.Parameter(
                    _to_persistent(emb_slice, device, torch.bfloat16), requires_grad=False
                )

                r, ws = rank, world_size
                for i, layer in enumerate(encoder.layers):
                    p = f"model.language_model.layers.{i}."
                    layer.input_layernorm._parameters["weight"] = nn.Parameter(
                        _to_persistent(get_tensor(p + "input_layernorm.weight"), device, torch.bfloat16),
                        requires_grad=False,
                    )
                    layer.post_attention_layernorm._parameters["weight"] = nn.Parameter(
                        _to_persistent(get_tensor(p + "post_attention_layernorm.weight"), device, torch.bfloat16),
                        requires_grad=False,
                    )

                    if layer.self_attn is not None:
                        sa = layer.self_attn
                        q_full = get_tensor(p + "self_attn.q_proj.weight")
                        q_chunk = q_full.shape[0] // ws
                        sa.q_proj.load_from_tensor(q_full[r * q_chunk : (r + 1) * q_chunk].to(device))
                        del q_full
                        k_full = get_tensor(p + "self_attn.k_proj.weight")
                        k_chunk = k_full.shape[0] // ws
                        sa.k_proj.load_from_tensor(k_full[r * k_chunk : (r + 1) * k_chunk].to(device))
                        del k_full
                        v_full = get_tensor(p + "self_attn.v_proj.weight")
                        v_chunk = v_full.shape[0] // ws
                        sa.v_proj.load_from_tensor(v_full[r * v_chunk : (r + 1) * v_chunk].to(device))
                        del v_full
                        o_full = get_tensor(p + "self_attn.o_proj.weight")
                        o_chunk = o_full.shape[1] // ws
                        sa.o_proj.load_from_tensor(o_full[:, r * o_chunk : (r + 1) * o_chunk].to(device))
                        del o_full
                        sa.q_norm._parameters["weight"] = nn.Parameter(
                            _to_persistent(get_tensor(p + "self_attn.q_norm.weight"), device, torch.bfloat16),
                            requires_grad=False,
                        )
                        sa.k_norm._parameters["weight"] = nn.Parameter(
                            _to_persistent(get_tensor(p + "self_attn.k_norm.weight"), device, torch.bfloat16),
                            requires_grad=False,
                        )
                    else:
                        la = layer.linear_attn
                        kd = la.local_key_dim
                        vd = la.local_value_dim
                        full_kd = kd * ws
                        qkv_full = get_tensor(p + "linear_attn.in_proj_qkv.weight")
                        qkv_local = torch.cat(
                            (
                                qkv_full[r * kd : (r + 1) * kd],
                                qkv_full[full_kd + r * kd : full_kd + (r + 1) * kd],
                                qkv_full[2 * full_kd + r * vd : 2 * full_kd + (r + 1) * vd],
                            ),
                            dim=0,
                        )
                        la.in_proj_qkv.load_from_tensor(qkv_local.to(device))
                        del qkv_full, qkv_local

                        conv_full = get_tensor(p + "linear_attn.conv1d.weight")
                        conv_local = torch.cat(
                            (
                                conv_full[r * kd : (r + 1) * kd],
                                conv_full[full_kd + r * kd : full_kd + (r + 1) * kd],
                                conv_full[2 * full_kd + r * vd : 2 * full_kd + (r + 1) * vd],
                            ),
                            dim=0,
                        )
                        la.conv1d._parameters["weight"] = nn.Parameter(
                            _to_persistent(conv_local, device, torch.bfloat16), requires_grad=False
                        )
                        del conv_full, conv_local

                        z_full = get_tensor(p + "linear_attn.in_proj_z.weight")
                        la.in_proj_z.load_from_tensor(z_full[r * vd : (r + 1) * vd].to(device))
                        del z_full
                        b_full = get_tensor(p + "linear_attn.in_proj_b.weight")
                        vh = la.local_v_heads
                        la.in_proj_b.load_from_tensor(b_full[r * vh : (r + 1) * vh].to(device))
                        del b_full
                        a_full = get_tensor(p + "linear_attn.in_proj_a.weight")
                        la.in_proj_a.load_from_tensor(a_full[r * vh : (r + 1) * vh].to(device))
                        del a_full
                        la._parameters["dt_bias"] = nn.Parameter(
                            _to_persistent(get_tensor(p + "linear_attn.dt_bias")[r * vh : (r + 1) * vh], device, torch.bfloat16),
                            requires_grad=False,
                        )
                        la._parameters["A_log"] = nn.Parameter(
                            _to_persistent(get_tensor(p + "linear_attn.A_log")[r * vh : (r + 1) * vh], device, torch.float32),
                            requires_grad=False,
                        )
                        la.norm._parameters["weight"] = nn.Parameter(
                            _to_persistent(get_tensor(p + "linear_attn.norm.weight"), device, torch.bfloat16),
                            requires_grad=False,
                        )
                        out_full = get_tensor(p + "linear_attn.out_proj.weight")
                        la.out_proj.load_from_tensor(out_full[:, r * vd : (r + 1) * vd].to(device))
                        del out_full

                    # MLP
                    mlp = layer.mlp
                    inter = mlp.gate_proj.out_features
                    g_full = get_tensor(p + "mlp.gate_proj.weight")
                    mlp.gate_proj.load_from_tensor(g_full[r * inter : (r + 1) * inter].to(device))
                    del g_full
                    u_full = get_tensor(p + "mlp.up_proj.weight")
                    mlp.up_proj.load_from_tensor(u_full[r * inter : (r + 1) * inter].to(device))
                    del u_full
                    d_full = get_tensor(p + "mlp.down_proj.weight")
                    mlp.down_proj.load_from_tensor(d_full[:, r * inter : (r + 1) * inter].to(device))
                    del d_full
        finally:
            handles.clear()
        return encoder.eval().requires_grad_(False)

    def forward(
        self,
        input_ids: torch.Tensor,
        text_length: torch.Tensor,
        *,
        prefill_positions: torch.Tensor | None = None,
        vision_token_indices: torch.Tensor | None = None,
        vision_features: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        return_length: bool = False,
    ):
        """Encode `[1, T]` token IDs (+ optional ViT features) -> `[1, out_len, 5120]` BF16 suffix features."""
        bsz, seq_len = input_ids.shape
        device = input_ids.device

        # Vocab-parallel embedding lookup + all-reduce
        in_range = (input_ids >= self.vocab_start) & (input_ids < self.vocab_end)
        local_ids = (input_ids - self.vocab_start).clamp(0, self.local_vocab - 1)
        hidden = self.embed_tokens(local_ids)
        hidden = torch.where(in_range.unsqueeze(-1), hidden, torch.zeros_like(hidden))
        hidden = self.all_reduce_fn(hidden)

        # Splice Qwen3.5 ViT features at `<|image_pad|>` / `<|video_pad|>` positions (`vision_token_indices >= 0`).
        has_vis = torch.zeros((), dtype=torch.bool, device=device)
        if vision_token_indices is not None and vision_features is not None:
            vidx = vision_token_indices.reshape(seq_len).to(torch.long)
            v_mask = vidx >= 0
            has_vis = v_mask.any()
            safe_vidx = vidx.clamp(0, vision_features.shape[0] - 1)
            gathered_vis = vision_features.index_select(0, safe_vidx).to(dtype=hidden.dtype).unsqueeze(0)
            hidden = torch.where(v_mask.view(1, seq_len, 1), gathered_vis, hidden)

        pos = torch.arange(seq_len, device=device, dtype=torch.long)
        default_mrope = pos.view(1, 1, seq_len).expand(3, bsz, seq_len)
        if prefill_positions is not None:
            cand_mrope = prefill_positions.reshape(seq_len, 3).to(torch.long).transpose(0, 1).unsqueeze(1).contiguous()
            mrope_pos = torch.where(has_vis, cand_mrope, default_mrope)
        else:
            mrope_pos = default_mrope
        position_embeddings = self.rotary_emb(hidden, mrope_pos)

        # Graph-safe causal + valid-token attention mask
        valid_len = text_length.reshape(1).to(torch.long)
        valid_tok = pos < valid_len  # [T]
        token_mask = valid_tok.view(1, seq_len, 1).to(hidden.dtype)
        tril = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device))
        key_ok = valid_tok.unsqueeze(0) | (pos.unsqueeze(0) == 0)
        mask_bool = tril & key_ok
        causal_mask = torch.where(
            mask_bool,
            torch.zeros((), dtype=hidden.dtype, device=device),
            torch.full((), torch.finfo(hidden.dtype).min, dtype=hidden.dtype, device=device),
        ).view(1, 1, seq_len, seq_len)

        if cu_seqlens is None:
            cu_seqlens = torch.stack(
                (
                    torch.zeros((), dtype=torch.int64, device=device),
                    torch.full((), seq_len, dtype=torch.int64, device=device),
                )
            )

        for layer in self.layers:
            hidden = layer(hidden, position_embeddings, causal_mask, token_mask, cu_seqlens, self.all_reduce_fn)

        # Dynamically locate the end of `User Prompt:` + newline delimiter (robust even if prompt starts with `\n`).
        if self.marker_len > 0 and seq_len >= self.marker_len:
            k = self.marker_len
            ids_1d = input_ids[0]
            starts = torch.arange(seq_len - k + 1, device=device, dtype=torch.long)
            match = (starts + k) <= valid_len[0]
            for j in range(k):
                match = match & (ids_1d[j : seq_len - k + 1 + j] == self.marker_ids_buf[j])
            found_any = match.any()
            matched_end = torch.where(match, starts + k, torch.zeros_like(starts)).amax()
            fallback_start = torch.full((), self.drop_idx, dtype=torch.long, device=device)
            prompt_start = torch.where(found_any, (matched_end + 1).clamp(max=seq_len - 1), fallback_start)
        else:
            prompt_start = torch.full((), self.drop_idx, dtype=torch.long, device=device)

        out_len = self.max_prompt_out if return_length else max(1, seq_len - self.drop_idx)
        out_arange = torch.arange(out_len, device=device, dtype=torch.long)
        gather_idx = (prompt_start + out_arange).clamp(0, seq_len - 1)
        prompt_hidden = hidden.index_select(1, gather_idx)
        effective_len = (valid_len[0] - prompt_start).clamp(1, out_len)
        prompt_valid = (out_arange < effective_len).view(1, out_len, 1)
        out = torch.where(prompt_valid, prompt_hidden, torch.zeros_like(prompt_hidden)).contiguous()
        if return_length:
            return out, effective_len.reshape(1, 1).to(torch.int32)
        return out


def compute_magi2_drop_idx(tokenizer_dir: str | Path) -> int:
    """Compute exact token count of `<|im_start|>user\n` + MAGI2_RULES_PREFIX."""
    from transformers import AutoTokenizer
    from .recipe import MAGI2_RULES_PREFIX

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    prefix = "<|im_start|>user\n" + MAGI2_RULES_PREFIX
    return len(tokenizer.encode(prefix, add_special_tokens=False))


def compute_magi2_marker_ids(tokenizer_dir: str | Path) -> tuple[int, ...]:
    """Compute exact token IDs for MAGI-2's `User Prompt:` suffix label (newline delimiter skipped dynamically)."""
    from transformers import AutoTokenizer
    from .recipe import MAGI2_USER_PROMPT_MARKER

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    label = MAGI2_USER_PROMPT_MARKER.rstrip("\n")
    return tuple(int(t) for t in tokenizer.encode(label, add_special_tokens=False))
