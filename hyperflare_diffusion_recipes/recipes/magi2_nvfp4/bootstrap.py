# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""4-GPU preparation bootstrap for MAGI-2 NVFP4 audio-video diffusion cores.

Prepares 4-rank captured `DIFFUSION_ENCODE`, `DIFFUSION_DENOISE`, and
`DIFFUSION_DECODE` CUDA graphs over:
- TP=4 per-row FP8 Qwen3.5-27B text encoder (layers 0..61, ~6.25 GiB/GPU)
- 4-GPU Ulysses + expert-parallel NVFP4 MAGI-2 482B DiT (~71.3 GiB/GPU)
- Rank-0-only Turbo-VAED video decoder + EAR-VAE audio decoder (~0.7 GiB on rank 0)

Emits Helios-native `VIDEO_NV12_U8` (BT.709 NV12 at 25 fps for Rank-0 NVENC H.264)
co-emitted with `AUDIO_PCM_F32` (44.1 kHz stereo PCM muxed by Helios into MP4).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import contextlib
import ctypes
from dataclasses import dataclass, field
import gc
import hashlib
from pathlib import Path
from typing import Any, Optional

from ignition.components.capacity import image_capacity, request_capacity
from ignition.components.completion import COMPLETION_FRAMES
from ignition.preparation import contract as contract_lib
from ignition.preparation import runtime_core_pb2 as pb
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.diffusion import diffusion_server_config
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature, OutputReadback
from ignition.preparation.frontend import (
    ImageProcessorSpec,
    PromptEncoder,
    VideoFraming,
    VideoInputSpec,
    frontend_assets,
    image_settings,
    prepare_frontend,
    verified_text_asset,
    video_settings,
)
from ignition.preparation.model import PreparedModel
from ignition.preparation.module_images import ModuleImages
from ignition.preparation.rebuild_manifest import WeightDeclaration, declare_weights
from ignition.preparation.runtime_core import (
    CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY,
    RecordedExportGraph,
    capture_graph,
    instantiate_graph,
    record_export_graph,
)
import json
import torch
import torch.distributed as dist
import torch.nn as nn

from hyperflare_diffusion_recipes.components.philox import PhiloxGaussianNoise
from hyperflare_diffusion_recipes.components.preparation import (
    COMPLETION_RECORD_FIELDS,
    STATUS_FINISHED,
    STATUS_RUNNING,
    DiffusionSession,
    register_module_numeric_buffers,
    register_numeric_buffers,
    write_diffusion_completion,
)
from hyperflare_diffusion_recipes.components.state_layout import (
    DiffusionStateArena,
    DiffusionStateLayout,
)

from .model import (
    HIDDEN_SIZE,
    Magi2CommTP4,
    Magi2TransformerTP4,
    Magi2UniversalVideoAudioDenoiser,
    Magi2VideoAudioDecoder,
    Magi2VideoAudioDenoiser,
)
from .recipe import (
    AUDIO_LATENT_CHANNELS,
    AUDIO_SAMPLE_RATE,
    ENCODE_TEXT_BUCKETS,
    MAGI2_CHAT_TEMPLATE,
    MAX_FIRST_FRAME_TOKENS,
    MAX_INPUT_TEXT_TOKENS,
    MAX_REF_ITEMS,
    MAX_REF_LATENT_TOKENS,
    MAX_UNIPC_STEPS,
    QWEN_IMAGE_TOKEN_ID,
    QWEN_VIDEO_TOKEN_ID,
    RECIPE,
    REF_TIER_BASE,
    REF_VIDEO_FPS,
    REF_VIDEO_MAX_FRAMES,
    REF_VIDEO_MAX_PIXELS,
    REF_VIDEO_MIN_FRAMES,
    REF_VIDEO_MIN_PIXELS,
    TEXT_EMBED_DIM,
    TIER0_MAX_TEXT_TOKENS,
    UNIVERSAL_AUDIO_MAX,
    UNIVERSAL_TIER0P5_MAX_TEXT,
    UNIVERSAL_TIER0P5_PROFILE_12P5FPS,
    UNIVERSAL_TIER0P5_PROFILE_25FPS,
    UNIVERSAL_TIER0P5_TOTAL_ROWS,
    UNIVERSAL_TIER1_PROFILE_12P5FPS,
    UNIVERSAL_TIER1_PROFILE_25FPS,
    UNIVERSAL_TIER1_TOTAL_ROWS,
    UNIVERSAL_TIER2_PROFILE_12P5FPS,
    UNIVERSAL_TIER2_PROFILE_25FPS,
    UNIVERSAL_TIER2_TOTAL_ROWS,
    VIDEO_LATENT_CHANNELS,
    VISION_FEATURES_PER_REQUEST,
    VISION_MAX_IMAGES,
    VISION_MAX_PIXELS,
    VISION_MIN_PIXELS,
    VISION_PATCH_CAPACITIES,
    VISION_PATCHES_PER_FEATURE,
    Magi2NVFP4Parameters,
    magi2_bucket_key,
    magi2_fps_label,
    magi2_video_geometry,
)
from .text_encoder_tp4 import (
    Magi2Qwen35TP4Encoder,
    compute_magi2_drop_idx,
    compute_magi2_marker_ids,
)
from .vaes import Magi2AudioDecoder, Magi2TurboVAED, Magi2Wan22VAEEncoder
from .vision_tp4 import (
    Magi2Qwen35VisionTP4,
    Magi2VisionInputs,
    Magi2VisionState,
    PreparedMagi2VisionForward,
)

_ENCODE_INPUTS: tuple[str, ...] = (
    "request_state_rows",
    "row_slot_ids",
    "row_generations",
    "live_rows",
    "sampling_seed",
    "image_width",
    "image_height",
    "video_frames",
    "diffusion_step_count",
    "token_ids",
    "query_lengths",
    "prefill_positions",
    "vision_token_indices",
    "vision_feature_slot",
)
_MAGI2_CORE_PARAMETERS: tuple[dict[str, Any], ...] = (
    contract_lib.core_parameter("sparse_tau", 0.0, minimum=0.0, maximum=10.0),
    contract_lib.core_parameter("sparse_tau_min", 0.0, minimum=0.0, maximum=10.0),
    contract_lib.core_parameter("sparse_start_percent", 1.0, minimum=0.0, maximum=1.0),
)
_DENOISE_INPUTS: tuple[str, ...] = (
    "request_state_rows",
    "row_slot_ids",
    "row_generations",
    "live_rows",
    "sampling_seed",
    "image_width",
    "image_height",
    "video_frames",
    "diffusion_step_count",
    "diffusion_step_index",
    "sparse_tau",
    "sparse_tau_min",
    "sparse_start_percent",
)
_DECODE_INPUTS: tuple[str, ...] = (
    "request_state_rows",
    "row_slot_ids",
    "row_generations",
    "live_rows",
    "sampling_seed",
    "image_width",
    "image_height",
    "video_frames",
    "diffusion_step_count",
)


def _extract_magi2_qwen_image_payload(image: Mapping[str, Any], model: Mapping[str, Any]) -> dict[str, Any]:
    del image
    return {
        "min_pixels": VISION_MIN_PIXELS,
        "max_pixels": VISION_MAX_PIXELS,
        "position_side": 48,
        "image_token_id": int(model.get("image_token_id", QWEN_IMAGE_TOKEN_ID)),
        "video_token_id": int(model.get("video_token_id", QWEN_VIDEO_TOKEN_ID)),
    }


MAGI2_QWEN_IMAGE_SPEC = ImageProcessorSpec(
    profile="qwen",
    label="MAGI-2 Qwen3.5",
    image_processor_fields={
        "image_processor_type": "Qwen2VLImageProcessorFast",
        "patch_size": 16,
        "temporal_patch_size": 2,
        "merge_size": 2,
    },
    model_fields={"model_type": "qwen3_5"},
    vision_fields={
        "patch_size": 16,
        "temporal_patch_size": 2,
        "spatial_merge_size": 2,
        "in_channels": 3,
    },
    extract=_extract_magi2_qwen_image_payload,
)


def _prepare_magi2_frontend_and_assets(
    text_encoder_dir: Path,
    *,
    prompt_encoder: PromptEncoder | str,
) -> tuple[dict[str, Any], dict[str, dict[str, str]]]:
    encoder = (
        prompt_encoder if isinstance(prompt_encoder, PromptEncoder) else PromptEncoder[prompt_encoder]
    )
    frontend = prepare_frontend(
        text_encoder_dir,
        eos_token_ids=(),
        prompt_encoder=encoder,
        encode_only=True,
    )
    proc_cfg = json.loads((text_encoder_dir / "preprocessor_config.json").read_text(encoding="utf-8"))
    model_cfg = json.loads((text_encoder_dir / "config.json").read_text(encoding="utf-8"))
    frontend["image"] = image_settings(proc_cfg, model_cfg, MAGI2_QWEN_IMAGE_SPEC)
    frontend["video"] = video_settings(
        VideoInputSpec(
            temporal_patch_size=2,
            chunk_frames=2,
            fps=REF_VIDEO_FPS,
            min_frames=REF_VIDEO_MIN_FRAMES,
            max_frames=REF_VIDEO_MAX_FRAMES,
            min_pixels=REF_VIDEO_MIN_PIXELS,
            max_pixels=REF_VIDEO_MAX_PIXELS,
            framing=VideoFraming.CONTIGUOUS_VIDEO_FRAMING,
        )
    )
    assets = frontend_assets(
        text_encoder_dir,
        prompt_encoder=encoder,
        chat_template=verified_text_asset(MAGI2_CHAT_TEMPLATE),
    )
    return frontend, assets


def _magi2_frontend_contract(*, image_token_id: int, video_token_id: int) -> dict[str, Any]:
    return dict(
        tools=None,
        reasoning=None,
        image_preparation=pb.QWEN_IMAGE_PREPARATION,
        image_layout=pb.QWEN_IMAGE_LAYOUT,
        position_dimensions=3,
        rejected_tokens=[],
        assistant_marker="",
        message_end_markers=[],
        prefix_boundary=None,
        image_tokens=dict(
            feature_token=int(image_token_id),
            video_feature_token=int(video_token_id),
            span=None,
        ),
    )


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    """Preparation settings for 4-GPU MAGI-2 NVFP4 graph capture."""

    parameters: Magi2NVFP4Parameters = field(default_factory=lambda: RECIPE.parameters)
    devices: tuple[int, ...] = (0, 1, 2, 3)
    dtype: torch.dtype = torch.bfloat16

    def __post_init__(self) -> None:
        if not isinstance(self.parameters, Magi2NVFP4Parameters):
            raise TypeError("MAGI-2 NVFP4 PreparationConfig requires Magi2NVFP4Parameters")
        if len(self.devices) != 4:
            raise ValueError(f"MAGI-2 NVFP4 requires 4 devices, got {self.devices!r}")


@dataclass(frozen=True)
class _VideoVariantSpec:
    """One prepared MAGI-2 audio-video output variant."""

    width: int
    height: int
    seconds: int
    fps: float
    rate_hz: int
    saved_frames: int  # NV12 output frames emitted to NVENC (doubled for 12.5 fps -> 25 fps)
    audio_samples: int
    patch_tokens: int  # Denoise bucket token capacity (v_max + audio_latents)
    audio_offset: int  # Bucket v_max where audio latents begin inside packed latents

    @property
    def label(self) -> str:
        return f"{self.width}x{self.height}_{self.seconds}s_{magi2_fps_label(self.fps)}"

    @property
    def video_buffer_name(self) -> str:
        return f"video_nv12_{self.label}"

    @property
    def audio_buffer_name(self) -> str:
        return f"audio_pcm_{self.label}"


@dataclass(frozen=True)
class _Magi2ExecutionBuffers:
    """Contiguous CUDA execution buffers for MAGI-2 video+audio+vision diffusion graphs."""

    frame_index: torch.Tensor
    submission_sequence: torch.Tensor
    completion_records: torch.Tensor
    request_state_rows: torch.Tensor
    row_slot_ids: torch.Tensor
    row_generations: torch.Tensor
    live_rows: torch.Tensor
    sampling_seed: torch.Tensor
    image_width: torch.Tensor
    image_height: torch.Tensor
    video_frames: torch.Tensor
    diffusion_step_count: torch.Tensor
    diffusion_step_index: torch.Tensor
    sparse_tau: torch.Tensor
    sparse_tau_min: torch.Tensor
    sparse_start_percent: torch.Tensor
    token_ids: torch.Tensor
    query_lengths: torch.Tensor
    prefill_positions: torch.Tensor
    vision_token_indices: torch.Tensor
    vision_inputs: Magi2VisionInputs
    vision_state: Magi2VisionState
    arena: DiffusionStateArena
    video_output_slab: torch.Tensor
    audio_output_slab: torch.Tensor
    video_outputs: Mapping[str, torch.Tensor]
    audio_outputs: Mapping[str, torch.Tensor]

    @classmethod
    def allocate(
        cls,
        *,
        max_active: int,
        max_input_tokens: int,
        layout: DiffusionStateLayout,
        variants: Sequence[_VideoVariantSpec],
        rank: int,
        vae_encoder: Optional[Magi2Wan22VAEEncoder],
        device: torch.device,
        core_storage: Any = None,
    ) -> _Magi2ExecutionBuffers:
        slots = request_capacity(max_active)
        state_rows = 1 + slots
        feat_slots = image_capacity(max_active)
        arena = DiffusionStateArena.allocate(
            layout,
            state_rows,
            device,
            storage=core_storage,
            backed_slots=state_rows,
        )

        def zeros(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            return torch.zeros(shape, dtype=dtype, device=device)

        max_video_bytes = max(v.saved_frames * (v.height * 3 // 2) * v.width for v in variants)
        max_audio_elems = max(2 * v.audio_samples for v in variants)
        video_output_slab = zeros((max_video_bytes,), torch.uint8)
        audio_output_slab = zeros((max_audio_elems,), torch.float32)

        video_outputs = {
            v.video_buffer_name: video_output_slab[
                : v.saved_frames * (v.height * 3 // 2) * v.width
            ].view(1, v.saved_frames, v.height * 3 // 2, v.width)
            for v in variants
        }
        audio_outputs = {
            v.audio_buffer_name: audio_output_slab[: 2 * v.audio_samples].view(1, 2, v.audio_samples)
            for v in variants
        }
        vision_inputs = Magi2VisionInputs.allocate(device, max_patches=max(VISION_PATCH_CAPACITIES))
        vision_state = Magi2VisionState.allocate(
            feature_slots=feat_slots,
            request_slots=slots,
            rank=rank,
            vae_encoder=vae_encoder,
            device=device,
            dtype=torch.bfloat16,
        )
        return cls(
            frame_index=zeros((1,), torch.int32),
            submission_sequence=zeros((1,), torch.int64),
            completion_records=zeros((COMPLETION_FRAMES, slots, COMPLETION_RECORD_FIELDS), torch.int64),
            request_state_rows=zeros((slots, 1), torch.int32),
            row_slot_ids=torch.full((slots,), -1, dtype=torch.int32, device=device),
            row_generations=zeros((slots,), torch.int64),
            live_rows=zeros((1,), torch.int32),
            sampling_seed=zeros((slots,), torch.int64),
            image_width=zeros((slots,), torch.int32),
            image_height=zeros((slots,), torch.int32),
            video_frames=zeros((slots,), torch.int32),
            diffusion_step_count=zeros((slots,), torch.int32),
            diffusion_step_index=zeros((slots,), torch.int32),
            sparse_tau=zeros((slots,), torch.float32),
            sparse_tau_min=zeros((slots,), torch.float32),
            sparse_start_percent=torch.ones((slots,), dtype=torch.float32, device=device),
            token_ids=zeros((max_input_tokens,), torch.int32),
            query_lengths=zeros((slots,), torch.int32),
            prefill_positions=zeros((max_input_tokens, 3), torch.int64),
            vision_token_indices=torch.full((max_input_tokens,), -1, dtype=torch.int32, device=device),
            vision_inputs=vision_inputs,
            vision_state=vision_state,
            arena=arena,
            video_output_slab=video_output_slab,
            audio_output_slab=audio_output_slab,
            video_outputs=video_outputs,
            audio_outputs=audio_outputs,
        )

    @property
    def slots(self) -> int:
        return int(self.completion_records.shape[1])

    def as_buffer_dict(self) -> dict[str, torch.Tensor]:
        result: dict[str, torch.Tensor] = {
            "frame_index": self.frame_index,
            "submission_sequence": self.submission_sequence,
            "completion_records": self.completion_records,
            "request_state_rows": self.request_state_rows,
            "row_slot_ids": self.row_slot_ids,
            "row_generations": self.row_generations,
            "live_rows": self.live_rows,
            "sampling_seed": self.sampling_seed,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "video_frames": self.video_frames,
            "diffusion_step_count": self.diffusion_step_count,
            "diffusion_step_index": self.diffusion_step_index,
            "sparse_tau": self.sparse_tau,
            "sparse_tau_min": self.sparse_tau_min,
            "sparse_start_percent": self.sparse_start_percent,
            "token_ids": self.token_ids,
            "query_lengths": self.query_lengths,
            "prefill_positions": self.prefill_positions,
            "vision_token_indices": self.vision_token_indices,
            "vision_feature_slot": self.vision_state.feature_slot,
            "state_pool": self.arena.backing,
            "memory_capacity": self.arena.memory_capacity,
        }
        result.update(self.vision_inputs.buffers())
        result.update(self.video_outputs)
        result.update(self.audio_outputs)
        return result

    def zero_ranges(self) -> tuple[tuple[int, int], ...]:
        zero_tensors = [
            self.frame_index,
            self.submission_sequence,
            self.completion_records,
            self.request_state_rows,
            self.row_slot_ids,
            self.row_generations,
            self.live_rows,
            self.sampling_seed,
            self.image_width,
            self.image_height,
            self.video_frames,
            self.diffusion_step_count,
            self.diffusion_step_index,
            self.sparse_tau,
            self.sparse_tau_min,
            self.sparse_start_percent,
            self.token_ids,
            self.query_lengths,
            self.prefill_positions,
            self.vision_token_indices,
            *self.vision_inputs.buffers().values(),
            *self.vision_state.zero_tensors(),
            self.video_output_slab,
            self.audio_output_slab,
        ]
        return storage_ranges(zero_tensors)


def _resolve_active_state_rows(
    buffers: _Magi2ExecutionBuffers,
    *,
    row_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    slots = buffers.slots
    slot_ids = buffers.row_slot_ids[:1].to(torch.long)
    safe_slots = slot_ids.clamp(0, slots - 1)
    state_rows = buffers.request_state_rows.index_select(0, safe_slots).squeeze(1).to(torch.long)
    live = buffers.live_rows[0].to(torch.long)
    limit = buffers.arena.memory_capacity[0].to(torch.long)
    active = (
        (row_indices < live)
        & (slot_ids >= 0)
        & (slot_ids < slots)
        & (state_rows > 0)
        & (state_rows < limit)
    )
    safe_state_rows = torch.where(active, state_rows, torch.zeros_like(state_rows))
    return state_rows, safe_state_rows, active.to(torch.int32)


class _Magi2EncodeForward(nn.Module):
    """CUDA-graph-capturable TP=4 `DIFFUSION_ENCODE` callable."""

    def __init__(
        self,
        encoder: Magi2Qwen35TP4Encoder,
        buffers: _Magi2ExecutionBuffers,
        *,
        token_capacity: int,
        max_text_tokens: int,
        drop_idx: int,
        prompt_dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.exec_buffers = buffers
        self.token_capacity = int(token_capacity)
        self.max_text_tokens = int(max_text_tokens)
        self.drop_idx = int(drop_idx)
        self.prompt_dtype = prompt_dtype
        device = buffers.frame_index.device
        self.register_buffer("row_indices", torch.arange(1, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("slot_indices", torch.arange(buffers.slots, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("zero_generated", torch.zeros((1,), dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("token_positions", torch.arange(self.token_capacity, dtype=torch.int32, device=device), persistent=False)
        self.register_buffer("zero_token", torch.zeros((1,), dtype=torch.int64, device=device), persistent=False)
        self.register_buffer(
            "cu_seqlens",
            torch.tensor([0, self.token_capacity], dtype=torch.int64, device=device),
            persistent=False,
        )

    def forward(self) -> None:
        device = self.exec_buffers.frame_index.device
        state_rows, _, active_i32 = _resolve_active_state_rows(self.exec_buffers, row_indices=self.row_indices)
        raw_len = self.exec_buffers.query_lengths[:1].clamp(1, self.token_capacity).to(torch.int32)
        raw_ids = self.exec_buffers.token_ids[: self.token_capacity].to(torch.long)
        valid_tokens = self.token_positions < raw_len
        input_ids = torch.where(valid_tokens, raw_ids, self.zero_token).unsqueeze(0)

        vs = self.exec_buffers.vision_state
        feat_slot = vs.feature_slot[:1].to(torch.long)
        has_vis_slot = (feat_slot >= 0) & (feat_slot < vs.feature_slots)
        safe_fs = feat_slot.clamp(0, vs.feature_slots - 1)
        vis_feats = vs.vit_features.index_select(0, safe_fs).squeeze(0)  # [MAX_VIT, 5120]

        raw_vidx = self.exec_buffers.vision_token_indices[: self.token_capacity]
        vidx = torch.where(valid_tokens & has_vis_slot, raw_vidx, torch.full_like(raw_vidx, -1))
        pos_3d = self.exec_buffers.prefill_positions[: self.token_capacity]

        encoded, effective_len = self.encoder(
            input_ids,
            text_length=raw_len,
            prefill_positions=pos_3d,
            vision_token_indices=vidx,
            vision_features=vis_feats,
            cu_seqlens=self.cu_seqlens,
            return_length=True,
        )
        prompt_embeds = encoded.to(dtype=self.prompt_dtype).contiguous()

        # Copy reference VAE latents + metadata + optional first_frame from vision_state (zeroed when T2V).
        ref_lat = vs.ref_latents.index_select(0, safe_fs)
        ref_lat = torch.where(has_vis_slot.view(1, 1, 1), ref_lat, torch.zeros_like(ref_lat)).to(dtype=self.prompt_dtype)
        ref_items = vs.ref_items.index_select(0, safe_fs)
        ref_items = torch.where(has_vis_slot.view(1, 1, 1), ref_items, torch.zeros_like(ref_items))
        ref_item_count = torch.where(has_vis_slot, vs.ref_item_count.index_select(0, safe_fs), torch.zeros((1,), dtype=torch.int32, device=device)).reshape(1, 1)
        ref_active = torch.where(has_vis_slot, vs.ref_token_cursor.index_select(0, safe_fs), torch.zeros((1,), dtype=torch.int32, device=device)).reshape(1, 1)

        ff_lat = vs.first_frame_latent.index_select(0, safe_fs)
        ff_lat = torch.where(has_vis_slot.view(1, 1, 1), ff_lat, torch.zeros_like(ff_lat)).to(dtype=self.prompt_dtype)
        ff_hw = vs.first_frame_hw.index_select(0, safe_fs)
        ff_hw = torch.where(has_vis_slot.view(1, 1), ff_hw, torch.ones_like(ff_hw))
        has_ff = torch.where(has_vis_slot, vs.has_first_frame.index_select(0, safe_fs), torch.zeros((1,), dtype=torch.int32, device=device)).reshape(1, 1)

        seed = self.exec_buffers.sampling_seed[:1].reshape(1, 1).to(torch.int64)
        zero_step = torch.zeros((1, 1), dtype=torch.int32, device=device)

        self.exec_buffers.arena.scatter_region("prompt_embeds", prompt_embeds, state_rows, active_i32, allow_zero=False)
        self.exec_buffers.arena.scatter_region("text_length", effective_len, state_rows, active_i32, allow_zero=False)
        self.exec_buffers.arena.scatter_region("step_index", zero_step, state_rows, active_i32, allow_zero=False)
        self.exec_buffers.arena.scatter_region("seed", seed, state_rows, active_i32, allow_zero=False)
        self.exec_buffers.arena.scatter_region("ref_latents", ref_lat, state_rows, active_i32, allow_zero=False)
        self.exec_buffers.arena.scatter_region("ref_items", ref_items, state_rows, active_i32, allow_zero=False)
        self.exec_buffers.arena.scatter_region("ref_item_count", ref_item_count, state_rows, active_i32, allow_zero=False)
        self.exec_buffers.arena.scatter_region("ref_active", ref_active, state_rows, active_i32, allow_zero=False)
        self.exec_buffers.arena.scatter_region("first_frame_latent", ff_lat, state_rows, active_i32, allow_zero=False)
        self.exec_buffers.arena.scatter_region("first_frame_hw", ff_hw, state_rows, active_i32, allow_zero=False)
        self.exec_buffers.arena.scatter_region("has_first_frame", has_ff, state_rows, active_i32, allow_zero=False)

        write_diffusion_completion(
            completion_records=self.exec_buffers.completion_records,
            frame_index=self.exec_buffers.frame_index,
            submission_sequence=self.exec_buffers.submission_sequence,
            row_slot_ids=self.exec_buffers.row_slot_ids,
            row_generations=self.exec_buffers.row_generations,
            live_rows=self.exec_buffers.live_rows,
            consumed_tokens=self.exec_buffers.query_lengths[:1],
            generated_tokens=self.zero_generated,
            status_value=STATUS_RUNNING,
            batch_capacity=1,
            row_indices=self.row_indices,
            slot_indices=self.slot_indices,
        )


class _Magi2DenoiseForward(nn.Module):
    """CUDA-graph-capturable 4-GPU `DIFFUSION_DENOISE` callable."""

    def __init__(
        self,
        denoiser: Any,
        buffers: _Magi2ExecutionBuffers,
        *,
        patch_tokens: int,
        prompt_dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.denoiser = denoiser
        self.is_universal = isinstance(denoiser, Magi2UniversalVideoAudioDenoiser)
        self.exec_buffers = buffers
        self.patch_tokens = int(patch_tokens)
        self.max_patch_tokens = int(buffers.arena.layout.region("latents").shape[0])
        self.prompt_shape = buffers.arena.layout.region("prompt_embeds").shape
        self.prompt_dtype = prompt_dtype
        device = buffers.frame_index.device
        noise_tokens = self.max_patch_tokens if self.is_universal else self.patch_tokens
        self.noise = PhiloxGaussianNoise((1, noise_tokens, AUDIO_LATENT_CHANNELS), dtype=torch.float32).to(device)
        self.register_buffer("row_indices", torch.arange(1, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("slot_indices", torch.arange(buffers.slots, dtype=torch.int64, device=device), persistent=False)

    def forward(self) -> None:
        device = self.exec_buffers.frame_index.device
        state_rows, safe_state_rows, active_i32 = _resolve_active_state_rows(
            self.exec_buffers, row_indices=self.row_indices
        )

        prompt_embeds = torch.empty((1, *self.prompt_shape), dtype=self.prompt_dtype, device=device)
        text_length = torch.empty((1, 1), dtype=torch.int32, device=device)
        full_latents = torch.empty((1, self.max_patch_tokens, AUDIO_LATENT_CHANNELS), dtype=torch.float32, device=device)
        ff_latent = torch.empty((1, MAX_FIRST_FRAME_TOKENS, VIDEO_LATENT_CHANNELS), dtype=self.prompt_dtype, device=device)
        ff_hw = torch.empty((1, 2), dtype=torch.int32, device=device)
        has_ff = torch.empty((1, 1), dtype=torch.int32, device=device)

        self.exec_buffers.arena.gather_region("prompt_embeds", safe_state_rows, prompt_embeds)
        self.exec_buffers.arena.gather_region("text_length", safe_state_rows, text_length)
        self.exec_buffers.arena.gather_region("latents", safe_state_rows, full_latents)
        self.exec_buffers.arena.gather_region("first_frame_latent", safe_state_rows, ff_latent)
        self.exec_buffers.arena.gather_region("first_frame_hw", safe_state_rows, ff_hw)
        self.exec_buffers.arena.gather_region("has_first_frame", safe_state_rows, has_ff)

        needs_refs = self.is_universal or self.denoiser.ref_max > 0
        if needs_refs:
            ref_latents: Optional[torch.Tensor] = torch.empty(
                (1, MAX_REF_LATENT_TOKENS, VIDEO_LATENT_CHANNELS), dtype=self.prompt_dtype, device=device
            )
            ref_items: Optional[torch.Tensor] = torch.empty((1, MAX_REF_ITEMS, 6), dtype=torch.int32, device=device)
            ref_item_count: Optional[torch.Tensor] = torch.empty((1, 1), dtype=torch.int32, device=device)
            ref_active: Optional[torch.Tensor] = torch.empty((1, 1), dtype=torch.int32, device=device)
            self.exec_buffers.arena.gather_region("ref_latents", safe_state_rows, ref_latents)
            self.exec_buffers.arena.gather_region("ref_items", safe_state_rows, ref_items)
            self.exec_buffers.arena.gather_region("ref_item_count", safe_state_rows, ref_item_count)
            self.exec_buffers.arena.gather_region("ref_active", safe_state_rows, ref_active)
        else:
            ref_latents = None
            ref_items = None
            ref_item_count = None
            ref_active = None

        if self.is_universal:
            stored_latents = full_latents
        else:
            stored_latents = full_latents[:, : self.patch_tokens].contiguous()
            del full_latents

        step_index = self.exec_buffers.diffusion_step_index[:1]
        is_first = (step_index == 0).view(1, 1, 1)
        seed = self.exec_buffers.sampling_seed[:1]
        initial_noise = self.noise(seed)
        current_latents = torch.where(is_first, initial_noise, stored_latents)
        del initial_noise, stored_latents

        extra_kwargs: dict[str, Any] = {}
        if self.is_universal:
            extra_kwargs["video_frames"] = self.exec_buffers.video_frames[:1]
        prompt_embeds_in = (
            prompt_embeds
            if self.denoiser.max_text_tokens >= self.prompt_shape[0]
            else prompt_embeds[:, : self.denoiser.max_text_tokens].contiguous()
        )
        full_vel, step_ctx = self.denoiser.predict_velocity(
            current_latents,
            prompt_embeds_in,
            step_index,
            text_length=text_length.reshape(1),
            image_width=self.exec_buffers.image_width[:1],
            image_height=self.exec_buffers.image_height[:1],
            seed=seed,
            ref_latents=ref_latents,
            ref_items=ref_items,
            ref_item_count=None if ref_item_count is None else ref_item_count.reshape(1),
            ref_active=None if ref_active is None else ref_active.reshape(1),
            first_frame_latent=ff_latent,
            first_frame_hw=ff_hw.reshape(2),
            has_first_frame=has_ff.reshape(1),
            sparse_tau=self.exec_buffers.sparse_tau[:1],
            sparse_tau_min=self.exec_buffers.sparse_tau_min[:1],
            sparse_start_percent=self.exec_buffers.sparse_start_percent[:1],
            step_count=self.exec_buffers.diffusion_step_count[:1],
            **extra_kwargs,
        )
        # Release DiT prompt/reference inputs BEFORE gathering UniPC-BH2 history so peak graph_pool stays unchanged.
        del prompt_embeds, prompt_embeds_in, ref_latents, ref_items

        cb_v_full = torch.empty((1, self.max_patch_tokens, VIDEO_LATENT_CHANNELS), dtype=torch.float16, device=device)
        pm_v_full = torch.empty((1, self.max_patch_tokens, VIDEO_LATENT_CHANNELS), dtype=torch.float16, device=device)
        cb_a = torch.empty((1, UNIVERSAL_AUDIO_MAX, AUDIO_LATENT_CHANNELS), dtype=torch.float32, device=device)
        pm_a = torch.empty((1, UNIVERSAL_AUDIO_MAX, AUDIO_LATENT_CHANNELS), dtype=torch.float32, device=device)
        self.exec_buffers.arena.gather_region("unipc_corr_base_v", safe_state_rows, cb_v_full)
        self.exec_buffers.arena.gather_region("unipc_prev_m_v", safe_state_rows, pm_v_full)
        self.exec_buffers.arena.gather_region("unipc_corr_base_a", safe_state_rows, cb_a)
        self.exec_buffers.arena.gather_region("unipc_prev_m_a", safe_state_rows, pm_a)

        cb_v_in = torch.where(is_first, torch.zeros_like(cb_v_full), cb_v_full)
        pm_v_in = torch.where(is_first, torch.zeros_like(pm_v_full), pm_v_full)
        cb_a_in = torch.where(is_first, torch.zeros_like(cb_a), cb_a)
        pm_a_in = torch.where(is_first, torch.zeros_like(pm_a), pm_a)
        del cb_v_full, pm_v_full, cb_a, pm_a

        next_latents, new_cb_v, new_pm_v, new_cb_a, new_pm_a = self.denoiser.unipc_step(
            current_latents,
            full_vel,
            step_ctx,
            cb_v_in if self.is_universal else cb_v_in[:, : self.denoiser.v_max],
            pm_v_in if self.is_universal else pm_v_in[:, : self.denoiser.v_max],
            cb_a_in,
            pm_a_in,
            first_frame_latent=ff_latent,
        )
        del current_latents, full_vel, ff_latent, cb_v_in, pm_v_in, cb_a_in, pm_a_in

        next_step = (step_index + 1).reshape(1, 1).to(torch.int32)
        if self.is_universal or self.patch_tokens == self.max_patch_tokens:
            scatter_latents = next_latents
        else:
            scatter_latents = torch.zeros(
                (1, self.max_patch_tokens, AUDIO_LATENT_CHANNELS), dtype=torch.float32, device=device
            )
            scatter_latents[:, : self.patch_tokens].copy_(next_latents)
        if self.is_universal or new_cb_v.shape[1] == self.max_patch_tokens:
            scatter_cb_v = new_cb_v
            scatter_pm_v = new_pm_v
        else:
            scatter_cb_v = torch.zeros(
                (1, self.max_patch_tokens, VIDEO_LATENT_CHANNELS), dtype=torch.float16, device=device
            )
            scatter_pm_v = torch.zeros(
                (1, self.max_patch_tokens, VIDEO_LATENT_CHANNELS), dtype=torch.float16, device=device
            )
            scatter_cb_v[:, : new_cb_v.shape[1]].copy_(new_cb_v)
            scatter_pm_v[:, : new_pm_v.shape[1]].copy_(new_pm_v)
        self.exec_buffers.arena.scatter_region("latents", scatter_latents, state_rows, active_i32, allow_zero=False)
        self.exec_buffers.arena.scatter_region("unipc_corr_base_v", scatter_cb_v, state_rows, active_i32, allow_zero=False)
        self.exec_buffers.arena.scatter_region("unipc_prev_m_v", scatter_pm_v, state_rows, active_i32, allow_zero=False)
        self.exec_buffers.arena.scatter_region("unipc_corr_base_a", new_cb_a, state_rows, active_i32, allow_zero=False)
        self.exec_buffers.arena.scatter_region("unipc_prev_m_a", new_pm_a, state_rows, active_i32, allow_zero=False)
        self.exec_buffers.arena.scatter_region("step_index", next_step, state_rows, active_i32, allow_zero=False)

        progress_steps = next_step.reshape(1).to(torch.int64)
        write_diffusion_completion(
            completion_records=self.exec_buffers.completion_records,
            frame_index=self.exec_buffers.frame_index,
            submission_sequence=self.exec_buffers.submission_sequence,
            row_slot_ids=self.exec_buffers.row_slot_ids,
            row_generations=self.exec_buffers.row_generations,
            live_rows=self.exec_buffers.live_rows,
            consumed_tokens=progress_steps,
            generated_tokens=progress_steps,
            status_value=STATUS_RUNNING,
            batch_capacity=1,
            row_indices=self.row_indices,
            slot_indices=self.slot_indices,
        )


class _Magi2DecodeForward(nn.Module):
    """CUDA-graph-capturable `DIFFUSION_DECODE` callable (Rank 0 decodes NV12+PCM; peers no-op)."""

    def __init__(
        self,
        decoder: Magi2VideoAudioDecoder,
        buffers: _Magi2ExecutionBuffers,
        *,
        variant: _VideoVariantSpec,
    ) -> None:
        super().__init__()
        self.decoder = decoder
        self.exec_buffers = buffers
        self.variant = variant
        self.video_output = buffers.video_outputs[variant.video_buffer_name]
        self.audio_output = buffers.audio_outputs[variant.audio_buffer_name]
        self.max_patch_tokens = int(buffers.arena.layout.region("latents").shape[0])
        device = buffers.frame_index.device
        self.register_buffer("row_indices", torch.arange(1, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("slot_indices", torch.arange(buffers.slots, dtype=torch.int64, device=device), persistent=False)

    def forward(self) -> None:
        device = self.exec_buffers.frame_index.device
        _, safe_state_rows, _ = _resolve_active_state_rows(self.exec_buffers, row_indices=self.row_indices)

        if self.decoder.rank == 0:
            full_latents = torch.empty((1, self.max_patch_tokens, AUDIO_LATENT_CHANNELS), dtype=torch.float32, device=device)
            self.exec_buffers.arena.gather_region("latents", safe_state_rows, full_latents)
            _, pcm = self.decoder(full_latents[:, : self.variant.patch_tokens], dst_nv12=self.video_output)
            assert pcm is not None
            self.audio_output.copy_(pcm)

        step_count = self.exec_buffers.diffusion_step_count[:1].to(torch.int64)
        write_diffusion_completion(
            completion_records=self.exec_buffers.completion_records,
            frame_index=self.exec_buffers.frame_index,
            submission_sequence=self.exec_buffers.submission_sequence,
            row_slot_ids=self.exec_buffers.row_slot_ids,
            row_generations=self.exec_buffers.row_generations,
            live_rows=self.exec_buffers.live_rows,
            consumed_tokens=step_count,
            generated_tokens=step_count,
            status_value=STATUS_FINISHED,
            batch_capacity=1,
            row_indices=self.row_indices,
            slot_indices=self.slot_indices,
        )


def _resolve_magi2_dirs(snapshot: str | Path) -> dict[str, Path]:
    root = Path(snapshot)
    base_dir = root / "base" if (root / "base" / "model.safetensors.index.json").is_file() else root
    text_dir = root / "text_encoder"
    turbo_dir = root / "turbo_vae"
    vae_pth = root / "vae" / "Wan2.2_VAE.pth"
    ear_dir = root / "ear_vae"
    stats_path = base_dir / "audio_latent_stats.safetensors"
    for label, p in (
        ("base DiT", base_dir / "model.safetensors.index.json"),
        ("text_encoder", text_dir / "model.safetensors.index.json"),
        ("turbo_vae", turbo_dir / "model.safetensors"),
        ("wan22_vae", vae_pth),
        ("ear_vae", ear_dir / "pretrained_weight" / "ear_vae_44k.pyt"),
        ("audio_latent_stats", stats_path),
    ):
        if not p.is_file():
            raise FileNotFoundError(f"MAGI-2 NVFP4 snapshot {root} missing {label}: {p}")
    return {
        "base": base_dir,
        "text_encoder": text_dir,
        "turbo_vae": turbo_dir,
        "wan22_vae": vae_pth,
        "ear_vae": ear_dir,
        "audio_stats": stats_path,
    }


def _declare_magi2_weights(
    vision_tp4: nn.Module,
    text_encoder: nn.Module,
    transformer: nn.Module,
    turbo_vae: Optional[nn.Module],
    vae_encoder: Optional[nn.Module],
    audio_vae: Optional[nn.Module],
) -> WeightDeclaration:
    roots: dict[str, object] = {
        "visual": vision_tp4,
        "text_encoder": text_encoder,
        "transformer": transformer,
    }
    components: dict[str, str] = {
        "visual.patch_embed_proj": "visual",
        "visual.pos_embed": "visual",
        "visual.merger_norm": "visual",
        "visual.merger_fc1": "visual",
        "visual.merger_fc2": "visual",
        "text_encoder.embed_tokens": "embedding",
        "transformer.pre_adapter": "transformer",
        "transformer.post_adapter": "transformer",
    }
    if turbo_vae is not None:
        roots["turbo_vae"] = turbo_vae
        components["turbo_vae"] = "vae"
    if vae_encoder is not None:
        roots["vae_encoder"] = vae_encoder
        components["vae_encoder"] = "vae"
    if audio_vae is not None:
        roots["audio_vae"] = audio_vae
        components["audio_vae"] = "audio_vae"
    return declare_weights(roots, components=components, layers=("blocks", "layers", "block.layers"))


def _seed_buffers_for_capture(
    buffers: _Magi2ExecutionBuffers,
    *,
    kind: str,
    variant: _VideoVariantSpec,
    token_capacity: int,
    drop_idx: int,
    steps: int,
) -> None:
    buffers.frame_index.fill_(0)
    buffers.submission_sequence.fill_(1)
    if kind == "vision":
        vi = buffers.vision_inputs
        vi.vision_slot.fill_(0)
        vi.vision_generation.fill_(1)
        n_p = min(16, token_capacity)
        vi.vision_num_patches.fill_(n_p)
        vi.vision_cu_seqlens[0] = 0
        vi.vision_cu_seqlens[1] = n_p
        vi.vision_feature_offset.fill_(0)
        vi.vision_pixel_values.zero_()
        vi.vision_interpolation_indices.zero_()
        vi.vision_interpolation_weights.zero_()
        vi.vision_interpolation_weights[:n_p, 0] = 1.0
        vi.vision_position_ids.zero_()
        for idx in range(n_p):
            vi.vision_position_ids[idx, 0] = idx // 4
            vi.vision_position_ids[idx, 1] = idx % 4
        vi.vision_media_meta.zero_()
        vi.vision_media_meta[3] = 1
        buffers.vision_state.feature_slot.fill_(0)
        return

    buffers.live_rows.fill_(1)
    buffers.row_slot_ids.fill_(-1)
    buffers.row_slot_ids[0] = 0
    buffers.row_generations.fill_(0)
    buffers.row_generations[0] = 1
    buffers.request_state_rows.fill_(0)
    buffers.request_state_rows[0, 0] = 1
    buffers.sampling_seed.fill_(0)
    buffers.sampling_seed[0] = 42
    buffers.image_width.fill_(variant.width)
    buffers.image_height.fill_(variant.height)
    buffers.video_frames.fill_(variant.saved_frames)
    buffers.diffusion_step_count.fill_(steps)
    buffers.diffusion_step_index.fill_(0)
    buffers.sparse_tau.fill_(0.0)
    buffers.sparse_tau_min.fill_(0.0)
    buffers.sparse_start_percent.fill_(1.0)
    buffers.token_ids.fill_(1)
    buffers.query_lengths.fill_(min(token_capacity, max(drop_idx + 8, 16)))
    buffers.prefill_positions.zero_()
    buffers.vision_token_indices.fill_(-1)
    buffers.vision_state.feature_slot.fill_(-1)
    # Seed valid metadata in state_pool row 1 so DENOISE warmup/capture has valid lengths & indices.
    buffers.arena.slot_view(1, "text_length").fill_(8)
    buffers.arena.slot_view(1, "ref_item_count").fill_(0)
    buffers.arena.slot_view(1, "ref_active").fill_(0)
    buffers.arena.slot_view(1, "has_first_frame").fill_(0)
    buffers.arena.slot_view(1, "first_frame_hw").fill_(16)


def prepare_rank(
    snapshot: str | Path,
    config: PreparationConfig,
    *,
    rank: int,
    group: Any,
    progress: Any = None,
    core_storage: Any = None,
) -> PreparedModel:
    """Prepare one rank of a 4-GPU MAGI-2 NVFP4 audio-video+reference core."""
    del progress
    import b12x.comm.pcie as pcie

    world_size = len(config.devices)
    device_index = config.devices[rank]
    torch_device = torch.device("cuda", device_index)
    torch.cuda.set_device(torch_device)

    params = config.parameters
    dirs = _resolve_magi2_dirs(snapshot)
    drop_idx = compute_magi2_drop_idx(dirs["text_encoder"])
    marker_ids = compute_magi2_marker_ids(dirs["text_encoder"])

    # Encode buckets span up to MAX_INPUT_TEXT_TOKENS (16,384, matching upstream MAGI-2 MAX_PROMPT_TOKENS)
    # and the extracted prompt suffix stored in `state_pool` supports full `params.max_text_tokens` (16,384).
    text_buckets = tuple(b for b in ENCODE_TEXT_BUCKETS if b >= max(256, drop_idx + 1))
    if not text_buckets or text_buckets[-1] < MAX_INPUT_TEXT_TOKENS:
        text_buckets = tuple(sorted({*text_buckets, MAX_INPUT_TEXT_TOKENS}))

    durations = params.parsed_seconds()
    fps_catalog = params.parsed_fps()
    resolutions = params.resolutions.parsed()

    bucket_geoms: dict[tuple[str, int, float], list[tuple[int, int, int, float, dict[str, Any]]]] = {}
    for fps_val in fps_catalog:
        for sec in durations:
            for res in resolutions:
                g = magi2_video_geometry(res.width, res.height, sec, fps_val)
                bkey = magi2_bucket_key(res.width, res.height, sec, fps_val)
                bucket_geoms.setdefault(bkey, []).append((res.width, res.height, sec, fps_val, g))

    bucket_meta: dict[tuple[str, int, float], tuple[int, int, int, int, int, int, float]] = {}
    seen_bucket_tokens: dict[int, tuple[str, int, float]] = {}
    for bkey, entries in bucket_geoms.items():
        v_min = min(g["video_tokens"] for _, _, _, _, g in entries)
        v_max = max(g["video_tokens"] for _, _, _, _, g in entries)
        a_tok = entries[0][4]["audio_latents"]
        bucket_tokens = v_max + a_tok
        if bucket_tokens in seen_bucket_tokens:
            raise ValueError(
                f"denoise bucket token collision ({bucket_tokens}) between {seen_bucket_tokens[bucket_tokens]} and {bkey}"
            )
        seen_bucket_tokens[bucket_tokens] = bkey
        rep_w, rep_h, rep_s, rep_fps, _ = max(entries, key=lambda item: item[4]["video_tokens"])
        bucket_meta[bkey] = (v_min, v_max, bucket_tokens, rep_w, rep_h, rep_s, rep_fps)

    variants: list[_VideoVariantSpec] = []
    for fps_val in fps_catalog:
        for sec in durations:
            for res in resolutions:
                g = magi2_video_geometry(res.width, res.height, sec, fps_val)
                bkey = magi2_bucket_key(res.width, res.height, sec, fps_val)
                _, v_max, bucket_tokens, _, _, _, _ = bucket_meta[bkey]
                variants.append(
                    _VideoVariantSpec(
                        width=res.width,
                        height=res.height,
                        seconds=sec,
                        fps=g["fps"],
                        rate_hz=g["rate_hz"],
                        saved_frames=g["output_frames"],
                        audio_samples=g["audio_samples"],
                        patch_tokens=bucket_tokens,
                        audio_offset=v_max,
                    )
                )

    # 1. Initialize 4-GPU PCIe DMA collective runtime backed by CoreStorage.peer_storage when exporting.
    max_comm_bytes = 128 << 20
    dma_runtime = pcie.DmaAllReduce(
        exchange_group=group,
        device=torch_device,
        max_bytes=max_comm_bytes,
        ipc=None if core_storage is None else core_storage.peer_storage,
    )
    comm = Magi2CommTP4(dma_runtime, rank=rank, world_size=world_size, max_bytes=max_comm_bytes)

    load_ctx = (
        (lambda: core_storage.transient(allow_pinned=True))
        if core_storage is not None
        else contextlib.nullcontext
    )

    # 2. Load TP=4 FP8 Qwen3.5-27B Vision Encoder (~130 MiB/GPU) + Text Encoder (~6.25 GiB/GPU).
    with load_ctx():
        vision_tp4 = Magi2Qwen35VisionTP4.from_checkpoint(
            dirs["text_encoder"],
            rank=rank,
            world_size=world_size,
            device=torch_device,
            all_reduce_fn=comm.all_reduce,
        )
        text_encoder = Magi2Qwen35TP4Encoder.from_checkpoint(
            dirs["text_encoder"],
            rank=rank,
            world_size=world_size,
            drop_idx=drop_idx,
            device=torch_device,
            all_reduce_fn=comm.all_reduce,
            marker_ids=marker_ids,
            max_prompt_out=params.max_text_tokens,
        )

    # 3. Load 4-GPU NVFP4 MAGI-2 482B DiT (~71.3 GiB/GPU).
    with load_ctx():
        transformer = Magi2TransformerTP4.from_checkpoint(
            dirs["base"],
            rank=rank,
            world_size=world_size,
            device=torch_device,
        )

    # 4. Load Turbo-VAED + EAR-VAE decoder on Rank 0 (~0.7 GiB), and Wan2.2 VAE encoder on Rank 1 (~0.28 GiB).
    # Placing Wan2.2 VAE encoder on Rank 1 keeps GPU 0's VRAM footprint unchanged (+0 MiB weights on GPU 0!).
    turbo_vae: Optional[Magi2TurboVAED] = None
    audio_vae: Optional[Magi2AudioDecoder] = None
    vae_encoder: Optional[Magi2Wan22VAEEncoder] = None
    if rank == 0:
        with load_ctx():
            turbo_vae = Magi2TurboVAED.from_checkpoint(dirs["turbo_vae"], device=torch_device, dtype=torch.bfloat16)
            audio_vae = Magi2AudioDecoder.from_checkpoint(dirs["ear_vae"], dirs["audio_stats"], device=torch_device)
    elif rank == 1:
        with load_ctx():
            vae_encoder = Magi2Wan22VAEEncoder.from_checkpoint(
                dirs["wan22_vae"], device=torch_device, dtype=torch.bfloat16
            )
    torch.cuda.empty_cache()
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass

    # 5. Allocate state arena (with reference & first_frame regions) and video+audio+vision execution buffers.
    max_patch_tokens = max(v.patch_tokens for v in variants)
    layout = DiffusionStateLayout.from_diffusion_specs(
        prompt_shape=(params.max_text_tokens, TEXT_EMBED_DIM),
        latent_shape=(max_patch_tokens, AUDIO_LATENT_CHANNELS),
        prompt_dtype=config.dtype,
        latent_dtype=torch.float32,
        extra_regions=(
            ("ref_latents", (MAX_REF_LATENT_TOKENS, VIDEO_LATENT_CHANNELS), config.dtype),
            ("ref_items", (MAX_REF_ITEMS, 6), torch.int32),
            ("ref_item_count", (1,), torch.int32),
            ("ref_active", (1,), torch.int32),
            ("first_frame_latent", (MAX_FIRST_FRAME_TOKENS, VIDEO_LATENT_CHANNELS), config.dtype),
            ("first_frame_hw", (2,), torch.int32),
            ("has_first_frame", (1,), torch.int32),
            ("unipc_corr_base_v", (max_patch_tokens, VIDEO_LATENT_CHANNELS), torch.float16),
            ("unipc_prev_m_v", (max_patch_tokens, VIDEO_LATENT_CHANNELS), torch.float16),
            ("unipc_corr_base_a", (UNIVERSAL_AUDIO_MAX, AUDIO_LATENT_CHANNELS), torch.float32),
            ("unipc_prev_m_a", (UNIVERSAL_AUDIO_MAX, AUDIO_LATENT_CHANNELS), torch.float32),
        ),
    )
    buffers = _Magi2ExecutionBuffers.allocate(
        max_active=config.max_active,
        max_input_tokens=MAX_INPUT_TEXT_TOKENS,
        layout=layout,
        variants=variants,
        rank=rank,
        vae_encoder=vae_encoder,
        device=torch_device,
        core_storage=core_storage,
    )

    # 6. Build 16 fast Tier-0 per-bucket denoisers (`ref_max = 8,192`) plus 4 universal FPS-shared
    #    long-reference denoisers (Tier 1: `196,608` rows, Tier 2: `460,800` rows -> full 60s @ 896x512).
    #    Sharing Tier 1 and Tier 2 across all `(resolution, duration)` variants per FPS cuts denoise graph
    #    count from 48 -> 20 and saves ~8 GiB/GPU of CUDA driver graph-node memory!
    denoisers_by_profile: dict[int, tuple[str, int, Any]] = {}
    variant_by_profile: dict[int, _VideoVariantSpec] = {}
    universal_specs_by_fps: dict[float, list[tuple[int, int, int, int, int, float]]] = {}
    rep_variant_by_fps: dict[float, _VideoVariantSpec] = {}
    for bkey, (v_min, v_max, bucket_tokens, rep_w, rep_h, rep_s, rep_fps) in bucket_meta.items():
        rep_v = next(
            v
            for v in variants
            if v.width == rep_w and v.height == rep_h and v.seconds == rep_s and v.fps == rep_fps
        )
        den = Magi2VideoAudioDenoiser(
            transformer,
            comm,
            width=rep_w,
            height=rep_h,
            seconds=rep_s,
            fps=rep_fps,
            steps=params.steps,
            max_text_tokens=min(params.max_text_tokens, TIER0_MAX_TEXT_TOKENS),
            device=torch_device,
            v_min=v_min,
            v_max=v_max,
            max_ref_tokens=REF_TIER_BASE,
        )
        denoisers_by_profile[bucket_tokens] = (f"denoise_b1_p{bucket_tokens}", bucket_tokens, den)
        variant_by_profile[bucket_tokens] = rep_v

        tier_is_720 = 1 if bkey[0] == "720p" else 0
        universal_specs_by_fps.setdefault(rep_fps, []).append(
            (tier_is_720, rep_v.saved_frames, den.video_latents, v_max, den.audio_tokens, den.clip_seconds)
        )
        rep_variant_by_fps.setdefault(rep_fps, rep_v)

    for fps_val, specs in universal_specs_by_fps.items():
        is_half = fps_val < 20.0
        fps_tag = magi2_fps_label(fps_val)
        rep_v = rep_variant_by_fps[fps_val]
        t0p5_profile = UNIVERSAL_TIER0P5_PROFILE_12P5FPS if is_half else UNIVERSAL_TIER0P5_PROFILE_25FPS
        t1_profile = UNIVERSAL_TIER1_PROFILE_12P5FPS if is_half else UNIVERSAL_TIER1_PROFILE_25FPS
        t2_profile = UNIVERSAL_TIER2_PROFILE_12P5FPS if is_half else UNIVERSAL_TIER2_PROFILE_25FPS
        denoisers_by_profile[t0p5_profile] = (
            f"denoise_b1_ref65k_{fps_tag}",
            0,
            Magi2UniversalVideoAudioDenoiser(
                transformer,
                comm,
                fps=fps_val,
                total_rows=UNIVERSAL_TIER0P5_TOTAL_ROWS,
                audio_max=UNIVERSAL_AUDIO_MAX,
                max_text_tokens=min(params.max_text_tokens, UNIVERSAL_TIER0P5_MAX_TEXT),
                max_patch_tokens=max_patch_tokens,
                max_ref_alloc=MAX_REF_LATENT_TOKENS,
                steps=params.steps,
                bucket_specs=specs,
                device=torch_device,
            ),
        )
        variant_by_profile[t0p5_profile] = rep_v
        denoisers_by_profile[t1_profile] = (
            f"denoise_b1_ref64k_{fps_tag}",
            0,
            Magi2UniversalVideoAudioDenoiser(
                transformer,
                comm,
                fps=fps_val,
                total_rows=UNIVERSAL_TIER1_TOTAL_ROWS,
                audio_max=UNIVERSAL_AUDIO_MAX,
                max_text_tokens=params.max_text_tokens,
                max_patch_tokens=max_patch_tokens,
                max_ref_alloc=MAX_REF_LATENT_TOKENS,
                steps=params.steps,
                bucket_specs=specs,
                device=torch_device,
            ),
        )
        variant_by_profile[t1_profile] = rep_v
        denoisers_by_profile[t2_profile] = (
            f"denoise_b1_ref60s_{fps_tag}",
            0,
            Magi2UniversalVideoAudioDenoiser(
                transformer,
                comm,
                fps=fps_val,
                total_rows=UNIVERSAL_TIER2_TOTAL_ROWS,
                audio_max=UNIVERSAL_AUDIO_MAX,
                max_text_tokens=params.max_text_tokens,
                max_patch_tokens=max_patch_tokens,
                max_ref_alloc=MAX_REF_LATENT_TOKENS,
                steps=params.steps,
                bucket_specs=specs,
                device=torch_device,
            ),
        )
        variant_by_profile[t2_profile] = rep_v

    all_denoisers = [entry[2] for entry in denoisers_by_profile.values()]
    comm.register_plans(
        device=torch_device,
        text_buckets=text_buckets,
        local_rows_list=tuple(sorted({d.local_rows for d in all_denoisers})),
        vision_patch_caps=VISION_PATCH_CAPACITIES,
    )

    decoders: dict[str, Magi2VideoAudioDecoder] = {
        v.label: Magi2VideoAudioDecoder(
            turbo_vae,
            audio_vae,
            width=v.width,
            height=v.height,
            seconds=v.seconds,
            fps=v.fps,
            rank=rank,
            audio_offset=v.audio_offset,
        )
        for v in variants
    }

    # 7. Assemble graph callables, signatures, and semantic output contracts.
    forwards: dict[str, nn.Module] = {}
    signatures: dict[str, GraphSignature] = {}
    graph_outputs: dict[str, list[dict[str, Any]]] = {}

    vision_input_fields = (*buffers.vision_inputs.buffers(), "vision_feature_slot")
    for cap in VISION_PATCH_CAPACITIES:
        name = f"vision_p{cap}"
        forwards[name] = PreparedMagi2VisionForward(
            vision_tp4,
            vae_encoder,
            buffers.vision_inputs,
            buffers.vision_state,
            comm.all_reduce,
            patch_capacity=cap,
            rank=rank,
            completion_records=buffers.completion_records,
            frame_index=buffers.frame_index,
            submission_sequence=buffers.submission_sequence,
            slots=buffers.slots,
        )
        signatures[name] = GraphSignature(
            kind="vision",
            batch_capacity=1,
            token_capacity=cap,
            inputs=vision_input_fields,
            speculation_enabled=False,
        )

    for bucket in text_buckets:
        name = f"encode_b1_t{bucket}"
        forwards[name] = _Magi2EncodeForward(
            text_encoder,
            buffers,
            token_capacity=bucket,
            max_text_tokens=params.max_text_tokens,
            drop_idx=drop_idx,
            prompt_dtype=config.dtype,
        )
        signatures[name] = GraphSignature(
            kind="diffusion_encode",
            batch_capacity=1,
            token_capacity=bucket,
            inputs=_ENCODE_INPUTS,
        )

    for profile, (name, bucket_tokens, denoiser) in denoisers_by_profile.items():
        forwards[name] = _Magi2DenoiseForward(
            denoiser,
            buffers,
            patch_tokens=bucket_tokens,
            prompt_dtype=config.dtype,
        )
        signatures[name] = GraphSignature(
            kind="diffusion_denoise",
            batch_capacity=1,
            token_capacity=profile,
            inputs=_DENOISE_INPUTS,
        )

    default_index = 0
    for preferred in (
        (1280, 720, 10, 25.0),
        (896, 512, 5, 25.0),
        (1280, 720, 10, 12.5),
        (896, 512, 5, 12.5),
    ):
        hit = next(
            (i for i, v in enumerate(variants) if (v.width, v.height, v.seconds, v.fps) == preferred),
            None,
        )
        if hit is not None:
            default_index = hit
            break

    decode_variants: dict[str, _VideoVariantSpec] = {}
    for index, v in enumerate(variants):
        name = f"decode_b1_{v.label}"
        decode_variants[name] = v
        forwards[name] = _Magi2DecodeForward(decoders[v.label], buffers, variant=v)
        signatures[name] = GraphSignature(
            kind="diffusion_decode",
            batch_capacity=1,
            token_capacity=v.patch_tokens,
            inputs=_DECODE_INPUTS,
            output_bindings=(
                OutputReadback(buffer_name=v.video_buffer_name, rank_zero_only=True),
                OutputReadback(buffer_name=v.audio_buffer_name, rank_zero_only=True),
            ),
        )
        graph_outputs[name] = [
            contract_lib.output_binding(
                v.video_buffer_name,
                pb.VIDEO_NV12_U8,
                rate_hz=v.rate_hz,
                default_variant=(index == default_index),
            ),
            contract_lib.output_binding(
                v.audio_buffer_name,
                pb.AUDIO_PCM_F32,
                rate_hz=AUDIO_SAMPLE_RATE,
                default_variant=False,
            ),
        ]

    # 8. Register all uint8 / int32 / int64 / FP8 buffers as numeric storage to prevent pointer-scan false positives.
    buffer_dict = buffers.as_buffer_dict()
    register_numeric_buffers(
        [
            *buffer_dict.values(),
            *buffers.vision_state.numeric_tensors(),
            buffers.video_output_slab,
            buffers.audio_output_slab,
            buffers.arena.memory_capacity,
        ],
        core_storage=core_storage,
    )
    extra_mods: list[nn.Module] = [
        vision_tp4,
        text_encoder,
        transformer,
        *all_denoisers,
        *decoders.values(),
        *forwards.values(),
    ]
    if turbo_vae is not None:
        extra_mods.append(turbo_vae)
    if vae_encoder is not None:
        extra_mods.append(vae_encoder)
    if audio_vae is not None:
        extra_mods.append(audio_vae)
    register_module_numeric_buffers(extra_mods, core_storage=core_storage)

    # 9. Lockstep 4-rank warmup and CUDA graph capture.
    stream = torch.cuda.Stream(device=torch_device)
    graph_pool = torch.cuda.graph_pool_handle() if core_storage is None else core_storage.graph_pool.id
    graphs: dict[str, torch.cuda.CUDAGraph] = {}

    if core_storage is not None:
        with torch.cuda.use_mem_pool(core_storage.cublas_workspace_pool(), device=torch_device):
            with torch.cuda.stream(stream):
                _a = torch.empty((16, 16), dtype=torch.bfloat16, device=torch_device)
                _ = torch.mm(_a, _a)
                _a8 = torch.zeros((16, 16), dtype=torch.float8_e4m3fn, device=torch_device)
                _s = torch.ones((16, 1), dtype=torch.float32, device=torch_device)
                _ = torch._scaled_mm(_a8, _a8.t(), scale_a=_s, scale_b=_s.t(), out_dtype=torch.bfloat16)
                del _a, _a8, _s
            stream.synchronize()

    capture_order = sorted(
        forwards.keys(),
        key=lambda k: (
            0 if signatures[k].kind == "diffusion_denoise"
            else 1 if signatures[k].kind == "diffusion_decode"
            else 2 if signatures[k].kind == "vision"
            else 3,
            -denoisers_by_profile[signatures[k].token_capacity][2].local_rows
            if signatures[k].kind == "diffusion_denoise"
            else -signatures[k].token_capacity,
            k,
        ),
    )

    def _sample_for(name: str) -> tuple[_VideoVariantSpec, int]:
        sig = signatures[name]
        if sig.kind == "diffusion_decode":
            return decode_variants[name], text_buckets[0]
        if sig.kind == "diffusion_denoise":
            return variant_by_profile[sig.token_capacity], text_buckets[0]
        return variants[0], sig.token_capacity

    denoise_names = [k for k in capture_order if signatures[k].kind == "diffusion_denoise"]
    decode_names = [k for k in capture_order if signatures[k].kind == "diffusion_decode"]
    vision_names = [k for k in capture_order if signatures[k].kind == "vision"]
    encode_names = [k for k in capture_order if signatures[k].kind == "diffusion_encode"]

    warmup_names: list[str] = []
    if denoise_names:
        warmup_names.append(denoise_names[-1])
        chunk_hit = next(
            (
                k
                for k in reversed(denoise_names[:-1])
                if denoisers_by_profile[signatures[k].token_capacity][2].ctx.total_rows >= 65536
                and not isinstance(denoisers_by_profile[signatures[k].token_capacity][2], Magi2UniversalVideoAudioDenoiser)
            ),
            denoise_names[-2] if len(denoise_names) > 1 else None,
        )
        if chunk_hit is not None and chunk_hit not in warmup_names:
            warmup_names.append(chunk_hit)
        univ_hit = next(
            (
                k
                for k in reversed(denoise_names)
                if isinstance(denoisers_by_profile[signatures[k].token_capacity][2], Magi2UniversalVideoAudioDenoiser)
            ),
            None,
        )
        if univ_hit is not None and univ_hit not in warmup_names:
            warmup_names.append(univ_hit)
    seen_res: dict[tuple[int, int], str] = {}
    for k in decode_names:
        v = decode_variants[k]
        key = (v.width, v.height)
        prev = seen_res.get(key)
        if prev is None:
            seen_res[key] = k
        else:
            pv = decode_variants[prev]
            better_dur = (v.seconds >= 5 and (pv.seconds < 5 or v.seconds < pv.seconds)) or (
                pv.seconds < 5 and v.seconds > pv.seconds
            )
            if better_dur or (v.seconds == pv.seconds and v.fps > pv.fps):
                seen_res[key] = k
    warmup_names.extend(seen_res.values())
    half_fps_warmup = next(
        (k for k in reversed(decode_names) if decode_variants[k].fps < 20.0 and k not in warmup_names),
        None,
    )
    if half_fps_warmup is not None:
        warmup_names.append(half_fps_warmup)
    warmup_names.extend(vision_names)
    warmup_names.extend(encode_names)

    with torch.no_grad(), torch.cuda.device(torch_device):
        # Prime every unique b12x DMA plan shape across denoise, vision, and encode.
        # Synchronize & release transient allocations per shape so large `lr` buffers never pile up in the transient pool!
        with load_ctx():
            with torch.cuda.stream(stream):
                _ = comm.all_reduce(torch.zeros((8, 128), dtype=torch.float32, device=torch_device))
            stream.synchronize()
        for lr in sorted({d.local_rows for d in all_denoisers}):
            with load_ctx():
                with torch.cuda.stream(stream):
                    _q8 = torch.zeros((lr, 64, 64), dtype=torch.bfloat16, device=torch_device)
                    _q8 = comm.seq_to_head(_q8, head_first=True)
                    del _q8
                    _q_out = torch.zeros((16, lr * world_size, 128), dtype=torch.bfloat16, device=torch_device)
                    _q_out = comm.head_to_seq(_q_out, head_first=True)
                    del _q_out
                    _aw = torch.zeros((8, lr * world_size, 66), dtype=torch.bfloat16, device=torch_device)
                    _aw = comm.head_to_seq(_aw, head_first=True)
                    del _aw
                    _kv = torch.zeros((lr, 8, 192), dtype=torch.bfloat16, device=torch_device)
                    _kv = comm.seq_to_head(_kv, head_first=True)
                    del _kv
                    _sc = torch.zeros((lr // 128, 72), dtype=torch.float32, device=torch_device)
                    _sc = comm.all_gather_rows(_sc)
                    del _sc
                    _m = torch.zeros((lr, 16, 512), dtype=torch.bfloat16, device=torch_device)
                    _m = comm.seq_to_head(_m, head_first=True)
                    _m = comm.head_to_seq(_m, head_first=True)
                    del _m
                    _ms = torch.zeros((lr, 16, 258), dtype=torch.bfloat16, device=torch_device)
                    _ms = comm.seq_to_head(_ms, head_first=True)
                    del _ms
                    _mo = torch.zeros((1, lr * world_size, 264), dtype=torch.bfloat16, device=torch_device)
                    _mo = comm.head_to_seq(_mo, head_first=True)
                    del _mo
                    _o = torch.zeros((lr, AUDIO_LATENT_CHANNELS), dtype=torch.float32, device=torch_device)
                    _o = comm.all_gather_rows(_o)
                    del _o
                stream.synchronize()
            torch.cuda.empty_cache()
        with load_ctx():
            with torch.cuda.stream(stream):
                for cap in VISION_PATCH_CAPACITIES:
                    _ = comm.all_reduce(torch.zeros((cap, 1152), dtype=torch.bfloat16, device=torch_device))
                    _ = comm.all_reduce(torch.zeros((cap // 4, TEXT_EMBED_DIM), dtype=torch.bfloat16, device=torch_device))
                    _ = comm.all_reduce(torch.zeros((cap, VIDEO_LATENT_CHANNELS), dtype=torch.bfloat16, device=torch_device))
                for bucket in text_buckets:
                    _ = comm.all_reduce(torch.zeros((1, bucket, TEXT_EMBED_DIM), dtype=torch.bfloat16, device=torch_device))
            stream.synchronize()
        torch.cuda.empty_cache()
        dist.barrier(group=group)

        def _rss_gib() -> float:
            try:
                for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
                    if line.startswith("VmRSS:"):
                        return int(line.split()[1]) / (1 << 20)
            except Exception:
                pass
            return 0.0

        def _trim_host() -> None:
            gc.collect()
            try:
                ctypes.CDLL("libc.so.6").malloc_trim(0)
            except Exception:
                pass

        for idx, name in enumerate(warmup_names, 1):
            forward_mod = forwards[name]
            sample_v, sample_tok = _sample_for(name)
            _seed_buffers_for_capture(
                buffers,
                kind=signatures[name].kind,
                variant=sample_v,
                token_capacity=sample_tok,
                drop_idx=drop_idx,
                steps=params.steps,
            )
            if signatures[name].kind == "diffusion_denoise":
                # Exercise the Spark-Attn-Adaptive branch during warmup so every Triton kernel compiles cleanly.
                buffers.sparse_tau.fill_(1.40)
                buffers.sparse_tau_min.fill_(0.60)
                buffers.sparse_start_percent.fill_(0.0)
            dist.barrier(group=group)
            with load_ctx():
                with torch.cuda.stream(stream):
                    if signatures[name].kind == "diffusion_decode" and rank == 0:
                        _wp = torch.empty((9 << 30,), dtype=torch.uint8, device=torch_device)
                        del _wp
                    forward_mod()
                stream.synchronize()
            torch.cuda.empty_cache()
            dist.barrier(group=group)
            if rank == 0:
                free_b, _ = torch.cuda.mem_get_info(torch_device)
                print(
                    f"[magi2-export] warmup {idx}/{len(warmup_names)}: {name} "
                    f"(free={free_b/(1<<30):.2f} GiB rss={_rss_gib():.2f} GiB)",
                    flush=True,
                )
        torch.cuda.empty_cache()
        _trim_host()

        total_graphs = len(capture_order)
        max_local_rows = max((d.local_rows for d in all_denoisers), default=0)
        denoise_prime_bytes = max_local_rows * (4 * HIDDEN_SIZE + 8192 + 8256) * 2 + int(1.35 * (1 << 30))
        max_hw = max((v.width * v.height for v in variants), default=0)
        decode_prime_bytes = int(6.5 * (1 << 30)) if max_hw >= 720 * 960 else int(3.5 * (1 << 30))
        prime_bytes = ((max(denoise_prime_bytes, decode_prime_bytes) + (2 << 20) - 1) // (2 << 20)) * (2 << 20)
        pool_primed = False
        first_decode_logged = False
        use_recorded_template = (
            core_storage is not None
            and ModuleImages.current() is not None
        )
        for idx, name in enumerate(capture_order, 1):
            forward_mod = forwards[name]
            sample_v, sample_tok = _sample_for(name)
            _seed_buffers_for_capture(
                buffers,
                kind=signatures[name].kind,
                variant=sample_v,
                token_capacity=sample_tok,
                drop_idx=drop_idx,
                steps=params.steps,
            )
            dist.barrier(group=group)
            graph = (
                torch.cuda.CUDAGraph(keep_graph=True)
                if use_recorded_template
                else capture_graph(retain_graphs=config.retain_graphs)
            )
            with torch.cuda.graph(graph, pool=graph_pool, stream=stream):
                if not pool_primed:
                    _primed = torch.empty((prime_bytes,), dtype=torch.uint8, device=torch_device)
                    del _primed
                    pool_primed = True
                forward_mod()
            stream.synchronize()
            dist.barrier(group=group)

            if use_recorded_template:
                import flare_heliopause

                assert core_storage is not None
                images = ModuleImages.current()
                assert images is not None
                recorded_id = images.native.record_template(int(graph.raw_cuda_graph()), 0)
                ctx_handle, _ = flare_heliopause.current_context()
                pools = [core_storage.pool, core_storage.graph_pool]
                for attr in ("_cublas_workspace_pool", "_retained_pool"):
                    extra_pool = getattr(core_storage, attr, None)
                    if extra_pool is not None:
                        pools.append(extra_pool)
                recorded = RecordedExportGraph(
                    images.native,
                    recorded_id,
                    ctx_handle,
                    pools,
                    owners=(forward_mod,),
                )
                graph.reset()
                graphs[name] = recorded
            elif core_storage is not None:
                has_metadata = getattr(graph, "_flare_graph_metadata", None) is not None
                inst_flags = (
                    None
                    if (has_metadata or not config.retain_graphs)
                    else CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY
                )
                graph = record_export_graph(
                    graph,
                    core_storage,
                    owners=(forward_mod,),
                    instantiation_flags=inst_flags,
                )
                graphs[name] = graph
            else:
                if config.retain_graphs:
                    instantiate_graph(graph)
                graphs[name] = graph
            if idx % 10 == 0 or signatures[name].kind in ("diffusion_denoise", "diffusion_encode"):
                _trim_host()
            is_first_decode = signatures[name].kind == "diffusion_decode" and not first_decode_logged
            if is_first_decode:
                first_decode_logged = True
            if rank == 0 and (
                signatures[name].kind != "diffusion_decode"
                or is_first_decode
                or idx == total_graphs
                or idx % 12 == 0
            ):
                free_b, _ = torch.cuda.mem_get_info(torch_device)
                res_b = torch.cuda.memory_reserved(torch_device)
                alloc_b = torch.cuda.memory_allocated(torch_device)
                print(
                    f"[magi2-export] capture {idx}/{total_graphs}: {name} "
                    f"(free={free_b/(1<<30):.2f} GiB reserved={res_b/(1<<30):.2f} GiB "
                    f"alloc={alloc_b/(1<<30):.2f} GiB rss={_rss_gib():.2f} GiB)",
                    flush=True,
                )

        # Reset mutable buffers to clean zeros after warmup/capture.
        buffers.arena.backing.zero_()
        buffers.vision_state.clear()
        buffers.completion_records.zero_()
        buffers.video_output_slab.zero_()
        buffers.audio_output_slab.zero_()
        torch.cuda.synchronize(torch_device)
        dist.barrier(group=group)

    # 10. Build ModelContract, frontend assets (image + video), server_config, and PreparedModel.
    frontend, assets = _prepare_magi2_frontend_and_assets(
        dirs["text_encoder"],
        prompt_encoder=params.prompt_encoder,
    )
    vision_sigs = {name: sig for name, sig in signatures.items() if sig.kind == "vision"}
    diff_sigs = {name: sig for name, sig in signatures.items() if sig.kind.startswith("diffusion_")}

    vision_input_table = {"vision": contract_lib.vision_inputs(vision_input_fields)}
    diffusion_input_table = {
        "diffusion_encode": contract_lib.diffusion_inputs("diffusion_encode"),
        "diffusion_denoise": contract_lib.diffusion_inputs(
            "diffusion_denoise",
            core_parameters=_MAGI2_CORE_PARAMETERS,
        ),
        "diffusion_decode": contract_lib.diffusion_inputs("diffusion_decode"),
    }
    continuation = contract_lib.state_view("state_pool", layout.row_bytes)
    vision_contracts = contract_lib.graph_contracts(
        vision_sigs,
        vision_input_table,
        continuation=None,
        pending=None,
    )
    diff_contracts = contract_lib.graph_contracts(
        diff_sigs,
        diffusion_input_table,
        continuation=continuation,
        rows=1,
        outputs=graph_outputs,
    )
    iter_bounds = contract_lib.iteration_bounds(
        default_steps=params.steps,
        min_steps=1,
        max_steps=max(MAX_UNIPC_STEPS, params.steps),
    )
    model_contract = contract_lib.model_contract(
        vocabulary=0,
        input_vocabulary=text_encoder.vocab_size,
        vision=dict(
            features_per_request=VISION_FEATURES_PER_REQUEST,
            max_images=VISION_MAX_IMAGES,
            patches_per_feature=VISION_PATCHES_PER_FEATURE,
            patch_capacities=list(VISION_PATCH_CAPACITIES),
            feature_slots=buffers.vision_state.feature_slots,
        ),
        page_tokens=0,
        page_tables=(),
        regions=(),
        graphs=[*vision_contracts, *diff_contracts],
        frontend=_magi2_frontend_contract(
            image_token_id=QWEN_IMAGE_TOKEN_ID,
            video_token_id=QWEN_VIDEO_TOKEN_ID,
        ),
        core_parameters=_MAGI2_CORE_PARAMETERS,
        iteration_bounds=iter_bounds,
    )
    identity_payload = f"mesmertech/MAGI-2-NVFP4:ref-v6-roofline-unipc2-8step-spark:{params.steps}:" + ",".join(
        f"{v.label}:{v.patch_tokens}" for v in variants
    )
    resolved_identity = hashlib.sha256(identity_payload.encode("utf-8")).hexdigest()
    server_config = diffusion_server_config(
        model_id="mesmertech/MAGI-2-NVFP4",
        identity=resolved_identity,
        model_contract=model_contract,
        max_sequence_tokens=MAX_INPUT_TEXT_TOKENS,
        state_rows=buffers.slots,
        frontend=frontend,
        assets=assets,
        max_active=config.max_active,
        served_names=(RECIPE.served_model_name,),
    )

    free_bytes, total_bytes = torch.cuda.mem_get_info(torch_device)
    memory_report = {
        "rank": rank,
        "world_size": world_size,
        "device": device_index,
        "pages": 0,
        "page_tokens": 0,
        "page_bytes": 0,
        "kv_bytes": 0,
        "state_rows": buffers.slots,
        "state_row_bytes": layout.row_bytes,
        "continuation_bytes": buffers.arena.backing.nbytes,
        "vision_feature_slots": buffers.vision_state.feature_slots,
        "vision_vit_bytes": buffers.vision_state.vit_features.nbytes,
        "vision_vae_bytes": buffers.vision_state.ref_latents.nbytes,
        "video_output_bytes": buffers.video_output_slab.nbytes,
        "audio_output_bytes": buffers.audio_output_slab.nbytes,
        "completion_output_bytes": buffers.completion_records.nbytes,
        "graphs": len(graphs),
        "variants": [v.label for v in variants],
        "text_buckets": list(text_buckets),
        "vision_patch_capacities": list(VISION_PATCH_CAPACITIES),
        "free_device_bytes": free_bytes,
        "total_device_bytes": total_bytes,
        "headroom_bytes": config.headroom_bytes,
    }

    session = DiffusionSession()
    session.freeze()
    scratch_zero_tensors: list[torch.Tensor] = []
    for d in all_denoisers:
        scratch_zero_tensors.extend((d.moe_tile_table, d.moe_total_tiles, d.moe_offsets_buf))
    export_zero = buffers.zero_ranges() + storage_ranges(scratch_zero_tensors)

    rebuild_weights = _declare_magi2_weights(vision_tp4, text_encoder, transformer, turbo_vae, vae_encoder, audio_vae)
    return PreparedModel(
        device=device_index,
        graphs=graphs,
        buffers=buffer_dict,
        signatures=signatures,
        max_active=config.max_active,
        session=session,
        server_config=server_config,
        memory_report=memory_report,
        forwards=forwards,
        export_zero_ranges=export_zero,
        rebuild_weights=rebuild_weights,
        resources=(
            dma_runtime,
            comm,
            buffers,
            vision_tp4,
            text_encoder,
            transformer,
            turbo_vae,
            vae_encoder,
            audio_vae,
            denoisers_by_profile,
            decoders,
            forwards,
            stream,
            graph_pool,
            session,
        ),
    )
