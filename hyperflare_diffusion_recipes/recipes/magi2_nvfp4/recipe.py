# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 NVFP4 4-GPU audio-video diffusion recipe declaration.

Imports no GPU, PyTorch, or Diffusers modules so CLI help, resolution, and
memory planning run offline without a CUDA runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import Any

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope, RecipeParameters, param
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_diffusion_recipes.parameters import (
    PROMPT_ENCODER_JINJA,
    DiffusionResolutionsParameters,
    estimate_diffusion_state_row_bytes,
)

DEFAULT_RESOLUTIONS = "896x512"
ALL_MAGI2_RESOLUTIONS = (
    "896x512,512x896,832x624,624x832,720x720,1120x480,"
    "1280x720,720x1280,1120x832,832x1120,960x960,1472x640"
)
DEFAULT_SECONDS = "5"
ALL_MAGI2_SECONDS = "3,5,10,15"
DEFAULT_FPS = "25"
ALL_MAGI2_FPS = "12.5,25"
SUPPORTED_MAGI2_FPS: tuple[float, ...] = (12.5, 25.0)
DEFAULT_STEPS = 8
MAX_UNIPC_STEPS = 32
DEFAULT_MAX_TEXT_TOKENS = 16384
MAX_TEXT_TOKENS = 16384
# Compact Tier-0 per-bucket T2V/I2V denoise graphs accept up to 512 extracted prompt tokens
# with zero reference padding (`ref_max = 0`), eliminating dead padding on T2V/I2V; requests with
# references or > 512 prompt tokens route automatically to Universal Tier 0.5 (65k) / Tier 1 (196k) / Tier 2 (460k).
TIER0_MAX_TEXT_TOKENS = 512
# Full multimodal Qwen3.5-27B input budget (up to MAGI-2's upstream MAX_PROMPT_TOKENS = 16,384).
MAX_INPUT_TEXT_TOKENS = 16384
ENCODE_TEXT_BUCKETS: tuple[int, ...] = (256, 512, 1024, 2048, 4096, 8192, 16384)
TEXT_EMBED_DIM = 5120
VAE_STRIDE_T = 4
VAE_STRIDE_H = 16
VAE_STRIDE_W = 16
VIDEO_LATENT_CHANNELS = 48
AUDIO_LATENT_CHANNELS = 64
AUDIO_SAMPLE_RATE = 44100
AUDIO_HOP_SAMPLES = 1024

# Vision & Reference conditioning geometry (matching Qwen3.5-27B + Wan2.2 VAE):
# - Qwen3.5 ViT uses 16x16 patches, 2x2 spatial merge (4 patches per merged ViT token),
#   position_side = 48 (2304 learned pos embeddings), and symmetric [-1, 1] normalization.
# - Wan2.2 VAE has spatial stride 16, so 1 Qwen 16x16 patch == 1 Wan2.2 VAE latent token!
# - Reference videos use decoupled dual-FPS conditioning matching upstream MAGI-2:
#   ~2 fps smart-resized frames for Qwen3.5 ViT + 12.5 fps full-res causal 3D Wan2.2 VAE.
VISION_PATCH_CAPACITIES: tuple[int, ...] = (512, 2048, 4096)
VISION_CANVAS_SIDES: MappingProxyType[int, int] = MappingProxyType({512: 512, 2048: 896, 4096: 1280})
VISION_FEATURES_PER_REQUEST = 7680
VISION_PATCHES_PER_FEATURE = 4
VISION_MAX_IMAGES = 2048
VISION_MIN_PIXELS = 32 * 32
VISION_MAX_PIXELS = 1024 * 1024
VISION_PIXEL_WIDTH = 1536  # 3 * 2 * 16 * 16
VISION_POSITION_EMBEDDINGS = 2304
QWEN_IMAGE_TOKEN_ID = 248056
QWEN_VIDEO_TOKEN_ID = 248057
# Video reference sampling (MAGI-2 uses 12.5 fps, <= 896x512 area, up to 750 frames = 60s -> 188 VAE latents).
REF_VIDEO_FPS = 12.5
REF_VIDEO_MIN_FRAMES = 2
REF_VIDEO_MAX_FRAMES = 750
REF_VIDEO_MIN_PIXELS = 65536
REF_VIDEO_MAX_PIXELS = 896 * 512
# Maximum clean reference image/video VAE latent tokens appended to DiT sequence:
# 344,064 tokens = full 60s @ 12.5 fps x 896x512 (192 x 56 x 32).
# Denoise graphs use 16 compact Tier-0 per-bucket T2V/I2V graphs (`ref_max = 0, max_text = 512`)
# plus 6 universal FPS-shared multimodal/long-prompt graphs:
# - Tier 0 (`profile = bucket_tokens`): zero ref padding, up to 512 prompt tokens (fastest T2V & I2V first_frame)
# - Tier 0.5 (`profile = 500_025 / 500_012`): universal 65,536-token graph (`v_active + ref <= 60,672`, 4k text)
# - Tier 1 (`profile = 1_000_025 / 1_000_012`): universal 196,608-token graph (`v_active + ref <= 179,456`, 16k text)
# - Tier 2 (`profile = 2_000_025 / 2_000_012`): universal 460,800-token graph (`v_active + ref <= 443,648`, 60s + 16k text)
MAX_REF_LATENT_TOKENS = 344_064
TOTAL_DIT_TOKEN_CAP = 460_800
UNIVERSAL_AUDIO_MAX = 656
UNIVERSAL_TIER0P5_TOTAL_ROWS = 65_536
UNIVERSAL_TIER0P5_MAX_TEXT = 4_096
UNIVERSAL_TIER0P5_V_REF_END = 60_672
UNIVERSAL_TIER1_TOTAL_ROWS = 196_608
UNIVERSAL_TIER1_V_REF_END = 179_456
UNIVERSAL_TIER2_TOTAL_ROWS = 460_800
UNIVERSAL_TIER2_V_REF_END = 443_648
UNIVERSAL_TIER0P5_PROFILE_25FPS = 500_025
UNIVERSAL_TIER0P5_PROFILE_12P5FPS = 500_012
UNIVERSAL_TIER1_PROFILE_25FPS = 1_000_025
UNIVERSAL_TIER1_PROFILE_12P5FPS = 1_000_012
UNIVERSAL_TIER2_PROFILE_25FPS = 2_000_025
UNIVERSAL_TIER2_PROFILE_12P5FPS = 2_000_012
REF_TIER_BASE = 0
REF_TIER_MED = 65_536
REF_TIER_PROFILE_STRIDE = 1_000_000
MAX_REF_ITEMS = 256
MAX_FIRST_FRAME_TOKENS = 4096


def magi2_bucket_ref_max(bucket_tokens: int, max_text_tokens: int = DEFAULT_MAX_TEXT_TOKENS) -> int:
    """Maximum reference VAE latent tokens supported by a denoise bucket within `UNIVERSAL_TIER2_V_REF_END`."""
    del max_text_tokens
    avail = UNIVERSAL_TIER2_V_REF_END - int(bucket_tokens)
    return min(MAX_REF_LATENT_TOKENS, max(REF_TIER_BASE, avail))


def parse_seconds_catalog(value: str | int) -> tuple[int, ...]:
    """Parse `--seconds` (`"5"` or comma-separated `"3,5,10,15"`) into validated unique integer durations."""
    if isinstance(value, int):
        raw = (str(value),)
    else:
        raw = tuple(part.strip() for part in str(value).split(",") if part.strip())
    if not raw:
        raise UsageError("--seconds requires at least one integer duration between 2 and 15")
    parsed: list[int] = []
    seen: set[int] = set()
    for part in raw:
        try:
            sec = int(part)
        except ValueError as exc:
            raise UsageError(f"invalid --seconds entry {part!r}; expected integer seconds in 2..15") from exc
        if not 2 <= sec <= 15:
            raise UsageError(f"--seconds entry {sec} out of supported range 2..15")
        if sec not in seen:
            seen.add(sec)
            parsed.append(sec)
    return tuple(parsed)


def parse_fps_catalog(value: str | int | float) -> tuple[float, ...]:
    """Parse `--fps` (`"25"`, `"12.5"`, or comma-separated `"12.5,25"`) into validated unique frame rates."""
    if isinstance(value, (int, float)):
        raw = (str(value),)
    else:
        raw = tuple(part.strip() for part in str(value).split(",") if part.strip())
    if not raw:
        raise UsageError("--fps requires at least one supported frame rate (12.5 or 25)")
    parsed: list[float] = []
    seen: set[float] = set()
    for part in raw:
        try:
            val = float(part)
        except ValueError as exc:
            raise UsageError(f"invalid --fps entry {part!r}; supported rates are 12.5 and 25") from exc
        canonical = next((s for s in SUPPORTED_MAGI2_FPS if math.isclose(val, s, rel_tol=0.0, abs_tol=1e-6)), None)
        if canonical is None:
            raise UsageError(f"--fps entry {part!r} unsupported; MAGI-2 supports 12.5 and 25 fps")
        if canonical not in seen:
            seen.add(canonical)
            parsed.append(canonical)
    return tuple(parsed)


def magi2_fps_rate_hz(fps: float) -> int:
    """Encode logical video frame rate into Helios's `OutputBinding.rate_hz` (`u32`).

    Integer rates (`<= 1000`) are stored verbatim (`25 -> 25`).
    Half-rate fractional video (`12.5 fps`, frame-doubled into 25 fps NV12 for NVENC) is
    encoded in millihertz (`12_500`), which Helios decodes as logical `12.5 fps` and NVENC `25 fps`.
    """
    fps_f = float(fps)
    if math.isclose(fps_f, 25.0, rel_tol=0.0, abs_tol=1e-6):
        return 25
    if math.isclose(fps_f, 12.5, rel_tol=0.0, abs_tol=1e-6):
        return 12_500
    raise UsageError(f"unsupported MAGI-2 fps {fps!r}; expected 12.5 or 25")


def magi2_fps_label(fps: float) -> str:
    """Short filesystem/graph identifier for a MAGI-2 frame rate (`'25fps'` or `'12p5fps'`)."""
    fps_f = float(fps)
    if math.isclose(fps_f, 25.0, rel_tol=0.0, abs_tol=1e-6):
        return "25fps"
    if math.isclose(fps_f, 12.5, rel_tol=0.0, abs_tol=1e-6):
        return "12p5fps"
    return f"{fps_f:g}fps".replace(".", "p")


def magi2_bucket_key(width: int, height: int, seconds: int, fps: float = 25.0) -> tuple[str, int, float]:
    """Group aspect ratios of the same resolution tier, duration, and fps into one shared denoise graph bucket."""
    tier = "540p" if width * height <= 650_000 else "720p"
    return (tier, int(seconds), float(fps))

# Exact MAGI-2 conditioning rules prefix; Helios renders this via PROMPT_JINJA.
MAGI2_RULES_HEADER = (
    "以下是本次请求的参考素材。ref_N 是全局槽位编号；figure_N、video_N、\n"
    "audio_N 是各模态内的槽位编号。同一行两个编号指同一个参考槽位。\n"
    "请结合参考素材理解后面的 User Prompt。\n\n"
)
MAGI2_USER_PROMPT_MARKER = "User Prompt:\n"
MAGI2_RULES_PREFIX = MAGI2_RULES_HEADER + MAGI2_USER_PROMPT_MARKER

_ESC_RULES_HEADER = MAGI2_RULES_HEADER.replace("\\", "\\\\").replace("\n", "\\n").replace("'", "\\'")
_ESC_USER_MARKER = MAGI2_USER_PROMPT_MARKER.replace("\\", "\\\\").replace("\n", "\\n").replace("'", "\\'")

# Supports BOTH plain string content (T2V via `render_prompt` -> identical to MAGI2_RULES_PREFIX + prompt)
# AND multimodal content lists (reference images/videos + first_frame via `render_chat`).
MAGI2_CHAT_TEMPLATE = (
    "{%- for message in messages -%}"
    "{{- '<|im_start|>' + message.role + '\\n' -}}"
    "{%- if message.role == 'user' -%}"
    "{{- '" + _ESC_RULES_HEADER + "' -}}"
    "{%- if message.content is string -%}"
    "{{- '" + _ESC_USER_MARKER + "' + message.content -}}"
    "{%- else -%}"
    "{%- for item in message.content -%}"
    "{%- if item.type == 'image_url' or item.type == 'image' or 'image' in item or 'image_url' in item -%}"
    "{{- '<|vision_start|><|image_pad|><|vision_end|>' -}}"
    "{%- elif item.type == 'video_url' or item.type == 'video' or 'video' in item or 'video_url' in item -%}"
    "{{- '<|vision_start|><|video_pad|><|vision_end|>' -}}"
    "{%- elif 'text' in item -%}"
    "{{- item.text -}}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- endif -%}"
    "{%- else -%}"
    "{{- message.content -}}"
    "{%- endif -%}"
    "{{- '<|im_end|>\\n' -}}"
    "{%- endfor -%}"
)

# Total disk bytes across NVFP4 DiT (272.25 GB) + Qwen3.5-27B (55.59 GB) + VAEs (3.8 GB).
_MAGI2_NVFP4_STORED_BYTES = 331_640_000_000
# Resident 4-GPU aggregate device bytes with lossless NVFP4-CSF + Rank-3-only text_embedder:
# 4 * ~68 GiB DiT + 4 * 6.6 GiB FP8 Qwen3.5 + 1.0 GiB VAEs.
_MAGI2_NVFP4_DEVICE_BYTES = 300_000_000_000


def magi2_video_geometry(width: int, height: int, seconds: int, fps: float) -> dict[str, Any]:
    """Compute exact MAGI-2 latent, decoded frame, NVENC output frame, and audio sample counts."""
    fps_f = float(fps)
    tail = 1 if math.isclose(fps_f, 25.0, rel_tol=0.0, abs_tol=1e-6) else 0
    raw_frames = seconds * fps_f
    snapped = round(raw_frames) if math.isclose(raw_frames, round(raw_frames), rel_tol=0.0, abs_tol=1e-6) else raw_frames
    video_latents = max(1, math.ceil((snapped - 1 - tail) / VAE_STRIDE_T) + 1)
    decoded_frames = 1 + VAE_STRIDE_T * (video_latents - 1)
    saved_frames = decoded_frames + tail
    frame_repeat = 2 if math.isclose(fps_f, 12.5, rel_tol=0.0, abs_tol=1e-6) else 1
    output_frames = saved_frames * frame_repeat
    clip_seconds = saved_frames / fps_f
    audio_latents = max(1, math.ceil(clip_seconds * AUDIO_SAMPLE_RATE / AUDIO_HOP_SAMPLES))
    audio_samples = audio_latents * AUDIO_HOP_SAMPLES
    lat_h = height // VAE_STRIDE_H
    lat_w = width // VAE_STRIDE_W
    video_tokens = video_latents * lat_h * lat_w
    return {
        "width": width,
        "height": height,
        "fps": fps_f,
        "rate_hz": magi2_fps_rate_hz(fps_f),
        "tail_frames": tail,
        "frame_repeat": frame_repeat,
        "video_latents": video_latents,
        "decoded_frames": decoded_frames,
        "saved_frames": saved_frames,
        "output_frames": output_frames,
        "audio_latents": audio_latents,
        "audio_samples": audio_samples,
        "lat_h": lat_h,
        "lat_w": lat_w,
        "video_tokens": video_tokens,
        "patch_tokens": video_tokens + audio_latents,
    }


_DEFAULT_GEOM = magi2_video_geometry(896, 512, 5, parse_fps_catalog(DEFAULT_FPS)[0])
_DEFAULT_STATE_ROW_BYTES = estimate_diffusion_state_row_bytes(
    prompt_shape=(DEFAULT_MAX_TEXT_TOKENS, TEXT_EMBED_DIM),
    latent_shape=(_DEFAULT_GEOM["patch_tokens"], AUDIO_LATENT_CHANNELS),
    prompt_dtype="bfloat16",
    latent_dtype="float32",
)


@dataclass(frozen=True)
class Magi2NVFP4Parameters(RecipeParameters):
    """Preparation parameters for 4-GPU MAGI-2 NVFP4 audio-video serving."""

    resolutions: DiffusionResolutionsParameters = DiffusionResolutionsParameters(
        catalog=DEFAULT_RESOLUTIONS,
        spatial_multiple=16,
        min_side=480,
        max_side=1472,
    )
    seconds: str = param(
        DEFAULT_SECONDS,
        flag="--seconds",
        group="diffusion options",
        metavar="S[,S...]",
        value_type=str,
        manifest_key="video_seconds",
        dict_key="video_seconds",
        scope=ParameterScope.COMBINE,
        repro_always=True,
        help="clip duration(s) in seconds for prepared video variants, e.g. '5' or '3,5,10,15' (default: 5)",
        status_label=lambda v: f"{v}s clip",
    )
    fps: str = param(
        DEFAULT_FPS,
        flag="--fps",
        group="diffusion options",
        metavar="FPS[,FPS...]",
        value_type=str,
        manifest_key="video_fps",
        dict_key="video_fps",
        scope=ParameterScope.COMBINE,
        repro_always=True,
        help="output video frame rate(s): '25', '12.5', or '12.5,25' (default: 25)",
        status_label=lambda v: f"{v} fps",
    )
    steps: int = param(
        DEFAULT_STEPS,
        flag="--steps",
        group="diffusion options",
        metavar="N",
        value_type=int,
        min_value=1,
        max_value=MAX_UNIPC_STEPS,
        manifest_key="diffusion_steps",
        dict_key="diffusion_steps",
        scope=ParameterScope.COMBINE,
        repro_always=True,
        help="default UniPC-BH2 (order=2) denoising steps (default: 8, runtime 1..=32)",
        status_label=lambda v: f"steps {v}",
    )
    max_text_tokens: int = param(
        DEFAULT_MAX_TEXT_TOKENS,
        flag="--max-text-tokens",
        group="diffusion options",
        metavar="N",
        value_type=int,
        min_value=128,
        max_value=MAX_TEXT_TOKENS,
        multiple_of=64,
        manifest_key="max_text_tokens",
        dict_key="max_text_tokens",
        scope=ParameterScope.COMBINE,
        repro_always=True,
        help="maximum chat-templated prompt tokens encoded by Qwen3.5-27B layer 61",
        status_label=lambda v: f"max text tokens {v}",
    )
    prompt_encoder: str = param(
        PROMPT_ENCODER_JINJA,
        cli=False,
        manifest_key="prompt_encoder",
        dict_key="prompt_encoder",
        scope=ParameterScope.COMBINE,
    )

    def parsed_seconds(self) -> tuple[int, ...]:
        return parse_seconds_catalog(self.seconds)

    def parsed_fps(self) -> tuple[float, ...]:
        return parse_fps_catalog(self.fps)

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        parse_seconds_catalog(self.seconds)
        parse_fps_catalog(self.fps)
        if self.prompt_encoder != PROMPT_ENCODER_JINJA:
            raise UsageError(
                f"magi2-nvfp4 requires prompt_encoder={PROMPT_ENCODER_JINJA!r}, got {self.prompt_encoder!r}"
            )


def prepare(
    snapshot,
    plan,
    *,
    compile_forwards,
    kernel_cache,
    progress,
    retain_graphs=False,
    core_storage=None,
    ranks=None,
):
    """Prepare 4-GPU captured ENCODE, DENOISE, and DECODE graphs for MAGI-2 NVFP4."""
    from ignition.preparation.rank_group import prepare_group
    from .bootstrap import PreparationConfig, prepare_rank

    if plan.world_size != 4:
        raise ValueError(f"MAGI-2 NVFP4 preparation requires 4 GPUs (world_size=4), got {plan.world_size}")
    kwargs = common_preparation_kwargs(
        plan, compile_forwards=compile_forwards, kernel_cache=kernel_cache, retain_graphs=retain_graphs
    )
    # ignition.cli.environment.apply() pins CUDA_VISIBLE_DEVICES to the selected GPUs as local 0..world_size-1.
    devices = tuple(range(plan.world_size))
    config = PreparationConfig(devices=devices, **kwargs)
    return prepare_group(
        snapshot,
        config,
        prepare_rank,
        progress=progress,
        core_storage=core_storage,
        ranks=ranks,
        checkpoint=plan.checkpoint,
    )


def usage(prepared):
    """Report per-rank device memory usage after 4-GPU preparation."""
    if isinstance(prepared.memory_report, dict) and "ranks" in prepared.memory_report:
        return tuple(
            RankUsage(report["pages"], report["free_device_bytes"])
            for report in prepared.memory_report["ranks"]
        )
    return (RankUsage(prepared.memory_report["pages"], prepared.memory_report["free_device_bytes"]),)


RECIPE = Recipe(
    name="magi2_nvfp4",
    served_model_name="MAGI-2-NVFP4",
    prepare=prepare,
    usage=usage,
    sampling_defaults=None,
    checkpoints=(
        Checkpoint(
            alias="magi2-nvfp4",
            repository="mesmertech/MAGI-2-NVFP4",
            revision="main",
            architecture="Magi2NVFP4Model",
            stored_bytes=_MAGI2_NVFP4_STORED_BYTES,
            device_bytes=_MAGI2_NVFP4_DEVICE_BYTES,
            served_model_name="MAGI-2-NVFP4",
        ),
    ),
    context=MAX_INPUT_TEXT_TOKENS,
    page_tokens=0,
    parameters=Magi2NVFP4Parameters(
        max_concurrency=1,
        max_concurrency_limit=2,
        prefill_chunk=DEFAULT_MAX_TEXT_TOKENS,
    ),
    ranks=MappingProxyType(
        {
            4: RankCosts(state_row_bytes=_DEFAULT_STATE_ROW_BYTES, page_bytes=0, graph_bytes=4 << 30),
        }
    ),
)
