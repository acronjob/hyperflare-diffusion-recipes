# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-safe TurboVAED video decoder and decoder-only EAR-VAE audio decoder for MAGI-2.

Both decoders pack their final parameters into persistent device storage when
exporting (`persistent_empty`), keep all normalization statistics on device,
and fold `weight_norm` into plain Conv1d/ConvTranspose1d weights so there are
zero host-device transfers or dynamic hooks inside captured DECODE graphs.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional, Tuple, Union

from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.modeling_utils import ModelMixin
from ignition.preparation.persistent import persistent_empty
from safetensors.torch import load_file
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import remove_weight_norm, weight_norm

from .kernels import rgb_f32_to_bt709_nv12_u8_into, turbo_rmsnorm_act_5d


def _move_persistent(module: nn.Module, device: torch.device, dtype: Optional[torch.dtype] = None) -> None:
    """Move all parameters and buffers of `module` into persistent CUDA storage."""
    for sub in module.modules():
        for name, param in list(sub._parameters.items()):
            if param is None:
                continue
            target_dtype = dtype if (dtype is not None and param.is_floating_point()) else param.dtype
            src = param.detach().to(device=device, dtype=target_dtype).contiguous()
            dst = persistent_empty(src.shape, target_dtype, device)
            dst.copy_(src)
            sub._parameters[name] = nn.Parameter(dst, requires_grad=False)
        for name, buf in list(sub._buffers.items()):
            if buf is None:
                continue
            target_dtype = dtype if (dtype is not None and buf.is_floating_point()) else buf.dtype
            src = buf.detach().to(device=device, dtype=target_dtype).contiguous()
            dst = persistent_empty(src.shape, target_dtype, device)
            dst.copy_(src)
            sub._buffers[name] = dst


# ---------------------------------------------------------------------------
# Turbo-VAED Video Decoder (CUDA-graph-safe)
# ---------------------------------------------------------------------------

_ACT2CLS = {
    "swish": nn.SiLU,
    "silu": nn.SiLU,
    "mish": nn.Mish,
    "gelu": nn.GELU,
    "relu": nn.ReLU,
}


def _get_act(act_fn: str) -> nn.Module:
    return _ACT2CLS[act_fn.lower()]()


def _turbo_unpatchify(x: torch.Tensor, patch_size: int) -> torch.Tensor:
    if patch_size == 1:
        return x
    b, c_patches, f, h, w = x.shape
    c = c_patches // (patch_size * patch_size)
    x = x.view(b, c, patch_size, patch_size, f, h, w)
    x = x.permute(0, 1, 4, 5, 3, 6, 2).contiguous()
    return x.view(b, c, f, h * patch_size, w * patch_size)


class _TurboRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float, elementwise_affine: bool = True) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim)) if elementwise_affine else None

    def forward(self, x: torch.Tensor, inplace: bool = False, act_kind: Optional[str] = None) -> torch.Tensor:
        if x.ndim == 5 and x.shape[0] == 1 and self.weight is None:
            return turbo_rmsnorm_act_5d(x, eps=self.eps, act_kind=act_kind, inplace=inplace)
        input_dtype = x.dtype
        variance = x.to(torch.float32).pow(2).mean(1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        if self.weight is not None:
            if self.weight.dtype in (torch.float16, torch.bfloat16):
                x = x.to(self.weight.dtype)
            x = x * self.weight
        else:
            x = x.to(input_dtype)
        if act_kind == "relu":
            x = F.relu(x, inplace=True)
        elif act_kind == "silu":
            x = F.silu(x, inplace=True)
        return x


class _TurboConv2dSplitUpsampler(nn.Module):
    def __init__(
        self,
        in_channels: int,
        kernel_size: Union[int, Tuple[int, int]] = 3,
        stride: Union[int, Tuple[int, int]] = 1,
        padding_mode: str = "zeros",
    ) -> None:
        super().__init__()
        self.stride = stride if isinstance(stride, tuple) else (stride, stride)
        ks = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=ks, stride=1, padding=(ks[0] // 2, ks[1] // 2), padding_mode=padding_mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.pixel_shuffle(self.conv(x), self.stride[0])


class _TurboConv3d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, Tuple[int, int, int]] = 3,
        stride: Union[int, Tuple[int, int, int]] = 1,
        dilation: Union[int, Tuple[int, int, int]] = 1,
        groups: int = 1,
        padding_mode: str = "zeros",
        is_causal: bool = False,
    ) -> None:
        super().__init__()
        ks = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size, kernel_size)
        dil = dilation if isinstance(dilation, tuple) else (dilation, 1, 1)
        st = stride if isinstance(stride, tuple) else (stride, stride, stride)
        self.kernel_size = ks
        self.conv = nn.Conv3d(
            in_channels, out_channels, ks, stride=st, dilation=dil, groups=groups,
            padding=(0, ks[1] // 2, ks[2] // 2), padding_mode=padding_mode,
        )

    def forward_slabbed(
        self,
        x: torch.Tensor,
        *,
        norm: Optional[nn.Module] = None,
        act_kind: Optional[str] = None,
        add_into: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply optional per-frame RMSNorm + activation + Conv3d in 4-frame temporal slabs.

        Avoids allocating a full 5D normalized/activated copy (saves 2+ GiB at 720p) and,
        when `add_into` is supplied, accumulates directly into the residual tensor.
        """
        kt = self.kernel_size[0]
        pad_n = (kt - 1) // 2 if kt > 1 else 0
        t_out = x.shape[2]
        in_bytes = int(x.numel()) * int(x.element_size())
        use_slab = (
            kt > 1
            and t_out >= 16
            and in_bytes > (256 << 20)
            and self.conv.stride[0] == 1
            and self.conv.dilation[0] == 1
        )
        if not use_slab:
            if norm is not None:
                h = norm(x, inplace=False, act_kind=act_kind)
            else:
                h = x
                if act_kind == "relu":
                    h = F.relu(h, inplace=False)
                elif act_kind == "silu":
                    h = F.silu(h, inplace=False)
            if kt > 1:
                h = torch.cat([h[:, :, :1].repeat(1, 1, pad_n, 1, 1), h, h[:, :, -1:].repeat(1, 1, pad_n, 1, 1)], dim=2)
            y = self.conv(h)
            if add_into is not None:
                return add_into.add_(y)
            return y

        out = (
            add_into
            if add_into is not None
            else torch.empty((x.shape[0], self.conv.out_channels, t_out, x.shape[3], x.shape[4]), dtype=x.dtype, device=x.device)
        )
        step = 8
        for t0 in range(0, t_out, step):
            t1 = min(t_out, t0 + step)
            parts = []
            left_start = t0 - pad_n
            if left_start < 0:
                parts.append(x[:, :, :1].repeat(1, 1, -left_start, 1, 1))
                left_start = 0
            right_end = t1 + pad_n
            extra_right = max(0, right_end - t_out)
            right_end = min(t_out, right_end)
            parts.append(x[:, :, left_start:right_end])
            if extra_right > 0:
                parts.append(x[:, :, -1:].repeat(1, 1, extra_right, 1, 1))
            slab = parts[0].clone() if (len(parts) == 1 and norm is not None) else (parts[0] if len(parts) == 1 else torch.cat(parts, dim=2))
            if norm is not None:
                slab = norm(slab, inplace=True, act_kind=act_kind)
            elif act_kind == "relu":
                slab = F.relu(slab, inplace=True)
            elif act_kind == "silu":
                slab = F.silu(slab, inplace=True)
            y_slab = self.conv(slab)
            if add_into is not None:
                out[:, :, t0:t1].add_(y_slab)
            else:
                out[:, :, t0:t1].copy_(y_slab)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_slabbed(x)


class _TurboDWConv3d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, Tuple[int, int, int]] = 3,
        stride: Union[int, Tuple[int, int, int]] = 1,
        dilation: Union[int, Tuple[int, int, int]] = 1,
        padding_mode: str = "zeros",
        is_causal: bool = True,
    ) -> None:
        super().__init__()
        ks = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size, kernel_size)
        dil = dilation if isinstance(dilation, tuple) else (dilation, 1, 1)
        st = stride if isinstance(stride, tuple) else (stride, stride, stride)
        self.kernel_size = ks
        pad = (0, ks[1] // 2, ks[2] // 2)
        self.depthwise_conv = nn.Conv3d(in_channels, in_channels, ks, stride=st, dilation=dil, groups=in_channels, padding=pad, padding_mode=padding_mode)
        self.pointwise_conv = nn.Conv3d(in_channels, out_channels, kernel_size=1)

    def forward_slabbed(
        self,
        x: torch.Tensor,
        *,
        norm: Optional[nn.Module] = None,
        act_kind: Optional[str] = None,
        add_into: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        kt = self.kernel_size[0]
        pad_n = (kt - 1) // 2 if kt > 1 else 0
        t_out = x.shape[2]
        in_bytes = int(x.numel()) * int(x.element_size())
        use_slab = (
            kt > 1
            and t_out >= 16
            and in_bytes > (256 << 20)
            and self.depthwise_conv.stride[0] == 1
            and self.depthwise_conv.dilation[0] == 1
        )
        if not use_slab:
            if norm is not None:
                h = norm(x, inplace=False, act_kind=act_kind)
            else:
                h = x
                if act_kind == "relu":
                    h = F.relu(h, inplace=False)
                elif act_kind == "silu":
                    h = F.silu(h, inplace=False)
            if kt > 1:
                h = torch.cat([h[:, :, :1].repeat(1, 1, pad_n, 1, 1), h, h[:, :, -1:].repeat(1, 1, pad_n, 1, 1)], dim=2)
            y = self.pointwise_conv(self.depthwise_conv(h))
            if add_into is not None:
                return add_into.add_(y)
            return y

        out = (
            add_into
            if add_into is not None
            else torch.empty((x.shape[0], self.pointwise_conv.out_channels, t_out, x.shape[3], x.shape[4]), dtype=x.dtype, device=x.device)
        )
        step = 8
        for t0 in range(0, t_out, step):
            t1 = min(t_out, t0 + step)
            parts = []
            left_start = t0 - pad_n
            if left_start < 0:
                parts.append(x[:, :, :1].repeat(1, 1, -left_start, 1, 1))
                left_start = 0
            right_end = t1 + pad_n
            extra_right = max(0, right_end - t_out)
            right_end = min(t_out, right_end)
            parts.append(x[:, :, left_start:right_end])
            if extra_right > 0:
                parts.append(x[:, :, -1:].repeat(1, 1, extra_right, 1, 1))
            slab = parts[0].clone() if (len(parts) == 1 and norm is not None) else (parts[0] if len(parts) == 1 else torch.cat(parts, dim=2))
            if norm is not None:
                slab = norm(slab, inplace=True, act_kind=act_kind)
            elif act_kind == "relu":
                slab = F.relu(slab, inplace=True)
            elif act_kind == "silu":
                slab = F.silu(slab, inplace=True)
            y_slab = self.pointwise_conv(self.depthwise_conv(slab))
            if add_into is not None:
                out[:, :, t0:t1].add_(y_slab)
            else:
                out[:, :, t0:t1].copy_(y_slab)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_slabbed(x)


class _TurboResNet3d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: Optional[int] = None,
        eps: float = 1e-6,
        non_linearity: str = "swish",
        is_causal: bool = True,
        is_upsampler_modified: bool = False,
        is_dw_conv: bool = False,
        dw_kernel_size: int = 3,
    ) -> None:
        super().__init__()
        out_channels = out_channels or in_channels
        self.nonlinearity = _get_act(non_linearity)
        self.replace_nonlinearity = _get_act("relu")
        self.is_upsampler_modified = is_upsampler_modified
        conv_cls = _TurboDWConv3d if is_dw_conv else _TurboConv3d
        ks = dw_kernel_size if is_dw_conv else 3
        self.norm1 = _TurboRMSNorm(in_channels, eps=1e-8, elementwise_affine=False)
        self.conv1 = conv_cls(in_channels, out_channels, kernel_size=ks, is_causal=is_causal)
        self.norm2 = _TurboRMSNorm(out_channels, eps=1e-8, elementwise_affine=False)
        self.conv2 = conv_cls(out_channels, out_channels, kernel_size=ks, is_causal=is_causal)
        self.norm3 = None
        self.conv_shortcut = None
        if in_channels != out_channels:
            self.norm3 = _TurboRMSNorm(in_channels, eps=eps, elementwise_affine=False)
            self.conv_shortcut = conv_cls(in_channels, out_channels, kernel_size=1, stride=1, is_causal=is_causal)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        act1 = "relu" if self.is_upsampler_modified else ("silu" if isinstance(self.nonlinearity, nn.SiLU) else None)
        act2 = "silu" if isinstance(self.nonlinearity, nn.SiLU) else None
        if act1 is not None and act2 is not None:
            if self.norm3 is None and self.conv_shortcut is None:
                # Same-channel path: fuse norm+act into 4-frame slabs and accumulate conv2 into `inputs` in-place.
                h = self.conv1.forward_slabbed(inputs, norm=self.norm1, act_kind=act1)
                return self.conv2.forward_slabbed(h, norm=self.norm2, act_kind=act2, add_into=inputs)
            # Channel-changing path (e.g. up_blocks.3.conv_in: 128->64 @ 720p):
            # fuse norm1+act1+conv1, norm2+act2+conv2, and slabbed norm3+conv_shortcut directly into `h2`
            # so we NEVER allocate a duplicate full-size copy of `inputs`!
            h1 = self.conv1.forward_slabbed(inputs, norm=self.norm1, act_kind=act1)
            h2 = self.conv2.forward_slabbed(h1, norm=self.norm2, act_kind=act2)
            del h1
            t_len = inputs.shape[2]
            in_bytes = int(inputs.numel()) * int(inputs.element_size())
            step = 8 if (t_len >= 16 and in_bytes > (256 << 20)) else t_len
            for t0 in range(0, t_len, step):
                t1 = min(t_len, t0 + step)
                sc = inputs[:, :, t0:t1]
                if self.norm3 is not None:
                    sc = self.norm3(sc)
                if self.conv_shortcut is not None:
                    sc = self.conv_shortcut(sc)
                h2[:, :, t0:t1].add_(sc)
            return h2
        h = self.norm1(inputs)
        if self.is_upsampler_modified:
            h = F.relu(h, inplace=True)
        elif isinstance(self.nonlinearity, nn.SiLU):
            h = F.silu(h, inplace=True)
        else:
            h = self.nonlinearity(h)
        h = self.conv1(h)
        h = self.norm2(h, inplace=True)
        if isinstance(self.nonlinearity, nn.SiLU):
            h = F.silu(h, inplace=True)
        else:
            h = self.nonlinearity(h)
        h = self.conv2(h)
        if self.norm3 is not None:
            inputs = self.norm3(inputs)
        if self.conv_shortcut is not None:
            inputs = self.conv_shortcut(inputs)
        return h.add_(inputs)


class _WanUpsample(nn.Upsample):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x.float()).type_as(x)


class _WanResample(nn.Module):
    def __init__(self, dim: int, mode: str, upsample_out_dim: Optional[int] = None) -> None:
        super().__init__()
        self.mode = mode
        out_dim = dim // 2 if upsample_out_dim is None else upsample_out_dim
        if mode in ("upsample2d", "upsample3d"):
            self.resample = nn.Sequential(
                _WanUpsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                nn.Conv2d(dim, out_dim, 3, padding=1),
            )
            if mode == "upsample3d":
                self.time_conv = _TurboConv3d(dim, dim * 2, (3, 1, 1))
        else:
            self.resample = nn.Identity()

    def forward(self, x: torch.Tensor, is_first_chunk: bool = True) -> torch.Tensor:
        b, c, t, h, w = x.shape
        if self.mode == "upsample3d":
            x = self.time_conv(x)
            x = x.view(b, 2, c, t, h, w).permute(0, 2, 3, 1, 4, 5).reshape(b, c, t * 2, h, w)
            if is_first_chunk:
                x = x[:, :, 1:]
        b, c, t2, h, w = x.shape
        out_dim = self.resample[1].out_channels if self.mode in ("upsample2d", "upsample3d") else c
        out_bytes = b * out_dim * t2 * (h * 2) * (w * 2) * int(x.element_size())
        if t2 >= 16 and out_bytes > (256 << 20) and self.mode in ("upsample2d", "upsample3d"):
            out = torch.empty((b, out_dim, t2, h * 2, w * 2), dtype=x.dtype, device=x.device)
            for t0 in range(0, t2, 8):
                t1 = min(t2, t0 + 8)
                x_s = x[:, :, t0:t1].permute(0, 2, 1, 3, 4).reshape(b * (t1 - t0), c, h, w)
                y_s = self.resample(x_s)
                out[:, :, t0:t1].copy_(y_s.view(b, t1 - t0, out_dim, h * 2, w * 2).permute(0, 2, 1, 3, 4))
            return out
        x = x.permute(0, 2, 1, 3, 4).reshape(b * t2, c, h, w)
        x = self.resample(x)
        _, c2, h2, w2 = x.shape
        return x.view(b, t2, c2, h2, w2).permute(0, 2, 1, 3, 4).contiguous()


class _TurboMidBlock3d(nn.Module):
    def __init__(self, in_channels: int, num_layers: int, resnet_eps: float, is_causal: bool, is_dw_conv: bool, dw_kernel_size: int) -> None:
        super().__init__()
        self.resnets = nn.ModuleList([
            _TurboResNet3d(in_channels, in_channels, eps=resnet_eps, is_causal=is_causal, is_dw_conv=is_dw_conv, dw_kernel_size=dw_kernel_size)
            for _ in range(num_layers)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for r in self.resnets:
            x = r(x)
        return x


class _TurboUpBlock3d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_layers: int,
        resnet_eps: float,
        spatio_temporal_scale: bool,
        is_causal: bool,
        is_dw_conv: bool,
        dw_kernel_size: int,
        spatio_only: bool,
    ) -> None:
        super().__init__()
        self.conv_in = (
            _TurboResNet3d(in_channels, out_channels, eps=resnet_eps, is_causal=is_causal, is_dw_conv=is_dw_conv, dw_kernel_size=dw_kernel_size)
            if in_channels != out_channels
            else None
        )
        self.upsamplers = (
            nn.ModuleList([_WanResample(out_channels, "upsample2d" if spatio_only else "upsample3d", upsample_out_dim=out_channels)])
            if spatio_temporal_scale
            else None
        )
        self.resnets = nn.ModuleList([
            _TurboResNet3d(
                out_channels, out_channels, eps=resnet_eps, is_causal=is_causal,
                is_dw_conv=is_dw_conv, dw_kernel_size=dw_kernel_size, is_upsampler_modified=spatio_temporal_scale,
            )
            for _ in range(num_layers)
        ])

    def forward(self, x: torch.Tensor, is_first_chunk: bool) -> torch.Tensor:
        if self.conv_in is not None:
            x = self.conv_in(x)
        if self.upsamplers is not None:
            for up in self.upsamplers:
                x = up(x, is_first_chunk=is_first_chunk)
        for r in self.resnets:
            x = r(x)
        return x


class _TurboDecoder3d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        block_out_channels: Tuple[int, ...],
        spatio_temporal_scaling: Tuple[bool, ...],
        layers_per_block: Tuple[int, ...],
        patch_size: int,
        resnet_norm_eps: float,
        is_causal: bool,
        decoder_is_dw_conv: Tuple[bool, ...],
        decoder_dw_kernel_size: int,
        spatio_only: Tuple[bool, ...],
        use_unpatchify: bool,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.use_unpatchify = use_unpatchify
        boc = tuple(reversed(block_out_channels))
        sts = tuple(reversed(spatio_temporal_scaling))
        lpb = tuple(reversed(layers_per_block))
        dwc = tuple(reversed(decoder_is_dw_conv))
        spo = tuple(reversed(spatio_only))
        out_ch = boc[0]
        self.conv_in = _TurboConv3d(in_channels, out_ch, kernel_size=3, stride=1, is_causal=is_causal)
        self.mid_block = _TurboMidBlock3d(out_ch, lpb[0], resnet_norm_eps, is_causal, dwc[0], decoder_dw_kernel_size)
        self.up_blocks = nn.ModuleList()
        for i, next_ch in enumerate(boc):
            self.up_blocks.append(
                _TurboUpBlock3d(out_ch, next_ch, lpb[i + 1], resnet_norm_eps, sts[i], is_causal, dwc[i + 1], decoder_dw_kernel_size, spo[i])
            )
            out_ch = next_ch
        if not use_unpatchify:
            self.norm_up_1 = _TurboRMSNorm(out_ch, eps=1e-8, elementwise_affine=False)
            self.upsampler2d_1 = _TurboConv2dSplitUpsampler(out_ch, kernel_size=3, stride=(2, 2))
            out_ch = out_ch // 4
        self.conv_act = nn.SiLU()
        conv_out_ch = out_channels * patch_size * patch_size if (use_unpatchify and patch_size >= 2) else out_channels
        self.conv_out = _TurboConv3d(out_ch, conv_out_ch, kernel_size=3, stride=1, is_causal=is_causal)

    def forward(self, x: torch.Tensor, is_first_chunk: bool) -> torch.Tensor:
        x = self.mid_block(self.conv_in(x))
        for up in self.up_blocks:
            x = up(x, is_first_chunk=is_first_chunk)
        if not self.use_unpatchify:
            x = self.conv_act(self.norm_up_1(x))
            b, c, t, h, w = x.shape
            x2d = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
            x2d = self.upsampler2d_1(x2d)
            _, c2, h2, w2 = x2d.shape
            x = x2d.view(b, t, c2, h2, w2).permute(0, 2, 1, 3, 4).contiguous()
        x = turbo_rmsnorm_act_5d(x, eps=1e-8, act_kind="silu", inplace=True)
        x = self.conv_out(x)
        if self.use_unpatchify:
            x = _turbo_unpatchify(x, self.patch_size)
        return x


class Magi2TurboVAED(ModelMixin, ConfigMixin):
    """CUDA-graph-safe Turbo-VAED video decoder matching MAGI-2's Wan2.2 latent distribution."""

    @register_to_config
    def __init__(
        self,
        out_channels: int = 3,
        latent_channels: int = 48,
        decoder_block_out_channels: Tuple[int, ...] = (128, 256, 512, 512),
        decoder_layers_per_block: Tuple[int, ...] = (4, 3, 3, 3, 4),
        decoder_spatio_temporal_scaling: Tuple[bool, ...] = (True, True, True, False),
        patch_size: int = 2,
        patch_size_t: int = 1,
        resnet_norm_eps: float = 1e-6,
        decoder_causal: bool = False,
        decoder_is_dw_conv: Tuple[bool, ...] = (False, False, False, False, False),
        decoder_dw_kernel_size: int = 3,
        decoder_spatio_only: Tuple[bool, ...] = (False, False, False, False),
        first_chunk_size: int = 3,
        step_size: int = 5,
        spatial_compression_ratio: int = 16,
        temporal_compression_ratio: int = 4,
        use_unpatchify: bool = False,
    ) -> None:
        super().__init__()
        self.decoder = _TurboDecoder3d(
            in_channels=latent_channels,
            out_channels=out_channels,
            block_out_channels=decoder_block_out_channels,
            spatio_temporal_scaling=decoder_spatio_temporal_scaling,
            layers_per_block=decoder_layers_per_block,
            patch_size=patch_size,
            resnet_norm_eps=resnet_norm_eps,
            is_causal=decoder_causal,
            decoder_is_dw_conv=decoder_is_dw_conv,
            decoder_dw_kernel_size=decoder_dw_kernel_size,
            spatio_only=decoder_spatio_only,
            use_unpatchify=use_unpatchify,
        )
        self.first_chunk_size = first_chunk_size
        self.step_size = step_size
        self.temporal_compression_ratio = temporal_compression_ratio
        self.z_dim = latent_channels
        mean = torch.tensor(
            [
                -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557,
                -0.1382, 0.0542, 0.2813, 0.0891, 0.1570, -0.0098, 0.0375, -0.1825,
                -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502,
                -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230,
                -0.0313, -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748,
                0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667,
            ],
            dtype=torch.float32,
        ).view(1, 48, 1, 1, 1)
        std = torch.tensor(
            [
                0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013,
                0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978,
                0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
                0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093,
                0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887,
                0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
            ],
            dtype=torch.float32,
        ).view(1, 48, 1, 1, 1)
        self.register_buffer("latent_mean", mean, persistent=False)
        self.register_buffer("latent_std", std, persistent=False)

    @classmethod
    def from_checkpoint(cls, model_dir: str | Path, device: torch.device, dtype: torch.dtype = torch.bfloat16) -> Magi2TurboVAED:
        root = Path(model_dir)
        cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
        model = cls.from_config(cfg)
        state = load_file(str(root / "model.safetensors"))
        model.load_state_dict(state, strict=True)
        model.eval().requires_grad_(False)
        _move_persistent(model, device, dtype=dtype)
        # Keep normalization stats in FP32 for exact denormalization.
        for name in ("latent_mean", "latent_std"):
            b = model._buffers[name].float().contiguous()
            dst = persistent_empty(b.shape, torch.float32, device)
            dst.copy_(b)
            model._buffers[name] = dst
        return model

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode `[1, 48, T_lat, H_lat, W_lat]` -> `[1, 3, 1 + 4*(T_lat - 1), H, W]`."""
        z_dtype = z.dtype
        z = (z.float() * self.latent_std + self.latent_mean).to(z_dtype)
        first_chunk = self.first_chunk_size
        step = self.step_size
        overlap = self.temporal_compression_ratio
        num_frames = z.shape[2]
        pad = 0
        if num_frames < first_chunk:
            pad = first_chunk - num_frames
        elif (num_frames - first_chunk) % step != 0:
            pad = step - (num_frames - first_chunk) % step
        if pad > 0:
            z = torch.cat([z, z[:, :, -1:].repeat(1, 1, pad, 1, 1)], dim=2)
            num_frames += pad

        chunks = []
        if num_frames == first_chunk:
            chunks.append(self.decoder(z, is_first_chunk=True))
        else:
            chunks.append(self.decoder(z[:, :, : first_chunk + 1], is_first_chunk=True)[:, :, :-overlap])
            for i in range(first_chunk, num_frames, step):
                is_last = (i + step == num_frames)
                left = i - 1
                right = i + step if is_last else i + step + 1
                out_c = self.decoder(z[:, :, left:right], is_first_chunk=False)
                chunks.append(out_c[:, :, overlap:] if is_last else out_c[:, :, overlap:-overlap])
        out = torch.cat(chunks, dim=2)
        if pad > 0:
            out = out[:, :, : -pad * self.temporal_compression_ratio]
        return out

    def decode_to_nv12(
        self,
        z: torch.Tensor,
        dst_nv12: torch.Tensor,
        *,
        tail_frames: int = 0,
        frame_repeat: int = 1,
    ) -> torch.Tensor:
        """Stream-decode `[1, 48, T_lat, H_lat, W_lat]` directly into `dst_nv12[1, T_out, H*3//2, W]`.

        Avoids materializing the full `[1, 3, T_dec, H, W]` RGB clip so peak VRAM is independent of duration.
        """
        from .kernels import rgb_f32_to_bt709_nv12_u8_into

        rep = int(frame_repeat)
        z_dtype = z.dtype
        z = (z.float() * self.latent_std + self.latent_mean).to(z_dtype)
        first_chunk = self.first_chunk_size
        step = self.step_size
        overlap = self.temporal_compression_ratio
        orig_frames = z.shape[2]
        decoded_total = 1 + overlap * (orig_frames - 1)

        pad = 0
        if orig_frames < first_chunk:
            pad = first_chunk - orig_frames
        elif (orig_frames - first_chunk) % step != 0:
            pad = step - (orig_frames - first_chunk) % step
        num_frames = orig_frames
        if pad > 0:
            z = torch.cat([z, z[:, :, -1:].repeat(1, 1, pad, 1, 1)], dim=2)
            num_frames += pad

        cursor = 0

        def _emit(chunk_bcthw: torch.Tensor) -> None:
            nonlocal cursor
            remaining = decoded_total - cursor
            if remaining <= 0:
                return
            take = min(int(chunk_bcthw.shape[2]), remaining)
            # [1, 3, take, H, W] -> [take, 3, H, W]
            frames = chunk_bcthw[0, :, :take].permute(1, 0, 2, 3)
            rgb_f32_to_bt709_nv12_u8_into(frames, dst_nv12, cursor, chunk_frames=8, frame_repeat=rep)
            cursor += take

        if num_frames == first_chunk:
            out_c = self.decoder(z, is_first_chunk=True)
            _emit(out_c)
            del out_c
        else:
            out_c = self.decoder(z[:, :, : first_chunk + 1], is_first_chunk=True)
            _emit(out_c[:, :, :-overlap])
            del out_c
            for i in range(first_chunk, num_frames, step):
                is_last = i + step == num_frames
                left = i - 1
                right = i + step if is_last else i + step + 1
                out_c = self.decoder(z[:, :, left:right], is_first_chunk=False)
                valid_c = out_c[:, :, overlap:] if is_last else out_c[:, :, overlap:-overlap]
                _emit(valid_c)
                del valid_c, out_c

        # Append repeated tail frames (MAGI-2 uses 1 repeated tail frame at 25 fps, 0 at 12.5 fps).
        written = decoded_total * rep
        for t_idx in range(tail_frames * rep):
            dst_nv12[0, written + t_idx].copy_(dst_nv12[0, written - 1])
        return dst_nv12


# ---------------------------------------------------------------------------
# EAR-VAE Decoder-Only Audio VAE (CUDA-graph-safe, weight_norm baked)
# ---------------------------------------------------------------------------


def _wn_conv1d(*args, **kwargs) -> nn.Module:
    return weight_norm(nn.Conv1d(*args, **kwargs))


def _wn_conv_transpose1d(*args, **kwargs) -> nn.Module:
    return weight_norm(nn.ConvTranspose1d(*args, **kwargs))


class _SnakeBeta(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = torch.exp(self.alpha.view(1, -1, 1))
        beta = torch.exp(self.beta.view(1, -1, 1))
        return x + (1.0 / (beta + 1e-9)) * torch.sin(x * alpha).pow(2)


class _AudioResidualUnit(nn.Module):
    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        act = _SnakeBeta(channels)
        pad = (dilation * 6) // 2
        self.layers = nn.Sequential(
            act,
            _wn_conv1d(channels, channels, kernel_size=7, dilation=dilation, padding=pad),
            act,
            _wn_conv1d(channels, channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.layers(x)


class _AudioDecoderBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            _SnakeBeta(in_ch),
            _wn_conv_transpose1d(in_ch, out_ch, kernel_size=2 * stride, stride=stride, padding=math.ceil(stride / 2)),
            _AudioResidualUnit(out_ch, dilation=1),
            _AudioResidualUnit(out_ch, dilation=3),
            _AudioResidualUnit(out_ch, dilation=9),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class _OobleckDecoder(nn.Module):
    def __init__(self, out_channels: int = 2, channels: int = 128, latent_dim: int = 64, c_mults=(1, 2, 4, 8, 16), strides=(2, 4, 4, 4, 8)) -> None:
        super().__init__()
        widths = [channels * m for m in (1, *c_mults)]
        layers: list[nn.Module] = [_wn_conv1d(latent_dim, widths[-1], kernel_size=7, padding=3)]
        layers += [_AudioDecoderBlock(widths[i], widths[i - 1], strides[i - 1]) for i in range(len(strides), 0, -1)]
        layers += [_SnakeBeta(widths[0]), _wn_conv1d(widths[0], out_channels, kernel_size=7, padding=3, bias=False)]
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class _AudioLayerNorm(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))
        self.register_buffer("beta", torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, x.shape[-1:], weight=self.gamma, bias=self.beta)


class _AudioGLU(nn.Module):
    def __init__(self, dim_in: int, dim_out: int) -> None:
        super().__init__()
        self.act = nn.SiLU()
        self.proj = nn.Linear(dim_in, dim_out * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v, g = self.proj(x).chunk(2, dim=-1)
        return v * self.act(g)


class _AudioFeedForward(nn.Module):
    def __init__(self, dim: int, mult: int = 4) -> None:
        super().__init__()
        self.ff = nn.Sequential(_AudioGLU(dim, dim * mult), nn.Identity(), nn.Linear(dim * mult, dim), nn.Identity())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ff(x)


def _audio_apply_rope(t: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    rot_dim = cos.shape[-1]
    t_rot, t_pass = t[..., :rot_dim], t[..., rot_dim:]
    t1, t2 = t_rot.chunk(2, dim=-1)
    rotated = torch.cat((-t2, t1), dim=-1)
    return torch.cat((t_rot * cos + rotated * sin, t_pass), dim=-1)


class _AudioAttention(nn.Module):
    def __init__(self, dim: int, dim_heads: int) -> None:
        super().__init__()
        self.num_heads = dim // dim_heads
        self.head_dim = dim_heads
        self.to_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.to_out = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        q = q.view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        q = _audio_apply_rope(q.float(), cos, sin).to(torch.float16)
        k = _audio_apply_rope(k.float(), cos, sin).to(torch.float16)
        v = v.to(torch.float16)
        out = F.scaled_dot_product_attention(q, k, v).to(x.dtype)
        out = out.transpose(1, 2).reshape(b, n, -1)
        return self.to_out(out)


class _AudioTransformerBlock(nn.Module):
    def __init__(self, dim: int, dim_heads: int) -> None:
        super().__init__()
        self.pre_norm = _AudioLayerNorm(dim)
        self.self_attn = _AudioAttention(dim, dim_heads)
        self.ff_norm = _AudioLayerNorm(dim)
        self.ff = _AudioFeedForward(dim)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.pre_norm(x), cos, sin)
        return x + self.ff(self.ff_norm(x))


class _AudioContinuousTransformer(nn.Module):
    def __init__(self, dim: int = 64, depth: int = 2, dim_heads: int = 32, max_seq: int = 2048) -> None:
        super().__init__()
        rot_dim = max(dim_heads // 2, 32)
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, rot_dim, 2, dtype=torch.float32) / rot_dim))
        t = torch.arange(max_seq, dtype=torch.float32)
        freqs = torch.cat((torch.outer(t, inv_freq), torch.outer(t, inv_freq)), dim=-1)
        self.register_buffer("rope_cos", freqs.cos(), persistent=False)
        self.register_buffer("rope_sin", freqs.sin(), persistent=False)
        self.layers = nn.ModuleList([_AudioTransformerBlock(dim, dim_heads) for _ in range(depth)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.shape[1]
        cos = self.rope_cos[:seq_len]
        sin = self.rope_sin[:seq_len]
        for layer in self.layers:
            x = layer(x, cos, sin)
        return x


class Magi2AudioDecoder(nn.Module):
    """Decoder-only 44.1 kHz stereo EAR-VAE with folded weight_norm and MAGI-2 latent denormalization."""

    def __init__(self) -> None:
        super().__init__()
        self.transformers = _AudioContinuousTransformer(dim=64, depth=2, dim_heads=32)
        self.decoder = _OobleckDecoder(out_channels=2, channels=128, latent_dim=64)
        self.register_buffer("latent_mean", torch.zeros(1, 64, 1, dtype=torch.float32), persistent=False)
        self.register_buffer("latent_std", torch.ones(1, 64, 1, dtype=torch.float32), persistent=False)

    @classmethod
    def from_checkpoint(
        cls,
        ear_vae_dir: str | Path,
        stats_path: str | Path,
        device: torch.device,
    ) -> Magi2AudioDecoder:
        model = cls()
        raw = torch.load(
            Path(ear_vae_dir) / "pretrained_weight" / "ear_vae_44k.pyt",
            map_location="cpu",
            weights_only=False,
        )
        # Keep only decoder + latent transformer weights (drop unused OobleckEncoder + rotary inv_freq).
        filtered = {
            k: v
            for k, v in raw.items()
            if (k.startswith("decoder.") or k.startswith("transformers."))
            and not k.startswith("transformers.rotary_pos_emb.")
        }
        model.load_state_dict(filtered, strict=True)
        # Bake weight_norm into plain Conv1d/ConvTranspose1d weights for zero-overhead CUDA-graph replay.
        for sub in model.modules():
            if isinstance(sub, (nn.Conv1d, nn.ConvTranspose1d)):
                remove_weight_norm(sub)
        stats = load_file(str(stats_path))
        model._buffers["latent_mean"] = stats["mean"].float().view(1, 64, 1).contiguous()
        model._buffers["latent_std"] = stats["std"].float().view(1, 64, 1).contiguous()
        model.eval().requires_grad_(False)
        _move_persistent(model, device, dtype=torch.float32)
        return model

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode `[A, 64]` normalized FP32 audio latents -> `[1, 2, A * 1024]` stereo FP32 PCM."""
        z = latents.float().transpose(0, 1).unsqueeze(0) * self.latent_std + self.latent_mean  # [1, 64, A]
        z = self.transformers(z.transpose(1, 2)).transpose(1, 2)
        return self.decoder(z).clamp(-1.0, 1.0).contiguous()


# ---------------------------------------------------------------------------
# Wan2.2 VAE Encoder-Only (CUDA-graph-safe, BF16, masked dynamic (H, W) + 3D causal cache)
# ---------------------------------------------------------------------------

_WAN22_MEAN: tuple[float, ...] = (
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557,
    -0.1382, 0.0542, 0.2813, 0.0891, 0.1570, -0.0098, 0.0375, -0.1825,
    -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502,
    -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230,
    -0.0313, -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748,
    0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667,
)
_WAN22_STD: tuple[float, ...] = (
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013,
    0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978,
    0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
    0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093,
    0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887,
    0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
)


def _wan_patchify2(x: torch.Tensor) -> torch.Tensor:
    """Exact Wan2.2 2x2 spatial patchify: `(b, c, f, h*2, w*2) -> (b, c*4, f, h, w)` in `(c, r, q)` order."""
    b, c, f, h2, w2 = x.shape
    h, w = h2 // 2, w2 // 2
    return x.view(b, c, f, h, 2, w, 2).permute(0, 1, 6, 4, 2, 3, 5).reshape(b, c * 4, f, h, w).contiguous()


def _spatial_mask_5d(x: torch.Tensor, valid_h: torch.Tensor, valid_w: torch.Tensor) -> torch.Tensor:
    """Zero out padded spatial region `(y >= valid_h | x >= valid_w)` for bit-exact masked Conv3d."""
    h, w = x.shape[3], x.shape[4]
    ym = torch.arange(h, device=x.device, dtype=torch.int64) < valid_h.reshape(1).to(torch.int64)
    xm = torch.arange(w, device=x.device, dtype=torch.int64) < valid_w.reshape(1).to(torch.int64)
    m = (ym.view(1, 1, 1, h, 1) & xm.view(1, 1, 1, 1, w))
    return torch.where(m, x, torch.zeros_like(x))


class _WanCausalConv3d(nn.Conv3d):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._padding = (
            self.padding[2],
            self.padding[2],
            self.padding[1],
            self.padding[1],
            2 * self.padding[0],
            0,
        )
        self.padding = (0, 0, 0)

    def forward(self, x: torch.Tensor, cache_x: Optional[torch.Tensor] = None) -> torch.Tensor:
        pad = list(self._padding)
        if cache_x is not None and pad[4] > 0:
            x = torch.cat((cache_x, x), dim=2)
            pad[4] -= cache_x.shape[2]
        if any(p > 0 for p in pad):
            x = F.pad(x, pad)
        return super().forward(x)


class _WanRMSNorm(nn.Module):
    def __init__(self, dim: int, *, images: bool = False) -> None:
        super().__init__()
        self.scale = dim**0.5
        shape = (dim, 1, 1) if images else (dim, 1, 1, 1)
        self.gamma = nn.Parameter(torch.ones(shape))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inv_norm = torch.rsqrt((x * x).sum(dim=1, keepdim=True, dtype=torch.float32).clamp_min(1e-24))
        return x * (inv_norm * self.scale).to(x.dtype) * self.gamma


class _WanAvgDown3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, factor_t: int, factor_s: int = 1) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = factor_t * factor_s * factor_s
        self.group_size = in_channels * self.factor // out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pad_t = (self.factor_t - x.shape[2] % self.factor_t) % self.factor_t
        if pad_t > 0:
            x = F.pad(x, (0, 0, 0, 0, pad_t, 0))
        b, c, t, h, w = x.shape
        x = x.view(b, c, t // self.factor_t, self.factor_t, h // self.factor_s, self.factor_s, w // self.factor_s, self.factor_s)
        x = x.permute(0, 1, 3, 5, 7, 2, 4, 6).contiguous()
        x = x.view(b, self.out_channels, self.group_size, t // self.factor_t, h // self.factor_s, w // self.factor_s)
        return x.mean(dim=2)


class _WanResampleDown(nn.Module):
    def __init__(self, dim: int, mode: str) -> None:
        super().__init__()
        self.mode = mode
        self.resample = nn.Sequential(
            nn.ZeroPad2d((0, 1, 0, 1)),
            nn.Conv2d(dim, dim, 3, stride=(2, 2)),
        )
        if mode == "downsample3d":
            self.time_conv = _WanCausalConv3d(dim, dim, (3, 1, 1), stride=(2, 1, 1), padding=(0, 0, 0))

    def forward(
        self,
        x: torch.Tensor,
        *,
        valid_h: torch.Tensor,
        valid_w: torch.Tensor,
        cache_in: Optional[torch.Tensor] = None,
        do_time_conv: bool = False,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        x = _spatial_mask_5d(x, valid_h, valid_w)
        b, c, t, h, w = x.shape
        x2d = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        x2d = self.resample(x2d)
        nh, nw = x2d.shape[2], x2d.shape[3]
        x = x2d.reshape(b, t, c, nh, nw).permute(0, 2, 1, 3, 4).contiguous()
        next_vh = valid_h // 2
        next_vw = valid_w // 2
        x = _spatial_mask_5d(x, next_vh, next_vw)
        cache_out: Optional[torch.Tensor] = None
        if self.mode == "downsample3d":
            cache_out = x[:, :, -1:, :, :].contiguous()
            if do_time_conv:
                assert cache_in is not None
                x = self.time_conv(torch.cat((cache_in, x), dim=2))
                x = _spatial_mask_5d(x, next_vh, next_vw)
        return x, cache_out


class _WanEncResBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.residual = nn.Sequential(
            _WanRMSNorm(in_dim, images=False),
            nn.SiLU(inplace=True),
            _WanCausalConv3d(in_dim, out_dim, 3, padding=1),
            _WanRMSNorm(out_dim, images=False),
            nn.SiLU(inplace=True),
            nn.Dropout(0.0),
            _WanCausalConv3d(out_dim, out_dim, 3, padding=1),
        )
        self.shortcut = _WanCausalConv3d(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        *,
        valid_h: torch.Tensor,
        valid_w: torch.Tensor,
        cache_list: Optional[list[torch.Tensor]] = None,
        cache_cursor: Optional[list[int]] = None,
        cache_out_list: Optional[list[torch.Tensor]] = None,
    ) -> torch.Tensor:
        h = self.shortcut(x)
        for layer in self.residual:
            if isinstance(layer, _WanCausalConv3d):
                x = _spatial_mask_5d(x, valid_h, valid_w)
                if cache_list is not None and cache_cursor is not None:
                    idx = cache_cursor[0]
                    cache_in = cache_list[idx]
                    if x.shape[2] == 1:
                        new_c = torch.cat((cache_in[:, :, -1:, :, :], x), dim=2).contiguous()
                    else:
                        new_c = x[:, :, -2:, :, :].contiguous()
                    if cache_out_list is not None:
                        cache_out_list.append(new_c)
                    x = layer(x, cache_in)
                    cache_cursor[0] = idx + 1
                else:
                    if cache_out_list is not None:
                        new_c = (
                            torch.cat((torch.zeros_like(x), x), dim=2).contiguous()
                            if x.shape[2] == 1
                            else x[:, :, -2:, :, :].contiguous()
                        )
                        cache_out_list.append(new_c)
                    x = layer(x)
            else:
                x = layer(x)
        return _spatial_mask_5d(x + h, valid_h, valid_w)


class _WanEncDownBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, *, mult: int, temporal_downsample: bool, down_flag: bool) -> None:
        super().__init__()
        self.down_flag = down_flag
        self.temporal_downsample = temporal_downsample
        self.avg_shortcut = _WanAvgDown3D(
            in_dim,
            out_dim,
            factor_t=2 if temporal_downsample else 1,
            factor_s=2 if down_flag else 1,
        )
        mods: list[nn.Module] = []
        cur = in_dim
        for _ in range(mult):
            mods.append(_WanEncResBlock(cur, out_dim))
            cur = out_dim
        if down_flag:
            mods.append(_WanResampleDown(out_dim, "downsample3d" if temporal_downsample else "downsample2d"))
        self.downsamples = nn.Sequential(*mods)

    def forward(
        self,
        x: torch.Tensor,
        *,
        valid_h: torch.Tensor,
        valid_w: torch.Tensor,
        cache_list: Optional[list[torch.Tensor]] = None,
        cache_cursor: Optional[list[int]] = None,
        cache_out_list: Optional[list[torch.Tensor]] = None,
        do_time_conv: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = _spatial_mask_5d(x, valid_h, valid_w)
        # Compute downsampled shortcut up front so the full-resolution input copy is freed immediately!
        shortcut = self.avg_shortcut(x)
        vh, vw = valid_h, valid_w
        for mod in self.downsamples:
            if isinstance(mod, _WanEncResBlock):
                x = mod(
                    x,
                    valid_h=vh,
                    valid_w=vw,
                    cache_list=cache_list,
                    cache_cursor=cache_cursor,
                    cache_out_list=cache_out_list,
                )
            else:
                assert isinstance(mod, _WanResampleDown)
                c_in = None
                if mod.mode == "downsample3d" and cache_list is not None and cache_cursor is not None:
                    idx = cache_cursor[0]
                    c_in = cache_list[idx]
                    cache_cursor[0] = idx + 1
                x, c_out = mod(x, valid_h=vh, valid_w=vw, cache_in=c_in, do_time_conv=do_time_conv)
                if mod.mode == "downsample3d" and cache_out_list is not None:
                    assert c_out is not None
                    cache_out_list.append(c_out)
                vh = vh // 2
                vw = vw // 2
        shortcut = _spatial_mask_5d(shortcut, vh, vw)
        return _spatial_mask_5d(x + shortcut, vh, vw), vh, vw


class _WanEncAttnBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = _WanRMSNorm(dim, images=True)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x: torch.Tensor, *, valid_h: torch.Tensor, valid_w: torch.Tensor) -> torch.Tensor:
        identity = x
        b, c, t, h, w = x.shape
        x2d = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        x2d = self.norm(x2d)
        qkv = self.to_qkv(x2d).reshape(b * t, 1, c * 3, h * w).permute(0, 1, 3, 2).contiguous()
        q, k, v = qkv.chunk(3, dim=-1)

        # Mask spatial attention so valid positions `[0:valid_h, 0:valid_w]` never attend to padded positions.
        ym = torch.arange(h, device=x.device, dtype=torch.int64) < valid_h.reshape(1).to(torch.int64)
        xm = torch.arange(w, device=x.device, dtype=torch.int64) < valid_w.reshape(1).to(torch.int64)
        valid_flat = (ym[:, None] & xm[None, :]).reshape(-1)  # [h*w]
        n = h * w
        eye = torch.eye(n, dtype=torch.bool, device=x.device)
        mask = ((valid_flat[:, None] & valid_flat[None, :]) | eye).view(1, 1, n, n)

        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False)
        attn = attn.squeeze(1).permute(0, 2, 1).reshape(b * t, c, h, w)
        out = self.proj(attn).reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4).contiguous()
        return _spatial_mask_5d(out + identity, valid_h, valid_w)


class _WanEncoder3d(nn.Module):
    def __init__(self, dim: int = 160, z_dim: int = 96) -> None:
        super().__init__()
        dim_mult = [1, 2, 4, 4]
        temporal_downsample = [False, True, True]
        dims = [dim * u for u in [1] + dim_mult]
        self.conv1 = _WanCausalConv3d(12, dims[0], 3, padding=1)
        self.downsamples = nn.Sequential(
            *[
                _WanEncDownBlock(
                    in_dim,
                    out_dim,
                    mult=2,
                    temporal_downsample=temporal_downsample[i] if i < len(temporal_downsample) else False,
                    down_flag=i != len(dim_mult) - 1,
                )
                for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:]))
            ]
        )
        out_dim = dims[-1]
        self.middle = nn.Sequential(
            _WanEncResBlock(out_dim, out_dim),
            _WanEncAttnBlock(out_dim),
            _WanEncResBlock(out_dim, out_dim),
        )
        self.head = nn.Sequential(
            _WanRMSNorm(out_dim, images=False),
            nn.SiLU(),
            _WanCausalConv3d(out_dim, z_dim, 3, padding=1),
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        valid_h: torch.Tensor,
        valid_w: torch.Tensor,
        cache_list: Optional[list[torch.Tensor]] = None,
        do_time_conv: bool = False,
        record_cache: bool = False,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        cache_cursor = [0] if cache_list is not None else None
        want_cache_out = (cache_list is not None) or record_cache
        cache_out: list[torch.Tensor] = []
        vh, vw = valid_h, valid_w

        x = _spatial_mask_5d(x, vh, vw)
        if cache_list is not None and cache_cursor is not None and x.shape[2] == 4:
            # Split T=4 into two exact causal T=2 micro-chunks through conv1 + downsamples[0] (temporal_downsample=False).
            # Cuts peak 448x448 activation + cuDNN workspace in HALF on Rank 1 with 100% bit-identical output!
            d0 = self.downsamples[0]
            assert isinstance(d0, _WanEncDownBlock)
            # Micro-chunk A: frames 0..1
            c_cur_a = [0]
            c_mid: list[torch.Tensor] = []
            xa = x[:, :, :2].contiguous()
            c0_in = cache_list[0]
            c_mid.append(xa[:, :, -2:].contiguous())
            xa = _spatial_mask_5d(self.conv1(xa, c0_in), vh, vw)
            c_cur_a[0] = 1
            xa, vh1, vw1 = d0(
                xa,
                valid_h=vh,
                valid_w=vw,
                cache_list=cache_list,
                cache_cursor=c_cur_a,
                cache_out_list=c_mid,
                do_time_conv=do_time_conv,
            )
            # Micro-chunk B: frames 2..3 using c_mid as causal cache
            c_cur_b = [0]
            c_end: list[torch.Tensor] = []
            xb = x[:, :, 2:].contiguous()
            c_end.append(xb[:, :, -2:].contiguous())
            xb = _spatial_mask_5d(self.conv1(xb, c_mid[0]), vh, vw)
            c_cur_b[0] = 1
            xb, vh1, vw1 = d0(
                xb,
                valid_h=vh,
                valid_w=vw,
                cache_list=c_mid,
                cache_cursor=c_cur_b,
                cache_out_list=c_end,
                do_time_conv=do_time_conv,
            )
            cache_out.extend(c_end)
            cache_cursor[0] = c_cur_a[0]
            x = torch.cat((xa, xb), dim=2).contiguous()
            vh, vw = vh1, vw1
            rem_blocks = list(self.downsamples)[1:]
        else:
            if cache_list is not None and cache_cursor is not None:
                c_in = cache_list[0]
                cache_out.append(
                    torch.cat((c_in[:, :, -1:, :, :], x), dim=2).contiguous()
                    if x.shape[2] == 1
                    else x[:, :, -2:].contiguous()
                )
                x = self.conv1(x, c_in)
                cache_cursor[0] = 1
            else:
                if want_cache_out:
                    cache_out.append(
                        torch.cat((torch.zeros_like(x), x), dim=2).contiguous()
                        if x.shape[2] == 1
                        else x[:, :, -2:].contiguous()
                    )
                x = self.conv1(x)
            x = _spatial_mask_5d(x, vh, vw)
            rem_blocks = list(self.downsamples)

        for block in rem_blocks:
            assert isinstance(block, _WanEncDownBlock)
            x, vh, vw = block(
                x,
                valid_h=vh,
                valid_w=vw,
                cache_list=cache_list,
                cache_cursor=cache_cursor,
                cache_out_list=cache_out if want_cache_out else None,
                do_time_conv=do_time_conv,
            )

        for layer in self.middle:
            if isinstance(layer, _WanEncResBlock):
                x = layer(
                    x,
                    valid_h=vh,
                    valid_w=vw,
                    cache_list=cache_list,
                    cache_cursor=cache_cursor,
                    cache_out_list=cache_out if want_cache_out else None,
                )
            else:
                assert isinstance(layer, _WanEncAttnBlock)
                x = layer(x, valid_h=vh, valid_w=vw)

        for layer in self.head:
            if isinstance(layer, _WanCausalConv3d):
                x = _spatial_mask_5d(x, vh, vw)
                if cache_list is not None and cache_cursor is not None:
                    idx = cache_cursor[0]
                    c_in = cache_list[idx]
                    cache_out.append(
                        torch.cat((c_in[:, :, -1:, :, :], x), dim=2).contiguous()
                        if x.shape[2] == 1
                        else x[:, :, -2:].contiguous()
                    )
                    x = layer(x, c_in)
                    cache_cursor[0] = idx + 1
                else:
                    if want_cache_out:
                        cache_out.append(
                            torch.cat((torch.zeros_like(x), x), dim=2).contiguous()
                            if x.shape[2] == 1
                            else x[:, :, -2:].contiguous()
                        )
                    x = layer(x)
            else:
                x = layer(x)
        return _spatial_mask_5d(x, vh, vw), cache_out


class Magi2Wan22VAEEncoder(nn.Module):
    """Encoder-only Wan2.2 VAE in BF16 (~285 MiB) for reference images, first_frame, and causal reference videos."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = _WanEncoder3d(dim=160, z_dim=96)
        self.conv1 = _WanCausalConv3d(96, 96, 1)
        self.register_buffer("mean", torch.tensor(_WAN22_MEAN, dtype=torch.bfloat16).view(1, 48, 1, 1, 1), persistent=False)
        self.register_buffer("inv_std", (1.0 / torch.tensor(_WAN22_STD, dtype=torch.float32)).to(torch.bfloat16).view(1, 48, 1, 1, 1), persistent=False)

    @classmethod
    def from_checkpoint(cls, vae_pth: str | Path, device: torch.device, dtype: torch.dtype = torch.bfloat16) -> Magi2Wan22VAEEncoder:
        model = cls()
        raw = torch.load(str(vae_pth), map_location="cpu", weights_only=True)
        filtered = {k: v for k, v in raw.items() if k.startswith("encoder.") or k.startswith("conv1.")}
        del raw
        model.load_state_dict(filtered, strict=True)
        del filtered
        model.eval().requires_grad_(False)
        _move_persistent(model, device, dtype=dtype)
        return model

    def allocate_video_cache(self, canvas_h: int, canvas_w: int, device: torch.device, dtype: torch.dtype = torch.bfloat16) -> list[torch.Tensor]:
        """Allocate the 24 fixed-shape causal Conv3d / downsample3d cache tensors for `(canvas_h, canvas_w)`."""
        h2, w2 = canvas_h // 2, canvas_w // 2
        h4, w4 = canvas_h // 4, canvas_w // 4
        h8, w8 = canvas_h // 8, canvas_w // 8
        h16, w16 = canvas_h // 16, canvas_w // 16
        specs = [
            (12, 2, h2, w2),
            # Stage 0 (160 -> 160, 2 res blocks, down2d)
            (160, 2, h2, w2), (160, 2, h2, w2), (160, 2, h2, w2), (160, 2, h2, w2),
            # Stage 1 (160 -> 320, 2 res blocks, down3d)
            (160, 2, h4, w4), (320, 2, h4, w4), (320, 2, h4, w4), (320, 2, h4, w4),
            (320, 1, h8, w8),
            # Stage 2 (320 -> 640, 2 res blocks, down3d)
            (320, 2, h8, w8), (640, 2, h8, w8), (640, 2, h8, w8), (640, 2, h8, w8),
            (640, 1, h16, w16),
            # Stage 3 (640 -> 640, 2 res blocks, no down)
            (640, 2, h16, w16), (640, 2, h16, w16), (640, 2, h16, w16), (640, 2, h16, w16),
            # Middle (2 res blocks)
            (640, 2, h16, w16), (640, 2, h16, w16), (640, 2, h16, w16), (640, 2, h16, w16),
            # Head conv
            (640, 2, h16, w16),
        ]
        return [torch.zeros((1, c, t, h, w), dtype=dtype, device=device) for (c, t, h, w) in specs]

    def encode_frame_stateless(
        self,
        rgb_neg1_1: torch.Tensor,
        grid_h: torch.Tensor,
        grid_w: torch.Tensor,
    ) -> torch.Tensor:
        """Encode single-frame `[1, 3, 1, H_c, W_c]` BF16 -> normalized `[1, 48, 1, H_c//16, W_c//16]` BF16."""
        x = _wan_patchify2(rgb_neg1_1)
        vh = grid_h.reshape(1).to(torch.int64) * 8
        vw = grid_w.reshape(1).to(torch.int64) * 8
        out, _ = self.encoder(x, valid_h=vh, valid_w=vw, cache_list=None, do_time_conv=False)
        mu = self.conv1(out)[:, :48]
        mu = (mu - self.mean) * self.inv_std
        return _spatial_mask_5d(mu, grid_h, grid_w)

    def encode_video_chunk(
        self,
        rgb_neg1_1: torch.Tensor,
        grid_h: torch.Tensor,
        grid_w: torch.Tensor,
        cache_in: Optional[list[torch.Tensor]],
        *,
        is_first_frame: bool,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Encode either chunk 0 (`T=1, is_first_frame=True`) or continuation (`T=4, is_first_frame=False`)."""
        x = _wan_patchify2(rgb_neg1_1)
        vh = grid_h.reshape(1).to(torch.int64) * 8
        vw = grid_w.reshape(1).to(torch.int64) * 8
        out, cache_out = self.encoder(
            x,
            valid_h=vh,
            valid_w=vw,
            cache_list=None if is_first_frame else cache_in,
            do_time_conv=not is_first_frame,
            record_cache=True,
        )
        mu = self.conv1(out)[:, :48]
        mu = (mu - self.mean) * self.inv_std
        return _spatial_mask_5d(mu, grid_h, grid_w), cache_out
