"""
GLIM-Neck: Global–Local Illumination-Modulated Neck (standalone implementation).

This file provides paper-aligned implementations of the GLIM-Neck
components used in the endoscopic setting. It does *not* inherit from
the original GoldYOLO modules; instead the algorithms are reimplemented
in a clearer, more modular form while following the same math as in the
GLIM-Neck notes.

Components:
- GlobalContextPyramidAggregator (GCPA)
- GlobalContextTransformerHead (GCT-Head)
- ResolutionAlignmentPoolFusion (RAPF)
- FIGatedDualInjection (FI-GDI)
"""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from engine.extra_module.ultralytics_nn.conv import Conv
from engine.extra_module.custom_nn.conv_module.FourierConv import FourierConv
from engine.extra_module.custom_nn.conv_module.IDWC import InceptionDWBlock


def _onnx_adaptive_avg_pool2d(x: torch.Tensor, output_size: Tuple[int, int]) -> torch.Tensor:
    """ONNX-friendly adaptive average pooling with integer kernel/stride."""
    stride_size = np.floor(np.array(x.shape[-2:]) / np.array(output_size)).astype(np.int32)
    kernel_size = np.array(x.shape[-2:]) - (np.array(output_size) - 1) * stride_size
    avg = nn.AvgPool2d(kernel_size=list(kernel_size), stride=list(stride_size))
    return avg(x)


def _select_avg_pool() -> callable:
    """Return the appropriate adaptive avg-pooling op depending on export mode."""
    if torch.onnx.is_in_onnx_export():
        return _onnx_adaptive_avg_pool2d
    return F.adaptive_avg_pool2d


class GlobalContextPyramidAggregator(nn.Module):
    """
    Global Context Pyramid Aggregator (GCPA).

    Aggregates multi-scale backbone features at a coarse target stride
    via adaptive pooling and channel concatenation followed by a 1×1
    projection, as described in the GLIM-Neck formulation.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        target_stride: int,
    ) -> None:
        super().__init__()
        self.target_stride = target_stride
        self.proj = Conv(in_channels, out_channels, 1)

    def forward(self, inputs: Sequence[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            inputs: list of feature maps [F8, F16, F32] in C×H×W format.
        Returns:
            Aggregated context tensor G0 at stride target_stride.
        """
        assert len(inputs) > 0, "GCPA expects a non-empty feature list."
        _, _, h_last, w_last = inputs[-1].shape
        h_t = (h_last - 1) // self.target_stride + 1
        w_t = (w_last - 1) // self.target_stride + 1
        output_size = (h_t, w_t)

        pool = _select_avg_pool()
        pooled = [pool(x, output_size) for x in inputs]
        fused = torch.cat(pooled, dim=1)
        return self.proj(fused)


def _drop_path(x: torch.Tensor, drop_prob: float = 0.0, training: bool = False) -> torch.Tensor:
    """Stochastic depth / DropPath implementation."""
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1.0 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    return x.div(keep_prob) * random_tensor


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return _drop_path(x, self.drop_prob, self.training)


class GLIMMLP(nn.Module):
    """Depthwise-enhanced MLP used inside GCT-Head."""

    def __init__(self, dim: int, hidden_dim: int, drop: float = 0.0) -> None:
        super().__init__()
        self.fc1 = Conv(dim, hidden_dim, act=False)
        self.dw = nn.Conv2d(hidden_dim, hidden_dim, 3, 1, 1, groups=hidden_dim, bias=True)
        self.act = nn.ReLU6(inplace=True)
        self.fc2 = Conv(hidden_dim, dim, act=False)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.dw(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class GLIMAttention(nn.Module):
    """
    Lightweight multi-head attention over spatial tokens.

    Operates on NCHW tensors by internally reshaping to head × key_dim
    format and applying standard dot-product attention.
    """

    def __init__(self, dim: int, key_dim: int, num_heads: int, attn_ratio: float = 2.0) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.key_dim = key_dim
        self.scale = key_dim ** -0.5
        self.d = int(attn_ratio * key_dim)
        self.dh = self.d * num_heads

        self.to_q = Conv(dim, num_heads * key_dim, 1, act=False)
        self.to_k = Conv(dim, num_heads * key_dim, 1, act=False)
        self.to_v = Conv(dim, self.dh, 1, act=False)
        self.proj = nn.Sequential(nn.ReLU6(inplace=True), Conv(self.dh, dim, act=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape

        q = self.to_q(x).reshape(b, self.num_heads, self.key_dim, h * w).permute(0, 1, 3, 2)
        k = self.to_k(x).reshape(b, self.num_heads, self.key_dim, h * w)
        v = self.to_v(x).reshape(b, self.num_heads, self.d, h * w).permute(0, 1, 3, 2)

        attn = torch.matmul(q, k) * self.scale
        attn = attn.softmax(dim=-1)
        out = torch.matmul(attn, v)

        out = out.permute(0, 1, 3, 2).reshape(b, self.dh, h, w)
        return self.proj(out)


class GlobalContextTransformerBlock(nn.Module):
    """Single GCT-Head block: Attention + depthwise MLP with residuals."""

    def __init__(
        self,
        dim: int,
        key_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        attn_ratio: float = 2.0,
        drop: float = 0.0,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.attn = GLIMAttention(dim, key_dim=key_dim, num_heads=num_heads, attn_ratio=attn_ratio)
        hidden_dim = int(dim * mlp_ratio)
        self.mlp = GLIMMLP(dim, hidden_dim, drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path(self.attn(x))
        x = x + self.drop_path(self.mlp(x))
        return x


class GlobalContextTransformerHead(nn.Module):
    """
    Global Context Transformer Head (GCT-Head).

    Applies a small stack of attention+MLP blocks to the coarse global
    tensor G0 and then projects it to level-specific channel slices.
    """

    def __init__(
        self,
        embedding_dim: int,
        level_splits: Sequence[int],
        block_depth: int = 2,
        key_dim: int = 8,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        attn_ratio: float = 2.0,
        drop: float = 0.0,
        drop_path: float | Sequence[float] = 0.0,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList()
        for i in range(block_depth):
            dp = drop_path[i] if isinstance(drop_path, (list, tuple)) else drop_path
            self.blocks.append(
                GlobalContextTransformerBlock(
                    dim=embedding_dim,
                    key_dim=key_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    attn_ratio=attn_ratio,
                    drop=drop,
                    drop_path=dp,
                )
            )
        self.proj = nn.Conv2d(embedding_dim, sum(level_splits), kernel_size=1)
        self.level_splits = list(level_splits)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            x = blk(x)
        return self.proj(x)


class ResolutionAlignmentPoolFusion(nn.Module):
    """
    Resolution-Alignment Pooling Fusion (RAPF).

    Aligns a low-resolution feature to a higher-resolution one via
    adaptive average pooling (or ONNX-friendly approximation) and
    concatenates them along channels.
    """

    def forward(self, features: Sequence[torch.Tensor]) -> torch.Tensor:
        assert len(features) == 2, "RAPF expects exactly two feature maps."
        x_low, x_high = features
        _, _, h, w = x_high.shape
        pool = _select_avg_pool()
        x_low = pool(x_low, (h, w))
        return torch.cat([x_low, x_high], dim=1)


class FIGatedDualInjection(nn.Module):
    """
    FI-GDI: FourierConv + InceptionDWB Gated Dual Injection.

    For each level ℓ, combines a local feature L_ℓ with a sliced global
    context M_ℓ using:

        a_ℓ = σ(R(W_a * M_ℓ))
        g_ℓ = R( FourierConv(M_ℓ) )
        Y_ℓ = InceptionDWB(L_ℓ) ⊙ a_ℓ + g_ℓ
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        global_splits: Sequence[int],
        global_index: int,
        fourier_size: Tuple[int, int],
    ) -> None:
        super().__init__()
        self.global_splits = list(global_splits)
        self.global_index = int(global_index)

        # Local branch: multi-receptive-field depthwise block.
        self.local_block = InceptionDWBlock(in_channels, out_channels)

        # Global branch: gating and FourierConv.
        g_ch = self.global_splits[self.global_index]
        self.global_gate_conv = Conv(g_ch, out_channels, 1, act=False)
        self.global_fourier = FourierConv(g_ch, out_channels, size=fourier_size, act=False)
        self.gate_act = nn.Hardsigmoid(inplace=True)

    def forward(self, x: Sequence[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            x: [L, G] where
               L: local feature, shape [B, C_in, H, W]
               G: concatenated global context, shape [B, sum(global_splits), H_g, W_g]
        """
        x_local, x_global = x
        b, c, h, w = x_local.shape
        _, g_c, g_h, g_w = x_global.shape

        # Slice global context channels for this level.
        splits = torch.split(x_global, self.global_splits, dim=1)
        g_slice = splits[self.global_index]

        # Local path.
        local_feat = self.local_block(x_local)

        # Global gate and Fourier context.
        gate_feat = self.global_gate_conv(g_slice)
        fourier_feat = self.global_fourier(g_slice)

        # Resize to match local resolution if necessary.
        if h < g_h or w < g_w:
            pool = _select_avg_pool()
            out_size = (h, w)
            gate_feat = pool(gate_feat, out_size)
            fourier_feat = pool(fourier_feat, out_size)
        else:
            gate_feat = F.interpolate(gate_feat, size=(h, w), mode="bilinear", align_corners=False)
            fourier_feat = F.interpolate(fourier_feat, size=(h, w), mode="bilinear", align_corners=False)

        gate = self.gate_act(gate_feat)
        return local_feat * gate + fourier_feat
    
class InjectionMultiSum_Auto_pool_Adaptive(nn.Module):
    """自适应版 IMAP：结构与 InjectionMultiSum_Auto_pool 相同，
    只是把原来的直接相加改成带可训练权重的自适应融合。"""

    def __init__(
            self,
            inp: int,
            oup: int,
            global_inp: list,
            flag: int,
            fusion_init: float = 0.0
    ) -> None:
        super().__init__()
        self.global_inp = global_inp
        self.flag = flag
        # 与 InjectionMultiSum_Auto_pool 完全相同的局部/全局 conv 定义
        self.local_embedding = Conv(inp, oup, 1, act=False)
        self.global_embedding = Conv(global_inp[self.flag], oup, 1, act=False)
        self.global_act = Conv(global_inp[self.flag], oup, 1, act=False)
        self.act = nn.Hardsigmoid()
        # 标量参数，经 sigmoid 后得到 w∈(0,1)，控制局部/全局比例
        self.fuse_alpha = nn.Parameter(torch.tensor(fusion_init))

    def forward(self, x):
        """
        x_g: global features
        x_l: local features
        """
        x_l, x_g = x
        B, C, H, W = x_l.shape
        g_B, g_C, g_H, g_W = x_g.shape
        use_pool = H < g_H

        gloabl_info = x_g.split(self.global_inp, dim=1)[self.flag]

        local_feat = self.local_embedding(x_l)

        global_act = self.global_act(gloabl_info)
        global_feat = self.global_embedding(gloabl_info)

        if use_pool:
            avg_pool = _select_avg_pool()
            output_size = np.array([H, W])

            sig_act = avg_pool(global_act, output_size)
            global_feat = avg_pool(global_feat, output_size)
        else:
            sig_act = F.interpolate(self.act(global_act), size=(H, W), mode='bilinear', align_corners=False)
            global_feat = F.interpolate(global_feat, size=(H, W), mode='bilinear', align_corners=False)

        # 自适应融合：w 控制局部/全局分支比例
        local_branch = local_feat * sig_act
        w = torch.sigmoid(self.fuse_alpha)
        out = w * local_branch + (1.0 - w) * global_feat
        return out    


class AdaptiveGlobalContextModule(nn.Module):
    """
    Unified module that adapts between GCPA and RAPF behaviour.

    - If given >=3 feature maps: use GCPA-style global context aggregation.
    - If given exactly 2 feature maps: use RAPF-style resolution-aligned fusion.
    - If given a single feature map: return it unchanged.

    This is designed so that config code can reference a single neck
    module while still reproducing the original GCPA and RAPF logic
    depending on how many feature levels are provided.
    """

    def __init__(
        self,
        in_channels: int | None = None,
        out_channels: int | None = None,
        target_stride: int | None = None,
    ) -> None:
        """
        Args:
            in_channels: total input channels for GCPA when using >=3 features
                         (typically sum of per-level channels).
            out_channels: output channels of the GCPA 1×1 projection.
            target_stride: target stride for GCPA pooling grid.

        When all three arguments are provided, the GCPA branch is
        enabled. If they are omitted, only RAPF behaviour (and identity
        for single-input) is available.
        """
        super().__init__()

        self._has_gcpa = (
            in_channels is not None and out_channels is not None and target_stride is not None
        )
        self.gcpa = (
            GlobalContextPyramidAggregator(
                in_channels=in_channels,
                out_channels=out_channels,
                target_stride=target_stride,
            )
            if self._has_gcpa
            else None
        )
        self.rapf = ResolutionAlignmentPoolFusion()

    def forward(self, inputs: Sequence[torch.Tensor]) -> torch.Tensor:
        num_feats = len(inputs)
        assert num_feats > 0, "AdaptiveGlobalContextModule expects a non-empty feature list."

        # Single level: nothing to aggregate, passthrough.
        if num_feats == 1:
            return inputs[0]

        # Two levels: RAPF-style resolution alignment + concat.
        if num_feats == 2:
            return self.rapf(inputs)

        # Three or more levels: GCPA-style global context pyramid.
        assert (
            self.gcpa is not None
        ), "GCPA path requires in_channels, out_channels and target_stride at init."
        return self.gcpa(inputs)


# Aliases used in notes / configs.
GCPA = AdaptiveGlobalContextModule
GCTHead = GlobalContextTransformerHead
RAPF = AdaptiveGlobalContextModule
FIGDI = FIGatedDualInjection

__all__ = [
    "GlobalContextPyramidAggregator",
    "GlobalContextTransformerHead",
    "ResolutionAlignmentPoolFusion",
    "AdaptiveGlobalContextModule",
    "FIGatedDualInjection",
    "GCPA",
    "GCTHead",
    "RAPF",
    "FIGDI",
]
