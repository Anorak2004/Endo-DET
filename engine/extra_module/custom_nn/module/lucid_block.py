"""
LUCID-Block: Lesion-Aware Unified Calibration and Illumination-Robust Discrimination.

Standalone implementation of the dual-stage intra-layer calibration
block described in the LUCID notes, without inheriting from or simply
wrapping existing blocks.

Stages:
- DSRM: Dual-Stream Reciprocal Modulator
- PCS: Progressive Channel Sculptor
"""

from __future__ import annotations

from typing import Type

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.LayerNorm):
    """
    Simple 2D LayerNorm operating on ``(B, C, H, W)`` tensors.

    This is a lightweight variant used to approximate the \\ ``LN(·)``
    operator in the LUCID formulation while remaining friendly to
    convolutional feature maps.
    """

    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__(num_channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        b, c, h, w = x.shape
        x_ = x.permute(0, 2, 3, 1).contiguous()
        x_ = super().forward(x_)
        return x_.permute(0, 3, 1, 2).contiguous()


class DualStreamReciprocalModulator(nn.Module):
    """
    Stage A: Dual-Stream Reciprocal Modulator (DSRM).

    Explicit implementation of the asymmetric detail/context split and
    reciprocal spatial–channel modulation described in the LUCID notes.
    """

    def __init__(self, dim: int, dim_out: int | None = None) -> None:
        super().__init__()
        dim_out = dim if dim_out is None else dim_out

        # Asymmetric split: detail (narrow) + context (wide).
        self.detail_channels = dim // 4
        self.context_channels = dim - self.detail_channels

        # Detail stream: deep 3×3 stack + 1×1 projection.
        self.detail_conv1 = nn.Conv2d(self.detail_channels, self.detail_channels, 3, padding=1, bias=False)
        self.detail_conv2 = nn.Conv2d(self.detail_channels, self.detail_channels, 3, padding=1, bias=False)
        self.detail_proj = nn.Conv2d(self.detail_channels, self.detail_channels, 1, bias=False)

        # Context stream: lightweight 1×1 projection.
        self.context_proj = nn.Conv2d(self.context_channels, self.context_channels, 1, bias=False)

        # Reciprocal gates.
        self.spatial_gate_conv = nn.Conv2d(self.context_channels, self.detail_channels, 1, bias=False)
        self.spatial_gate_bn = nn.BatchNorm2d(self.detail_channels)

        self.channel_gate_dw = nn.Conv2d(self.detail_channels, self.detail_channels, 3, padding=1, groups=self.detail_channels, bias=False)
        self.channel_gate_gap = nn.AdaptiveAvgPool2d(1)

        self.sigmoid = nn.Sigmoid()

        # Fuse back to full dim_out.
        self.fuse_conv = nn.Conv2d(self.detail_channels + self.context_channels, dim_out, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Split channels.
        f_det, f_ctx = torch.split(x, [self.detail_channels, self.context_channels], dim=1)

        # Detail stream.
        d = F.relu(self.detail_conv1(f_det), inplace=True)
        d = F.relu(self.detail_conv2(d), inplace=True)
        d_exp = self.detail_proj(d)

        # Context stream.
        c_exp = self.context_proj(f_ctx)

        # Spatial gate from context → applied to detail.
        a_spatial = self.sigmoid(self.spatial_gate_bn(self.spatial_gate_conv(c_exp)))
        d_mod = d_exp * a_spatial

        # Channel gate from detail → applied to context.
        ch_feat = self.channel_gate_dw(d_exp)
        a_channel = self.sigmoid(self.channel_gate_gap(ch_feat))  # [B, C_det, 1, 1]
        # Broadcast to context channels via simple 1x1 mapping.
        a_channel_ctx = a_channel.mean(dim=1, keepdim=True)
        c_mod = c_exp * a_channel_ctx

        fused = torch.cat([d_mod, c_mod], dim=1)
        return self.fuse_conv(fused)


class ProgressiveChannelSculptor(nn.Module):
    """
    Stage B: Progressive Channel Sculptor (PCS).

    Expand–depthwise–gating–projection pipeline matching the PCS stage.
    """

    def __init__(
        self,
        dim: int,
        hidden_dim: int | None = None,
        dim_out: int | None = None,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        dim_out = dim if dim_out is None else dim_out
        hidden_dim = hidden_dim or dim_out * 2 // 3

        self.proj_in = nn.Conv2d(dim, 2 * hidden_dim, kernel_size=1, bias=True)
        self.dw = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim, bias=True)
        self.act = nn.GELU()
        self.proj_out = nn.Conv2d(hidden_dim, dim_out, kernel_size=1, bias=True)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # [X, V] split along channels.
        x_proj = self.proj_in(x)
        x_main, v_gate = torch.chunk(x_proj, 2, dim=1)

        x_main = self.act(self.dw(x_main))
        z = x_main * v_gate
        z = self.drop(z)
        z = self.proj_out(z)
        z = self.drop(z)
        return z


class LUCIDBlock(nn.Module):
    """
    Full LUCID block (DSRM + PCS with normalization and residuals).

    Given input :math:`\\mathbf{F} \\in \\mathbb{R}^{C \\times H \\times W}`,
    the block computes

    .. math::

        \\mathbf{F}^{(1)} &= \\mathbf{F}
            + \\operatorname{DSRM}(\\operatorname{LN}(\\mathbf{F})),\\\\
        \\mathbf{F}^{\\text{out}} &= \\mathbf{F}^{(1)}
            + \\operatorname{PCS}(\\operatorname{LN}(\\mathbf{F}^{(1)})).

    Args:
        dim: Number of input channels ``C``.
        norm_layer: Normalization layer class; defaults to LayerNorm2d.
        drop: Dropout probability inside PCS (ConvolutionalGLU).
    """

    def __init__(
        self,
        dim: int,
        norm_layer: Type[nn.Module] = LayerNorm2d,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim = dim

        # Stage A – DSRM
        self.norm1 = norm_layer(dim)
        self.dsrn = DualStreamReciprocalModulator(dim, dim_out=dim)

        # Stage B – PCS
        self.norm2 = norm_layer(dim)
        self.pcs = ProgressiveChannelSculptor(dim, hidden_dim=int(2 * dim / 3), dim_out=dim, drop=drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the LUCID block.

        Args:
            x: Input tensor of shape ``[B, C, H, W]``.

        Returns:
            Tensor of the same shape after dual-stage calibration.
        """

        # Stage A: DSRM with residual.
        y = x + self.dsrn(self.norm1(x))
        # Stage B: PCS with residual.
        y = y + self.pcs(self.norm2(y))
        return y


__all__ = [
    "LayerNorm2d",
    "DualStreamReciprocalModulator",
    "ProgressiveChannelSculptor",
    "LUCIDBlock",
]
