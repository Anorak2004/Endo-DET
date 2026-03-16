from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class AdaptiveLesionDiscriminativeFiltering(nn.Module):
    """
    Adaptive Lesion-Discriminative Filtering (ALDF) attention block.

    Standalone implementation following the ALDF formulation:
    Partition → 3D Projection → Flatten → Sparse Simplex Projection.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,     
        retention_ratio: float = 0.8,
        groups: int = 4,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.retention_ratio = retention_ratio
        self.groups = groups
        self.dim_group = dim // groups

        self.temperature = nn.Parameter(torch.ones(1, num_heads, 1, 1))

        # 3D grouped projections: Conv3D 1x1x1 → depthwise 1x3x3.
        self.qkv = nn.Conv3d(groups, groups * 3, kernel_size=(1, 1, 1), bias=False)
        self.qkv_dw = nn.Conv3d(
            groups * 3,
            groups * 3,
            kernel_size=(1, 3, 3),
            padding=(0, 1, 1),
            groups=groups * 3,
            bias=bias,
        )
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, C, H, W]
        Returns:
            Tensor of same shape after sparse selective attention.
        """
        b, c, h, w = x.shape
        assert c % self.groups == 0, "Channel dim must be divisible by groups."

        # Partition channels into groups: [B, G, C/G, H, W]
        x_g = x.reshape(b, self.groups, c // self.groups, h, w)

        # 3D projection to Q/K/V with spatial depthwise refinement.
        qkv = self.qkv_dw(self.qkv(x_g))
        q, k, v = qkv.chunk(3, dim=1)

        # Flatten to multi-head tokens along (H * W * G).
        q = rearrange(q, "b g (head c) h w -> b head c (h w g)", head=self.num_heads)
        k = rearrange(k, "b g (head c) h w -> b head c (h w g)", head=self.num_heads)
        v = rearrange(v, "b g (head c) h w -> b head c (h w g)", head=self.num_heads)

        # L2 normalization stabilizes logits.
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        _, _, _, n_tokens = q.shape  # N = H * W * G

        # Sparse Simplex Projection via top-k masking.
        logits = torch.matmul(q.transpose(-2, -1), k) * self.temperature  # [B, Hh, N, N]

        k_top = max(1, int(n_tokens * self.retention_ratio))
        topk_idx = logits.topk(k=k_top, dim=-1, largest=True)[1]

        mask = torch.zeros_like(logits, dtype=torch.bool)
        mask.scatter_(-1, topk_idx, True)

        masked_logits = torch.where(mask, logits, torch.full_like(logits, float("-inf")))
        attn = masked_logits.softmax(dim=-1)

        # Aggregate values only over selected tokens.
        out = torch.matmul(attn, v.transpose(-2, -1)).transpose(-2, -1)  # [B, Hh, C_h, N]

        # Back to grouped 3D layout then to NCHW.
        out = rearrange(
            out,
            "b head c (h w g) -> b (g head c) h w",
            head=self.num_heads,
            h=h,
            w=w,
            g=self.groups,
        )
        out = self.project_out(out)
        return out


class ALDFEncoderLayer(nn.Module):
    """
    Conv-friendly encoder layer that integrates ALDF.

    Structure (following the pseudocode in the ALDF notes):

    .. code-block:: text

        X_1 = X + Drop(ALDF(Norm(X)))
        X_2 = X_1 + Drop(FFN(Norm(X_1)))

    where ALDF is implemented by :class:`AdaptiveLesionDiscriminativeFiltering`
    and FFN is a 1×1 → depthwise 3×3 → 1×1 convolutional MLP.

    Args:
        dim: Channel dimension of the input feature map.
        num_heads: Number of ALDF attention heads.
        groups: Number of channel groups.
        retention_ratio: Retention ratio :math:`\\alpha` for ALDF.
        ff_ratio: Expansion ratio of the feed-forward network.
        dropout: Dropout probability applied after ALDF and FFN.
        norm_layer: Normalization layer class (defaults to BatchNorm2d).
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        groups: int = 4,
        retention_ratio: float = 0.8,
        ff_ratio: int = 4,
        dropout: float = 0.1,
        norm_layer: type[nn.Module] = nn.BatchNorm2d,
    ) -> None:
        super().__init__()
        self.dim = dim

        self.norm1 = norm_layer(dim)
        self.aldf = AdaptiveLesionDiscriminativeFiltering(
            dim=dim,
            num_heads=num_heads,
            retention_ratio=retention_ratio,
            groups=groups,
        )
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = norm_layer(dim)
        hidden_dim = ff_ratio * dim
        self.ffn = nn.Sequential(
            nn.Conv2d(dim, hidden_dim, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim, bias=True),
            nn.GELU(),
            nn.Conv2d(hidden_dim, dim, kernel_size=1, bias=True),
        )
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the ALDF encoder layer.

        Args:
            x: Input tensor of shape ``[B, C, H, W]``.

        Returns:
            Tensor of the same shape after ALDF attention and FFN.
        """

        # Stage 1: ALDF attention with residual.
        y = x + self.drop1(self.aldf(self.norm1(x)))
        # Stage 2: Conv-FFN with residual.
        y = y + self.drop2(self.ffn(self.norm2(y)))
        return y


__all__ = ["AdaptiveLesionDiscriminativeFiltering", "ALDFEncoderLayer"]
