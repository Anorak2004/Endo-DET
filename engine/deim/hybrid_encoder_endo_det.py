"""
Endo-DET encoder: ALDF + multi-scale fusion + LUCID integration.

This module extends the DEIM HybridEncoder with the domain-specific
components described in the Endo-DET paper:

- ALDF (Adaptive Lesion-Discriminative Filtering) inside the encoder.
- LUCID blocks after multi-scale fusion.

The GLIM-Neck standalone components are provided separately in
`engine/extra_module/custom_nn/neck_module/glim_neck.py`.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core import register
from .hybrid_encoder import HybridEncoder
from engine.extra_module.custom_nn.transformer.aldf import ALDFEncoderLayer
from engine.extra_module.custom_nn.module.lucid_block import LUCIDBlock

__all__ = ["HybridEncoder_EndoDET"]


@register()
class HybridEncoder_EndoDET(HybridEncoder):
    """Endo-DET encoder built on top of the DEIM HybridEncoder."""

    __share__ = ["eval_spatial_size"]

    def __init__(
        self,
        in_channels=...,
        feat_strides=...,
        hidden_dim: int = 256,
        nhead: int = 8,
        dim_feedforward: int = 1024,
        dropout: float = 0.0,
        enc_act: str = "gelu",
        use_encoder_idx=...,
        num_encoder_layers: int = 1,
        pe_temperature: int = 10000,
        expansion: float = 1.0,
        depth_mult: float = 1.0,
        act: str = "silu",
        eval_spatial_size=None,
        version: str = "dfine",
    ) -> None:
        super().__init__(
            in_channels=in_channels,
            feat_strides=feat_strides,
            hidden_dim=hidden_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            enc_act=enc_act,
            use_encoder_idx=use_encoder_idx,
            num_encoder_layers=num_encoder_layers,
            pe_temperature=pe_temperature,
            expansion=expansion,
            depth_mult=depth_mult,
            act=act,
            eval_spatial_size=eval_spatial_size,
            version=version,
        )

        ff_ratio = max(1, dim_feedforward // hidden_dim)
        self.encoder = nn.ModuleList(
            [
                nn.Sequential(
                    *[
                        ALDFEncoderLayer(
                            dim=hidden_dim,
                            num_heads=nhead,
                            groups=4,
                            retention_ratio=0.8,
                            ff_ratio=ff_ratio,
                            dropout=dropout,
                        )
                        for _ in range(num_encoder_layers)
                    ]
                )
                for _ in range(len(use_encoder_idx))
            ]
        )

        self.lucid_blocks = nn.ModuleList(
            [LUCIDBlock(hidden_dim) for _ in range(len(in_channels))]
        )

    def forward(self, feats):
        assert len(feats) == len(self.in_channels)
        proj_feats = [self.input_proj[i](feat) for i, feat in enumerate(feats)]

        if self.num_encoder_layers > 0:
            for i, enc_ind in enumerate(self.use_encoder_idx):
                x = proj_feats[enc_ind]
                _, c, h, w = x.shape

                if self.training or self.eval_spatial_size is None:
                    pos_embed = self.build_2d_sincos_position_embedding(
                        w, h, self.hidden_dim, self.pe_temperature
                    ).to(x.device)
                else:
                    pos_embed = getattr(self, f"pos_embed{enc_ind}", None).to(x.device)

                pos_nchw = (
                    pos_embed.view(1, h * w, c)
                    .permute(0, 2, 1)
                    .reshape(1, c, h, w)
                )
                proj_feats[enc_ind] = self.encoder[i](x + pos_nchw)

        inner_outs = [proj_feats[-1]]
        for idx in range(len(self.in_channels) - 1, 0, -1):
            feat_high = inner_outs[0]
            feat_low = proj_feats[idx - 1]
            feat_high = self.lateral_convs[len(self.in_channels) - 1 - idx](feat_high)
            inner_outs[0] = feat_high
            upsample_feat = F.interpolate(feat_high, scale_factor=2.0, mode="nearest")
            inner_out = self.fpn_blocks[len(self.in_channels) - 1 - idx](
                torch.concat([upsample_feat, feat_low], dim=1)
            )
            inner_outs.insert(0, inner_out)

        outs = [inner_outs[0]]
        for idx in range(len(self.in_channels) - 1):
            feat_low = outs[-1]
            feat_high = inner_outs[idx + 1]
            downsample_feat = self.downsample_convs[idx](feat_low)
            out = self.pan_blocks[idx](
                torch.concat([downsample_feat, feat_high], dim=1)
            )
            outs.append(out)

        return [self.lucid_blocks[i](o) for i, o in enumerate(outs)]
