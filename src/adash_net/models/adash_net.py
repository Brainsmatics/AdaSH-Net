from __future__ import annotations

from typing import Sequence, Tuple

import torch
import torch.nn as nn

SH_ORDER_SPLITS: Tuple[int, ...] = (1, 5, 9, 13)


class SHAwareEncoder(nn.Module):
    """Spherical-harmonic order-aware encoder.

    The input FOD/TOD coefficients are split by SH order. For lmax=6 and
    even-order real SH coefficients, the channel split is 1, 5, 9 and 13.
    """

    def __init__(
        self,
        order_splits: Sequence[int] = SH_ORDER_SPLITS,
        out_channels: int = 64,
        groups: int = 8,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.order_splits = tuple(order_splits)
        self.num_orders = len(self.order_splits)
        self.out_channels = out_channels

        self.order_projections = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv3d(n_channels, out_channels, kernel_size=3, padding=1),
                    nn.GroupNorm(groups, out_channels),
                    nn.SiLU(),
                    nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1),
                )
                for n_channels in self.order_splits
            ]
        )

        self.norm = nn.LayerNorm(out_channels)
        self.cross_order_attn = nn.MultiheadAttention(
            out_channels, num_heads=num_heads, batch_first=True
        )
        self.fusion = nn.Sequential(
            nn.Conv3d(out_channels * self.num_orders, out_channels, kernel_size=1),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError(f"Expected 5D tensor [B,C,D,H,W], got shape {tuple(x.shape)}")
        if x.shape[1] != sum(self.order_splits):
            raise ValueError(
                f"Input channel count {x.shape[1]} does not match SH splits {self.order_splits}"
            )

        batch_size = x.shape[0]
        orders = torch.split(x, self.order_splits, dim=1)
        order_feats = [proj(order) for proj, order in zip(self.order_projections, orders)]

        tokens = torch.stack([feat.mean(dim=(2, 3, 4)) for feat in order_feats], dim=1)
        tokens = self.norm(tokens)
        attn_out, _ = self.cross_order_attn(tokens, tokens, tokens)

        modulated = []
        for idx, feat in enumerate(order_feats):
            weight = torch.sigmoid(attn_out[:, idx, :]).view(
                batch_size, self.out_channels, 1, 1, 1
            )
            modulated.append(feat * weight)

        return self.fusion(torch.cat(modulated, dim=1))


class SHAwareDecoder(nn.Module):
    """Order-specific decoder for reconstructing SH coefficient groups."""

    def __init__(
        self,
        order_splits: Sequence[int] = SH_ORDER_SPLITS,
        in_channels: int = 64,
        groups: int = 8,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.order_splits = tuple(order_splits)
        self.num_orders = len(self.order_splits)

        self.order_extractors = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv3d(in_channels, in_channels, kernel_size=3, padding=1),
                    nn.GroupNorm(groups, in_channels),
                    nn.SiLU(),
                )
                for _ in range(self.num_orders)
            ]
        )
        self.attn_norm = nn.LayerNorm(in_channels)
        self.cross_order_attn = nn.MultiheadAttention(
            in_channels, num_heads=num_heads, batch_first=True
        )
        self.final_projections = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv3d(in_channels, in_channels, kernel_size=3, padding=1),
                    nn.SiLU(),
                    nn.Conv3d(in_channels, n_channels, kernel_size=1),
                )
                for n_channels in self.order_splits
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, _, _, _ = x.shape
        order_feats = [extractor(x) for extractor in self.order_extractors]

        tokens = torch.stack([feat.mean(dim=(2, 3, 4)) for feat in order_feats], dim=1)
        tokens = self.attn_norm(tokens)
        attn_out, _ = self.cross_order_attn(tokens, tokens, tokens)

        outputs = []
        for idx, projection in enumerate(self.final_projections):
            gate = torch.sigmoid(attn_out[:, idx, :]).view(batch_size, channels, 1, 1, 1)
            outputs.append(projection(order_feats[idx] * gate))

        return torch.cat(outputs, dim=1)


class ResidualBlock3D(nn.Module):
    """Pre-activation 3D residual block."""

    def __init__(self, in_channels: int, out_channels: int, groups: int = 8) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, in_channels)
        self.act1 = nn.SiLU()
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(groups, out_channels)
        self.act2 = nn.SiLU()
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1)
        self.skip = (
            nn.Conv3d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.act1(self.norm1(x)))
        h = self.conv2(self.act2(self.norm2(h)))
        return h + self.skip(x)


class AdaSHNet(nn.Module):
    """AdaSH-Net for patch-to-patch FOD/TOD optimization.

    Expected tensor shape is [B, 28, 7, 7, 7]. The architecture keeps the
    SH-order-aware encoder/decoder and a lightweight 3D residual U-Net
    backbone. The training script uses ordinary MSE between the full predicted
    patch and the target patch.
    """

    def __init__(
        self,
        in_channels: int = 28,
        out_channels: int = 28,
        base_channels: int = 64,
        sh_order_splits: Sequence[int] = SH_ORDER_SPLITS,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.base_channels = base_channels
        self.sh_order_splits = tuple(sh_order_splits)

        if sum(self.sh_order_splits) != in_channels:
            raise ValueError(
                f"sum(sh_order_splits)={sum(self.sh_order_splits)} must equal in_channels={in_channels}"
            )
        if out_channels != in_channels:
            raise ValueError("This implementation assumes out_channels == in_channels.")

        mid_channels = base_channels * 4

        self.sh_encoder = SHAwareEncoder(
            order_splits=self.sh_order_splits, out_channels=base_channels
        )
        self.enc_block = ResidualBlock3D(base_channels, base_channels)

        # For 7x7x7 patches: 7 -> 3.
        self.down = nn.Conv3d(base_channels, mid_channels, kernel_size=3, stride=2, padding=0)

        self.bottleneck1 = ResidualBlock3D(mid_channels, mid_channels)
        self.bottleneck2 = ResidualBlock3D(mid_channels, mid_channels)
        self.bottleneck3 = ResidualBlock3D(mid_channels, mid_channels)

        # For 3x3x3 latent maps: 3 -> 7.
        self.up = nn.ConvTranspose3d(mid_channels, base_channels, kernel_size=3, stride=2, padding=0)
        self.dec_block = ResidualBlock3D(base_channels * 2, base_channels)
        self.sh_decoder = SHAwareDecoder(
            order_splits=self.sh_order_splits, in_channels=base_channels
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.sh_encoder(x)
        x = self.enc_block(x)
        skip = x

        x = self.down(x)
        x = self.bottleneck1(x)
        x = self.bottleneck2(x)
        x = self.bottleneck3(x)

        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        x = self.dec_block(x)
        return self.sh_decoder(x)


# Backward-compatible alias for checkpoints/scripts that still use FlowNet.
FlowNet = AdaSHNet
