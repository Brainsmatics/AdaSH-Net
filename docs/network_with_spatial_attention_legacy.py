import math
from typing import Tuple, Dict, Optional, Union, Any
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

SH_ORDER_SPLITS = [1, 5, 9, 13]


class SHAwareEncoder(nn.Module):
    def __init__(self, out_channels: int = 64, groups: int = 8):
        super().__init__()
        self.order_splits = SH_ORDER_SPLITS
        self.num_orders = len(self.order_splits)
        self.out_channels = out_channels

        # 每阶独立升维，并加入 AdaGN 调制
        self.order_projections = nn.ModuleList([
            nn.Sequential(
                nn.Conv3d(n, out_channels, kernel_size=3, padding=1),
                nn.GroupNorm(groups, out_channels),
                nn.SiLU(),
                nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1),
            ) for n in self.order_splits
        ])

        self.norm = nn.LayerNorm(out_channels)
        self.cross_order_attn = nn.MultiheadAttention(out_channels, num_heads=4, batch_first=True)

        self.fusion = nn.Sequential(
            nn.Conv3d(out_channels * self.num_orders, out_channels, kernel_size=1),
            nn.GroupNorm(8, out_channels),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, _, D, H, W = x.shape
        orders = torch.split(x, self.order_splits, dim=1)

        # 1. 独立升维 (每个 Conv 块内部已有 AdaGN)
        order_feats = []
        for i, proj in enumerate(self.order_projections):
            # 分步执行以注入 t_emb
            h = proj[0](orders[i])  # Conv3d
            h = proj[1](h)  # GN
            h = proj[2](h)  # SiLU
            h = proj[3](h)  # Conv3d
            order_feats.append(h)

        # 2. 注意力
        tokens = torch.stack([f.mean(dim=[2, 3, 4]) for f in order_feats], dim=1)
        tokens = self.norm(tokens)

        attn_out, _ = self.cross_order_attn(tokens, tokens, tokens)

        # 3. 调制与融合
        modulated = []
        for i, feat in enumerate(order_feats):
            w = torch.sigmoid(attn_out[:, i, :]).view(B, self.out_channels, 1, 1, 1)
            modulated.append(feat * w)

        return self.fusion(torch.cat(modulated, dim=1))


class SHAwareDecoder(nn.Module):

    def __init__(self, in_channels: int = 64, groups: int = 8):
        super().__init__()
        self.order_splits = SH_ORDER_SPLITS
        self.num_orders = len(self.order_splits)

        # 初始特征提取 + 时间调制
        self.order_extractors = nn.ModuleList([
            nn.Sequential(
                nn.Conv3d(in_channels, in_channels, kernel_size=3, padding=1),
                nn.GroupNorm(groups, in_channels),
                nn.SiLU()
            ) for _ in range(self.num_orders)
        ])

        self.attn_norm = nn.LayerNorm(in_channels)
        self.cross_order_attn = nn.MultiheadAttention(in_channels, num_heads=4, batch_first=True)

        # 针对还原层的时间调制
        self.final_projections = nn.ModuleList([
            nn.Sequential(
                nn.Conv3d(in_channels, in_channels, kernel_size=3, padding=1),
                nn.SiLU(),
                nn.Conv3d(in_channels, n, kernel_size=1)
            ) for n in self.order_splits
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, D, H, W = x.shape
        order_feats = []
        for extractor in self.order_extractors:
            h = extractor[0](x)
            h = extractor[1](h)
            h = extractor[2](h)
            order_feats.append(h)

        # 2. 跨阶注意力
        tokens = torch.stack([f.mean(dim=[2, 3, 4]) for f in order_feats], dim=1)
        tokens = self.attn_norm(tokens)
        attn_out, _ = self.cross_order_attn(tokens, tokens, tokens)

        # 3. 调制输出
        outputs = []
        for i, proj in enumerate(self.final_projections):
            gate = torch.sigmoid(attn_out[:, i, :]).view(B, C, 1, 1, 1)
            feat = order_feats[i] * gate
            outputs.append(proj(feat))

        return torch.cat(outputs, dim=1)


class SelfAttention3D(nn.Module):

    def __init__(self, channels: int, num_heads: int = 8):
        super().__init__()
        self.num_heads = num_heads
        self.norm = nn.GroupNorm(8, channels)
        self.qkv = nn.Conv3d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv3d(channels, channels, kernel_size=1)
        # 零初始化，初始状态接近恒等
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, D, H, W = x.shape
        h = self.norm(x)

        qkv = self.qkv(h)  # (B, 3*C, D, H, W)
        qkv = qkv.reshape(B, 3, self.num_heads, C // self.num_heads, D * H * W)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]  # (B, heads, C//heads, N)

        q = q.permute(0, 1, 3, 2)  # (B, heads, N, C//heads)
        k = k.permute(0, 1, 3, 2)
        v = v.permute(0, 1, 3, 2)

        # Scaled dot-product attention
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.permute(0, 1, 3, 2).reshape(B, C, D, H, W)

        return x + self.proj(attn)


class ResBlock3D(nn.Module):

    def __init__(self, in_channels: int, out_channels: int, groups: int = 8):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.norm1 = nn.GroupNorm(groups, in_channels)
        self.act1 = nn.SiLU()
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1)

        self.norm2 = nn.GroupNorm(groups, out_channels)
        self.act2 = nn.SiLU()
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1)

        if in_channels != out_channels:
            self.skip = nn.Conv3d(in_channels, out_channels, kernel_size=1)
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        h = self.act1(h)
        h = self.conv1(h)

        h = self.norm2(h)
        h = self.act2(h)
        h = self.conv2(h)

        return h + self.skip(x)


class FlowNet(nn.Module):

    def __init__(
            self,
            in_channels: int = 28,
            out_channels: int = 28,
            base_channels: int = 64,
            sh_order_splits: Tuple[int, ...] = (1, 5, 9, 13),
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.base_channels = base_channels
        self.sh_order_splits = sh_order_splits

        # 可学习的球谐阶权重（初始化为 1.0）
        # 每个球谐阶一个权重，用于加权 MSE loss
        self.sh_order_weights = nn.Parameter(
            torch.ones(len(sh_order_splits), dtype=torch.float32)
        )

        # mid_channels_half = base_channels * 2  # 128
        mid_channels = base_channels * 4  # 256

        # ============== Encoder ==============
        self.sh_encoder = SHAwareEncoder(out_channels=base_channels)
        self.enc_block1 = ResBlock3D(base_channels, base_channels)

        self.down1 = nn.Conv3d(base_channels, mid_channels, kernel_size=3, stride=1, padding=0)

        # ============== Bottleneck ==============
        self.bottleneck1 = ResBlock3D(mid_channels, mid_channels)
        self.bottleneck2 = ResBlock3D(mid_channels, mid_channels)
        self.bottleneck_attn = SelfAttention3D(mid_channels, num_heads=8)
        self.bottleneck3 = ResBlock3D(mid_channels, mid_channels)

        # ============== Decoder ==============

        self.up2 = nn.ConvTranspose3d(mid_channels, base_channels, kernel_size=3, stride=1, padding=0,
                                      output_padding=0)
        self.dec_block2 = ResBlock3D(base_channels * 2, base_channels)  # 拼接 skip1

        # ============== SH 感知解码器 ==============
        self.sh_decoder = SHAwareDecoder(in_channels=base_channels)

    def forward(self, x_t: torch.Tensor) -> torch.Tensor:
        # ============== Encoder ==============
        x = self.sh_encoder(x_t)  # (B, 28, 7, 7, 7) -> (B, 64, 7, 7, 7)
        x = self.enc_block1(x)  # (B, 64, 7, 7, 7)
        skip1 = x  # 保存 7x7x7 的 skip connection

        x = self.down1(x)

        # ============== Bottleneck ==============
        x = self.bottleneck1(x)  # (B, 256, 3, 3, 3)
        x = self.bottleneck2(x)
        x = self.bottleneck_attn(x)
        x = self.bottleneck3(x)

        # ============== Decoder ==============

        x = self.up2(x)  # (B, 128, 5, 5, 5) -> (B, 64, 7, 7, 7)
        x = torch.cat([x, skip1], dim=1)  # (B, 128, 7, 7, 7) - 拼接 7x7x7 skip
        x = self.dec_block2(x)  # (B, 64, 7, 7, 7)

        pred = self.sh_decoder(x)  # (B, 64, 7, 7, 7) -> (B, 28, 7, 7, 7)
        return pred


def flownet_loss(
        model: FlowNet,
        x0: torch.Tensor,
        x1: torch.Tensor,
) -> Tuple[int, Dict[str, Any]]:
    """
    改进的损失函数：
    1. 删除 acc_loss
    2. 使用可学习的球谐阶权重加权 MSE loss

    Args:
        model: FlowNet 模型
        x0: 输入 [B, C, D, H, W]
        x1: 目标 [B, C, D, H, W]

    Returns:
        loss_total: 总损失
        stats: 统计信息字典
    """
    x_in = x0
    x_pred = model(x_in)  # [B, C, D, H, W]

    # 按球谐阶分组计算加权 MSE loss
    sh_order_splits = model.sh_order_splits
    sh_weights = torch.softmax(model.sh_order_weights, dim=0)  # 归一化权重

    # 分组计算损失
    loss_per_order = []
    loss_per_order_raw = []  # 未加权的原始loss，用于监控
    start_idx = 0
    for i, n_channels in enumerate(sh_order_splits):
        end_idx = start_idx + n_channels

        # 提取当前阶的预测和目标
        pred_order = x_pred[:, start_idx:end_idx]
        gt_order = x1[:, start_idx:end_idx]

        # 计算当前阶的 MSE，使用平方根归一化
        # 这样可以避免系数多的阶（如第3阶13个系数）主导梯度
        # 但不会像除以 n_channels 那样导致 loss 过小
        loss_order_raw = F.mse_loss(pred_order, gt_order, reduction='mean')
        loss_order = loss_order_raw / math.sqrt(n_channels)  # 平方根归一化

        loss_per_order_raw.append(loss_order_raw)

        # 加权
        weighted_loss = sh_weights[i] * loss_order
        loss_per_order.append(weighted_loss)

        start_idx = end_idx

    # 总损失
    loss_total = sum(loss_per_order)

    # 计算熵值用于监控（不作为正则化项，避免负损失）
    # 熵越大，分布越均匀；熵越小，分布越集中
    entropy = -(sh_weights * torch.log(sh_weights + 1e-8)).sum()

    # 统计信息
    stats = {
        "loss_total": loss_total.detach(),
        "loss_flow": loss_total.detach(),  # 保持兼容性
        "entropy": entropy.detach(),  # 记录权重分布的熵
    }

    # 添加每阶的权重和损失到统计信息（用于监控）
    for i in range(len(sh_order_splits)):
        stats[f"sh_order_{i}_weight"] = sh_weights[i].detach()
        stats[f"sh_order_{i}_loss"] = loss_per_order[i].detach()
        stats[f"sh_order_{i}_loss_raw"] = loss_per_order_raw[i].detach()  # 原始未归一化的loss

    return loss_total, stats

# if __name__ == "__main__":
#     # 简单自测，确保脚本可运行
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     model = FlowNet(in_channels=28, out_channels=28).to(device)
#
#     batch_size = 2
#     x0 = torch.randn(batch_size, 28, 7, 7, 7, device=device)
#     x1 = torch.randn(batch_size, 28, 7, 7, 7, device=device)
#     t = torch.rand(batch_size, device=device)
#
#     loss, stats = flownet_loss(model, x0, x1, lambda_acc=0)
#     print("Loss:", loss.item())
#     print("Stats:", {k: float(v.cpu()) for k, v in stats.items()})
