"""YOLO-MFG neck downsampling and the original two-branch checkpoint variant."""

import math

import antialiased_cnns
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..modules.conv import Focus

__all__ = ["FPD", "FPDLegacy"]


class ECA(nn.Module):
    """Efficient channel attention with a channel-dependent odd kernel size."""

    def __init__(self, channels, gamma=2, b=1):
        super().__init__()
        t = int(abs((math.log2(channels) + b) / gamma))
        k = t if t % 2 else t + 1
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)

    def forward(self, x):
        weights = self.avg_pool(x).flatten(2).transpose(1, 2)  # B, 1, C
        weights = self.conv(weights).sigmoid().transpose(1, 2).unsqueeze(-1)
        return x * weights


class SPDConv(Focus):
    """Rearrange 2x2 neighborhoods into 4C channels, then project to C with a stride-1 convolution."""

    def __init__(self, channels):
        super().__init__(channels, channels, k=1, s=1)


class _FPDBase(nn.Module):
    """Shared DSConv stem, anti-aliased pooling and multi-scale depthwise paths."""

    def __init__(self, dim, dim_out):
        super().__init__()
        self.dim = dim
        self.outdim = dim_out

        self.dwconv = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim)
        self.pwconv = nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0)

        # BlurPool provides the 2x downsampling so this path matches the other two.
        self.max_m1 = nn.MaxPool2d(kernel_size=2, stride=1)
        self.max_m2 = antialiased_cnns.BlurPool(dim, stride=2)
        self.bn_max = nn.BatchNorm2d(dim)

        self.dwconv3 = nn.Conv2d(dim, dim, kernel_size=3, stride=2, padding=1, groups=dim)
        self.dwconv5 = nn.Conv2d(dim, dim, kernel_size=5, stride=2, padding=2, groups=dim)

        self.bn3 = nn.BatchNorm2d(dim)
        self.bn5 = nn.BatchNorm2d(dim)
        self.act = nn.GELU()

        self.pw_fuse = nn.Conv2d(dim * 2, dim, 1)
        self.bn_fuse = nn.BatchNorm2d(dim)

    def _branches(self, x):
        x = self.pwconv(self.dwconv(x))
        max_feat = self.bn_max(self.max_m2(self.max_m1(x)))
        c3 = self.act(self.bn3(self.dwconv3(x)))
        c5 = self.act(self.bn5(self.dwconv5(x)))
        conv_feat = self.act(self.bn_fuse(self.pw_fuse(torch.cat((c3, c5), dim=1))))
        return x, max_feat, conv_feat


class FPD(_FPDBase):
    """Fuse pooled, ECA-weighted multi-scale and SPD-Conv features at half resolution."""

    def __init__(self, dim, dim_out):
        super().__init__(dim, dim_out)
        self.eca = ECA(dim)
        self.spd_conv = SPDConv(dim)
        self.fusion = nn.Conv2d(3 * dim, dim_out, 1)

    def forward(self, x):
        # Whole-model checkpoints saved under the previous FPD name skip __init__.
        if hasattr(self, "coord_att"):
            return FPDLegacy.forward(self, x)

        h, w = x.shape[-2:]
        if h % 2 or w % 2:
            x = F.pad(x, (0, w % 2, 0, h % 2))
        stem, max_feat, conv_feat = self._branches(x)
        features = torch.cat((max_feat, self.eca(conv_feat), self.spd_conv(stem)), dim=1)
        return self.fusion(features)


class FPDLegacy(_FPDBase):
    """Original two-branch FID with coordinate attention and unchanged state_dict keys."""

    def __init__(self, dim, dim_out):
        super().__init__(dim, dim_out)
        self.coord_att = CoordAttention(dim)
        self.fusion = nn.Conv2d(2 * dim, dim_out, 1)

    def forward(self, x):
        _, max_feat, conv_feat = self._branches(x)
        return self.fusion(torch.cat((self.coord_att(conv_feat), max_feat), dim=1))


class CoordAttention(nn.Module):
    def __init__(self, inp, reduction=32):
        super(CoordAttention, self).__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))  # 保留 H
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))  # 保留 W

        mip = max(8, inp // reduction)  # 中间维度

        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = nn.ReLU(inplace=True)

        self.conv_h = nn.Conv2d(mip, inp, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, inp, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        identity = x
        n, c, h, w = x.size()

        # 水平池化 (H方向)
        x_h = self.pool_h(x)  # [B, C, H, 1]
        # 垂直池化 (W方向)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)  # [B, C, 1, W]

        # 拼接
        y = torch.cat([x_h, x_w], dim=2)  # [B, C, H+W, 1]

        # 降维
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)

        # 拆开
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)

        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w).sigmoid()

        out = identity * a_h * a_w
        return out
