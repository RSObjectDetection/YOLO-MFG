"""Keep imports and pickled objects from earlier FID experiments loadable."""

import torch
import torch.nn as nn

from .FPD import CoordAttention, FPDLegacy as FID

__all__ = ["FID", "CoordAttention", "PII", "Shift_channel_mix"]


class PII(nn.Module):

    def __init__(self, dim, n_div):
        super().__init__()
        self.dim_conv = dim // n_div
        self.dim_untouched = int((dim / 2) - self.dim_conv)
        self.conv = nn.Conv2d(self.dim_conv*2, self.dim_conv*2, 3, 1, 1, bias=False)

    def forward(self, x):

        x1, x2, x3, x4 = torch.split(x, [self.dim_conv, self.dim_untouched, self.dim_conv, self.dim_untouched], dim=1)
        x = torch.cat((x1, x3), 1)
        x1 = self.conv(x)
        x = torch.cat((x1, x2, x4), 1)

        return x

class Shift_channel_mix(nn.Module):
    def __init__(self, shift_size=1):
        super(Shift_channel_mix, self).__init__()
        self.shift_size = shift_size

    def forward(self, x):  # x的张量 [B,C,H,W]
        x1, x2, x3, x4 = x.chunk(4, dim=1)

        x1 = torch.roll(x1, self.shift_size, dims=2)  # [:,:,1:,:]

        x2 = torch.roll(x2, -self.shift_size, dims=2)  # [:,:,:-1,:]

        x3 = torch.roll(x3, self.shift_size, dims=3)  # [:,:,:,1:]

        x4 = torch.roll(x4, -self.shift_size, dims=3)  # [:,:,:,:-1]

        x = torch.cat([x1, x2, x3, x4], 1)

        return x
