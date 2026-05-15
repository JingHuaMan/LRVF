# others/other_components/lrvf/lrvf_encoder.py
import torch
from torch import nn
import torch.nn.functional as F


def _norm_layer(norm, ch):
    norm = (norm or 'none').lower()
    if norm == 'none':
        return nn.Identity()
    if norm == 'batch':
        return nn.BatchNorm3d(ch)
    if norm == 'instance':
        return nn.InstanceNorm3d(ch, affine=True)
    if norm == 'group':
        g = 8
        if ch < g:
            g = 1
        return nn.GroupNorm(g, ch)
    raise ValueError("Unknown norm: %s" % norm)


class ConvAct3D(nn.Module):
    def __init__(self, in_ch, out_ch, norm, k=3, s=1, p=1):
        super().__init__()
        self.conv = nn.Conv3d(in_ch, out_ch, kernel_size=k, stride=s, padding=p)
        self.norm = _norm_layer(norm, out_ch)
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class ResBlock3D(nn.Module):
    def __init__(self, ch, norm):
        super().__init__()
        self.c1 = nn.Conv3d(ch, ch, kernel_size=3, padding=1)
        self.n1 = _norm_layer(norm, ch)
        self.a1 = nn.LeakyReLU(0.2, inplace=True)
        self.c2 = nn.Conv3d(ch, ch, kernel_size=3, padding=1)
        self.n2 = _norm_layer(norm, ch)

    def forward(self, x):
        y = self.a1(self.n1(self.c1(x)))
        y = self.n2(self.c2(y))
        # FIX: torch.leaky_relu 不存在，用 F.leaky_relu
        return F.leaky_relu(x + y, negative_slope=0.2, inplace=True)


class ScaleEncoder3D(nn.Module):
    """
    Per-scale deep encoder:
      stem -> several ResBlocks -> output features
    """
    def __init__(self, in_ch, base_ch, num_res_blocks, norm):
        super().__init__()
        b = int(base_ch)
        n = int(num_res_blocks)
        if n < 1:
            n = 1

        self.stem = nn.Sequential(
            ConvAct3D(in_ch, b, norm, k=3, s=1, p=1),
            ConvAct3D(b, b, norm, k=3, s=1, p=1),
        )

        blocks = []
        for _ in range(n):
            blocks.append(ResBlock3D(b, norm))
        self.blocks = nn.Sequential(*blocks)

        self.tail = nn.Sequential(
            ConvAct3D(b, b, norm, k=3, s=1, p=1),
            ConvAct3D(b, b, norm, k=1, s=1, p=0),
        )

        self.out_ch = b

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = self.tail(x)
        return x


class MultiScaleEncoder3D(nn.Module):
    """
    Input: dict {scale_factor: img} already downsampled outside.
    Output: dict {scale_factor: feat} with stronger per-scale encoders.
    """
    def __init__(self, in_ch, base_ch, num_blocks, norm, scales, scale_ch_multipliers=None):
        super().__init__()
        self.scales = [int(s) for s in scales]

        if scale_ch_multipliers is None:
            scale_ch_multipliers = {}
            for s in self.scales:
                if s >= 4:
                    scale_ch_multipliers[s] = 1
                elif s == 2:
                    scale_ch_multipliers[s] = 2
                else:
                    scale_ch_multipliers[s] = 4

        self.encoders = nn.ModuleDict()
        self.out_channels_by_scale = {}
        for s in self.scales:
            mult = int(scale_ch_multipliers.get(s, 1))
            ch = int(base_ch) * mult
            self.encoders[str(s)] = ScaleEncoder3D(in_ch, ch, num_blocks, norm)
            self.out_channels_by_scale[s] = ch

    def forward(self, img_pyr):
        feats = {}
        for s in self.scales:
            x = img_pyr[int(s)]
            feats[int(s)] = self.encoders[str(int(s))](x)
        return feats
