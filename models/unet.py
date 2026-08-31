r"""Simple conditional UNet velocity field for Flow Matching.

A deliberately small UNet (the study's variable is the loss, not the
architecture), in the spirit of the velocity models used in
facebookresearch/flow_matching's image examples, adapted to 2D fields:

  - input  : the FM state x_t (2ch: u, v) concatenated with the
             conditioning field u(t) (2ch), i.e. the model generates
             u(t+dt) conditioned on the current field;
  - scalar conditioning: FM time in [0,1] and Reynolds number, embedded
             and injected as FiLM (per-channel scale/shift) in every block;
  - circular padding throughout (the domain is a periodic torus), so the
             model is resolution-flexible -- required for the resolution
             OOD shift (train 64, test 128/256).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def sinusoidal_embedding(t: Tensor, dim: int) -> Tensor:
    """Standard sinusoidal embedding of a (B,) scalar into (B, dim)."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / max(1, half - 1))
    args = t.float().view(-1, 1) * freqs.view(1, -1)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


class FiLMBlock(nn.Module):
    """Two circular-padded convs with GroupNorm + SiLU and FiLM conditioning."""

    def __init__(self, in_ch: int, out_ch: int, cond_dim: int, groups: int = 8) -> None:
        super().__init__()
        g = math.gcd(groups, out_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, padding_mode="circular")
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, padding_mode="circular")
        self.norm1 = nn.GroupNorm(g, out_ch)
        self.norm2 = nn.GroupNorm(g, out_ch)
        self.film = nn.Linear(cond_dim, 2 * out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        scale, shift = self.film(cond).chunk(2, dim=-1)
        scale = scale.view(scale.shape[0], -1, 1, 1)
        shift = shift.view(shift.shape[0], -1, 1, 1)
        h = F.silu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        h = F.silu(h * (1 + scale) + shift)
        return h + self.skip(x)


class VelocityUNet(nn.Module):
    """Conditional UNet v_theta(x_t, t, u_current, Re).

    Args:
        channels: field channels (2 for velocity).
        cond_channels: conditioning-field channels concatenated to the input.
        width: base channel width.
        cond_dim: scalar-conditioning embedding width (t + Re).
    """

    def __init__(self, channels: int = 2, cond_channels: int = 2, width: int = 48, cond_dim: int = 128) -> None:
        super().__init__()
        self.channels = channels
        self.cond_dim = cond_dim
        self.t_mlp = nn.Sequential(nn.Linear(cond_dim, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim))
        self.re_mlp = nn.Sequential(nn.Linear(cond_dim, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim))

        in_ch = channels + cond_channels
        w = width
        self.in_block = FiLMBlock(in_ch, w, cond_dim)
        self.down1 = FiLMBlock(w, 2 * w, cond_dim)
        self.down2 = FiLMBlock(2 * w, 4 * w, cond_dim)
        self.mid = FiLMBlock(4 * w, 4 * w, cond_dim)
        self.up2 = FiLMBlock(4 * w + 4 * w, 2 * w, cond_dim)
        self.up1 = FiLMBlock(2 * w + 2 * w, w, cond_dim)
        self.out_block = FiLMBlock(w + w, w, cond_dim)
        self.out = nn.Conv2d(w, channels, 1)

    def _cond(self, t: Tensor, re: Tensor) -> Tensor:
        te = self.t_mlp(sinusoidal_embedding(t, self.cond_dim))
        # Re is O(100-1000); log-scale it so the embedding is well-conditioned.
        re_log = torch.log(re.float().clamp(min=1.0)).view(-1)
        re_e = self.re_mlp(sinusoidal_embedding(re_log, self.cond_dim))
        return te + re_e

    def forward(self, x: Tensor, t: Tensor, cond_field: Tensor, re: Tensor) -> Tensor:
        cond = self._cond(t, re)
        h0 = self.in_block(torch.cat([x, cond_field], dim=1), cond)      # (w, H, W)
        h1 = self.down1(F.avg_pool2d(h0, 2), cond)                       # (2w, H/2)
        h2 = self.down2(F.avg_pool2d(h1, 2), cond)                       # (4w, H/4)
        m = self.mid(h2, cond)
        u2 = self.up2(torch.cat([m, h2], dim=1), cond)                   # (2w, H/4)
        u2 = F.interpolate(u2, scale_factor=2, mode="nearest")          # (2w, H/2)
        u1 = self.up1(torch.cat([u2, h1], dim=1), cond)                  # (w, H/2)
        u1 = F.interpolate(u1, scale_factor=2, mode="nearest")          # (w, H)
        o = self.out_block(torch.cat([u1, h0], dim=1), cond)
        return self.out(o)
