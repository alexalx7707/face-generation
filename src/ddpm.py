"""DDPM (Ho et al., 2020): a small U-Net plus the fixed noise schedule and the sampling loop.

The four parts:
    1. UNet            - the only part that learns: noisy image + step number -> the noise in it
    2. Diffusion       - the fixed noise schedule (1,000 steps, the paper's linear betas)
    3. add_noise       - used by training: jump straight to step t of a real face
    4. sample          - generation: start from pure noise, remove a little noise 1,000 times

Simplifications vs the paper (to keep it small and explainable): one residual block per
resolution instead of two, no self-attention layers, no weight averaging (EMA).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def step_embedding(t, dim):
    """Turn the step number t into `dim` numbers (sines/cosines at different speeds),
    so the network can tell "step 10" from "step 950" smoothly."""
    half = dim // 2
    freqs = torch.exp(-math.log(10_000) * torch.arange(half, device=t.device) / half)
    angles = t.float()[:, None] * freqs[None, :]
    return torch.cat([angles.sin(), angles.cos()], dim=1)


class ResBlock(nn.Module):
    """Two 3x3 convolutions; the step information is added in between; the input is added
    back at the end ("residual"), which makes deep networks easier to train."""

    def __init__(self, in_ch, out_ch, step_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(32, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.step_proj = nn.Linear(step_dim, out_ch)
        self.norm2 = nn.GroupNorm(32, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, step_emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.step_proj(step_emb)[:, :, None, None]  # same value added to every pixel
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class UNet(nn.Module):
    """Image in, same-size image out. Shrinks (like the GAN discriminator), then grows back
    (like the generator); shortcuts carry each size's details straight across.

    With channels (64, 128, 128, 128): 64x64 -> 32 -> 16 -> 8 and back (or 32 -> 16 -> 8 -> 4)."""

    def __init__(self, channels=(64, 128, 128, 128)):
        super().__init__()
        step_dim = channels[0] * 4
        self.step_mlp = nn.Sequential(nn.Linear(channels[0], step_dim), nn.SiLU(),
                                      nn.Linear(step_dim, step_dim))
        self.inp = nn.Conv2d(3, channels[0], 3, padding=1)

        self.down = nn.ModuleList()
        self.downsample = nn.ModuleList()
        ch = channels[0]
        for i, out_ch in enumerate(channels):
            self.down.append(ResBlock(ch, out_ch, step_dim))
            last = i == len(channels) - 1
            self.downsample.append(nn.Identity() if last else nn.Conv2d(out_ch, out_ch, 3, 2, 1))
            ch = out_ch

        self.mid1 = ResBlock(ch, ch, step_dim)
        self.mid2 = ResBlock(ch, ch, step_dim)

        self.up = nn.ModuleList()
        self.upsample = nn.ModuleList()
        for i, out_ch in reversed(list(enumerate(channels))):
            self.up.append(ResBlock(ch + out_ch, out_ch, step_dim))  # + the shortcut's channels
            first = i == 0
            self.upsample.append(nn.Identity() if first else nn.Sequential(
                nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(out_ch, out_ch, 3, padding=1)))
            ch = out_ch

        self.out = nn.Sequential(nn.GroupNorm(32, ch), nn.SiLU(), nn.Conv2d(ch, 3, 3, padding=1))
        self.channels = channels

    def forward(self, x, t):
        emb = self.step_mlp(step_embedding(t, self.channels[0]))
        h = self.inp(x)
        shortcuts = []
        for block, down in zip(self.down, self.downsample):
            h = block(h, emb)
            shortcuts.append(h)
            h = down(h)
        h = self.mid2(self.mid1(h, emb), emb)
        for block, up in zip(self.up, self.upsample):
            h = block(torch.cat([h, shortcuts.pop()], dim=1), emb)
            h = up(h)
        return self.out(h)


class Diffusion:
    """The fixed noise schedule: how much noise is added at each of the T steps."""

    def __init__(self, T=1000, device="cpu"):
        self.T = T
        self.betas = torch.linspace(1e-4, 0.02, T, device=device)  # noise added at each step
        self.alphas = 1 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)  # how much of the image survives to step t

    def add_noise(self, x0, t, noise):
        """Jump straight to step t: keep sqrt(alpha_bar) of the image, add sqrt(1-alpha_bar) of noise."""
        ab = self.alpha_bars[t][:, None, None, None]
        return ab.sqrt() * x0 + (1 - ab).sqrt() * noise

    @torch.no_grad()
    def sample(self, model, n, image_size, device):
        """Generate n images: start from pure noise and denoise T times (Algorithm 2 of the paper)."""
        x = torch.randn(n, 3, image_size, image_size, device=device)
        for t in reversed(range(self.T)):
            steps = torch.full((n,), t, device=device, dtype=torch.long)
            predicted_noise = model(x, steps)
            a, ab, b = self.alphas[t], self.alpha_bars[t], self.betas[t]
            x = (x - b / (1 - ab).sqrt() * predicted_noise) / a.sqrt()  # remove a little noise
            if t > 0:
                x = x + b.sqrt() * torch.randn_like(x)  # plus a little fresh randomness
        return x.clamp(-1, 1)
