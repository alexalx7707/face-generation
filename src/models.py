"""DCGAN generator and discriminator for 64x64 RGB images (Radford et al., 2015).

Both GANs in this project use these exact networks. WGAN-GP only switches off
BatchNorm in the discriminator (use_batchnorm=False), so the comparison is fair.
"""

import torch
import torch.nn as nn

Z_DIM = 100  # length of the random noise vector the generator starts from
BASE = 64    # number of filters in the discriminator's first / generator's last hidden layer


def up(in_ch: int, out_ch: int, stride: int = 2, padding: int = 1) -> list[nn.Module]:
    """Generator block: transposed conv (doubles the size) + BatchNorm + ReLU."""
    return [
        nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=stride, padding=padding, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    ]


def down(in_ch: int, out_ch: int, batchnorm: bool) -> list[nn.Module]:
    """Discriminator block: conv (halves the size) + optional BatchNorm + LeakyReLU."""
    layers = [nn.Conv2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=not batchnorm)]
    if batchnorm:
        layers.append(nn.BatchNorm2d(out_ch))
    layers.append(nn.LeakyReLU(0.2, inplace=True))
    return layers


class Generator(nn.Module):
    """Noise z (100 numbers) -> image 3x64x64 with values in -1..1.

    100x1x1 -> 512x4x4 -> 256x8x8 -> 128x16x16 -> 64x32x32 -> 3x64x64
    """

    def __init__(self, z_dim: int = Z_DIM):
        super().__init__()
        self.net = nn.Sequential(
            *up(z_dim, BASE * 8, stride=1, padding=0),  # 1x1 -> 4x4
            *up(BASE * 8, BASE * 4),                    # 4x4 -> 8x8
            *up(BASE * 4, BASE * 2),                    # 8x8 -> 16x16
            *up(BASE * 2, BASE),                        # 16x16 -> 32x32
            nn.ConvTranspose2d(BASE, 3, kernel_size=4, stride=2, padding=1, bias=False),  # -> 64x64
            nn.Tanh(),                                  # squash to -1..1, like the real images
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # z arrives as [batch, 100]; transposed convs need [batch, 100, 1, 1]
        return self.net(z.view(z.size(0), -1, 1, 1))


class Discriminator(nn.Module):
    """Image 3x64x64 -> one score per image.

    3x64x64 -> 64x32x32 -> 128x16x16 -> 256x8x8 -> 512x4x4 -> 1x1x1

    Returns a raw score (a "logit"), not a probability. For DCGAN the sigmoid
    that turns it into 0..1 is inside the loss (BCEWithLogitsLoss); WGAN-GP
    uses the raw score directly.
    """

    def __init__(self, use_batchnorm: bool = True):
        super().__init__()
        self.net = nn.Sequential(
            *down(3, BASE, batchnorm=False),             # DCGAN: no BatchNorm on the first layer
            *down(BASE, BASE * 2, use_batchnorm),
            *down(BASE * 2, BASE * 4, use_batchnorm),
            *down(BASE * 4, BASE * 8, use_batchnorm),
            nn.Conv2d(BASE * 8, 1, kernel_size=4, stride=1, padding=0),  # 4x4 -> 1x1
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).view(-1)  # [batch, 1, 1, 1] -> [batch]


def init_weights(module: nn.Module) -> None:
    """DCGAN paper: start all weights as small random numbers (normal, std 0.02).

    Use with model.apply(init_weights), which calls this on every layer.
    """
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(module.weight, 0.0, 0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.normal_(module.weight, 1.0, 0.02)
        nn.init.zeros_(module.bias)
