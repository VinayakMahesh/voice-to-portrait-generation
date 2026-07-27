"""
PatchGAN Discriminator
──────────────────────
Classifies whether an image patch is real or generated.

Architecture:
 • 5-layer PatchGAN (Isola et al., Pix2Pix 2017)
 • Spectral Normalization on all conv layers (SNGAN)
 • Instance normalization (more stable for face generation)
 • Output: feature map of real/fake predictions (not scalar)

Input  : (B, 3, H, W)       — face image (real or generated)
Output : (B, 1, H', W')     — patch-level real/fake scores
"""

import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm


# ─────────────────────────────────────────────
# Discriminator Block
# ─────────────────────────────────────────────
def disc_block(in_ch: int, out_ch: int,
               stride: int = 2, norm: bool = True) -> nn.Sequential:
    layers = [
        spectral_norm(
            nn.Conv2d(in_ch, out_ch, kernel_size=4, stride=stride, padding=1, bias=False)
        )
    ]
    if norm:
        layers.append(nn.InstanceNorm2d(out_ch, affine=True))
    layers.append(nn.LeakyReLU(0.2, inplace=True))
    return nn.Sequential(*layers)


# ─────────────────────────────────────────────
# PatchGAN Discriminator
# ─────────────────────────────────────────────
class Discriminator(nn.Module):
    """
    PatchGAN Discriminator with Spectral Normalization.

    Args:
        in_channels   : Number of input image channels (default: 3, RGB)
        base_channels : Base channel count (doubles each layer)
        n_layers      : Number of stride-2 downsampling conv layers
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 64,
        n_layers: int = 5,
    ):
        super().__init__()

        # First layer: no norm (standard practice)
        layers = [disc_block(in_channels, base_channels, stride=2, norm=False)]

        ch_mult = 1
        for i in range(1, n_layers):
            ch_prev = base_channels * ch_mult
            ch_mult = min(ch_mult * 2, 8)
            ch_cur  = base_channels * ch_mult
            stride  = 2 if i < n_layers - 1 else 1
            layers.append(disc_block(ch_prev, ch_cur, stride=stride, norm=True))

        # Output prediction map (no activation — raw logits for hinge loss)
        layers.append(
            spectral_norm(
                nn.Conv2d(base_channels * ch_mult, 1,
                          kernel_size=4, stride=1, padding=1, bias=True)
            )
        )

        self.model = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """
        Args:
            image : (B, 3, H, W) — normalized face image in [−1, 1]

        Returns:
            logits : (B, 1, H', W') — patch real/fake scores (raw logits)
        """
        return self.model(image)


# ─────────────────────────────────────────────
# Multi-Scale Discriminator (Optional / Advanced)
# ─────────────────────────────────────────────
class MultiScaleDiscriminator(nn.Module):
    """
    Runs 3 PatchGAN discriminators at different image scales.
    Improves texture and global structure simultaneously.
    Used for higher-quality generation (64+ epochs).
    """

    def __init__(self, in_channels: int = 3, base_channels: int = 64, n_layers: int = 4):
        super().__init__()
        self.discriminators = nn.ModuleList([
            Discriminator(in_channels, base_channels, n_layers)
            for _ in range(3)
        ])
        self.downsample = nn.AvgPool2d(3, stride=2, padding=1, count_include_pad=False)

    def forward(self, image: torch.Tensor):
        """
        Returns list of (logits, feature_maps) at 3 scales.
        """
        outputs = []
        x = image
        for disc in self.discriminators:
            outputs.append(disc(x))
            x = self.downsample(x)
        return outputs


# ─────────────────────────────────────────────
# Quick test
# ─────────────────────────────────────────────
if __name__ == "__main__":
    disc = Discriminator(in_channels=3, base_channels=64, n_layers=5)
    real = torch.randn(2, 3, 256, 256)
    logits = disc(real)
    print(f"Input  : {tuple(real.shape)}")
    print(f"Output : {tuple(logits.shape)}")  # Something like (2, 1, H', W')
    n_params = sum(p.numel() for p in disc.parameters() if p.requires_grad)
    print(f"Trainable params: {n_params:,}")
