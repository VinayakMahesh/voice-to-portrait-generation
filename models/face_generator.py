"""
Face Generator (GAN Decoder)
─────────────────────────────
Maps a face embedding vector → a photorealistic portrait image.

Architecture:
 • Linear projection: embedding_dim → (base_channels × 4 × 4)
 • 6 progressive TransposedConv upsamplings through:
     4 → 8 → 16 → 32 → 64 → 128 → 256
 • Spectral Norm on all conv layers for stability
 • Self-Attention at 64×64 feature map for global coherence
 • tanh output: pixel values in [−1, 1]

Input  : (B, embedding_dim)      — face embedding
Output : (B, 3, img_size, img_size) — RGB portrait image
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm


# ─────────────────────────────────────────────
# Building Blocks
# ─────────────────────────────────────────────
def upsample_block(in_ch: int, out_ch: int,
                    norm: str = "batch") -> nn.Sequential:
    """TransposedConv upsample block with optional norm."""
    layers = [
        spectral_norm(
            nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=False)
        ),
    ]
    if norm == "batch":
        layers.append(nn.BatchNorm2d(out_ch))
    elif norm == "instance":
        layers.append(nn.InstanceNorm2d(out_ch, affine=True))
    layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class SelfAttention(nn.Module):
    """
    Self-Attention layer for capturing long-range dependencies.
    Referenced from SAGAN (Zhang et al., 2019).
    """
    def __init__(self, in_channels: int):
        super().__init__()
        mid = max(in_channels // 8, 1)
        self.query = spectral_norm(nn.Conv2d(in_channels, mid, 1, bias=False))
        self.key   = spectral_norm(nn.Conv2d(in_channels, mid, 1, bias=False))
        self.value = spectral_norm(nn.Conv2d(in_channels, in_channels, 1, bias=False))
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        q = self.query(x).view(B, -1, H * W).permute(0, 2, 1)  # (B, HW, C/8)
        k = self.key(x).view(B, -1, H * W)                      # (B, C/8, HW)
        attn = torch.softmax(torch.bmm(q, k), dim=-1)           # (B, HW, HW)
        v = self.value(x).view(B, -1, H * W)                    # (B, C, HW)
        out = torch.bmm(v, attn.permute(0, 2, 1)).view(B, C, H, W)
        return x + self.gamma * out


class PixelShuffleBlock(nn.Module):
    """Sub-pixel convolution upsample (alternative to TransposedConv)."""
    def __init__(self, in_ch: int, out_ch: int, scale: int = 2):
        super().__init__()
        self.conv = spectral_norm(
            nn.Conv2d(in_ch, out_ch * (scale ** 2), 3, 1, 1, bias=False)
        )
        self.ps   = nn.PixelShuffle(scale)
        self.bn   = nn.BatchNorm2d(out_ch)
        self.act  = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.ps(self.conv(x))))


# ─────────────────────────────────────────────
# Face Generator
# ─────────────────────────────────────────────
class FaceGenerator(nn.Module):
    """
    Progressive GAN Generator.

    Args:
        embedding_dim : Input embedding size (must match VoiceEncoder output)
        base_channels : Starting channel count (default 512, decreases with depth)
        img_size      : Output image resolution (default 256)
        norm          : Normalization type: 'batch' | 'instance' | 'none'
    """

    def __init__(
        self,
        embedding_dim: int = 512,
        base_channels: int = 512,
        img_size: int = 256,
        norm: str = "batch",
    ):
        super().__init__()

        self.init_size = 4   # Initial spatial size before upsampling
        self.base_ch   = base_channels

        # Project embedding → initial feature map (base_ch × 4 × 4)
        self.proj = nn.Sequential(
            nn.Linear(embedding_dim, base_channels * self.init_size * self.init_size, bias=False),
            nn.ReLU(inplace=True),
        )

        # Upsampling stages: 4→8→16→32→64→128→256
        # Channels:  512 → 512 → 256 → 128 → 64 → 32 → 16
        ch = [base_channels, base_channels, 256, 128, 64, 32, 16]
        self.up_blocks = nn.ModuleList()
        for i in range(len(ch) - 1):
            self.up_blocks.append(upsample_block(ch[i], ch[i + 1], norm=norm))

        # Self-Attention at 64×64 spatial resolution (after 4th upsample: index 3)
        self.attn = SelfAttention(ch[4])   # ch[4] = 64

        # Final conv to RGB
        self.final = nn.Sequential(
            spectral_norm(nn.Conv2d(ch[-1], 3, kernel_size=7, stride=1, padding=3, bias=True)),
            nn.Tanh(),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.ConvTranspose2d, nn.Conv2d, nn.Linear)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if hasattr(m, "bias") and m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.InstanceNorm2d)):
                if m.weight is not None:
                    nn.init.ones_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:
        """
        Args:
            embedding : (B, embedding_dim)

        Returns:
            image : (B, 3, img_size, img_size) in range [−1, 1]
        """
        B = embedding.shape[0]
        x = self.proj(embedding)                        # (B, base_ch * 4 * 4)
        x = x.view(B, self.base_ch, self.init_size, self.init_size)  # (B, C, 4, 4)

        for i, block in enumerate(self.up_blocks):
            x = block(x)
            if i == 3:  # After 4th upsample (64×64), apply attention
                x = self.attn(x)

        return self.final(x)                            # (B, 3, 256, 256)


# ─────────────────────────────────────────────
# Quick test
# ─────────────────────────────────────────────
if __name__ == "__main__":
    gen = FaceGenerator(embedding_dim=512, base_channels=512, img_size=256)
    emb = torch.randn(2, 512)
    out = gen(emb)
    print(f"Input embedding : {tuple(emb.shape)}")
    print(f"Output portrait : {tuple(out.shape)}")    # Expected: (2, 3, 256, 256)
    print(f"Pixel range     : [{out.min():.3f}, {out.max():.3f}]")
    n_params = sum(p.numel() for p in gen.parameters() if p.requires_grad)
    print(f"Trainable params: {n_params:,}")
