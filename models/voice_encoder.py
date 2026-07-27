"""
Voice Encoder (CNN)
───────────────────
Maps a log-mel spectrogram → a compact face embedding vector.

Architecture inspired by Speech2Face (CVPR 2019) with improvements:
 • 6-layer CNN on the spectrogram (frequency + partial-temporal pooling)
 • Temporal average pooling to handle variable-length audio
 • Fully-connected projection to `embedding_dim`-D embedding
 • L2-normalized output (unit sphere)

Input  : (B, 1, n_mels, T)   — batch of log-mel spectrograms
Output : (B, embedding_dim)  — L2-normalized face embeddings
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────
# Building Blocks
# ─────────────────────────────────────────────
def conv_bn_relu(in_ch: int, out_ch: int,
                 kernel: int = 3, stride: int = 1,
                 padding: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel, stride, padding, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class ResidualBlock(nn.Module):
    """Light residual block for deeper encoders."""
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(x + self.block(x))


# ─────────────────────────────────────────────
# Voice Encoder
# ─────────────────────────────────────────────
class VoiceEncoder(nn.Module):
    """
    CNN Voice Encoder.

    Args:
        n_mels        : Number of mel frequency bins (default: 80)
        embedding_dim : Output face embedding dimension (default: 512)
        channels      : List of channel widths per conv stage
        dropout       : Dropout rate before the final FC layer
    """

    def __init__(
        self,
        n_mels: int = 80,
        embedding_dim: int = 512,
        channels=(64, 128, 256, 512, 512, 512),
        dropout: float = 0.3,
    ):
        super().__init__()

        layers = []
        in_ch = 1
        for i, out_ch in enumerate(channels):
            layers.append(conv_bn_relu(in_ch, out_ch))
            if i < 3:
                # Downsample frequency axis only (stride on H/freq dim only)
                layers.append(nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)))
            else:
                layers.append(ResidualBlock(out_ch))
            in_ch = out_ch

        self.conv_net = nn.Sequential(*layers)

        # After 3 frequency-axis pooling steps, freq dim = n_mels // 8
        freq_dim_out = n_mels // (2 ** 3)   # 80 → 10

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Sequential(
            nn.Linear(channels[-1] * freq_dim_out, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(1024, embedding_dim),
        )

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """
        Args:
            mel : (B, 1, n_mels, T)

        Returns:
            emb : (B, embedding_dim) — L2-normalized face embedding
        """
        x = self.conv_net(mel)        # (B, C, freq', T')
        # Temporal average pooling → collapse time dimension
        x = x.mean(dim=-1)            # (B, C, freq')
        x = x.flatten(start_dim=1)    # (B, C * freq')
        x = self.dropout(x)
        x = self.fc(x)                # (B, embedding_dim)
        x = F.normalize(x, p=2, dim=-1)  # L2 normalize
        return x

    def get_output_dim(self) -> int:
        return self.fc[-1].out_features


# ─────────────────────────────────────────────
# Quick test
# ─────────────────────────────────────────────
if __name__ == "__main__":
    model = VoiceEncoder(n_mels=80, embedding_dim=512)
    dummy = torch.randn(4, 1, 80, 300)   # batch=4, mel
    emb = model(dummy)
    print(f"Input  : {tuple(dummy.shape)}")
    print(f"Output : {tuple(emb.shape)}")   # Expected: (4, 512)
    print(f"L2 norm (should be ≈ 1.0): {emb.norm(dim=-1).mean().item():.4f}")
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable params: {n_params:,}")
