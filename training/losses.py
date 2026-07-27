"""
Loss Functions for Voice-to-Portrait GAN Training
──────────────────────────────────────────────────
Implements three complementary losses:

1. HingeGANLoss     — Adversarial loss (Geometric GAN / SAGAN style)
2. PerceptualLoss   — L1 distance between VGG-16 feature maps (image quality)
3. EmbeddingLoss    — Cosine similarity between predicted and target face embeddings
4. PixelLoss        — L1 distance on raw pixel values (low-frequency fidelity)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from typing import List


# ─────────────────────────────────────────────
# 1. Hinge Adversarial Loss (Generator + Discriminator)
# ─────────────────────────────────────────────
class HingeGANLoss(nn.Module):
    """
    Hinge loss for GAN training (non-saturating, numerically stable).

    Usage:
        loss_fn = HingeGANLoss()
        d_loss  = loss_fn.discriminator_loss(real_logits, fake_logits)
        g_loss  = loss_fn.generator_loss(fake_logits)
    """

    def discriminator_loss(
        self,
        real_logits: torch.Tensor,
        fake_logits: torch.Tensor,
    ) -> torch.Tensor:
        """Discriminator wants real > 1 and fake < -1."""
        d_real = F.relu(1.0 - real_logits).mean()
        d_fake = F.relu(1.0 + fake_logits).mean()
        return d_real + d_fake

    def generator_loss(self, fake_logits: torch.Tensor) -> torch.Tensor:
        """
        Non-saturating generator loss (softplus).
        Provides strong gradients even when D confidently classifies fakes.
        Unlike raw hinge (-logits.mean()), softplus never has a zero gradient.
        """
        # softplus(x) = log(1 + exp(x))  →  gradient always flows
        return F.softplus(-fake_logits).mean()


# ─────────────────────────────────────────────
# 2. Perceptual Loss (VGG-16 feature matching)
# ─────────────────────────────────────────────
class PerceptualLoss(nn.Module):
    """
    Perceptual loss using pre-trained VGG-16 features.
    Compares intermediate feature maps of real and generated images
    to enforce high-level visual similarity (texture, structure).

    Feature layers extracted: relu1_2, relu2_2, relu3_3, relu4_3
    Images must be in [−1, 1] range (we internally rescale to [0, 1] + ImageNet-norm).
    """

    def __init__(self, weights: List[float] = None):
        super().__init__()
        if weights is None:
            weights = [1.0, 1.0, 1.0, 1.0]
        self.weights = weights

        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        features = vgg.features
        # Slice at each ReLU block
        self.slice1 = nn.Sequential(*list(features[:4]))    # relu1_2
        self.slice2 = nn.Sequential(*list(features[4:9]))   # relu2_2
        self.slice3 = nn.Sequential(*list(features[9:16]))  # relu3_3
        self.slice4 = nn.Sequential(*list(features[16:23])) # relu4_3

        # Freeze VGG weights — we only use it for feature extraction
        for p in self.parameters():
            p.requires_grad_(False)

        # ImageNet normalization (applied after scaling from [−1,1] to [0,1])
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        self.register_buffer("mean", mean)
        self.register_buffer("std",  std)

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        """Convert from [−1,1] → ImageNet-normalized [0,~3]."""
        x = (x + 1.0) / 2.0           # → [0, 1]
        return (x - self.mean) / self.std

    def _features(self, x: torch.Tensor):
        x = self._normalize(x)
        f1 = self.slice1(x)
        f2 = self.slice2(f1)
        f3 = self.slice3(f2)
        f4 = self.slice4(f3)
        return f1, f2, f3, f4

    def forward(self, generated: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            generated : (B, 3, H, W) — generated portrait in [−1, 1]
            target    : (B, 3, H, W) — real face image in [−1, 1]

        Returns:
            scalar perceptual loss
        """
        gen_feats = self._features(generated)
        tgt_feats = self._features(target.detach())  # detach real to avoid backprop

        loss = sum(
            w * F.l1_loss(gf, tf)
            for w, gf, tf in zip(self.weights, gen_feats, tgt_feats)
        )
        return loss


# ─────────────────────────────────────────────
# 3. Embedding Cosine Loss
# ─────────────────────────────────────────────
class EmbeddingLoss(nn.Module):
    """
    Embedding diversity loss.

    IMPORTANT: Voice embeddings and face embeddings live in completely different
    learned spaces — computing cosine similarity directly between them produces
    random gradients that destabilize training (the two networks have never been
    jointly calibrated into a shared space).

    Instead we penalize mode collapse by encouraging the voice embeddings
    within each batch to be DIVERSE (spread apart on the unit sphere).
    This pushes the encoder to produce discriminative, input-dependent embeddings
    rather than collapsing to a constant vector, which in turn forces the
    generator to produce diverse outputs.

    Loss = mean pairwise cosine similarity within the batch.
    Perfect diversity → all cosines = 0 → loss = 0.
    Full collapse     → all cosines = 1 → loss = 1.
    """

    def forward(
        self,
        pred_emb: torch.Tensor,
        target_emb: torch.Tensor,  # kept for API compatibility, not used
    ) -> torch.Tensor:
        """
        Args:
            pred_emb   : (B, D) — voice embedding batch (L2-normalised)
            target_emb : (B, D) — unused (kept for interface compatibility)

        Returns:
            Scalar diversity loss in [0, 1].
        """
        B = pred_emb.shape[0]
        if B < 2:
            return pred_emb.new_zeros(1).squeeze()
        # Gram matrix of pairwise cosine similarities: (B, B)
        # pred_emb is already L2-normalised, so dot product = cosine sim
        gram = torch.mm(pred_emb, pred_emb.t())   # (B, B)
        # Mask out diagonal (self-similarity = 1.0, not informative)
        mask = ~torch.eye(B, dtype=torch.bool, device=pred_emb.device)
        off_diag = gram[mask]   # (B*(B-1),)
        # We want diversity → minimise mean pairwise cosine similarity
        return off_diag.mean().clamp(min=0.0)


# ─────────────────────────────────────────────
# 4. Pixel L1 Loss
# ─────────────────────────────────────────────
class PixelLoss(nn.Module):
    """Simple L1 pixel loss for low-frequency fidelity."""

    def forward(self, generated: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.l1_loss(generated, target.detach())


# ─────────────────────────────────────────────
# 5. Saturation / Color Loss
# ─────────────────────────────────────────────
class SaturationLoss(nn.Module):
    """
    Penalizes grey / desaturated outputs.

    For a pixel with channels (R, G, B):
      saturation ∝ std(R, G, B)   —  0 when R=G=B (grey), high when colorful.

    Loss = mean(max(0, target_sat - generated_sat))
      → pushes the generator to match or exceed the color saturation of real faces.
    A pure penalty form: loss = -mean(std(R,G,B)) also works, but comparing
    against target saturation anchors the scale and is more stable.
    """

    def forward(self, generated: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            generated : (B, 3, H, W) in [-1, 1]
            target    : (B, 3, H, W) in [-1, 1]

        Returns:
            Scalar saturation loss.
        """
        # Per-pixel channel std across dim=1 (R,G,B); shape (B, H, W)
        gen_sat = generated.std(dim=1)       # 0 = grey, high = colorful
        tgt_sat = target.detach().std(dim=1)

        # Penalize when generated is LESS saturated than real face
        # clamp at 0 — no penalty when generated is MORE saturated (that's fine)
        loss = F.relu(tgt_sat - gen_sat).mean()
        return loss


# ─────────────────────────────────────────────
# Combined Loss Manager
# ─────────────────────────────────────────────
class VoicePortraitLoss(nn.Module):
    """
    Unified loss manager for the Voice-to-Portrait GAN system.

    Args:
        lambda_adv        : Weight for adversarial loss
        lambda_perceptual : Weight for perceptual (VGG) loss
        lambda_pixel      : Weight for pixel L1 loss
        lambda_embedding  : Weight for embedding diversity loss
        lambda_saturation : Weight for color/saturation loss (fights grey outputs)
    """

    def __init__(
        self,
        lambda_adv:        float = 1.0,
        lambda_perceptual: float = 10.0,
        lambda_pixel:      float = 5.0,
        lambda_embedding:  float = 2.0,
        lambda_saturation: float = 3.0,
    ):
        super().__init__()
        self.lambda_adv        = lambda_adv
        self.lambda_perceptual = lambda_perceptual
        self.lambda_pixel      = lambda_pixel
        self.lambda_embedding  = lambda_embedding
        self.lambda_saturation = lambda_saturation

        self.hinge      = HingeGANLoss()
        self.perceptual = PerceptualLoss()
        self.embedding  = EmbeddingLoss()
        self.pixel      = PixelLoss()
        self.saturation = SaturationLoss()

    def generator_loss(
        self,
        fake_logits:       torch.Tensor,
        generated:         torch.Tensor,
        target:            torch.Tensor,
        pred_emb:          torch.Tensor,
        target_emb:        torch.Tensor,
        pixel_weight_scale: float = 1.0,   # curriculum: 0.0 → 1.0 over first N epochs
    ) -> dict:
        """
        Returns individual losses and the combined total (for backprop).

        pixel_weight_scale: multiply lambda_pixel by this factor.
          Pass 0.0 for epoch 0, linearly ramp to 1.0 by epoch N.
          This prevents pixel L1 from locking the generator into a grey average
          before it has learned any color or structure.
        """
        l_adv  = self.hinge.generator_loss(fake_logits)
        l_perc = self.perceptual(generated, target)
        l_pix  = self.pixel(generated, target)
        l_emb  = self.embedding(pred_emb, target_emb)
        l_sat  = self.saturation(generated, target)

        total = (
            self.lambda_adv                            * l_adv
            + self.lambda_perceptual                   * l_perc
            + self.lambda_pixel * pixel_weight_scale   * l_pix
            + self.lambda_embedding                    * l_emb
            + self.lambda_saturation                   * l_sat
        )
        return {
            "total":      total,
            "adv":        l_adv.item(),
            "perceptual": l_perc.item(),
            "pixel":      l_pix.item(),
            "embedding":  l_emb.item(),
            "saturation": l_sat.item(),
        }

    def discriminator_loss(
        self,
        real_logits: torch.Tensor,
        fake_logits: torch.Tensor,
    ) -> dict:
        d_loss = self.hinge.discriminator_loss(real_logits, fake_logits)
        return {"total": d_loss, "hinge": d_loss.item()}


if __name__ == "__main__":
    loss_fn = VoicePortraitLoss()
    fake    = torch.randn(2, 3, 256, 256, requires_grad=True)
    real    = torch.randn(2, 3, 256, 256)
    p_emb   = F.normalize(torch.randn(2, 512), dim=-1)
    t_emb   = F.normalize(torch.randn(2, 512), dim=-1)
    f_logit = torch.randn(2, 1, 6, 6)
    r_logit = torch.randn(2, 1, 6, 6)

    g_losses = loss_fn.generator_loss(f_logit, fake, real, p_emb, t_emb)
    d_losses = loss_fn.discriminator_loss(r_logit, f_logit.detach())
    print("Generator losses:")
    for k, v in g_losses.items():
        val = v.item() if hasattr(v, "item") else v
        print(f"  {k:12s}: {val:.4f}")
    print("Discriminator losses:")
    for k, v in d_losses.items():
        val = v.item() if hasattr(v, "item") else v
        print(f"  {k:12s}: {val:.4f}")
