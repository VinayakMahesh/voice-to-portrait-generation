"""
Training Loop — Voice-to-Portrait GAN
───────────────────────────────────────
Full GAN training with:
 • Alternating Generator / Discriminator updates
 • Learning rate scheduling
 • TensorBoard logging
 • Checkpoint saving (best + periodic)
 • Visual sample generation every N epochs

Usage:
  python training/train.py --config config.yaml
  python training/train.py --config config.yaml --epochs 1 --sanity_check
  python training/train.py --config config.yaml --resume checkpoints/latest.pt
"""

import os
import sys
import argparse
import logging
import time
from pathlib import Path
from typing import Optional, Dict

import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import yaml
from tqdm import tqdm
import torchvision.utils as vutils
import torchvision.models as tv_models
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent.parent))
from models.voice_encoder   import VoiceEncoder
from models.face_generator  import FaceGenerator
from models.discriminator   import Discriminator
from training.dataset       import get_dataloaders
from training.losses        import VoicePortraitLoss

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Face Embedding Extractor (for identity loss)
# ─────────────────────────────────────────────
class FaceEmbeddingExtractor(nn.Module):
    """
    Extracts face embeddings from images using a lightweight ResNet-18
    pretrained on ImageNet. Provides a coarse face identity embedding for
    the EmbeddingLoss. Can be replaced with a proper face recognition model
    (e.g., ArcFace, FaceNet) for better identity preservation.
    """
    def __init__(self):
        super().__init__()
        backbone = tv_models.resnet18(weights=tv_models.ResNet18_Weights.IMAGENET1K_V1)
        self.features = nn.Sequential(*list(backbone.children())[:-1])  # Remove classifier
        self.proj     = nn.Linear(512, 512)
        for p in self.features.parameters():
            p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 3, H, W) in [−1, 1]
        x = (x + 1.0) / 2.0          # normalize to [0, 1]
        out = self.features(x).squeeze(-1).squeeze(-1)  # (B, 512)
        return F.normalize(self.proj(out), dim=-1)


# ─────────────────────────────────────────────
# Checkpoint Utilities
# ─────────────────────────────────────────────
def save_checkpoint(
    path: str,
    epoch: int,
    encoder, generator, discriminator,
    opt_g, opt_d,
    sched_g, sched_d,
    best_loss: float,
    metrics: dict,
) -> None:
    torch.save(
        {
            "epoch": epoch,
            "best_loss": best_loss,
            "metrics": metrics,
            "encoder_state_dict":       encoder.state_dict(),
            "generator_state_dict":     generator.state_dict(),
            "discriminator_state_dict": discriminator.state_dict(),
            "opt_g_state_dict":  opt_g.state_dict(),
            "opt_d_state_dict":  opt_d.state_dict(),
            "sched_g_state_dict": sched_g.state_dict(),
            "sched_d_state_dict": sched_d.state_dict(),
        },
        path,
    )


def load_checkpoint(
    path: str, encoder, generator, discriminator,
    opt_g, opt_d, sched_g, sched_d, device
) -> Dict:
    logger.info(f"Resuming from checkpoint: {path}")
    ckpt = torch.load(path, map_location=device)
    encoder.load_state_dict(ckpt["encoder_state_dict"])
    generator.load_state_dict(ckpt["generator_state_dict"])
    discriminator.load_state_dict(ckpt["discriminator_state_dict"])
    opt_g.load_state_dict(ckpt["opt_g_state_dict"])
    opt_d.load_state_dict(ckpt["opt_d_state_dict"])
    # Restore LR schedulers so learning rate continues correctly
    if "sched_g_state_dict" in ckpt:
        sched_g.load_state_dict(ckpt["sched_g_state_dict"])
    if "sched_d_state_dict" in ckpt:
        sched_d.load_state_dict(ckpt["sched_d_state_dict"])
    return ckpt


def _init_cuda_safe() -> torch.device:
    """
    Attempt CUDA initialization with a recovery path for the
    'CUDA unknown error' that occurs when the GPU driver loses
    its context after system sleep/suspend.

    Returns the best available device.
    """
    if not torch.cuda.is_available():
        logger.warning("CUDA not available — using CPU.")
        return torch.device("cpu")

    # Probe the GPU with a tiny allocation to catch post-sleep errors early
    try:
        torch.cuda.init()
        _ = torch.zeros(1, device="cuda")
        return torch.device("cuda:0")
    except RuntimeError as e:
        err = str(e).lower()
        if "unknown error" in err or "driver" in err or "invalid device" in err:
            logger.error(
                "\n" + "─" * 60 +
                "\n  GPU CONTEXT LOST (common after system sleep/suspend)."
                "\n  Fix: run the following, then restart this script:"
                "\n\n    sudo rmmod nvidia_uvm && sudo modprobe nvidia_uvm"
                "\n\n  Or on Windows: open Device Manager → Display Adapters"
                "\n  → right-click GPU → Disable, then Enable."
                "\n" + "─" * 60
            )
        else:
            logger.error(f"CUDA init failed: {e}")
        logger.warning("Falling back to CPU for this run.")
        return torch.device("cpu")


# ─────────────────────────────────────────────
# Training Step
# ─────────────────────────────────────────────
def train_step(
    mel: torch.Tensor,
    real_face: torch.Tensor,
    encoder, generator, discriminator,
    opt_g, opt_d,
    loss_fn: VoicePortraitLoss,
    face_embed_extractor: FaceEmbeddingExtractor,
    device: torch.device,
    scaler_g: GradScaler,
    scaler_d: GradScaler,
    use_amp: bool = True,
    n_disc_steps: int = 1,
    r1_gamma: float = 10.0,
    global_step: int = 0,
    pixel_weight_scale: float = 1.0,   # curriculum ramp: 0.0 → 1.0
) -> dict:
    """
    One training step (one mini-batch).
    Returns dict of scalar loss values.
    """
    mel       = mel.to(device, non_blocking=True)
    real_face = real_face.to(device, non_blocking=True)

    # ── Discriminator Update ──────────────────
    for _ in range(n_disc_steps):
        with torch.no_grad():
            with autocast("cuda", enabled=use_amp):
                voice_emb = encoder(mel)
                fake_face = generator(voice_emb)

        # R1 gradient penalty (lazy: every 4 steps to save compute)
        apply_r1 = (global_step % 4 == 0)
        if apply_r1:
            real_face_r1 = real_face.detach().requires_grad_(True)
            with autocast("cuda", enabled=False):   # R1 must be in float32
                real_logits_r1 = discriminator(real_face_r1.float())
            r1_grads = torch.autograd.grad(
                outputs=real_logits_r1.sum(),
                inputs=real_face_r1,
                create_graph=True,
            )[0]
            r1_penalty = r1_grads.pow(2).reshape(r1_grads.shape[0], -1).sum(1).mean()
            r1_loss = (r1_gamma / 2.0) * r1_penalty * 4  # scale for lazy reg
        else:
            r1_loss = torch.tensor(0.0, device=device)

        with autocast("cuda", enabled=use_amp):
            # Add small label noise (0.05) to real logits to prevent overconfidence
            real_logits = discriminator(real_face)
            real_logits = real_logits - 0.05
            fake_logits = discriminator(fake_face.detach())
            d_losses = loss_fn.discriminator_loss(real_logits, fake_logits)
            d_loss   = d_losses["total"] + r1_loss

        opt_d.zero_grad(set_to_none=True)
        scaler_d.scale(d_loss).backward()
        scaler_d.unscale_(opt_d)
        nn.utils.clip_grad_norm_(discriminator.parameters(), max_norm=1.0)
        scaler_d.step(opt_d)
        scaler_d.update()

    # ── Generator Update ─────────────────────
    with autocast("cuda", enabled=use_amp):
        voice_emb = encoder(mel)
        fake_face = generator(voice_emb)
        fake_logits = discriminator(fake_face)

        # Get face embeddings for identity loss
        with torch.no_grad():
            target_emb = face_embed_extractor(real_face)

        g_losses = loss_fn.generator_loss(
            fake_logits=fake_logits,
            generated=fake_face,
            target=real_face,
            pred_emb=voice_emb,
            target_emb=target_emb,
            pixel_weight_scale=pixel_weight_scale,
        )
        g_loss = g_losses["total"]

    opt_g.zero_grad(set_to_none=True)
    scaler_g.scale(g_loss).backward()
    scaler_g.unscale_(opt_g)
    nn.utils.clip_grad_norm_(
        list(encoder.parameters()) + list(generator.parameters()), max_norm=1.0
    )
    scaler_g.step(opt_g)
    scaler_g.update()

    return {
        "g_total":      g_losses["total"].item(),
        "g_adv":        g_losses["adv"],
        "g_perceptual": g_losses["perceptual"],
        "g_pixel":      g_losses["pixel"],
        "g_embedding":  g_losses["embedding"],
        "g_saturation": g_losses["saturation"],
        "d_loss":       d_losses["hinge"],
        "r1_penalty":   r1_penalty.item() if apply_r1 else 0.0,
    }


# ─────────────────────────────────────────────
# Validation Step
# ─────────────────────────────────────────────
@torch.no_grad()
def validate(
    dataloader, encoder, generator, loss_fn: VoicePortraitLoss,
    face_embed_extractor, device
) -> dict:
    encoder.eval();  generator.eval()
    totals = {}
    n = 0
    for mel, real_face in dataloader:
        mel       = mel.to(device)
        real_face = real_face.to(device)
        voice_emb = encoder(mel)
        fake_face = generator(voice_emb)
        target_emb = face_embed_extractor(real_face)

        # Only compute perceptual + pixel + embedding for validation
        g_losses = loss_fn.generator_loss(
            fake_logits=torch.zeros(mel.shape[0], 1, 6, 6, device=device),
            generated=fake_face,
            target=real_face,
            pred_emb=voice_emb,
            target_emb=target_emb,
        )
        for k, v in g_losses.items():
            val = v.item() if hasattr(v, "item") else v
            totals[k] = totals.get(k, 0.0) + val
        n += 1
    encoder.train(); generator.train()
    return {k: v / max(n, 1) for k, v in totals.items()}


# ─────────────────────────────────────────────
# Save Sample Grid
# ─────────────────────────────────────────────
@torch.no_grad()
def save_sample_grid(
    encoder, generator, dataloader, device, path: str, n: int = 8
) -> None:
    """Save a grid of (real face, generated face) pairs.
    Uses a random batch each time to confirm the generator produces
    diverse outputs, not just the same outputs for the same inputs.
    """
    encoder.eval(); generator.eval()
    # Skip a random number of batches so we don't always show the same samples
    skip = torch.randint(0, max(1, len(dataloader) // 4), (1,)).item()
    it = iter(dataloader)
    for _ in range(skip):
        try:
            next(it)
        except StopIteration:
            it = iter(dataloader)
            break
    mel, real_face = next(it)
    mel       = mel[:n].to(device)
    real_face = real_face[:n].to(device)
    voice_emb = encoder(mel)
    fake_face = generator(voice_emb)
    # Denormalize: [−1,1] → [0,1]
    real_grid = vutils.make_grid((real_face + 1) / 2, nrow=n // 2, padding=2)
    fake_grid = vutils.make_grid((fake_face + 1) / 2, nrow=n // 2, padding=2)
    combined  = torch.cat([real_grid, fake_grid], dim=1)  # stack vertically
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    vutils.save_image(combined, path)
    encoder.train(); generator.train()


# ─────────────────────────────────────────────
# Main Training Loop
# ─────────────────────────────────────────────
def train(
    config: dict,
    sanity_check: bool = False,
    resume: Optional[str] = None,
    gpu_id: Optional[int] = None,
) -> None:
    # Reproducibility
    seed = config["project"].get("seed", 42)
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Device — use safe CUDA init that handles post-sleep driver errors
    device = _init_cuda_safe()
    if device.type == "cuda" and gpu_id is not None:
        device = torch.device(f"cuda:{gpu_id}")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False

    use_amp = device.type == "cuda"   # AMP only on GPU

    logger.info(f"Device : {device}")
    if device.type == "cuda":
        logger.info(f"GPU    : {torch.cuda.get_device_name(device)}")
        logger.info(f"AMP    : enabled (mixed-precision float16)")
        logger.info(f"cuDNN  : benchmark={torch.backends.cudnn.benchmark}")
    else:
        logger.info("AMP    : disabled (CPU mode)")

    train_cfg = config["training"]
    audio_cfg = config["audio"]
    audio_cfg["image_size"]       = config["image"]["size"]
    audio_cfg["segment_duration"] = config["dataset"]["min_audio_duration"]

    # Data
    # On Windows, multiprocessing with CUDA requires num_workers=0
    num_workers = train_cfg["num_workers"]
    if device.type == "cuda" and os.name == "nt" and num_workers > 0:
        logger.warning(
            "Windows + CUDA detected: reducing num_workers to 0 to avoid "
            "DataLoader multiprocessing issues. Set num_workers=0 in config "
            "to suppress this warning."
        )
        num_workers = 0
    loaders = get_dataloaders(
        processed_dir=config["dataset"]["processed_dir"],
        config=audio_cfg,
        batch_size=train_cfg["batch_size"],
        num_workers=num_workers,
        pin_memory=train_cfg["pin_memory"] and (device.type == "cuda"),
    )
    logger.info(f"Train set: {len(loaders['train'].dataset)} samples")
    logger.info(f"Val   set: {len(loaders['val'].dataset)} samples")

    # Models
    model_cfg = config["model"]
    encoder       = VoiceEncoder(
        n_mels=audio_cfg["n_mels"],
        embedding_dim=model_cfg["voice_encoder"]["embedding_dim"],
        channels=model_cfg["voice_encoder"]["conv_channels"],
        dropout=model_cfg["voice_encoder"]["dropout"],
    ).to(device)

    generator     = FaceGenerator(
        embedding_dim=model_cfg["face_generator"]["input_dim"],
        base_channels=model_cfg["face_generator"]["base_channels"],
        img_size=config["image"]["size"],
        norm=model_cfg["face_generator"]["norm"],
    ).to(device)

    discriminator = Discriminator(
        in_channels=config["image"]["channels"],
        base_channels=model_cfg["discriminator"]["base_channels"],
        n_layers=model_cfg["discriminator"]["n_layers"],
    ).to(device)

    face_embedder = FaceEmbeddingExtractor().to(device).eval()

    # Optimizers
    opt_g = optim.Adam(
        list(encoder.parameters()) + list(generator.parameters()),
        lr=train_cfg["optimizer"]["lr_generator"],
        betas=(train_cfg["optimizer"]["beta1"], train_cfg["optimizer"]["beta2"]),
    )
    opt_d = optim.Adam(
        discriminator.parameters(),
        lr=train_cfg["optimizer"]["lr_discriminator"],
        betas=(train_cfg["optimizer"]["beta1"], train_cfg["optimizer"]["beta2"]),
    )

    # Schedulers (T_max = total epochs so cosine annealing spans the full run)
    n_epochs = 1 if sanity_check else train_cfg["num_epochs"]
    sched_g  = optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=n_epochs)
    sched_d  = optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=n_epochs)

    # Loss  (move VGG buffers to GPU so perceptual loss runs on GPU)
    loss_cfg = train_cfg["loss"]
    loss_fn  = VoicePortraitLoss(
        lambda_adv=loss_cfg["lambda_adversarial"],
        lambda_perceptual=loss_cfg["lambda_perceptual"],
        lambda_pixel=loss_cfg["lambda_pixel"],
        lambda_embedding=loss_cfg["lambda_embedding"],
        lambda_saturation=loss_cfg.get("lambda_saturation", 3.0),
    ).to(device)

    # AMP GradScalers (no-op on CPU)
    scaler_g = GradScaler("cuda", enabled=use_amp)
    scaler_d = GradScaler("cuda", enabled=use_amp)

    # Checkpoint / Logging dirs
    ckpt_dir = Path(train_cfg["checkpoint_dir"])
    log_dir  = Path(train_cfg["log_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(log_dir))

    start_epoch = 0
    best_loss   = float("inf")

    if resume and Path(resume).exists():
        ckpt = load_checkpoint(
            resume, encoder, generator, discriminator,
            opt_g, opt_d, sched_g, sched_d, device   # ← pass schedulers
        )
        start_epoch = ckpt.get("epoch", 0) + 1
        best_loss   = ckpt.get("best_loss", float("inf"))
        resumed_lr  = opt_g.param_groups[0]["lr"]
        logger.info(f"✅ Resumed from epoch {start_epoch} | LR={resumed_lr:.2e} | best_loss={best_loss:.4f}")
    elif resume and not Path(resume).exists():
        logger.warning(f"Checkpoint not found: '{resume}' — starting from scratch.")

    logger.info(f"Training epochs: {start_epoch} → {n_epochs}")
    logger.info(f"Sanity check mode: {sanity_check}")

    for epoch in range(start_epoch, n_epochs):
        epoch_start = time.time()
        encoder.train(); generator.train(); discriminator.train()

        running = {}
        n_steps  = 0
        pbar = tqdm(loaders["train"], desc=f"Epoch {epoch+1}/{n_epochs}", leave=False)

        # Pixel loss curriculum: ramp from 0 → 1 over first 20 epochs.
        # This prevents pixel L1 from locking the generator into grey-average
        # outputs before it has learned any color or structure.
        pixel_ramp_epochs = 20
        pixel_weight_scale = min(1.0, epoch / max(pixel_ramp_epochs, 1))

        for step_idx, (mel, real_face) in enumerate(pbar):
            step_losses = train_step(
                mel=mel, real_face=real_face,
                encoder=encoder, generator=generator,
                discriminator=discriminator,
                opt_g=opt_g, opt_d=opt_d,
                loss_fn=loss_fn,
                face_embed_extractor=face_embedder,
                device=device,
                scaler_g=scaler_g,
                scaler_d=scaler_d,
                use_amp=use_amp,
                global_step=n_steps,
                pixel_weight_scale=pixel_weight_scale,
            )
            for k, v in step_losses.items():
                running[k] = running.get(k, 0.0) + v
            n_steps += 1

            if n_steps % train_cfg["log_every_n_steps"] == 0:
                pbar.set_postfix({
                    "G": f"{running.get('g_total',0)/n_steps:.3f}",
                    "D": f"{running.get('d_loss',0)/n_steps:.3f}",
                })

            if sanity_check and n_steps >= 3:
                break

        sched_g.step(); sched_d.step()

        # Epoch-level averages
        avg = {k: v / max(n_steps, 1) for k, v in running.items()}

        # Validation
        val_losses = validate(loaders["val"], encoder, generator,
                              loss_fn, face_embedder, device)

        epoch_time = time.time() - epoch_start
        vram_msg = ""
        if device.type == "cuda":
            used_mb  = torch.cuda.memory_reserved(device) / 1024**2
            vram_msg = f" | VRAM={used_mb:.0f}MB"
        logger.info(
            f"Epoch {epoch+1:03d}/{n_epochs} | "
            f"G={avg.get('g_total',0):.4f} D={avg.get('d_loss',0):.4f} | "
            f"Val_G={val_losses.get('total',0):.4f} | "
            f"Time={epoch_time:.1f}s{vram_msg}"
        )

        # TensorBoard
        for k, v in avg.items():
            writer.add_scalar(f"train/{k}", v, epoch)
        for k, v in val_losses.items():
            writer.add_scalar(f"val/{k}", v, epoch)
        writer.add_scalar("lr/generator",     opt_g.param_groups[0]["lr"], epoch)
        writer.add_scalar("lr/discriminator", opt_d.param_groups[0]["lr"], epoch)

        # Sample images
        if (epoch + 1) % train_cfg["sample_every_n_epochs"] == 0:
            save_sample_grid(
                encoder, generator, loaders["val"], device,
                path=str(log_dir / "samples" / f"epoch_{epoch+1:04d}.png"),
            )

        # Save checkpoint (always include scheduler states for correct resume)
        is_best = val_losses.get("total", float("inf")) < best_loss
        if is_best:
            best_loss = val_losses.get("total", 0)
            save_checkpoint(
                str(ckpt_dir / "best_model.pt"),
                epoch, encoder, generator, discriminator, opt_g, opt_d,
                sched_g, sched_d, best_loss, metrics=val_losses,
            )

        if (epoch + 1) % train_cfg["save_every_n_epochs"] == 0:
            save_checkpoint(
                str(ckpt_dir / f"epoch_{epoch+1:04d}.pt"),
                epoch, encoder, generator, discriminator, opt_g, opt_d,
                sched_g, sched_d, best_loss, metrics=val_losses,
            )
        # Always save latest — this is the file used for --resume
        save_checkpoint(
            str(ckpt_dir / "latest.pt"),
            epoch, encoder, generator, discriminator, opt_g, opt_d,
            sched_g, sched_d, best_loss, metrics=val_losses,
        )

    writer.close()
    logger.info(f"\n✅ Training complete! Best val loss: {best_loss:.4f}")
    logger.info(f"   Best model saved to: {ckpt_dir / 'best_model.pt'}")


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Train Voice-to-Portrait GAN")
    parser.add_argument("--config",       default="./config.yaml",   help="Path to config.yaml")
    parser.add_argument("--epochs",       type=int, default=None,    help="Override num_epochs")
    parser.add_argument("--sanity_check", action="store_true",        help="Run 3 steps only (smoke test)")
    parser.add_argument("--resume",       default=None,              help="Resume from checkpoint path")
    parser.add_argument("--gpu",          type=int, default=None,    help="GPU index to use (default: 0)")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    if args.epochs is not None:
        config["training"]["num_epochs"] = args.epochs

    train(config, sanity_check=args.sanity_check, resume=args.resume, gpu_id=args.gpu)


if __name__ == "__main__":
    main()
