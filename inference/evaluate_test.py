"""
Test Evaluation Script — Voice-to-Portrait GAN
────────────────────────────────────────────────
Evaluates the trained model on the AVSpeech test set defined in
`dataset/avspeech_test.csv`.

The script:
  1. Reads avspeech_test.csv and matches entries to pre-processed
     (audio.wav, face.png) pairs in data/processed/.
  2. Loads the trained checkpoint.
  3. Runs inference on each matched sample.
  4. Computes:
       • SSIM  — structural similarity (skimage)
       • LPIPS — perceptual similarity  (VGG features, no extra package needed)
       • Cosine similarity — between voice embedding and face embedding
       • FID   — Fréchet Inception Distance (torchmetrics, optional)
  5. Saves outputs/test_metrics.json  and  outputs/test_samples.png.

Usage:
  python inference/evaluate_test.py --config config.yaml \
      --checkpoint checkpoints/best_model.pt --output_dir outputs

  # Quick smoke-test on 5 samples:
  python inference/evaluate_test.py --config config.yaml \
      --checkpoint checkpoints/best_model.pt --n_samples 5
"""

import os
import sys
import json
import argparse
import logging
from pathlib import Path
from typing import Optional, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.utils as vutils
import torchvision.models as tv_models
import torchvision.transforms as T
import yaml
import librosa
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# skimage for SSIM
try:
    from skimage.metrics import structural_similarity as ssim_fn
    SKIMAGE_OK = True
except ImportError:
    SKIMAGE_OK = False
    logging.warning("scikit-image not found; SSIM will be skipped.")

# torchmetrics FID (optional)
try:
    from torchmetrics.image.fid import FrechetInceptionDistance
    TORCHMETRICS_OK = True
except ImportError:
    TORCHMETRICS_OK = False

# ─── project root on path ────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent.parent))
from models.voice_encoder   import VoiceEncoder
from models.face_generator  import FaceGenerator

# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# AVSpeech Test Dataset
# ─────────────────────────────────────────────────────────────────────────────
class AVSpeechTestDataset(Dataset):
    """
    Reads avspeech_test.csv and matches rows to already-preprocessed
    (audio .wav, face .png) pairs in `processed_dir`.

    CSV format (no header):
        youtube_id, start_sec, end_sec, face_x, face_y

    Matching strategy:
        Pre-processed filenames follow the pattern:
            <youtube_id>_<start_ms_6digits>.wav / .png
        e.g.  u5MPyrRJPmc_108240000.wav
        We extract the youtube_id from each filename and compare it
        against the CSV, then verify the timestamp is within [start, end].
        If no timestamp info is available we match on youtube_id only.
    """

    def __init__(
        self,
        csv_path: str,
        processed_dir: str,
        config: dict,
        n_samples: Optional[int] = None,
        seed: int = 42,
    ):
        super().__init__()
        self.config   = config
        self.sr       = config.get("sample_rate",  16000)
        self.n_mels   = config.get("n_mels",       80)
        self.n_fft    = config.get("n_fft",        512)
        self.hop      = config.get("hop_length",   160)
        self.win      = config.get("win_length",   400)
        self.fmin     = config.get("fmin",         50)
        self.fmax     = config.get("fmax",         8000)
        self.seg_dur  = config.get("segment_duration", 3.0)
        self.img_size = config.get("image_size",   256)
        self.seg_len  = int(self.seg_dur * self.sr)
        self.mel_len  = int(self.seg_len / self.hop)

        # ------------------------------------------------------------------
        # Load CSV → build set of test youtube_ids
        # ------------------------------------------------------------------
        test_ids: dict = {}   # youtube_id -> list of (start, end)
        with open(csv_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(",")
                if len(parts) < 3:
                    continue
                yt_id  = parts[0].strip()
                try:
                    t_start = float(parts[1])
                    t_end   = float(parts[2])
                except ValueError:
                    continue
                test_ids.setdefault(yt_id, []).append((t_start, t_end))

        logger.info(f"Loaded {len(test_ids)} unique YouTube IDs from {csv_path}")

        # ------------------------------------------------------------------
        # Discover preprocessed pairs
        # ------------------------------------------------------------------
        audio_dir = Path(processed_dir) / "audio"
        face_dir  = Path(processed_dir) / "faces"

        audio_stems = {p.stem: p for p in audio_dir.glob("**/*.wav")}
        face_stems  = {p.stem: p for p in face_dir.glob("**/*.png")}
        matched_stems = sorted(audio_stems.keys() & face_stems.keys())

        if not matched_stems:
            raise FileNotFoundError(
                f"No preprocessed (audio, face) pairs found in '{processed_dir}'.\n"
                "Run: python data/preprocess.py  (or avspeech_preprocess.py) first."
            )

        logger.info(f"Total preprocessed pairs available: {len(matched_stems)}")

        # ------------------------------------------------------------------
        # Filter to test CSV entries
        # ------------------------------------------------------------------
        # Filename format: <youtube_id>_<start_ms>.ext
        # We split on the LAST '_' that is followed by only digits.
        import re
        pattern = re.compile(r"^(.+?)_(\d+)$")

        self.pairs: List[Tuple[Path, Path]] = []
        for stem in matched_stems:
            m = pattern.match(stem)
            if m:
                yt_id   = m.group(1)
                # start_ms encoded in filename (6-digit zero-padded milliseconds)
                start_ms = int(m.group(2))
                t_start_file = start_ms / 1000.0
            else:
                # Fallback: entire stem is the youtube_id
                yt_id = stem
                t_start_file = None

            if yt_id not in test_ids:
                continue

            # Optional: verify timestamp overlap
            if t_start_file is not None:
                segments = test_ids[yt_id]
                match = any(
                    abs(t_start_file - seg_start) < 5.0   # 5 s tolerance
                    for seg_start, seg_end in segments
                )
                if not match:
                    continue

            self.pairs.append((audio_stems[stem], face_stems[stem]))

        logger.info(f"Matched {len(self.pairs)} test pairs from CSV")

        if not self.pairs:
            logger.warning(
                "No pairs matched by youtube_id+timestamp. "
                "Falling back to matching on youtube_id only …"
            )
            # Fallback: accept any pair whose youtube_id appears in the CSV
            for stem in matched_stems:
                m = pattern.match(stem)
                yt_id = m.group(1) if m else stem
                if yt_id in test_ids:
                    self.pairs.append((audio_stems[stem], face_stems[stem]))
            logger.info(f"Fallback matched {len(self.pairs)} pairs")

        # Optionally sub-sample
        if n_samples and n_samples < len(self.pairs):
            rng = np.random.default_rng(seed)
            idxs = rng.choice(len(self.pairs), size=n_samples, replace=False)
            self.pairs = [self.pairs[i] for i in sorted(idxs)]

        logger.info(f"Using {len(self.pairs)} samples for evaluation")

        # Image transform (no augmentation during evaluation)
        self.img_transform = T.Compose([
            T.Resize((self.img_size, self.img_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.pairs)

    def _load_mel(self, wav_path: Path) -> torch.Tensor:
        try:
            y, _ = librosa.load(str(wav_path), sr=self.sr, mono=True,
                                 duration=self.seg_dur)
        except Exception:
            y = np.zeros(self.seg_len, dtype=np.float32)

        if len(y) < self.seg_len:
            y = np.pad(y, (0, self.seg_len - len(y)))
        else:
            y = y[:self.seg_len]

        mel = librosa.feature.melspectrogram(
            y=y, sr=self.sr,
            n_fft=self.n_fft, hop_length=self.hop,
            win_length=self.win, n_mels=self.n_mels,
            fmin=self.fmin, fmax=self.fmax,
        )
        log_mel = librosa.power_to_db(mel + 1e-9, ref=np.max)
        log_mel = (log_mel - log_mel.mean()) / (log_mel.std() + 1e-8)

        if log_mel.shape[1] < self.mel_len:
            log_mel = np.pad(log_mel, ((0, 0), (0, self.mel_len - log_mel.shape[1])))
        else:
            log_mel = log_mel[:, :self.mel_len]

        return torch.FloatTensor(log_mel).unsqueeze(0)   # (1, n_mels, T)

    def _load_face(self, face_path: Path) -> torch.Tensor:
        try:
            img = Image.open(str(face_path)).convert("RGB")
        except Exception:
            img = Image.fromarray(np.zeros((256, 256, 3), dtype=np.uint8))
        return self.img_transform(img)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        wav_path, face_path = self.pairs[idx]
        mel  = self._load_mel(wav_path)
        face = self._load_face(face_path)
        return mel, face, wav_path.stem   # also return sample id for reference


# ─────────────────────────────────────────────────────────────────────────────
# Face Embedding Extractor (reused from train.py)
# ─────────────────────────────────────────────────────────────────────────────
class FaceEmbeddingExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        backbone = tv_models.resnet18(weights=tv_models.ResNet18_Weights.IMAGENET1K_V1)
        self.features = nn.Sequential(*list(backbone.children())[:-1])
        self.proj     = nn.Linear(512, 512)
        for p in self.features.parameters():
            p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x   = (x + 1.0) / 2.0
        out = self.features(x).squeeze(-1).squeeze(-1)
        return F.normalize(self.proj(out), dim=-1)


# ─────────────────────────────────────────────────────────────────────────────
# VGG Perceptual Feature Extractor  (for LPIPS-style metric, no extra package)
# ─────────────────────────────────────────────────────────────────────────────
class VGGPerceptual(nn.Module):
    """Extracts multi-scale VGG features for perceptual distance."""
    def __init__(self):
        super().__init__()
        vgg = tv_models.vgg16(weights=tv_models.VGG16_Weights.IMAGENET1K_V1).features
        self.slice1 = vgg[:4]    # relu1_2
        self.slice2 = vgg[4:9]   # relu2_2
        self.slice3 = vgg[9:16]  # relu3_3
        for p in self.parameters():
            p.requires_grad_(False)
        # ImageNet normalisation
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std",  torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        x = (x + 1.0) / 2.0
        x = (x - self.mean) / self.std
        f1 = self.slice1(x)
        f2 = self.slice2(f1)
        f3 = self.slice3(f2)
        return [f1, f2, f3]

    @staticmethod
    def lpips_distance(feats_a, feats_b) -> float:
        dists = [F.mse_loss(a, b).item() for a, b in zip(feats_a, feats_b)]
        return float(np.mean(dists))


# ─────────────────────────────────────────────────────────────────────────────
# Metrics helpers
# ─────────────────────────────────────────────────────────────────────────────
def tensor_to_uint8(t: torch.Tensor) -> np.ndarray:
    """Convert (C,H,W) tensor in [-1,1] to uint8 HWC numpy array."""
    img = ((t.cpu().float() + 1.0) / 2.0).clamp(0, 1)
    img = (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    return img


def compute_ssim(real: torch.Tensor, fake: torch.Tensor) -> float:
    if not SKIMAGE_OK:
        return float("nan")
    r = tensor_to_uint8(real)
    f = tensor_to_uint8(fake)
    score = ssim_fn(r, f, channel_axis=2, data_range=255)
    return float(score)


# ─────────────────────────────────────────────────────────────────────────────
# Load checkpoint
# ─────────────────────────────────────────────────────────────────────────────
def load_models(checkpoint_path: str, config: dict, device: torch.device):
    model_cfg = config["model"]
    audio_cfg = config["audio"]

    encoder = VoiceEncoder(
        n_mels=audio_cfg["n_mels"],
        embedding_dim=model_cfg["voice_encoder"]["embedding_dim"],
        channels=model_cfg["voice_encoder"]["conv_channels"],
        dropout=model_cfg["voice_encoder"]["dropout"],
    ).to(device)

    generator = FaceGenerator(
        embedding_dim=model_cfg["face_generator"]["input_dim"],
        base_channels=model_cfg["face_generator"]["base_channels"],
        img_size=config["image"]["size"],
        norm=model_cfg["face_generator"]["norm"],
    ).to(device)

    ckpt = torch.load(checkpoint_path, map_location=device)
    encoder.load_state_dict(ckpt["encoder_state_dict"])
    generator.load_state_dict(ckpt["generator_state_dict"])
    logger.info(f"Loaded checkpoint from epoch {ckpt.get('epoch', '?')}")
    return encoder.eval(), generator.eval()


# ─────────────────────────────────────────────────────────────────────────────
# Main evaluation loop
# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def evaluate(
    config: dict,
    checkpoint_path: str,
    output_dir: str,
    n_samples: Optional[int] = None,
    batch_size: int = 8,
    device: Optional[torch.device] = None,
    num_workers: int = 0,
) -> dict:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device : {device}")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Build audio config expected by dataset
    audio_cfg = config["audio"].copy()
    audio_cfg["image_size"]       = config["image"]["size"]
    audio_cfg["segment_duration"] = config["dataset"]["min_audio_duration"]

    # Dataset & loader
    ds = AVSpeechTestDataset(
        csv_path      = config["dataset"]["csv_test"],
        processed_dir = config["dataset"]["processed_dir"],
        config        = audio_cfg,
        n_samples     = n_samples,
    )

    if len(ds) == 0:
        logger.error("No test samples found. Check that preprocessing has been run.")
        return {}

    loader = DataLoader(
        ds,
        batch_size  = batch_size,
        shuffle     = False,
        num_workers = num_workers,
        pin_memory  = (device.type == "cuda"),
    )

    # Models
    encoder, generator = load_models(checkpoint_path, config, device)
    face_embedder = FaceEmbeddingExtractor().to(device).eval()
    vgg_model     = VGGPerceptual().to(device).eval()

    # Optional FID
    fid_metric = None
    if TORCHMETRICS_OK:
        fid_metric = FrechetInceptionDistance(feature=64).to(device)

    # Accumulators
    ssim_scores  = []
    lpips_scores = []
    cos_scores   = []
    sample_reals = []   # for output grid
    sample_fakes = []

    logger.info("Running evaluation …")
    for batch in tqdm(loader, desc="Evaluating"):
        mel, real_face, _ = batch
        mel       = mel.to(device)
        real_face = real_face.to(device)

        voice_emb = encoder(mel)
        fake_face = generator(voice_emb)

        # ── Per-sample SSIM & LPIPS ──────────────────────────────────────
        real_feats = vgg_model(real_face)
        fake_feats = vgg_model(fake_face)

        for i in range(real_face.size(0)):
            ssim_score  = compute_ssim(real_face[i], fake_face[i])
            lpips_score = VGGPerceptual.lpips_distance(
                [f[i:i+1] for f in real_feats],
                [f[i:i+1] for f in fake_feats],
            )
            ssim_scores.append(ssim_score)
            lpips_scores.append(lpips_score)

        # ── Cosine similarity (voice embedding vs face embedding) ─────────
        face_emb = face_embedder(real_face)   # (B, 512)
        cos = F.cosine_similarity(
            F.normalize(voice_emb, dim=-1),
            face_emb,
            dim=-1
        )
        cos_scores.extend(cos.cpu().tolist())

        # ── FID update ────────────────────────────────────────────────────
        if fid_metric is not None:
            def to_uint8_batch(t):
                return ((t.float().clamp(-1, 1) + 1) / 2 * 255).to(torch.uint8)
            fid_metric.update(to_uint8_batch(real_face), real=True)
            fid_metric.update(to_uint8_batch(fake_face), real=False)

        # Keep first batch for grid
        if not sample_reals:
            n_grid = min(8, real_face.size(0))
            sample_reals.append(real_face[:n_grid].cpu())
            sample_fakes.append(fake_face[:n_grid].cpu())

    # ── Aggregate metrics ──────────────────────────────────────────────────
    valid_ssim  = [s for s in ssim_scores  if not np.isnan(s)]
    metrics = {
        "n_samples":        len(ds),
        "ssim":             float(np.mean(valid_ssim))  if valid_ssim  else None,
        "lpips_vgg":        float(np.mean(lpips_scores)) if lpips_scores else None,
        "cosine_similarity":float(np.mean(cos_scores))  if cos_scores  else None,
    }
    if fid_metric is not None and len(ds) >= 2:
        try:
            metrics["fid"] = float(fid_metric.compute().item())
        except Exception as e:
            logger.warning(f"FID computation failed: {e}")
            metrics["fid"] = None
    else:
        metrics["fid"] = None

    # ── Print results ──────────────────────────────────────────────────────
    logger.info("=" * 52)
    logger.info("  TEST SET EVALUATION RESULTS")
    logger.info("=" * 52)
    logger.info(f"  Samples evaluated  : {metrics['n_samples']}")
    logger.info(f"  SSIM               : {metrics['ssim']:.4f}"
                if metrics["ssim"] is not None else "  SSIM               : N/A")
    logger.info(f"  LPIPS (VGG proxy)  : {metrics['lpips_vgg']:.6f}"
                if metrics["lpips_vgg"] is not None else "  LPIPS              : N/A")
    logger.info(f"  Cosine Similarity  : {metrics['cosine_similarity']:.4f}"
                if metrics["cosine_similarity"] is not None else "  Cosine Similarity  : N/A")
    logger.info(f"  FID                : {metrics['fid']:.2f}"
                if metrics["fid"] is not None else "  FID                : N/A (torchmetrics not installed)")
    logger.info("=" * 52)

    # ── Save metrics JSON ──────────────────────────────────────────────────
    metrics_path = output_path / "test_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Metrics saved → {metrics_path}")

    # ── Save sample image grid ─────────────────────────────────────────────
    if sample_reals and sample_fakes:
        real_t = sample_reals[0]
        fake_t = sample_fakes[0]
        real_grid = vutils.make_grid((real_t + 1) / 2, nrow=real_t.size(0), padding=2)
        fake_grid = vutils.make_grid((fake_t + 1) / 2, nrow=fake_t.size(0), padding=2)
        combined  = torch.cat([real_grid, fake_grid], dim=1)      # stack vertically
        grid_path = output_path / "test_samples.png"
        vutils.save_image(combined, grid_path)
        logger.info(f"Sample grid saved → {grid_path}")
        logger.info("  (top row = real faces, bottom row = generated faces)")

    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Evaluate Voice-to-Portrait model on AVSpeech test set"
    )
    parser.add_argument("--config",     default="./config.yaml",
                        help="Path to config.yaml")
    parser.add_argument("--checkpoint", default=None,
                        help="Path to checkpoint .pt file "
                             "(defaults to inference.checkpoint in config)")
    parser.add_argument("--output_dir", default=None,
                        help="Directory for outputs "
                             "(defaults to inference.output_dir in config)")
    parser.add_argument("--n_samples",  type=int, default=None,
                        help="Limit evaluation to N random samples (None = all)")
    parser.add_argument("--batch_size", type=int, default=8,
                        help="Batch size for inference")
    parser.add_argument("--device",     default="auto",
                        help="Device: auto | cpu | cuda")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    # Resolve checkpoint / output_dir
    checkpoint = args.checkpoint or config["inference"]["checkpoint"]
    output_dir = args.output_dir or config["inference"]["output_dir"]

    if not Path(checkpoint).exists():
        logger.error(f"Checkpoint not found: {checkpoint}")
        sys.exit(1)

    # Device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    # Windows + CUDA: set num_workers=0
    num_workers = 4
    if device.type == "cuda" and os.name == "nt":
        num_workers = 0

    evaluate(
        config          = config,
        checkpoint_path = checkpoint,
        output_dir      = output_dir,
        n_samples       = args.n_samples,
        batch_size      = args.batch_size,
        device          = device,
        num_workers     = num_workers,
    )


if __name__ == "__main__":
    main()
