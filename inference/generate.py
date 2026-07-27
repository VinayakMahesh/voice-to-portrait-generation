"""
Inference Script — Voice → Portrait Generation
───────────────────────────────────────────────
Takes an audio file (WAV/MP3) as input and generates
a portrait image of the speaker using a trained model.

Usage:
  python inference/generate.py --audio path/to/voice.wav --output portrait.png
  python inference/generate.py --audio voice.wav --checkpoint checkpoints/best_model.pt
"""

import os
import sys
import argparse
import logging
from pathlib import Path

import torch
import numpy as np
import librosa
import cv2
from PIL import Image

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))
from models.voice_encoder import VoiceEncoder
from models.face_generator import FaceGenerator

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Audio Preprocessing
# ─────────────────────────────────────────────
def load_audio(audio_path: str, sample_rate: int = 16000,
               segment_duration: float = 3.0) -> np.ndarray:
    """Load audio file and return a fixed-duration numpy array."""
    y, sr = librosa.load(audio_path, sr=sample_rate, mono=True)
    seg_len = int(segment_duration * sample_rate)
    if len(y) > seg_len:
        # Use the first segment
        y = y[:seg_len]
    elif len(y) < seg_len:
        y = np.pad(y, (0, seg_len - len(y)))
    return y


def audio_to_melspec(
    y: np.ndarray,
    sample_rate: int = 16000,
    n_mels: int = 80,
    n_fft: int = 512,
    hop_length: int = 160,
    win_length: int = 400,
    fmin: int = 50,
    fmax: int = 8000,
) -> torch.Tensor:
    """Convert audio array → log-mel spectrogram tensor (1, 1, n_mels, T)."""
    mel = librosa.feature.melspectrogram(
        y=y, sr=sample_rate,
        n_fft=n_fft, hop_length=hop_length,
        win_length=win_length, n_mels=n_mels,
        fmin=fmin, fmax=fmax,
    )
    log_mel = librosa.power_to_db(mel + 1e-9, ref=np.max)
    log_mel = (log_mel - log_mel.mean()) / (log_mel.std() + 1e-8)
    tensor  = torch.FloatTensor(log_mel).unsqueeze(0).unsqueeze(0)  # (1, 1, n_mels, T)
    return tensor


# ─────────────────────────────────────────────
# Model Loading
# ─────────────────────────────────────────────
def load_model(checkpoint_path: str, device: torch.device):
    """Load VoiceEncoder + FaceGenerator from a checkpoint."""
    encoder = VoiceEncoder(n_mels=80, embedding_dim=512)
    generator = FaceGenerator(embedding_dim=512, base_channels=512, img_size=256, norm="instance")

    if checkpoint_path and Path(checkpoint_path).exists():
        logger.info(f"Loading checkpoint: {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location=device)

        if "encoder_state_dict" in ckpt:
            encoder.load_state_dict(ckpt["encoder_state_dict"])
        if "generator_state_dict" in ckpt:
            generator.load_state_dict(ckpt["generator_state_dict"])

        epoch = ckpt.get("epoch", "?")
        logger.info(f"  Loaded checkpoint from epoch {epoch}")
    else:
        logger.warning(
            "No checkpoint found — using UNTRAINED model weights.\n"
            "The output will be random noise until a model is trained.\n"
            "Train the model first with: python training/train.py"
        )

    encoder.to(device).eval()
    generator.to(device).eval()
    return encoder, generator


# ─────────────────────────────────────────────
# Portrait Generation
# ─────────────────────────────────────────────
def generate_portrait(
    audio_path: str,
    encoder: VoiceEncoder,
    generator: FaceGenerator,
    device: torch.device,
    sample_rate: int = 16000,
    segment_duration: float = 3.0,
) -> np.ndarray:
    """
    Full inference pipeline:
      audio file → mel spectrogram → voice embedding → portrait image

    Returns:
        np.ndarray of shape (256, 256, 3), uint8, RGB
    """
    # Step 1: Load audio
    logger.info(f"Loading audio: {audio_path}")
    y = load_audio(audio_path, sample_rate, segment_duration)

    # Step 2: Convert to mel spectrogram
    mel = audio_to_melspec(y, sample_rate=sample_rate).to(device)

    # Step 3: Encode voice → face embedding
    with torch.no_grad():
        embedding = encoder(mel)          # (1, 512)
        portrait  = generator(embedding)  # (1, 3, 256, 256)

    # Step 4: Convert to numpy image
    portrait_np = portrait.squeeze(0).cpu().numpy()      # (3, 256, 256)
    portrait_np = np.transpose(portrait_np, (1, 2, 0))   # (256, 256, 3)
    portrait_np = (portrait_np * 0.5 + 0.5) * 255.0      # [−1,1] → [0,255]
    portrait_np = np.clip(portrait_np, 0, 255).astype(np.uint8)

    return portrait_np   # RGB


# ─────────────────────────────────────────────
# Save & Display
# ─────────────────────────────────────────────
def save_portrait(portrait_rgb: np.ndarray, output_path: str) -> None:
    """Save RGB portrait as PNG."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(portrait_rgb, mode="RGB")
    img.save(str(output))
    logger.info(f"Portrait saved to: {output}")


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Generate a portrait from a voice recording",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python inference/generate.py --audio my_voice.wav
  python inference/generate.py --audio voice.wav --output outputs/portrait.png --checkpoint checkpoints/best_model.pt
        """,
    )
    parser.add_argument("--audio",      required=True, help="Path to input audio file (WAV/MP3)")
    parser.add_argument("--output",     default="outputs/generated_portrait.png",
                        help="Output portrait image path")
    parser.add_argument("--checkpoint", default="./checkpoints/best_model.pt",
                        help="Path to trained model checkpoint")
    parser.add_argument("--device",     default="auto",
                        help="Device: 'auto', 'cuda', or 'cpu'")
    parser.add_argument("--sample_rate",       type=int,   default=16000)
    parser.add_argument("--segment_duration",  type=float, default=3.0,
                        help="Audio segment duration in seconds to process")
    args = parser.parse_args()

    # Device selection — always fall back to CPU if CUDA is unavailable
    if args.device == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA requested but not available on this machine — falling back to CPU.")
        device = torch.device("cpu")
    elif args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    logger.info(f"Using device: {device}")

    # Load models
    encoder, generator = load_model(args.checkpoint, device)

    # Generate portrait
    portrait = generate_portrait(
        audio_path=args.audio,
        encoder=encoder,
        generator=generator,
        device=device,
        sample_rate=args.sample_rate,
        segment_duration=args.segment_duration,
    )

    # Save result
    save_portrait(portrait, args.output)
    print(f"\nSUCCESS: Portrait generated successfully: {args.output}")


if __name__ == "__main__":
    main()
