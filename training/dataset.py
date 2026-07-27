"""
PyTorch Dataset and DataLoader for Voice-to-Portrait training.
Each sample is a (mel_spectrogram, face_image) pair.
"""

import os
import json
import random
from pathlib import Path
from typing import Optional, Tuple, List, Dict

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split
import librosa
import cv2
from PIL import Image
import torchvision.transforms as T
import yaml


# ─────────────────────────────────────────────
# Voice-Portrait Dataset
# ─────────────────────────────────────────────
class VoicePortraitDataset(Dataset):
    """
    Loads matched (audio .wav, face .png) pairs from the processed data directory.

    __getitem__ returns:
        mel  : FloatTensor of shape (1, n_mels, T)   — log-mel spectrogram
        face : FloatTensor of shape (3, H, W)         — normalized face image [−1, 1]
    """

    def __init__(
        self,
        processed_dir: str,
        config: dict,
        split: str = "train",
        split_ratios: Tuple[float, float, float] = (0.90, 0.05, 0.05),
        augment: bool = True,
        seed: int = 42,
    ):
        super().__init__()
        self.config   = config
        self.split    = split
        self.augment  = augment and (split == "train")
        self.sr       = config.get("sample_rate", 16000)
        self.n_mels   = config.get("n_mels", 80)
        self.n_fft    = config.get("n_fft", 512)
        self.hop      = config.get("hop_length", 160)
        self.win      = config.get("win_length", 400)
        self.fmin     = config.get("fmin", 50)
        self.fmax     = config.get("fmax", 8000)
        self.seg_dur  = config.get("segment_duration", 3.0)
        self.img_size = config.get("image_size", 256)
        self.seg_len  = int(self.seg_dur * self.sr)   # samples
        self.mel_len  = int(self.seg_len / self.hop)  # mel time frames

        # Discover matched pairs
        audio_dir = Path(processed_dir) / "audio"
        face_dir  = Path(processed_dir) / "faces"
        audio_stems = {p.stem: p for p in audio_dir.glob("**/*.wav")}
        face_stems  = {p.stem: p for p in face_dir.glob("**/*.png")}
        matched = sorted(audio_stems.keys() & face_stems.keys())

        if not matched:
            raise FileNotFoundError(
                f"No matched (audio, face) pairs found in '{processed_dir}'.\n"
                "Run: python data/preprocess.py --input_dir <your_videos> --output_dir data/processed"
            )

        # Deterministic split
        rng = random.Random(seed)
        rng.shuffle(matched)
        n = len(matched)
        n_train = int(n * split_ratios[0])
        n_val   = int(n * split_ratios[1])

        if split == "train":
            keys = matched[:n_train]
        elif split == "val":
            keys = matched[n_train : n_train + n_val]
        else:
            keys = matched[n_train + n_val :]

        self.pairs: List[Tuple[Path, Path]] = [
            (audio_stems[k], face_stems[k]) for k in keys
        ]

        # Image transforms
        if augment:
            self.img_transform = T.Compose([
                T.Resize((self.img_size + 16, self.img_size + 16)),
                T.RandomCrop(self.img_size),
                T.RandomHorizontalFlip(p=0.5),
                T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
                T.ToTensor(),
                T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ])
        else:
            self.img_transform = T.Compose([
                T.Resize((self.img_size, self.img_size)),
                T.ToTensor(),
                T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ])

    def __len__(self) -> int:
        return len(self.pairs)

    def _load_mel(self, wav_path: Path) -> torch.Tensor:
        """Load WAV and return log-mel spectrogram padded/truncated to fixed length."""
        try:
            y, _ = librosa.load(str(wav_path), sr=self.sr, mono=True,
                                 duration=self.seg_dur)
        except Exception:
            y = np.zeros(self.seg_len, dtype=np.float32)

        # Pad or truncate to exact segment length
        if len(y) < self.seg_len:
            y = np.pad(y, (0, self.seg_len - len(y)))
        else:
            y = y[:self.seg_len]

        # Light augmentation: random gain, pitch shift
        if self.augment:
            gain = np.random.uniform(0.8, 1.2)
            y = y * gain
            if np.random.random() < 0.3:
                steps = np.random.uniform(-1.5, 1.5)
                y = librosa.effects.pitch_shift(y, sr=self.sr, n_steps=steps)

        mel = librosa.feature.melspectrogram(
            y=y, sr=self.sr,
            n_fft=self.n_fft, hop_length=self.hop,
            win_length=self.win, n_mels=self.n_mels,
            fmin=self.fmin, fmax=self.fmax,
        )
        log_mel = librosa.power_to_db(mel + 1e-9, ref=np.max)

        # Normalize to [−1, 1]
        log_mel = (log_mel - log_mel.mean()) / (log_mel.std() + 1e-8)

        # Pad / truncate time axis
        if log_mel.shape[1] < self.mel_len:
            pad = self.mel_len - log_mel.shape[1]
            log_mel = np.pad(log_mel, ((0, 0), (0, pad)))
        else:
            log_mel = log_mel[:, :self.mel_len]

        return torch.FloatTensor(log_mel).unsqueeze(0)  # (1, n_mels, T)

    def _load_face(self, face_path: Path) -> torch.Tensor:
        """Load face image and apply transforms."""
        try:
            img = Image.open(str(face_path)).convert("RGB")
        except Exception:
            img = Image.fromarray(np.zeros((256, 256, 3), dtype=np.uint8))
        return self.img_transform(img)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        wav_path, face_path = self.pairs[idx]
        mel  = self._load_mel(wav_path)
        face = self._load_face(face_path)
        return mel, face


# ─────────────────────────────────────────────
# DataLoader factory
# ─────────────────────────────────────────────
def get_dataloaders(
    processed_dir: str,
    config: dict,
    batch_size: int = 16,
    num_workers: int = 4,
    pin_memory: bool = True,
) -> Dict[str, DataLoader]:
    """
    Create train / val / test DataLoaders.

    Returns:
        dict with keys "train", "val", "test"
    """
    loaders = {}
    for split in ("train", "val", "test"):
        ds = VoicePortraitDataset(
            processed_dir=processed_dir,
            config=config,
            split=split,
            augment=(split == "train"),
        )
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=(split == "train"),
        )
    return loaders


# ─────────────────────────────────────────────
# Quick sanity-check helper
# ─────────────────────────────────────────────
def verify_dataloader(processed_dir: str, config: dict) -> None:
    """Load one batch and print tensor shapes."""
    print("Verifying DataLoader...")
    ds = VoicePortraitDataset(processed_dir, config, split="train", augment=False)
    print(f"  Total training samples: {len(ds)}")
    mel, face = ds[0]
    print(f"  mel  shape : {tuple(mel.shape)}   (expected: 1 × n_mels × T)")
    print(f"  face shape : {tuple(face.shape)}  (expected: 3 × 256 × 256)")


if __name__ == "__main__":
    import yaml
    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)
    audio_cfg       = cfg.get("audio", {})
    audio_cfg["image_size"]      = cfg["image"]["size"]
    audio_cfg["segment_duration"] = cfg["dataset"]["min_audio_duration"]
    verify_dataloader(cfg["dataset"]["processed_dir"], audio_cfg)
