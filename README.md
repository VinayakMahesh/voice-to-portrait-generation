# Voice-to-Portrait Generation

> **Generate realistic facial portraits from voice recordings using a GAN-based deep learning pipeline.**

---

## 🎯 Project Overview

This project implements a **Voice-to-Portrait Generation System** — a deep learning model that takes a short audio recording of a person's voice and generates a realistic facial portrait.

The architecture is inspired by [Speech2Face (CVPR 2019)](https://arxiv.org/abs/1905.09773) with modern improvements:
- **Progressive GAN** face generation with Self-Attention (SAGAN)
- **Spectral Normalization** throughout for training stability
- **Perceptual + Hinge + Pixel + Embedding** multi-loss training

```
🎤 Voice (WAV) → Mel Spectrogram → CNN Encoder → 512-D Embedding → GAN Decoder → 🖼️ Portrait (256×256)
```

---

## 🗂️ Project Structure

```
mini project/
├── config.yaml                     # All hyperparameters
├── requirements.txt                # Dependencies
├── README.md                       # This file
│
├── data/
│   ├── dataset_downloader.py       # Dataset info & directory setup
│   └── preprocess.py               # Video → (audio, face) pair extraction
│
├── models/
│   ├── voice_encoder.py            # CNN: mel spectrogram → face embedding
│   ├── face_generator.py           # Progressive GAN decoder: embedding → portrait
│   └── discriminator.py            # PatchGAN discriminator
│
├── training/
│   ├── dataset.py                  # PyTorch Dataset & DataLoader
│   ├── losses.py                   # Hinge + Perceptual + Pixel + Embedding losses
│   └── train.py                    # Full GAN training loop
│
├── inference/
│   └── generate.py                 # Audio → Portrait inference script
│
├── app/
│   └── demo.py                     # Gradio web demo
│
├── checkpoints/                    # Saved model weights
├── logs/                           # TensorBoard logs
└── outputs/                        # Generated portraits
```

---

## ⚡ Quick Start

### 1. Setup Environment

```bash
# Create virtual environment
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Get a Dataset

```bash
# See all available datasets
python data/dataset_downloader.py --list

# Get instructions for VoxCeleb2 (recommended)
python data/dataset_downloader.py --info voxceleb2

# Create directory structure
python data/dataset_downloader.py --setup voxceleb2
```

> See [Dataset Guide](#-dataset-guide) below for detailed instructions.

### 3. Preprocess the Dataset

```bash
# Extract (audio, face) pairs from your downloaded videos
python data/preprocess.py --input_dir data/raw/voxceleb2 --output_dir data/processed

# Test with just 5 videos first
python data/preprocess.py --input_dir data/raw/custom --output_dir data/processed --test

# Verify processed data
python data/dataset_downloader.py --verify --processed_dir data/processed
```

### 4. Train the Model

```bash
# Quick sanity check (3 steps)
python training/train.py --config config.yaml --sanity_check

# Full training
python training/train.py --config config.yaml

# Resume from checkpoint
python training/train.py --config config.yaml --resume checkpoints/latest.pt

# Monitor with TensorBoard
tensorboard --logdir logs/
```

### 5. Generate a Portrait

```bash
# Generate from an audio file
python inference/generate.py --audio path/to/voice.wav --output outputs/portrait.png

# With a specific checkpoint
python inference/generate.py --audio voice.wav --checkpoint checkpoints/best_model.pt
```

### 6. Launch the Web Demo

```bash
python app/demo.py
# Open http://localhost:7860 in your browser
```

---

## 📦 Dataset Guide

| Dataset | Size | Registration | Best For |
|---------|------|-------------|----------|
| **VoxCeleb2** | ~65 GB | Required (free) | Full training — 6,112 speakers |
| **HDTF** | ~15 GB | Not required | High-resolution fine-tuning |
| **LRW** | ~33 GB | Required (free) | Lighter alternative |
| **Custom** | Any | Not required | Your own videos |

### VoxCeleb2 (Recommended)
1. Register at: https://www.robots.ox.ac.uk/~vgg/data/voxceleb/vox2.html
2. Await email with credentials (usually < 24h)
3. Download using the official scripts

### Custom Dataset (To get started quickly)
1. Collect MP4 videos with clear face + speech (YouTube, personal recordings)
2. Place in `data/raw/custom/`
3. Run preprocessing → ready to train!

---

## 🧠 Model Architecture

### Voice Encoder (CNN)
```
Input: (B, 1, 80, T)  — Log-Mel Spectrogram
  ↓ 6× Conv + BN + ReLU + MaxPool (freq-axis only)
  ↓ Temporal Average Pooling
  ↓ FC(512) → L2-Normalize
Output: (B, 512)  — Unit-sphere face embedding
```

### Face Generator (Progressive GAN)
```
Input: (B, 512)  — Face embedding
  ↓ Linear → Reshape (512 × 4 × 4)
  ↓ 4 → 8 → 16 → 32 → [Self-Attention] → 64 → 128 → 256
  ↓ TransposedConv + BatchNorm + ReLU (each step)
  ↓ Conv(3) + Tanh
Output: (B, 3, 256, 256)  — RGB Portrait [-1, 1]
```

### Discriminator (PatchGAN)
```
Input: (B, 3, 256, 256)
  ↓ 5× SpectralNorm(Conv) + InstanceNorm + LeakyReLU
Output: (B, 1, H', W')  — Patch-level real/fake scores
```

---

## 📊 Loss Functions

| Loss | Weight | Purpose |
|------|--------|---------|
| Hinge GAN | λ=1.0 | Adversarial → photorealism |
| VGG Perceptual | λ=10.0 | High-level visual features |
| Pixel L1 | λ=5.0 | Low-frequency fidelity |
| Embedding Cosine | λ=2.0 | Voice-face identity alignment |

---

## ⚙️ Configuration

All settings are in `config.yaml`. Key parameters:

```yaml
training:
  batch_size: 16       # Reduce if OOM (try 8 or 4)
  num_epochs: 100
  optimizer:
    lr_generator: 0.0002
    lr_discriminator: 0.0002

model:
  voice_encoder:
    embedding_dim: 512
  face_generator:
    base_channels: 512   # Reduce to 256 for less VRAM
```

---

## 💻 Hardware Requirements

| Setup | RAM | VRAM | Training Time (est.) |
|-------|-----|------|---------------------|
| **Recommended** | 16 GB | 8+ GB GPU | 2–5 days (VoxCeleb2) |
| **Minimum** | 8 GB | 4 GB GPU | 1+ week |
| **CPU only** | 16 GB | — | Very slow (not recommended) |

---

## 📈 Expected Results

After **full training on VoxCeleb2**:
- Generated portraits will show approximate demographic features (age, gender, skin tone) correlated with voice characteristics
- Face identity will NOT be exact — this is by design (the model generalizes from voice → face statistics)
- Best results with 50–100 epochs of training

---

## 🔬 References

1. [Speech2Face: Learning the Face Behind a Voice](https://arxiv.org/abs/1905.09773) (CVPR 2019)
2. [Self-Attention Generative Adversarial Networks](https://arxiv.org/abs/1805.08318) (SAGAN, 2019)
3. [Spectral Normalization for GANs](https://arxiv.org/abs/1802.05957) (SNGAN, 2018)
4. [VoxCeleb2: Deep Speaker Recognition](https://arxiv.org/abs/1806.05629)

---

*Built with PyTorch · Gradio · Librosa · OpenCV · facenet-pytorch*
