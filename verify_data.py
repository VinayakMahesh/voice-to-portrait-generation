import torch
import numpy as np
import sys
sys.path.insert(0, r'c:\Users\USER\OneDrive\Desktop\mini project')
from inference.generate import load_audio, audio_to_melspec
import yaml
from training.dataset import VoicePortraitDataset

with open('verify_data.txt', 'w') as f:
    # 1. Inference method
    audio_path = r'data\processed\audio\--ky4axzxbY_00255822.wav'
    y = load_audio(audio_path)
    mel_inf = audio_to_melspec(y)
    f.write(f"Inference mel shape: {mel_inf.shape}\n")
    f.write(f"Inference mel stats: mean={mel_inf.mean():.4f}, std={mel_inf.std():.4f}, min={mel_inf.min():.4f}, max={mel_inf.max():.4f}\n")

    # 2. Training method
    with open("config.yaml") as conf_f:
        cfg = yaml.safe_load(conf_f)
    audio_cfg = cfg.get("audio", {})
    audio_cfg["image_size"] = cfg["image"]["size"]
    audio_cfg["segment_duration"] = cfg["dataset"]["min_audio_duration"]
    
    ds = VoicePortraitDataset(processed_dir=cfg["dataset"]["processed_dir"], config=audio_cfg, split="train", augment=False)
    
    # find the pair with exact same audio file
    found_idx = -1
    for i, (p_a, p_f) in enumerate(ds.pairs):
        if "--ky4axzxbY_00255822.wav" in str(p_a):
            found_idx = i
            break
            
    if found_idx >= 0:
        mel_train, face_train = ds[found_idx]
        mel_train = mel_train.unsqueeze(0) # (1, 1, 80, T)
        f.write(f"Train mel shape: {mel_train.shape}\n")
        f.write(f"Train mel stats: mean={mel_train.mean():.4f}, std={mel_train.std():.4f}, min={mel_train.min():.4f}, max={mel_train.max():.4f}\n")
        diff = torch.abs(mel_inf - mel_train)
        f.write(f"Mean Abs Error between inf and train: {diff.mean():.4f}\n")
    else:
        f.write("Audio not found in dataset!\n")

