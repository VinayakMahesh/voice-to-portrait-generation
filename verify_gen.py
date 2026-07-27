import torch
import numpy as np
import sys
sys.path.insert(0, r'c:\Users\USER\OneDrive\Desktop\mini project')
from models.voice_encoder import VoiceEncoder
from models.face_generator import FaceGenerator
from inference.generate import load_audio, audio_to_melspec

with open('verify_out.txt', 'w') as f:
    device = torch.device('cpu')
    f.write("Loading models...\n")
    encoder = VoiceEncoder(n_mels=80, embedding_dim=512)
    generator = FaceGenerator(embedding_dim=512, base_channels=512, img_size=256)

    ckpt = torch.load('checkpoints/best_model.pt', map_location=device)
    encoder.load_state_dict(ckpt['encoder_state_dict'])
    generator.load_state_dict(ckpt['generator_state_dict'])

    encoder.eval()
    generator.eval()

    audio_path = r'data\processed\audio\--ky4axzxbY_00255822.wav'
    y = load_audio(audio_path)
    mel = audio_to_melspec(y)

    with torch.no_grad():
        emb = encoder(mel)
        f.write(f"Embedding stats: mean={emb.mean().item():.4f}, std={emb.std().item():.4f}, min={emb.min().item():.4f}, max={emb.max().item():.4f}\n")
        
        out = generator(emb)
        f.write(f"Generator (eval mode) out: mean={out.mean().item():.4f}, std={out.std().item():.4f}, min={out.min().item():.4f}, max={out.max().item():.4f}\n")
        
        generator.train()
        out_train = generator(emb)
        f.write(f"Generator (train mode) out: mean={out_train.mean().item():.4f}, std={out_train.std().item():.4f}, min={out_train.min().item():.4f}, max={out_train.max().item():.4f}\n")
