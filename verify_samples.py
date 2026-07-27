import torch
import numpy as np
from PIL import Image
import os
import sys

samples_dir = r'c:\Users\USER\OneDrive\Desktop\mini project\logs\samples'
if os.path.exists(samples_dir):
    files = sorted(os.listdir(samples_dir))
    if files:
        last_file = files[-1]
        path = os.path.join(samples_dir, last_file)
        img = Image.open(path).convert('RGB')
        arr = np.array(img).astype(np.float32) / 255.0
        
        with open('verify_samples.txt', 'w') as f:
            f.write(f"Sample {last_file}:\n")
            f.write(f"Shape: {arr.shape}\n")
            f.write(f"Mean: {arr.mean():.4f}, Std: {arr.std():.4f}, Min: {arr.min():.4f}, Max: {arr.max():.4f}\n")
