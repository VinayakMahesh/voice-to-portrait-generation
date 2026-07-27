import os
import torch
from datasets import load_dataset
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

# ── CONFIG ─────────────────────────────────────────
OUTPUT_DIR    = "celeba_processed"
NUM_IMAGES    = 10000      # start with 10k, increase if training goes well
IMAGE_SIZE    = 512        # SD v1.5 native resolution
# ───────────────────────────────────────────────────

def prepare_dataset():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(f"{OUTPUT_DIR}/images", exist_ok=True)
    os.makedirs(f"{OUTPUT_DIR}/captions", exist_ok=True)

    print("Downloading CelebA from HuggingFace...")
    # This downloads only what's needed — no manual Google Drive login
    dataset = load_dataset(
        "nielsr/CelebA-faces",
        split=f"train[:{NUM_IMAGES}]",
        trust_remote_code=True
    )

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.CenterCrop(IMAGE_SIZE),
    ])

    print(f"Processing {NUM_IMAGES} images...")
    for idx, sample in enumerate(tqdm(dataset)):
        img = sample["image"]
        if img.mode != "RGB":
            img = img.convert("RGB")

        # Center crop + resize to 512x512
        img = transform(img)
        img.save(f"{OUTPUT_DIR}/images/{idx:06d}.png")

        # Generate a simple caption for each image
        # We'll improve this in Step 3
        caption = "a photo of a person, portrait, realistic face, detailed"
        with open(f"{OUTPUT_DIR}/captions/{idx:06d}.txt", "w") as f:
            f.write(caption)

    print(f"\n✓ Processed {NUM_IMAGES} images → {OUTPUT_DIR}/")
    print(f"  Images:   {OUTPUT_DIR}/images/")
    print(f"  Captions: {OUTPUT_DIR}/captions/")

if __name__ == "__main__":
    prepare_dataset()